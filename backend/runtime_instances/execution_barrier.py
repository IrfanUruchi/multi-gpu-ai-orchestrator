from __future__ import annotations

from dataclasses import replace

from backend.runtime_instances.docker import (
    ContainerInspection,
)
from backend.runtime_instances.launch_gate import (
    RuntimeInstanceLaunchPreparation,
)
from backend.runtime_instances.lifecycle import (
    RuntimeInstanceDockerError,
    RuntimeInstanceImageMissingError,
    RuntimeInstanceLifecycleService,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
)
from backend.runtime_instances.service import (
    RuntimeInstanceConflictError,
    RuntimeInstanceValidationError,
)


# RUNTIME_INSTANCE_EXECUTION_BARRIER_V2_4D4D4A3D2
#
# This is the first production-capable execution boundary
# for the new Vulkan trust chain.
#
# It is intentionally NOT wired to the router yet.


class RuntimeInstanceImageIdentityError(
    RuntimeInstanceDockerError
):
    """The locally installed image no longer matches authority."""

    pass


class RuntimeInstanceExecutionBarrier:
    def __init__(
        self,
        *,
        lifecycle_service: (
            RuntimeInstanceLifecycleService
            | None
        ) = None,
    ) -> None:
        self.lifecycle = (
            lifecycle_service
            or RuntimeInstanceLifecycleService()
        )

        # The barrier and lifecycle MUST observe the same
        # Docker engine/manager.
        self.docker = (
            self.lifecycle.docker_manager
        )

    def execute(
        self,
        preparation: RuntimeInstanceLaunchPreparation,
    ) -> RuntimeInstance:
        if preparation.mode == "legacy_provision":
            return self._execute_legacy(
                preparation
            )

        if (
            preparation.mode
            == "vulkan_fresh_reprovision"
        ):
            return self._execute_vulkan(
                preparation
            )

        raise RuntimeInstanceValidationError(
            "Unknown runtime launch preparation mode: "
            f"{preparation.mode!r}."
        )

    def _execute_legacy(
        self,
        preparation: RuntimeInstanceLaunchPreparation,
    ) -> RuntimeInstance:
        if preparation.runtime_id not in {
            "llamacpp-cuda",
            "llamacpp-cpu",
        }:
            raise RuntimeInstanceValidationError(
                "Legacy provisioning is restricted to "
                "the frozen CUDA/CPU runtimes."
            )

        if preparation.replace_existing_container:
            raise RuntimeInstanceValidationError(
                "Legacy provisioning must not request "
                "fresh-container replacement."
            )

        if preparation.expected_image_id is not None:
            raise RuntimeInstanceValidationError(
                "Legacy provisioning must not carry a "
                "Vulkan immutable-image requirement."
            )

        # Exact established lifecycle path.
        return self.lifecycle.provision_and_start(
            preparation.instance_id,
            spec=preparation.spec,
        )

    def _execute_vulkan(
        self,
        preparation: RuntimeInstanceLaunchPreparation,
    ) -> RuntimeInstance:
        if (
            preparation.runtime_id
            != "llamacpp-vulkan"
        ):
            raise RuntimeInstanceValidationError(
                "Fresh Vulkan reprovisioning requires "
                "runtime_id='llamacpp-vulkan'."
            )

        if not preparation.replace_existing_container:
            raise RuntimeInstanceValidationError(
                "Vulkan execution requires the "
                "fresh-container replacement policy."
            )

        expected_image_id = str(
            preparation.expected_image_id
            or ""
        ).strip()

        if (
            not expected_image_id.startswith(
                "sha256:"
            )
            or not expected_image_id[
                len("sha256:"):
            ]
        ):
            raise RuntimeInstanceValidationError(
                "Vulkan execution requires a Docker "
                "sha256 immutable image ID."
            )

        evidence = (
            preparation.vulkan_preparation
        )

        if (
            evidence is None
            or not evidence.authorized
            or evidence.spec
            != preparation.spec
            or evidence.pack_after is None
            or str(
                evidence.pack_after.image_id
                or ""
            ).strip()
            != expected_image_id
        ):
            raise RuntimeInstanceValidationError(
                "Vulkan launch preparation no longer "
                "matches its authorized A3C1 evidence."
            )

        instance = (
            self.lifecycle
            .instance_service
            .require_instance(
                preparation.instance_id
            )
        )

        if (
            instance.runtime_id
            != preparation.runtime_id
        ):
            raise RuntimeInstanceValidationError(
                "Launch preparation runtime does not "
                "match the persisted instance."
            )

        if (
            preparation.spec.container_name
            != instance.container_name
        ):
            # Validate before ANY stale-container removal.
            raise RuntimeInstanceValidationError(
                "Launch preparation container name does "
                "not match the persisted instance."
            )

        required_labels = {
            "mgai.instance_id="
            + instance.instance_id,
            "mgai.runtime_id="
            + instance.runtime_id,
        }

        if not required_labels.issubset(
            set(
                preparation.spec.labels
            )
        ):
            raise RuntimeInstanceValidationError(
                "Vulkan launch specification does not "
                "carry the managed instance ownership "
                "labels."
            )

        reference = (
            instance.container_id
            or instance.container_name
        )

        existing = (
            self.docker.inspect_container(
                reference
            )
        )

        self._raise_inspection_error(
            instance.instance_id,
            existing,
        )

        if existing.exists:
            if existing.running:
                raise RuntimeInstanceConflictError(
                    f"Instance '{instance.instance_id}' "
                    "already has a running Docker "
                    "container. Normal start will not "
                    "replace live inference."
                )

            self._require_owned_container(
                existing,
                instance_id=(
                    instance.instance_id
                ),
                runtime_id=(
                    instance.runtime_id
                ),
            )

        # Identity must still match BEFORE any destructive
        # stale-container removal.
        self._require_image_identity(
            image=preparation.spec.image,
            expected_image_id=(
                expected_image_id
            ),
        )

        if existing.exists:
            # If this instance record did not yet retain the
            # Docker ID, adopt the proven owned container by
            # exact immutable container ID before removal.
            #
            # This prevents a later name-resolution race from
            # redirecting the removal operation.
            if (
                instance.container_id is None
                and existing.container_id
            ):
                self.lifecycle.adopt_container(
                    instance.instance_id,
                    container_reference=(
                        existing.container_id
                    ),
                )

            self.lifecycle.remove_container(
                instance.instance_id
            )

        # Re-check the MUTABLE Runtime Pack tag after any
        # stale-container removal.
        #
        # If it changed while we were cleaning up, fail
        # before Docker create.
        self._require_image_identity(
            image=preparation.spec.image,
            expected_image_id=(
                expected_image_id
            ),
        )

        # Final Docker create uses the immutable image ID,
        # not the tag.
        #
        # Even if the tag is re-pointed after the check,
        # Docker receives the exact image object authorized
        # by A3C1.
        pinned_spec = replace(
            preparation.spec,
            image=expected_image_id,
        )

        # Fresh-only lifecycle refuses ALL existing
        # containers. This closes the container-appearance
        # race between our stale-container check and Docker
        # create.
        return (
            self.lifecycle
            .provision_fresh_and_start(
                instance.instance_id,
                spec=pinned_spec,
            )
        )

    def _require_image_identity(
        self,
        *,
        image: str,
        expected_image_id: str,
    ) -> None:
        current_image_id = (
            self.docker.image_id(
                image
            )
        )

        if current_image_id is None:
            raise RuntimeInstanceImageMissingError(
                f"Runtime image '{image}' is no longer "
                "inspectable locally. Runtime Packs must "
                "restore it explicitly."
            )

        if (
            current_image_id
            != expected_image_id
        ):
            raise RuntimeInstanceImageIdentityError(
                "Runtime image identity changed after "
                "Vulkan activation authorization: "
                f"expected '{expected_image_id}', "
                f"found '{current_image_id}'."
            )

    def _raise_inspection_error(
        self,
        instance_id: str,
        inspection: ContainerInspection,
    ) -> None:
        if not inspection.error:
            return

        self.lifecycle.instance_service.mark_error(
            instance_id,
            error=inspection.error,
        )

        raise RuntimeInstanceDockerError(
            inspection.error
        )

    @staticmethod
    def _require_owned_container(
        inspection: ContainerInspection,
        *,
        instance_id: str,
        runtime_id: str,
    ) -> None:
        raw = (
            inspection.raw
            if isinstance(
                inspection.raw,
                dict,
            )
            else {}
        )

        config = (
            raw.get("Config")
            if isinstance(
                raw.get("Config"),
                dict,
            )
            else {}
        )

        labels = (
            config.get("Labels")
            if isinstance(
                config.get("Labels"),
                dict,
            )
            else {}
        )

        if (
            labels.get(
                "mgai.managed"
            )
            != "true"
            or labels.get(
                "mgai.instance_id"
            )
            != instance_id
            or labels.get(
                "mgai.runtime_id"
            )
            != runtime_id
        ):
            raise RuntimeInstanceConflictError(
                "A Docker container occupies this "
                "managed instance reference but its "
                "ownership labels do not match. It will "
                "not be removed automatically."
            )
