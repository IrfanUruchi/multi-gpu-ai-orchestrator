from __future__ import annotations

from dataclasses import dataclass

from typing import Literal

from backend.runtime_binding.vulkan_orchestration import (
    VulkanActivationOrchestrator,
    VulkanActivationPreparation,
)
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
    RuntimeInstanceValidationError,
)


# RUNTIME_INSTANCE_LAUNCH_GATE_V2_4D4D4A3D1
#
# This module establishes policy/preparation authority only.
#
# It DOES NOT:
#
# - call RuntimeInstanceLifecycleService
# - create/start/stop/remove/restart Docker containers
# - persist Vulkan render-node/runtime-local identity
#
# A later milestone owns the execution barrier.


LaunchPreparationMode = Literal[
    "legacy_provision",
    "vulkan_fresh_reprovision",
]


RestartPreparationMode = Literal[
    "legacy_raw_restart",
    "vulkan_fresh_reprovision",
]


@dataclass(
    frozen=True,
    slots=True,
)
class RuntimeInstanceLaunchPreparation:
    instance_id: str
    runtime_id: str

    mode: LaunchPreparationMode

    spec: ManagedContainerSpec

    # Existing CUDA/CPU semantics allow lifecycle to reuse
    # an already-created container.
    #
    # Vulkan may NOT do that because render-node and
    # runtime-local identity are volatile evidence.
    replace_existing_container: bool

    # Vulkan A3C1 proves the immutable Docker image identity.
    #
    # A later execution barrier must ensure this exact image
    # identity is still the one that reaches Docker create.
    expected_image_id: str | None = None

    vulkan_preparation: (
        VulkanActivationPreparation
        | None
    ) = None


class RuntimeInstanceLaunchGate:
    def __init__(
        self,
        *,
        instance_service: (
            RuntimeInstanceService
            | None
        ) = None,
        vulkan_orchestrator: (
            VulkanActivationOrchestrator
            | None
        ) = None,
    ) -> None:
        self.instance_service = (
            instance_service
            or RuntimeInstanceService()
        )

        self.vulkan_orchestrator = (
            vulkan_orchestrator
        )

    def prepare_start(
        self,
        instance_id: str,
        *,
        host_models_directory: str,
        container_model_path: (
            str
            | None
        ) = None,
        context_size: (
            int
            | None
        ) = None,
        parallel: int = 1,
    ) -> RuntimeInstanceLaunchPreparation:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        if instance.runtime_id in {
            "llamacpp-cuda",
            "llamacpp-cpu",
        }:
            return (
                self._prepare_legacy_start(
                    instance,
                    host_models_directory=(
                        host_models_directory
                    ),
                    container_model_path=(
                        container_model_path
                    ),
                    context_size=context_size,
                    parallel=parallel,
                )
            )

        if (
            instance.runtime_id
            == "llamacpp-vulkan"
        ):
            return (
                self._prepare_vulkan_start(
                    instance,
                    host_models_directory=(
                        host_models_directory
                    ),
                    container_model_path=(
                        container_model_path
                    ),
                    context_size=context_size,
                    parallel=parallel,
                )
            )

        raise RuntimeInstanceValidationError(
            "Managed launch gate currently supports "
            "'llamacpp-cuda', 'llamacpp-cpu', and "
            "'llamacpp-vulkan'."
        )

    def restart_mode(
        self,
        instance_id: str,
    ) -> RestartPreparationMode:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        if instance.runtime_id in {
            "llamacpp-cuda",
            "llamacpp-cpu",
        }:
            return "legacy_raw_restart"

        if (
            instance.runtime_id
            == "llamacpp-vulkan"
        ):
            # Fresh A3C1 requires start-equivalent inputs,
            # including host_models_directory.
            #
            # The current restart API does not carry those
            # inputs, so production wiring remains closed.
            return "vulkan_fresh_reprovision"

        raise RuntimeInstanceValidationError(
            "Managed restart gate currently supports "
            "'llamacpp-cuda', 'llamacpp-cpu', and "
            "'llamacpp-vulkan'."
        )

    def _prepare_legacy_start(
        self,
        instance: RuntimeInstance,
        *,
        host_models_directory: str,
        container_model_path: (
            str
            | None
        ),
        context_size: (
            int
            | None
        ),
        parallel: int,
    ) -> RuntimeInstanceLaunchPreparation:
        spec = build_llamacpp_container_spec(
            instance,
            host_models_directory=(
                host_models_directory
            ),
            container_model_path=(
                container_model_path
            ),
            context_size=context_size,
            parallel=parallel,
        )

        return RuntimeInstanceLaunchPreparation(
            instance_id=instance.instance_id,
            runtime_id=instance.runtime_id,
            mode="legacy_provision",
            spec=spec,
            replace_existing_container=False,
            expected_image_id=None,
            vulkan_preparation=None,
        )

    def _prepare_vulkan_start(
        self,
        instance: RuntimeInstance,
        *,
        host_models_directory: str,
        container_model_path: (
            str
            | None
        ),
        context_size: (
            int
            | None
        ),
        parallel: int,
    ) -> RuntimeInstanceLaunchPreparation:
        if self.vulkan_orchestrator is None:
            raise RuntimeInstanceValidationError(
                "Vulkan launch requires a configured "
                "fresh activation orchestrator."
            )

        preparation = (
            self.vulkan_orchestrator.prepare(
                instance=instance,
                host_models_directory=(
                    host_models_directory
                ),
                container_model_path=(
                    container_model_path
                ),
                context_size=context_size,
                parallel=parallel,
            )
        )

        if (
            not preparation.authorized
            or preparation.spec is None
        ):
            raise RuntimeInstanceValidationError(
                "Vulkan activation preparation denied: "
                + preparation.reason
            )

        if preparation.pack_after is None:
            raise RuntimeInstanceValidationError(
                "Authorized Vulkan preparation omitted "
                "the final Runtime Pack authority."
            )

        image_id = str(
            preparation.pack_after.image_id
            or ""
        ).strip()

        if not image_id:
            raise RuntimeInstanceValidationError(
                "Authorized Vulkan preparation omitted "
                "the verified immutable image ID."
            )

        return RuntimeInstanceLaunchPreparation(
            instance_id=instance.instance_id,
            runtime_id=instance.runtime_id,
            mode="vulkan_fresh_reprovision",
            spec=preparation.spec,
            replace_existing_container=True,
            expected_image_id=image_id,
            vulkan_preparation=preparation,
        )
