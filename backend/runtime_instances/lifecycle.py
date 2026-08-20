from __future__ import annotations

from backend.runtime_instances.docker import (
    ContainerInspection,
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceHealth,
    RuntimeInstanceStatus,
    RuntimeInstanceUpdate,
    utc_now,
)
from backend.runtime_instances.service import (
    RuntimeInstanceConflictError,
    RuntimeInstanceService,
    RuntimeInstanceValidationError,
)


class RuntimeInstanceDockerError(Exception):
    pass


# RUNTIME_PACK_AUTHORITY_V2_1A2
class RuntimeInstanceImageMissingError(
    RuntimeInstanceDockerError
):
    """The runtime must be installed through Runtime Packs."""

    pass


class RuntimeInstanceContainerMissingError(
    RuntimeInstanceDockerError
):
    pass


class RuntimeInstanceLifecycleService:
    def __init__(
        self,
        *,
        instance_service: (
            RuntimeInstanceService | None
        ) = None,
        docker_manager: (
            RuntimeInstanceDockerManager | None
        ) = None,
    ) -> None:
        self.instance_service = (
            instance_service
            or RuntimeInstanceService()
        )
        self.docker_manager = (
            docker_manager
            or RuntimeInstanceDockerManager()
        )

    def adopt_container(
        self,
        instance_id: str,
        *,
        container_reference: str,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        if instance.container_id is not None:
            raise RuntimeInstanceConflictError(
                f"Instance '{instance_id}' already "
                "owns a Docker container."
            )

        inspection = (
            self.docker_manager.inspect_container(
                container_reference
            )
        )

        self._raise_for_inspection(
            inspection,
            container_reference=container_reference,
        )

        assert inspection.container_id is not None

        status, health = self._mapped_state(
            inspection
        )

        return self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                container_id=inspection.container_id,
                container_name=(
                    inspection.container_name
                    or instance.container_name
                ),
                image=inspection.image,
                image_id=inspection.image_id,
                status=status,
                health=health,
                started_at=(
                    utc_now()
                    if inspection.running
                    else instance.started_at
                ),
                stopped_at=(
                    None
                    if inspection.running
                    else utc_now()
                ),
                error=None,
            ),
        )

    def reconcile_instance(
        self,
        instance_id: str,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        reference = self._container_reference(
            instance
        )

        inspection = (
            self.docker_manager.inspect_container(
                reference
            )
        )

        if inspection.error:
            return self.instance_service.mark_error(
                instance_id,
                error=inspection.error,
            )

        if not inspection.exists:
            return self.instance_service.update_instance(
                instance_id,
                RuntimeInstanceUpdate(
                    status=RuntimeInstanceStatus.ERROR,
                    health=(
                        RuntimeInstanceHealth.UNHEALTHY
                    ),
                    container_id=None,
                    error=(
                        "The managed Docker container "
                        "no longer exists."
                    ),
                ),
            )

        status, health = self._mapped_state(
            inspection
        )

        return self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                status=status,
                health=health,
                container_id=inspection.container_id,
                container_name=(
                    inspection.container_name
                    or instance.container_name
                ),
                image=(
                    inspection.image
                    or instance.image
                ),
                image_id=(
                    inspection.image_id
                    or instance.image_id
                ),
                stopped_at=(
                    utc_now()
                    if not inspection.running
                    else None
                ),
                error=None,
            ),
        )

    def start_instance(
        self,
        instance_id: str,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        reference = self._container_reference(
            instance
        )

        inspection = (
            self.docker_manager.inspect_container(
                reference
            )
        )

        self._raise_for_inspection(
            inspection,
            container_reference=reference,
        )

        if inspection.running:
            return self.reconcile_instance(
                instance_id
            )

        self.instance_service.mark_starting(
            instance_id
        )

        result = (
            self.docker_manager.start_container(
                reference
            )
        )

        if not result.success:
            self.instance_service.mark_error(
                instance_id,
                error=(
                    result.error
                    or "Docker container start failed."
                ),
            )

            raise RuntimeInstanceDockerError(
                result.error
                or "Docker container start failed."
            )

        return self.reconcile_instance(
            instance_id
        )

    def stop_instance(
        self,
        instance_id: str,
        *,
        timeout_seconds: int = 20,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        reference = self._container_reference(
            instance
        )

        inspection = (
            self.docker_manager.inspect_container(
                reference
            )
        )

        self._raise_for_inspection(
            inspection,
            container_reference=reference,
        )

        if not inspection.running:
            return self.reconcile_instance(
                instance_id
            )

        self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                status=(
                    RuntimeInstanceStatus.STOPPING
                ),
                health=(
                    RuntimeInstanceHealth.UNKNOWN
                ),
            ),
        )

        result = (
            self.docker_manager.stop_container(
                reference,
                timeout_seconds=timeout_seconds,
            )
        )

        if not result.success:
            self.instance_service.mark_error(
                instance_id,
                error=(
                    result.error
                    or "Docker container stop failed."
                ),
            )

            raise RuntimeInstanceDockerError(
                result.error
                or "Docker container stop failed."
            )

        return self.reconcile_instance(
            instance_id
        )

    def restart_instance(
        self,
        instance_id: str,
        *,
        timeout_seconds: int = 20,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        reference = self._container_reference(
            instance
        )

        inspection = (
            self.docker_manager.inspect_container(
                reference
            )
        )

        self._raise_for_inspection(
            inspection,
            container_reference=reference,
        )

        self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                status=(
                    RuntimeInstanceStatus.RESTARTING
                ),
                health=(
                    RuntimeInstanceHealth.STARTING
                ),
                error=None,
            ),
        )

        result = (
            self.docker_manager.restart_container(
                reference,
                timeout_seconds=timeout_seconds,
            )
        )

        if not result.success:
            self.instance_service.mark_error(
                instance_id,
                error=(
                    result.error
                    or (
                        "Docker container restart "
                        "failed."
                    )
                ),
            )

            raise RuntimeInstanceDockerError(
                result.error
                or "Docker container restart failed."
            )

        return self.reconcile_instance(
            instance_id
        )

    def remove_container(
        self,
        instance_id: str,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        reference = self._container_reference(
            instance
        )

        inspection = (
            self.docker_manager.inspect_container(
                reference
            )
        )

        if inspection.error:
            raise RuntimeInstanceDockerError(
                inspection.error
            )

        if not inspection.exists:
            return self.instance_service.update_instance(
                instance_id,
                RuntimeInstanceUpdate(
                    container_id=None,
                    status=(
                        RuntimeInstanceStatus.STOPPED
                    ),
                    health=(
                        RuntimeInstanceHealth.UNKNOWN
                    ),
                    error=None,
                ),
            )

        if inspection.running:
            raise RuntimeInstanceConflictError(
                f"Instance '{instance_id}' is running. "
                "Stop it before removing its container."
            )

        self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                status=(
                    RuntimeInstanceStatus.REMOVING
                )
            ),
        )

        result = (
            self.docker_manager.remove_container(
                reference
            )
        )

        if not result.success:
            self.instance_service.mark_error(
                instance_id,
                error=(
                    result.error
                    or (
                        "Docker container removal "
                        "failed."
                    )
                ),
            )

            raise RuntimeInstanceDockerError(
                result.error
                or "Docker container removal failed."
            )

        return self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                container_id=None,
                status=RuntimeInstanceStatus.STOPPED,
                health=RuntimeInstanceHealth.UNKNOWN,
                stopped_at=utc_now(),
                error=None,
            ),
        )


    def provision_and_start(
        self,
        instance_id: str,
        *,
        spec: ManagedContainerSpec,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        if (
            spec.container_name
            != instance.container_name
        ):
            raise RuntimeInstanceValidationError(
                "Container specification name must "
                "match the managed instance name."
            )

        existing_reference = (
            instance.container_id
            or instance.container_name
        )

        existing = (
            self.docker_manager.inspect_container(
                existing_reference
            )
        )

        if existing.error:
            self.instance_service.mark_error(
                instance_id,
                error=existing.error,
            )

            raise RuntimeInstanceDockerError(
                existing.error
            )

        if existing.exists:
            if existing.container_id:
                self.instance_service.update_instance(
                    instance_id,
                    RuntimeInstanceUpdate(
                        container_id=(
                            existing.container_id
                        ),
                        container_name=(
                            existing.container_name
                            or instance.container_name
                        ),
                        image=(
                            existing.image
                            or spec.image
                        ),
                        image_id=(
                            existing.image_id
                        ),
                        error=None,
                    ),
                )

            if existing.running:
                return self.reconcile_instance(
                    instance_id
                )

            return self.start_instance(
                instance_id
            )

        # Runtime Packs are the ONLY installation
        # authority. Managed runtime lifecycle may inspect
        # an image, but it must never download one.
        if not self.docker_manager.image_exists(
            spec.image
        ):
            raise RuntimeInstanceImageMissingError(
                f"Runtime image '{spec.image}' is "
                "not installed. Install the "
                "corresponding Runtime Pack before "
                "starting this instance."
            )

        create_result = (
            self.docker_manager.create_container(
                spec
            )
        )

        if not create_result.success:
            error = (
                create_result.error
                or (
                    "Docker container creation "
                    "failed."
                )
            )

            self.instance_service.mark_error(
                instance_id,
                error=error,
            )

            raise RuntimeInstanceDockerError(
                error
            )

        container_id = (
            create_result.output.strip()
        )

        self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                container_id=container_id,
                container_name=(
                    spec.container_name
                ),
                image=spec.image,
                status=(
                    RuntimeInstanceStatus.CREATED
                ),
                health=(
                    RuntimeInstanceHealth.UNKNOWN
                ),
                error=None,
            ),
        )

        return self.start_instance(
            instance_id
        )


    # FRESH_CONTAINER_PROVISION_V2_4D4D4A3D2
    #
    # Fresh provisioning is deliberately separate from the
    # established provision_and_start() contract.
    #
    # provision_and_start() intentionally reuses an existing
    # managed container.
    #
    # This method NEVER reuses one. It is the execution-side
    # primitive for runtime bindings whose container geometry
    # is backed by fresh, volatile evidence.
    def provision_fresh_and_start(
        self,
        instance_id: str,
        *,
        spec: ManagedContainerSpec,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        if (
            spec.container_name
            != instance.container_name
        ):
            raise RuntimeInstanceValidationError(
                "Container specification name must "
                "match the managed instance name."
            )

        existing_reference = (
            instance.container_id
            or instance.container_name
        )

        existing = (
            self.docker_manager.inspect_container(
                existing_reference
            )
        )

        if existing.error:
            self.instance_service.mark_error(
                instance_id,
                error=existing.error,
            )

            raise RuntimeInstanceDockerError(
                existing.error
            )

        # Critical difference from provision_and_start():
        #
        # NEVER reconcile, start, or otherwise reuse an
        # existing container.
        if existing.exists:
            raise RuntimeInstanceConflictError(
                f"Instance '{instance_id}' still has "
                "a Docker container. Fresh provisioning "
                "requires the old container to be absent."
            )

        # Runtime Packs remain the sole installation
        # authority. This method may only inspect the exact
        # image reference supplied by the execution barrier.
        if not self.docker_manager.image_exists(
            spec.image
        ):
            raise RuntimeInstanceImageMissingError(
                f"Runtime image '{spec.image}' is "
                "not installed. Install the "
                "corresponding Runtime Pack before "
                "starting this instance."
            )

        create_result = (
            self.docker_manager.create_container(
                spec
            )
        )

        if not create_result.success:
            error = (
                create_result.error
                or (
                    "Docker container creation "
                    "failed."
                )
            )

            self.instance_service.mark_error(
                instance_id,
                error=error,
            )

            raise RuntimeInstanceDockerError(
                error
            )

        container_id = (
            create_result.output.strip()
        )

        self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                container_id=container_id,
                container_name=(
                    spec.container_name
                ),
                image=spec.image,
                status=(
                    RuntimeInstanceStatus.CREATED
                ),
                health=(
                    RuntimeInstanceHealth.UNKNOWN
                ),
                error=None,
            ),
        )

        return self.start_instance(
            instance_id
        )

    def get_logs(
        self,
        instance_id: str,
        *,
        tail: int = 200,
    ) -> str:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        reference = self._container_reference(
            instance
        )

        result = (
            self.docker_manager.container_logs(
                reference,
                tail=tail,
            )
        )

        if not result.success:
            raise RuntimeInstanceDockerError(
                result.error
                or "Docker log retrieval failed."
            )

        return result.output

    @staticmethod
    def _container_reference(
        instance: RuntimeInstance,
    ) -> str:
        reference = (
            instance.container_id
            or instance.container_name
        )

        if not reference.strip():
            raise RuntimeInstanceValidationError(
                f"Instance '{instance.instance_id}' "
                "has no Docker container reference."
            )

        return reference

    @staticmethod
    def _raise_for_inspection(
        inspection: ContainerInspection,
        *,
        container_reference: str,
    ) -> None:
        if inspection.error:
            raise RuntimeInstanceDockerError(
                inspection.error
            )

        if not inspection.exists:
            raise RuntimeInstanceContainerMissingError(
                f"Docker container "
                f"'{container_reference}' does not exist."
            )

    @staticmethod
    def _mapped_state(
        inspection: ContainerInspection,
    ) -> tuple[
        RuntimeInstanceStatus,
        RuntimeInstanceHealth,
    ]:
        if inspection.running:
            if inspection.health == "unhealthy":
                return (
                    RuntimeInstanceStatus.RUNNING,
                    RuntimeInstanceHealth.UNHEALTHY,
                )

            if inspection.health == "starting":
                return (
                    RuntimeInstanceStatus.STARTING,
                    RuntimeInstanceHealth.STARTING,
                )

            return (
                RuntimeInstanceStatus.RUNNING,
                RuntimeInstanceHealth.HEALTHY,
            )

        if inspection.state == "created":
            return (
                RuntimeInstanceStatus.CREATED,
                RuntimeInstanceHealth.UNKNOWN,
            )

        if inspection.state in {
            "exited",
            "dead",
            "removing",
        }:
            health = (
                RuntimeInstanceHealth.UNHEALTHY
                if inspection.exit_code
                not in {None, 0}
                else RuntimeInstanceHealth.UNKNOWN
            )

            return (
                RuntimeInstanceStatus.STOPPED,
                health,
            )

        return (
            RuntimeInstanceStatus.STOPPED,
            RuntimeInstanceHealth.UNKNOWN,
        )
