from __future__ import annotations

from threading import Lock

from backend.runtimes.docker import (
    DockerRuntimeManager,
)
from backend.runtimes.registry import RuntimeRegistry
from backend.schemas.runtime_registry import (
    RuntimeActionResponse,
    RuntimeContainerLog,
    RuntimeDefinition,
    RuntimeImageDetails,
    RuntimeLifecycleStatus,
    RuntimeListResponse,
    RuntimeLogsResponse,
    RuntimeRecord,
)


class RuntimeNotFoundError(Exception):
    pass


class RuntimeInUseError(Exception):
    pass


class RuntimeOperationError(Exception):
    pass



# RUNTIME_PACK_AUTHORITY_V2_1A3
class RuntimeMutationDeprecatedError(
    RuntimeOperationError
):
    """Runtime image lifecycle belongs to Runtime Packs."""

    def __init__(
        self,
        runtime_id: str,
        action: str,
    ) -> None:
        endpoint = (
            f"/api/v1/runtime-packs/{runtime_id}"
        )

        if action in {
            "install",
            "update",
        }:
            endpoint += f"/{action}"

        super().__init__(
            "Runtime Registry image lifecycle "
            "operations have moved to Runtime Packs. "
            f"Use {endpoint}."
        )


class RuntimeService:
    def __init__(
        self,
        *,
        registry: RuntimeRegistry | None = None,
        docker_manager: DockerRuntimeManager | None = None,
    ) -> None:
        self.registry = registry or RuntimeRegistry()
        self.docker_manager = (
            docker_manager or DockerRuntimeManager()
        )

        self._operation_states: dict[
            str,
            RuntimeLifecycleStatus,
        ] = {}

        self._operation_lock = Lock()

    def list_runtimes(self) -> RuntimeListResponse:
        runtimes = [
            self._build_runtime_record(definition)
            for definition
            in self.registry.list_definitions()
        ]

        return RuntimeListResponse(
            runtimes=runtimes,
            count=len(runtimes),
        )

    def get_runtime(
        self,
        runtime_id: str,
    ) -> RuntimeRecord | None:
        definition = self.registry.get_definition(
            runtime_id
        )

        if definition is None:
            return None

        return self._build_runtime_record(definition)

    def install_runtime(
        self,
        runtime_id: str,
    ) -> RuntimeActionResponse:
        self._require_definition(
            runtime_id
        )

        raise RuntimeMutationDeprecatedError(
            runtime_id,
            "install",
        )

    def update_runtime(
        self,
        runtime_id: str,
    ) -> RuntimeActionResponse:
        self._require_definition(
            runtime_id
        )

        raise RuntimeMutationDeprecatedError(
            runtime_id,
            "update",
        )

    def remove_runtime(
        self,
        runtime_id: str,
    ) -> RuntimeActionResponse:
        self._require_definition(
            runtime_id
        )

        raise RuntimeMutationDeprecatedError(
            runtime_id,
            "remove",
        )

    def get_runtime_logs(
        self,
        runtime_id: str,
        *,
        tail: int = 200,
    ) -> RuntimeLogsResponse:
        definition = self._require_definition(
            runtime_id
        )

        containers = (
            self.docker_manager.list_running_containers(
                definition.image
            )
        )

        if isinstance(containers, str):
            raise RuntimeOperationError(
                containers
            )

        logs: list[RuntimeContainerLog] = []

        for container in containers:
            result = self.docker_manager.container_logs(
                container.container_id,
                tail=tail,
            )

            if not result.success:
                raise RuntimeOperationError(
                    result.error
                    or (
                        "Could not retrieve logs for "
                        f"container {container.container_id}."
                    )
                )

            logs.append(
                RuntimeContainerLog(
                    container_id=(
                        container.container_id
                    ),
                    container_name=(
                        container.container_name
                    ),
                    logs=result.output,
                )
            )

        return RuntimeLogsResponse(
            runtime_id=runtime_id,
            containers=logs,
            count=len(logs),
        )

    def _build_runtime_record(
        self,
        definition: RuntimeDefinition,
    ) -> RuntimeRecord:
        operation_state = self._get_operation_state(
            definition.runtime_id
        )

        if operation_state is not None:
            return RuntimeRecord(
                runtime_id=definition.runtime_id,
                display_name=definition.display_name,
                backend=definition.backend,
                image=definition.image,
                description=definition.description,
                status=operation_state,
                installed=(
                    operation_state
                    not in {
                        RuntimeLifecycleStatus.PULLING,
                        RuntimeLifecycleStatus.NOT_INSTALLED,
                    }
                ),
                running_instances=0,
                enabled=definition.enabled,
                capabilities=definition.capabilities,
            )

        image_inspection = (
            self.docker_manager.inspect_image(
                definition.image
            )
        )

        if image_inspection.error:
            return RuntimeRecord(
                runtime_id=definition.runtime_id,
                display_name=definition.display_name,
                backend=definition.backend,
                image=definition.image,
                description=definition.description,
                status=RuntimeLifecycleStatus.ERROR,
                installed=False,
                running_instances=0,
                enabled=definition.enabled,
                capabilities=definition.capabilities,
                error=image_inspection.error,
            )

        if not image_inspection.installed:
            return RuntimeRecord(
                runtime_id=definition.runtime_id,
                display_name=definition.display_name,
                backend=definition.backend,
                image=definition.image,
                description=definition.description,
                status=(
                    RuntimeLifecycleStatus.NOT_INSTALLED
                ),
                installed=False,
                running_instances=0,
                enabled=definition.enabled,
                capabilities=definition.capabilities,
            )

        container_inspection = (
            self.docker_manager.count_running_containers(
                definition.image
            )
        )

        if container_inspection.error:
            return RuntimeRecord(
                runtime_id=definition.runtime_id,
                display_name=definition.display_name,
                backend=definition.backend,
                image=definition.image,
                description=definition.description,
                status=RuntimeLifecycleStatus.ERROR,
                installed=True,
                running_instances=0,
                enabled=definition.enabled,
                capabilities=definition.capabilities,
                image_details=self._image_details(
                    image_inspection.details
                ),
                error=container_inspection.error,
            )

        running_instances = (
            container_inspection.running_instances
        )

        status = (
            RuntimeLifecycleStatus.RUNNING
            if running_instances > 0
            else RuntimeLifecycleStatus.READY
        )

        return RuntimeRecord(
            runtime_id=definition.runtime_id,
            display_name=definition.display_name,
            backend=definition.backend,
            image=definition.image,
            description=definition.description,
            status=status,
            installed=True,
            running_instances=running_instances,
            enabled=definition.enabled,
            capabilities=definition.capabilities,
            image_details=self._image_details(
                image_inspection.details
            ),
        )

    def _require_definition(
        self,
        runtime_id: str,
    ) -> RuntimeDefinition:
        definition = self.registry.get_definition(
            runtime_id
        )

        if definition is None:
            raise RuntimeNotFoundError(
                runtime_id
            )

        return definition

    def _set_operation_state(
        self,
        runtime_id: str,
        state: RuntimeLifecycleStatus,
    ) -> None:
        with self._operation_lock:
            self._operation_states[
                runtime_id
            ] = state

    def _clear_operation_state(
        self,
        runtime_id: str,
    ) -> None:
        with self._operation_lock:
            self._operation_states.pop(
                runtime_id,
                None,
            )

    def _get_operation_state(
        self,
        runtime_id: str,
    ) -> RuntimeLifecycleStatus | None:
        with self._operation_lock:
            return self._operation_states.get(
                runtime_id
            )

    @staticmethod
    def _image_details(
        details: dict | None,
    ) -> RuntimeImageDetails | None:
        if not details:
            return None

        size = details.get("Size")

        return RuntimeImageDetails(
            image_id=details.get("Id"),
            repo_digests=details.get(
                "RepoDigests"
            )
            or [],
            repo_tags=details.get("RepoTags") or [],
            created=details.get("Created"),
            size_bytes=(
                size
                if isinstance(size, int)
                else None
            ),
        )
