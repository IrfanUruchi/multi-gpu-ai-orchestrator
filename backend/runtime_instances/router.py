from __future__ import annotations

from pydantic import BaseModel, Field
from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    status,
)

from backend.runtime_instances.lifecycle import (
    RuntimeInstanceContainerMissingError,
    RuntimeInstanceDockerError,
    RuntimeInstanceImageMissingError,
    RuntimeInstanceLifecycleService,
)
from backend.hardware.detector import (
    detect_hardware,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
    derive_linux_drm_access_evidence,
)
from backend.runtime_binding.vulkan_orchestration import (
    VulkanActivationOrchestrator,
)
from backend.runtime_instances.execution_barrier import (
    RuntimeInstanceExecutionBarrier,
)
from backend.runtime_instances.launch_gate import (
    RuntimeInstanceLaunchGate,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceCreate,
    RuntimeInstanceListResponse,
)
from backend.runtime_instances.service import (
    RuntimeInstanceConflictError,
    RuntimeInstanceNotFoundError,
    RuntimeInstanceService,
    RuntimeInstanceValidationError,
)


class RuntimeInstanceStartRequest(BaseModel):
    host_models_directory: str = Field(
        min_length=1,
    )

    container_model_path: str | None = None

    # RUNTIME_EXECUTION_CONTRACT_V2_2A
    #
    # None means "use the execution contract persisted on
    # the RuntimeInstance". A caller may still explicitly
    # override it for a manual low-level start.
    context_size: int | None = Field(
        default=None,
        ge=128,
        le=1_048_576,
    )

    parallel: int = Field(
        default=1,
        ge=1,
        le=64,
    )


class RuntimeInstanceLogsResponse(BaseModel):
    instance_id: str
    logs: str


router = APIRouter(
    prefix="/api/v1/runtime-instances",
    tags=["Runtime Instances"],
)

_instance_service = RuntimeInstanceService()

_lifecycle_service = (
    RuntimeInstanceLifecycleService(
        instance_service=_instance_service,
    )
)


# RUNTIME_INSTANCE_START_GATE_WIRING_V2_4D4D4A3D3
#
# Fresh physical identity -> volatile native-Linux DRM
# access evidence.
#
# Stable RuntimeInstance identity remains provider-neutral.
# We deliberately DO NOT persist renderD ordinals.
#
# A3C1 calls this resolver only after fresh Runtime Pack
# authority has permitted Vulkan preparation.
def _resolve_vulkan_physical_access(
    physical_device_id: str,
) -> PhysicalDeviceAccessEvidence:
    requested = str(
        physical_device_id
        or ""
    ).strip()

    if not requested:
        raise RuntimeInstanceValidationError(
            "Vulkan physical device ID "
            "must not be empty."
        )

    try:
        snapshot = detect_hardware()

    except Exception as error:
        raise RuntimeInstanceValidationError(
            "Fresh hardware discovery failed while "
            "resolving Vulkan device "
            f"'{requested}': {error}"
        ) from error

    matches = []

    for gpu in snapshot.gpus:
        identities = {
            value
            for value in (
                str(
                    gpu.id
                    or ""
                ).strip(),
                str(
                    gpu.uuid
                    or ""
                ).strip(),
            )
            if value
        }

        if requested in identities:
            matches.append(
                gpu
            )

    if not matches:
        raise RuntimeInstanceValidationError(
            "Vulkan physical device "
            f"'{requested}' is not present in "
            "fresh hardware discovery."
        )

    if len(matches) != 1:
        raise RuntimeInstanceValidationError(
            "Vulkan physical device "
            f"'{requested}' matched multiple "
            "fresh hardware records."
        )

    return derive_linux_drm_access_evidence(
        device=matches[0],
    )


_vulkan_orchestrator = (
    VulkanActivationOrchestrator(
        access_resolver=(
            _resolve_vulkan_physical_access
        ),
    )
)

_launch_gate = RuntimeInstanceLaunchGate(
    instance_service=_instance_service,
    vulkan_orchestrator=(
        _vulkan_orchestrator
    ),
)

_execution_barrier = (
    RuntimeInstanceExecutionBarrier(
        lifecycle_service=(
            _lifecycle_service
        ),
    )
)


def _not_found(
    instance_id: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=(
            f"Runtime instance "
            f"'{instance_id}' was not found."
        ),
    )


def _conflict(
    message: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=message,
    )


def _bad_request(
    message: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=message,
    )


def _docker_failure(
    message: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=message,
    )


@router.get(
    "",
    response_model=RuntimeInstanceListResponse,
)
def list_runtime_instances(
) -> RuntimeInstanceListResponse:
    return _instance_service.list_instances()


@router.post(
    "",
    response_model=RuntimeInstance,
    status_code=status.HTTP_201_CREATED,
)
def create_runtime_instance(
    request: RuntimeInstanceCreate,
) -> RuntimeInstance:
    try:
        return _instance_service.create_instance(
            request
        )

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except RuntimeInstanceValidationError as error:
        raise _bad_request(str(error)) from error


@router.get(
    "/{instance_id}",
    response_model=RuntimeInstance,
)
def get_runtime_instance(
    instance_id: str,
) -> RuntimeInstance:
    instance = _instance_service.get_instance(
        instance_id
    )

    if instance is None:
        raise _not_found(instance_id)

    return instance


@router.post(
    "/{instance_id}/start",
    response_model=RuntimeInstance,
)
def start_runtime_instance(
    instance_id: str,
    request: RuntimeInstanceStartRequest,
) -> RuntimeInstance:
    try:
        preparation = _launch_gate.prepare_start(
            instance_id,
            host_models_directory=(
                request.host_models_directory
            ),
            container_model_path=(
                request.container_model_path
            ),
            context_size=request.context_size,
            parallel=request.parallel,
        )

        return _execution_barrier.execute(
            preparation
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except (
        RuntimeInstanceValidationError,
        ValueError,
    ) as error:
        raise _bad_request(str(error)) from error

    except RuntimeInstanceImageMissingError as error:
        raise _conflict(str(error)) from error

    except RuntimeInstanceDockerError as error:
        raise _docker_failure(str(error)) from error


@router.post(
    "/{instance_id}/stop",
    response_model=RuntimeInstance,
)
def stop_runtime_instance(
    instance_id: str,
    timeout_seconds: int = Query(
        default=20,
        ge=1,
        le=300,
    ),
) -> RuntimeInstance:
    try:
        return _lifecycle_service.stop_instance(
            instance_id,
            timeout_seconds=timeout_seconds,
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except (
        RuntimeInstanceDockerError,
        RuntimeInstanceContainerMissingError,
    ) as error:
        raise _docker_failure(str(error)) from error


@router.post(
    "/{instance_id}/restart",
    response_model=RuntimeInstance,
)
def restart_runtime_instance(
    instance_id: str,
    timeout_seconds: int = Query(
        default=20,
        ge=1,
        le=300,
    ),
) -> RuntimeInstance:
    try:
        return (
            _lifecycle_service.restart_instance(
                instance_id,
                timeout_seconds=timeout_seconds,
            )
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except (
        RuntimeInstanceDockerError,
        RuntimeInstanceContainerMissingError,
    ) as error:
        raise _docker_failure(str(error)) from error


@router.post(
    "/{instance_id}/reconcile",
    response_model=RuntimeInstance,
)
def reconcile_runtime_instance(
    instance_id: str,
) -> RuntimeInstance:
    try:
        return (
            _lifecycle_service.reconcile_instance(
                instance_id
            )
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceDockerError as error:
        raise _docker_failure(str(error)) from error


@router.get(
    "/{instance_id}/logs",
    response_model=RuntimeInstanceLogsResponse,
)
def get_runtime_instance_logs(
    instance_id: str,
    tail: int = Query(
        default=200,
        ge=1,
        le=5000,
    ),
) -> RuntimeInstanceLogsResponse:
    try:
        logs = _lifecycle_service.get_logs(
            instance_id,
            tail=tail,
        )

        return RuntimeInstanceLogsResponse(
            instance_id=instance_id,
            logs=logs,
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceDockerError as error:
        raise _docker_failure(str(error)) from error


@router.delete(
    "/{instance_id}/container",
    response_model=RuntimeInstance,
)
def remove_runtime_instance_container(
    instance_id: str,
) -> RuntimeInstance:
    try:
        return (
            _lifecycle_service.remove_container(
                instance_id
            )
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except RuntimeInstanceDockerError as error:
        raise _docker_failure(str(error)) from error


@router.delete(
    "/{instance_id}",
    response_model=RuntimeInstance,
)
def delete_runtime_instance(
    instance_id: str,
) -> RuntimeInstance:
    try:
        return _instance_service.delete_instance(
            instance_id
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error
