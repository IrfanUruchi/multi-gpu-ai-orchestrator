from __future__ import annotations

from fastapi import (
    APIRouter,
    Depends,
    Header,
    HTTPException,
    status,
)

from backend.native_worker_commands import (
    NativeWorkerCommandConflictError,
    NativeWorkerCommandNotFoundError,
    NativeWorkerQueuedCommand,
)

from backend.native_worker_registry import (
    NativeWorkerHeartbeatSequenceError,
    NativeWorkerIdentityConflictError,
    NativeWorkerRegistryError,
    NativeWorkerUnknownError,
)
from backend.native_worker_transport import (
    NativeWorkerAuthenticationError,
    NativeWorkerTransportConfigurationError,
    NativeWorkerTransportConflictError,
    NativeWorkerTransportNotFoundError,
    NativeWorkerTransportError,
    NativeWorkerTransportService,
)


router = APIRouter(
    prefix="/api/v1/native-workers",
    tags=["Native Workers"],
)

_service = NativeWorkerTransportService()


def get_native_worker_transport_service(
) -> NativeWorkerTransportService:
    return _service


def _unauthorized(
    error: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail=str(error),
        headers={
            "WWW-Authenticate": "Bearer",
        },
    )


def _configuration_error(
    error: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
        detail=str(error),
    )


from backend.native_worker_protocol import (
    NativeWorkerCommandResult,
    NativeWorkerProtocolError,
    NativeWorkerHeartbeat,
    NativeWorkerRegistration,
)
from backend.native_worker_transport import (
    NativeWorkerTransportState,
)


def _not_found(
    error: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=str(error),
    )


def _conflict(
    error: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=str(error),
    )


@router.post(
    "/register",
    response_model=NativeWorkerTransportState,
)
def register_native_worker(
    registration: NativeWorkerRegistration,
    authorization: str | None = Header(
        default=None,
    ),
    service: NativeWorkerTransportService = Depends(
        get_native_worker_transport_service
    ),
) -> NativeWorkerTransportState:
    try:
        return service.register(
            authorization=authorization,
            registration=registration,
        )

    except NativeWorkerAuthenticationError as error:
        raise _unauthorized(
            error
        ) from error

    except NativeWorkerTransportConfigurationError as error:
        raise _configuration_error(
            error
        ) from error

    except NativeWorkerIdentityConflictError as error:
        raise _conflict(
            error
        ) from error


@router.post(
    "/heartbeat",
    response_model=NativeWorkerTransportState,
)
def heartbeat_native_worker(
    heartbeat: NativeWorkerHeartbeat,
    authorization: str | None = Header(
        default=None,
    ),
    service: NativeWorkerTransportService = Depends(
        get_native_worker_transport_service
    ),
) -> NativeWorkerTransportState:
    try:
        return service.heartbeat(
            authorization=authorization,
            heartbeat=heartbeat,
        )

    except NativeWorkerAuthenticationError as error:
        raise _unauthorized(
            error
        ) from error

    except NativeWorkerTransportConfigurationError as error:
        raise _configuration_error(
            error
        ) from error

    except NativeWorkerUnknownError as error:
        raise _not_found(
            error
        ) from error

    except (
        NativeWorkerHeartbeatSequenceError,
        NativeWorkerIdentityConflictError,
        NativeWorkerRegistryError,
    ) as error:
        raise _conflict(
            error
        ) from error


@router.get(
    "/{worker_id}",
    response_model=NativeWorkerTransportState,
)
def get_native_worker_state(
    worker_id: str,
    authorization: str | None = Header(
        default=None,
    ),
    service: NativeWorkerTransportService = Depends(
        get_native_worker_transport_service
    ),
) -> NativeWorkerTransportState:
    try:
        return service.worker_state(
            authorization=authorization,
            worker_id=worker_id,
        )

    except NativeWorkerAuthenticationError as error:
        raise _unauthorized(
            error
        ) from error

    except NativeWorkerTransportConfigurationError as error:
        raise _configuration_error(
            error
        ) from error

    except NativeWorkerTransportError as error:
        raise _not_found(
            error
        ) from error

@router.post(
    "/commands/{worker_id}/claim",
    response_model=NativeWorkerQueuedCommand | None,
)
def claim_native_worker_command(
    worker_id: str,
    authorization: str | None = Header(default=None),
    service: NativeWorkerTransportService = Depends(
        get_native_worker_transport_service
    ),
) -> NativeWorkerQueuedCommand | None:
    try:
        return service.claim_command(
            authorization=authorization,
            worker_id=worker_id,
        )
    except NativeWorkerAuthenticationError as error:
        raise _unauthorized(error) from error
    except NativeWorkerTransportConfigurationError as error:
        raise _configuration_error(error) from error
    except NativeWorkerTransportNotFoundError as error:
        raise _not_found(error) from error
    except NativeWorkerTransportConflictError as error:
        raise _conflict(error) from error

@router.post(
    "/commands/result",
    response_model=NativeWorkerQueuedCommand,
)
def submit_native_worker_command_result(
    result: NativeWorkerCommandResult,
    authorization: str | None = Header(default=None),
    service: NativeWorkerTransportService = Depends(
        get_native_worker_transport_service
    ),
) -> NativeWorkerQueuedCommand:
    try:
        return service.submit_command_result(
            authorization=authorization,
            result=result,
        )
    except NativeWorkerAuthenticationError as error:
        raise _unauthorized(error) from error
    except NativeWorkerTransportConfigurationError as error:
        raise _configuration_error(error) from error
    except NativeWorkerTransportNotFoundError as error:
        raise _not_found(error) from error
    except NativeWorkerCommandNotFoundError as error:
        raise _not_found(error) from error
    except (
        NativeWorkerTransportConflictError,
        NativeWorkerCommandConflictError,
        NativeWorkerProtocolError,
    ) as error:
        raise _conflict(error) from error
