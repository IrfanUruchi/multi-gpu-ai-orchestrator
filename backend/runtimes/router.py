from __future__ import annotations

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    status,
)

from fastapi.responses import (
    RedirectResponse,
)

from backend.runtimes.service import (
    RuntimeInUseError,
    RuntimeNotFoundError,
    RuntimeOperationError,
    RuntimeService,
)
from backend.schemas.runtime_registry import (
    RuntimeActionResponse,
    RuntimeListResponse,
    RuntimeLogsResponse,
    RuntimeRecord,
)


router = APIRouter(
    prefix="/api/v1/runtimes",
    tags=["Runtime Registry"],
)

_runtime_service = RuntimeService()


def _not_found(
    runtime_id: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=(
            f"Runtime '{runtime_id}' "
            "is not registered."
        ),
    )


def _operation_failed(
    message: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        detail=message,
    )


@router.get(
    "",
    response_model=RuntimeListResponse,
)
def list_runtimes() -> RuntimeListResponse:
    return _runtime_service.list_runtimes()


@router.get(
    "/{runtime_id}",
    response_model=RuntimeRecord,
)
def get_runtime(
    runtime_id: str,
) -> RuntimeRecord:
    runtime = _runtime_service.get_runtime(runtime_id)

    if runtime is None:
        raise _not_found(runtime_id)

    return runtime


@router.post(
    "/{runtime_id}/install",
    deprecated=True,
)
def install_runtime(
    runtime_id: str,
) -> RedirectResponse:
    return RedirectResponse(
        url=(
            "/api/v1/runtime-packs/"
            f"{runtime_id}/install"
        ),
        status_code=(
            status.HTTP_307_TEMPORARY_REDIRECT
        ),
    )

@router.post(
    "/{runtime_id}/update",
    deprecated=True,
)
def update_runtime(
    runtime_id: str,
) -> RedirectResponse:
    return RedirectResponse(
        url=(
            "/api/v1/runtime-packs/"
            f"{runtime_id}/update"
        ),
        status_code=(
            status.HTTP_307_TEMPORARY_REDIRECT
        ),
    )

@router.delete(
    "/{runtime_id}",
    deprecated=True,
)
def remove_runtime(
    runtime_id: str,
) -> RedirectResponse:
    return RedirectResponse(
        url=(
            "/api/v1/runtime-packs/"
            f"{runtime_id}"
        ),
        status_code=(
            status.HTTP_307_TEMPORARY_REDIRECT
        ),
    )

@router.get(
    "/{runtime_id}/logs",
    response_model=RuntimeLogsResponse,
)
def get_runtime_logs(
    runtime_id: str,
    tail: int = Query(
        default=200,
        ge=1,
        le=5000,
    ),
) -> RuntimeLogsResponse:
    try:
        return _runtime_service.get_runtime_logs(
            runtime_id,
            tail=tail,
        )
    except RuntimeNotFoundError:
        raise _not_found(runtime_id)
    except RuntimeOperationError as exc:
        raise _operation_failed(str(exc))
