from __future__ import annotations

from fastapi import (
    APIRouter,
    HTTPException,
    status,
)

from backend.runtime_packs.models import (
    RuntimeHostProfile,
    RuntimePackListResponse,
    RuntimePackTask,
    RuntimePackTaskList,
    RuntimePackView,
)
from backend.runtime_packs.service import (
    RuntimePackCompatibilityError,
    RuntimePackNotFoundError,
    RuntimePackService,
    RuntimePackUnavailableError,
)


router = APIRouter(
    prefix="/api/v1/runtime-packs",
    tags=["Runtime Packs"],
)

_service = RuntimePackService()


def _not_found(
    error: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=(
            status.HTTP_404_NOT_FOUND
        ),
        detail=str(error),
    )


def _conflict(
    error: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=(
            status.HTTP_409_CONFLICT
        ),
        detail=str(error),
    )


@router.get(
    "",
    response_model=
        RuntimePackListResponse,
)
def list_runtime_packs(
) -> RuntimePackListResponse:
    return _service.list_packs()


@router.get(
    "/host",
    response_model=
        RuntimeHostProfile,
)
def runtime_pack_host(
) -> RuntimeHostProfile:
    return _service.host_profile()


@router.get(
    "/tasks",
    response_model=
        RuntimePackTaskList,
)
def list_runtime_pack_tasks(
) -> RuntimePackTaskList:
    return _service.list_tasks()


@router.get(
    "/tasks/{task_id}",
    response_model=
        RuntimePackTask,
)
def get_runtime_pack_task(
    task_id: str,
) -> RuntimePackTask:
    try:
        return _service.get_task(
            task_id
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error


@router.get(
    "/{pack_id}",
    response_model=
        RuntimePackView,
)
def get_runtime_pack(
    pack_id: str,
) -> RuntimePackView:
    try:
        return _service.get_pack(
            pack_id
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error


@router.post(
    "/{pack_id}/install",
    response_model=
        RuntimePackTask,
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
def install_runtime_pack(
    pack_id: str,
) -> RuntimePackTask:
    try:
        return _service.install(
            pack_id
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error
    except (
        RuntimePackCompatibilityError,
        RuntimePackUnavailableError,
    ) as error:
        raise _conflict(
            error
        ) from error


@router.post(
    "/{pack_id}/update",
    response_model=
        RuntimePackTask,
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
def update_runtime_pack(
    pack_id: str,
) -> RuntimePackTask:
    try:
        return _service.install(
            pack_id,
            update=True,
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error
    except (
        RuntimePackCompatibilityError,
        RuntimePackUnavailableError,
    ) as error:
        raise _conflict(
            error
        ) from error


@router.delete(
    "/{pack_id}",
    response_model=
        RuntimePackTask,
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
def remove_runtime_pack(
    pack_id: str,
) -> RuntimePackTask:
    try:
        return _service.remove(
            pack_id
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error
    except RuntimePackUnavailableError as error:
        raise _conflict(
            error
        ) from error
