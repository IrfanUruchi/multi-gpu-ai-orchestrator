from __future__ import annotations

import asyncio

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    status,
)

from backend.huggingface_download.models import (
    HuggingFaceAuthRequest,
    HuggingFaceAuthStatus,
    HuggingFaceDownloadList,
    HuggingFaceDownloadRequest,
    HuggingFaceDownloadTask,
    HuggingFaceRepository,
)
from backend.huggingface_download.service import (
    HuggingFaceDownloadError,
    HuggingFaceDownloadService,
)


router = APIRouter(
    prefix="/api/v1/huggingface",
    tags=["Hugging Face Models"],
)

_service = (
    HuggingFaceDownloadService()
)


def _http_error(
    error: HuggingFaceDownloadError,
) -> HTTPException:
    return HTTPException(
        status_code=(
            status.HTTP_400_BAD_REQUEST
        ),
        detail=str(error),
    )


@router.get(
    "/auth",
    response_model=
        HuggingFaceAuthStatus,
)
def get_auth_status(
) -> HuggingFaceAuthStatus:
    return _service.auth_status()


@router.put(
    "/auth",
    response_model=
        HuggingFaceAuthStatus,
)
def save_auth_token(
    request:
        HuggingFaceAuthRequest,
) -> HuggingFaceAuthStatus:
    try:
        return _service.save_token(
            request.token
        )

    except HuggingFaceDownloadError as error:
        raise _http_error(
            error
        ) from error


@router.delete(
    "/auth",
    response_model=
        HuggingFaceAuthStatus,
)
def clear_auth_token(
) -> HuggingFaceAuthStatus:
    try:
        return _service.clear_token()

    except HuggingFaceDownloadError as error:
        raise _http_error(
            error
        ) from error


@router.get(
    "/repository",
    response_model=
        HuggingFaceRepository,
)
async def inspect_repository(
    repo_id: str = Query(
        min_length=3,
    ),
    revision: str = Query(
        default="main",
        min_length=1,
    ),
) -> HuggingFaceRepository:
    try:
        return await asyncio.to_thread(
            _service.inspect_repository,
            repo_id,
            revision,
        )

    except HuggingFaceDownloadError as error:
        raise _http_error(
            error
        ) from error


@router.get(
    "/downloads",
    response_model=
        HuggingFaceDownloadList,
)
def list_downloads(
) -> HuggingFaceDownloadList:
    return _service.list_downloads()


@router.post(
    "/downloads",
    response_model=
        HuggingFaceDownloadTask,
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
async def create_download(
    request:
        HuggingFaceDownloadRequest,
) -> HuggingFaceDownloadTask:
    try:
        return await asyncio.to_thread(
            _service.create_download,
            request,
        )

    except HuggingFaceDownloadError as error:
        raise _http_error(
            error
        ) from error


@router.get(
    "/downloads/{task_id}",
    response_model=
        HuggingFaceDownloadTask,
)
def get_download(
    task_id: str,
) -> HuggingFaceDownloadTask:
    try:
        return _service.require_download(
            task_id
        )

    except HuggingFaceDownloadError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(error),
        ) from error


@router.post(
    "/downloads/{task_id}/cancel",
    response_model=
        HuggingFaceDownloadTask,
)
def cancel_download(
    task_id: str,
) -> HuggingFaceDownloadTask:
    try:
        return _service.cancel_download(
            task_id
        )

    except HuggingFaceDownloadError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(error),
        ) from error
