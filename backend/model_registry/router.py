from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import (
    APIRouter,
    HTTPException,
    status,
)

from backend.model_registry.models import (
    ModelRegistryListResponse,
    ModelScanRequest,
    ModelScanResponse,
    RegisteredModel,
)
from backend.model_registry.service import (
    ModelNotFoundError,
    ModelRegistryService,
    ModelScanError,
)


_service = ModelRegistryService()


def _scan_on_start_enabled() -> bool:
    raw = os.getenv(
        "MGAI_MODEL_SCAN_ON_START",
        "1",
    ).strip().lower()

    return raw not in {
        "0",
        "false",
        "no",
        "off",
    }


@asynccontextmanager
async def model_registry_lifespan(
    _: object,
) -> AsyncIterator[None]:
    if (
        _scan_on_start_enabled()
        and _service.configured_directories()
    ):
        try:
            await asyncio.to_thread(
                _service.scan
            )
        except Exception:
            # Startup should not fail merely because
            # a removable model drive is unavailable.
            pass

    yield


router = APIRouter(
    prefix="/api/v1/models",
    tags=["Model Registry"],
    lifespan=model_registry_lifespan,
)


@router.get(
    "",
    response_model=ModelRegistryListResponse,
)
def list_registered_models(
) -> ModelRegistryListResponse:
    return _service.list_models()


@router.post(
    "/scan",
    response_model=ModelScanResponse,
)
async def scan_registered_models(
    request: ModelScanRequest,
) -> ModelScanResponse:
    try:
        return await asyncio.to_thread(
            _service.scan,
            directories=request.directories,
            recursive=request.recursive,
        )

    except ModelScanError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error


@router.get(
    "/{model_id}",
    response_model=RegisteredModel,
)
def get_registered_model(
    model_id: str,
) -> RegisteredModel:
    try:
        return _service.require_model(
            model_id
        )

    except ModelNotFoundError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(error),
        ) from error


@router.delete(
    "/{model_id}",
    response_model=RegisteredModel,
)
def delete_registered_model(
    model_id: str,
) -> RegisteredModel:
    try:
        return _service.delete_model(
            model_id
        )

    except ModelNotFoundError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(error),
        ) from error
