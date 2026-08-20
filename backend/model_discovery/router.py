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

from backend.model_discovery.models import (
    ModelDiscoveryScanResponse,
    ModelSource,
    ModelSourceCreate,
    ModelSourceList,
)
from backend.model_discovery.service import (
    ModelDiscoveryError,
    ModelDiscoveryService,
)


_service = ModelDiscoveryService()


def _scan_on_start_enabled(
) -> bool:
    value = str(
        os.getenv(
            "MGAI_MODEL_DISCOVERY_SCAN_ON_START",
            "1",
        )
        or "1"
    ).strip().lower()

    return value not in {
        "0",
        "false",
        "no",
        "off",
    }


@asynccontextmanager
async def model_discovery_lifespan(
    _: object,
) -> AsyncIterator[None]:
    if _scan_on_start_enabled():
        try:
            await asyncio.to_thread(
                _service.scan_all
            )
        except Exception:
            # A disconnected/removable model drive
            # must never stop the control plane.
            pass

    yield


router = APIRouter(
    prefix="/api/v1/model-discovery",
    tags=["Model Discovery"],
    lifespan=model_discovery_lifespan,
)


@router.get(
    "/sources",
    response_model=ModelSourceList,
)
def list_model_sources(
) -> ModelSourceList:
    return _service.overview()


@router.post(
    "/sources",
    response_model=ModelSource,
)
def add_model_source(
    request: ModelSourceCreate,
) -> ModelSource:
    try:
        return _service.add_source(
            request
        )
    except ModelDiscoveryError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error


@router.delete(
    "/sources/{source_id}",
    response_model=ModelSource,
)
def remove_model_source(
    source_id: str,
) -> ModelSource:
    try:
        return _service.remove_source(
            source_id
        )
    except ModelDiscoveryError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error


@router.post(
    "/scan",
    response_model=ModelDiscoveryScanResponse,
)
async def scan_all_model_sources(
) -> ModelDiscoveryScanResponse:
    try:
        return await asyncio.to_thread(
            _service.scan_all
        )
    except ModelDiscoveryError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error
