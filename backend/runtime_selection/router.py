from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from backend.model_registry.service import ModelNotFoundError
from backend.runtime_selection.models import (
    RuntimeFormatCatalog,
    RuntimeRecommendation,
    RuntimeRecommendationRequest,
)
from backend.runtime_selection.service import (
    RuntimeSelectionError,
    RuntimeSelectionService,
)


router = APIRouter(
    prefix="/api/v1/runtime-selection",
    tags=["Runtime-Aware Launch"],
)
_service = RuntimeSelectionService()


@router.get("/formats", response_model=RuntimeFormatCatalog)
def runtime_formats() -> RuntimeFormatCatalog:
    return _service.formats()


@router.post("/recommend", response_model=RuntimeRecommendation)
def recommend_runtime(
    request: RuntimeRecommendationRequest,
) -> RuntimeRecommendation:
    try:
        return _service.recommend(request)
    except ModelNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except RuntimeSelectionError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
