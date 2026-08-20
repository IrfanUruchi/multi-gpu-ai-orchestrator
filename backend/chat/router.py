from __future__ import annotations

from fastapi import (
    APIRouter,
    HTTPException,
    status,
)

from backend.chat.models import (
    ChatRequest,
)
from backend.chat.service import (
    ChatCompatibilityError,
    ChatCompatibilityService,
)


router = APIRouter(
    prefix="/api/v1/chat",
    tags=["Template-Aware Chat"],
)

_service = ChatCompatibilityService()


@router.get("/models")
async def chat_models():
    try:
        return await _service.list_models()

    except ChatCompatibilityError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_502_BAD_GATEWAY
            ),
            detail=str(error),
        ) from error


@router.post("/completions")
async def chat_completions(
    request: ChatRequest,
):
    try:
        return await _service.complete(
            request
        )

    except ChatCompatibilityError as error:
        message = str(error)

        status_code = (
            status.HTTP_404_NOT_FOUND
            if "was not found" in message
            else status.HTTP_502_BAD_GATEWAY
        )

        raise HTTPException(
            status_code=status_code,
            detail=message,
        ) from error
