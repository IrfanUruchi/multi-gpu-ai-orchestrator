from __future__ import annotations

import os
from pathlib import Path

from fastapi import (
    APIRouter,
    HTTPException,
    status,
)
from fastapi.responses import (
    FileResponse,
    RedirectResponse,
)


STATIC_DIRECTORY = (
    Path(__file__).resolve().parent
    / "static"
)

router = APIRouter(
    tags=["Web UI"],
)


@router.get(
    "/ui",
    include_in_schema=False,
)
def redirect_to_ui() -> RedirectResponse:
    return RedirectResponse(
        url="/ui/",
        status_code=status.HTTP_307_TEMPORARY_REDIRECT,
    )


@router.get(
    "/ui/",
    include_in_schema=False,
)
def web_ui_index() -> FileResponse:
    index_path = (
        STATIC_DIRECTORY / "index.html"
    )

    if not index_path.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Web UI index is unavailable.",
        )

    return FileResponse(
        index_path,
        media_type="text/html",
    )


@router.get(
    "/ui/assets/{asset_path:path}",
    include_in_schema=False,
)
def web_ui_asset(
    asset_path: str,
) -> FileResponse:
    static_root = STATIC_DIRECTORY.resolve()

    target = (
        STATIC_DIRECTORY / asset_path
    ).resolve()

    try:
        target.relative_to(static_root)
    except ValueError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Asset was not found.",
        ) from error

    if not target.is_file():
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Asset was not found.",
        )

    return FileResponse(target)


@router.get(
    "/api/v1/ui/config",
)
def web_ui_config() -> dict[str, object]:
    raw_refresh = os.getenv(
        "MGAI_UI_REFRESH_SECONDS",
        "8",
    )

    try:
        refresh_seconds = max(
            3,
            min(
                60,
                int(raw_refresh),
            ),
        )
    except ValueError:
        refresh_seconds = 8

    return {
        "title": os.getenv(
            "MGAI_UI_TITLE",
            "Multi-GPU AI Orchestrator",
        ),
        "version": "1.0.0",
        "refresh_seconds": refresh_seconds,
        "api_base": "/api/v1",
        "openai_base": "/v1",
        "docs_url": "/docs",
        "openapi_url": "/openapi.json",
    }
