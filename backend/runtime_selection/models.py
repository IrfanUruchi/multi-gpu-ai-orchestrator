from __future__ import annotations

from pydantic import BaseModel, Field


class RuntimeRecommendationRequest(BaseModel):
    model_id: str | None = None
    model_format: str | None = None
    goal: str = "balanced"


class RuntimeRecommendationPack(BaseModel):
    pack_id: str
    display_name: str
    engine: str
    backend: str
    release_stage: str
    image: str | None = None
    install_mode: str
    compatible: bool
    installable: bool
    installed: bool
    status: str
    installed_size_bytes: int | None = None
    auto_install: bool = False


class RuntimeRecommendation(BaseModel):
    model_id: str | None = None
    model_name: str | None = None
    model_format: str
    goal: str
    action: str
    ready: bool
    install_required: bool
    launch_supported: bool
    pack: RuntimeRecommendationPack | None = None
    reasons: list[str] = Field(default_factory=list)
    warning: str | None = None
    auto_install: bool = False


class RuntimeFormatCatalog(BaseModel):
    formats: dict[str, list[str]]
