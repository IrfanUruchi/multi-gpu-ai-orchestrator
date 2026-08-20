from __future__ import annotations

from pydantic import BaseModel, Field


class RuntimeHostProfile(BaseModel):
    host_platform: str
    operating_system: str
    architecture: str
    vendors: list[str] = Field(
        default_factory=list
    )
    accelerators: list[str] = Field(
        default_factory=list
    )
    docker_available: bool = False
    docker_operating_system: str | None = None
    docker_architecture: str | None = None
    platform_source: str


class RuntimePackView(BaseModel):
    pack_id: str
    display_name: str
    engine: str
    backend: str
    description: str
    image: str | None = None
    install_mode: str
    release_stage: str
    supported_model_formats: list[str]
    supported_vendors: list[str]
    supported_platforms: list[str]
    supported_architectures: list[str]
    required_devices: list[str] = Field(
        default_factory=list
    )
    compatible: bool
    compatibility_reason: str
    recommended: bool
    recommendation_reason: str | None = None
    installable: bool
    installed: bool
    installed_size_bytes: int | None = None
    image_id: str | None = None
    status: str
    auto_install: bool = False


class RuntimePackListResponse(BaseModel):
    host: RuntimeHostProfile
    packs: list[RuntimePackView]


class RuntimePackTask(BaseModel):
    task_id: str
    pack_id: str
    action: str
    status: str
    progress_percent: float = 0.0
    message: str
    error: str | None = None
    created_at: str
    updated_at: str


class RuntimePackTaskList(BaseModel):
    tasks: list[RuntimePackTask] = Field(
        default_factory=list
    )
