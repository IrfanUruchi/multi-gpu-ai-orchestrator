from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class RuntimeLifecycleStatus(str, Enum):
    NOT_INSTALLED = "not_installed"
    PULLING = "pulling"
    READY = "ready"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    UPDATING = "updating"
    REMOVING = "removing"
    ERROR = "error"


class RuntimeCapabilities(BaseModel):
    nvidia: bool = False
    amd: bool = False
    intel: bool = False
    cpu: bool = False
    multi_gpu: bool = False
    heterogeneous_gpu: bool = False
    openai_compatible_api: bool = False


class RuntimeDefinition(BaseModel):
    runtime_id: str
    display_name: str
    backend: str
    image: str
    description: str
    capabilities: RuntimeCapabilities
    default_container_name: str
    enabled: bool = True


class RuntimeImageDetails(BaseModel):
    image_id: str | None = None
    repo_digests: list[str] = Field(
        default_factory=list,
    )
    repo_tags: list[str] = Field(
        default_factory=list,
    )
    created: str | None = None
    size_bytes: int | None = None


class RuntimeRecord(BaseModel):
    runtime_id: str
    display_name: str
    backend: str
    image: str
    description: str
    status: RuntimeLifecycleStatus
    installed: bool
    running_instances: int = 0
    enabled: bool = True
    capabilities: RuntimeCapabilities
    image_details: RuntimeImageDetails | None = None
    error: str | None = None


class RuntimeListResponse(BaseModel):
    runtimes: list[RuntimeRecord]
    count: int


class RuntimeActionResponse(BaseModel):
    runtime_id: str
    action: str
    success: bool
    status: RuntimeLifecycleStatus
    message: str
    output: str | None = None


class RuntimeContainerLog(BaseModel):
    container_id: str
    container_name: str
    logs: str


class RuntimeLogsResponse(BaseModel):
    runtime_id: str
    containers: list[RuntimeContainerLog]
    count: int
