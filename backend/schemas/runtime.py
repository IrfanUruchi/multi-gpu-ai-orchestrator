from typing import Literal

from pydantic import BaseModel, Field

from backend.schemas.planner import (
    HeterogeneousSplitPlan,
    PlanningGoal,
)


LlamaCppSplitMode = Literal["layer", "row", "tensor"]
RuntimeSpecStatus = Literal["ready", "planning_failed"]


class LlamaCppLaunchSpecRequest(BaseModel):
    model_path: str = Field(
        min_length=1,
        description="Absolute host path to a GGUF model file.",
    )

    model_vram_mb: int = Field(
        gt=0,
        description=(
            "Estimated GPU-memory requirement for the model "
            "and runtime allocations."
        ),
    )

    goal: PlanningGoal = "balanced"

    context_size: int = Field(
        default=8192,
        ge=512,
        le=1048576,
    )

    host_port: int = Field(
        default=8080,
        ge=1,
        le=65535,
    )

    parallel_slots: int = Field(
        default=1,
        ge=1,
        le=64,
    )

    container_name: str = Field(
        default="multi-gpu-llamacpp",
        min_length=1,
        max_length=128,
        pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]*$",
    )

    image: str = Field(
        default="ghcr.io/ggml-org/llama.cpp:server-cuda",
        min_length=1,
    )

    split_mode: LlamaCppSplitMode = "layer"
    fit: Literal["on", "off"] = "off"


class LlamaCppLaunchSpec(BaseModel):
    adapter_version: str
    status: RuntimeSpecStatus
    runtime: Literal["llama.cpp"] = "llama.cpp"

    image: str
    container_name: str

    host_model_path: str
    container_model_path: str | None = None

    host_port: int
    container_port: int = 8080

    environment: dict[str, str]
    docker_arguments: list[str]
    server_arguments: list[str]

    command: list[str]
    shell_command: str | None = None

    plan: HeterogeneousSplitPlan
    warnings: list[str] = Field(default_factory=list)

    profile_source: Literal[
        "planner",
        "restored_cache",
    ] = "planner"

    tuning_required: bool = True
    tuning_fingerprint: str | None = None
