from typing import Literal

from pydantic import BaseModel, Field


PlanningGoal = Literal[
    "capacity",
    "balanced",
    "performance",
]

PlanStatus = Literal[
    "ready",
    "insufficient_capacity",
    "unavailable",
]


class HeterogeneousSplitRequest(BaseModel):
    model_vram_mb: int = Field(
        gt=0,
        description=(
            "Estimated VRAM required by model weights and runtime "
            "allocations before KV-cache growth."
        ),
    )
    goal: PlanningGoal = "balanced"


class GpuSplitAssignment(BaseModel):
    gpu_id: str
    provider_index: int
    name: str

    allocatable_vram_mb: int
    relative_compute_score: float | None = None

    planner_weight: float
    allocated_vram_mb: int

    split_fraction: float
    split_percent: float


class HeterogeneousSplitPlan(BaseModel):
    planner_version: str
    status: PlanStatus
    goal: PlanningGoal

    required_vram_mb: int
    total_allocatable_vram_mb: int
    unused_allocatable_vram_mb: int
    unallocated_model_vram_mb: int

    assignments: list[GpuSplitAssignment]

    cuda_visible_devices: str | None = None
    tensor_split: str | None = None

    explanation: str
    warnings: list[str] = Field(default_factory=list)
