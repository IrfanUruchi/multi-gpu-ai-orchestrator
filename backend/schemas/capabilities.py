from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


PlanningStatus = Literal[
    "ready",
    "constrained",
    "busy",
    "unavailable",
]

BenchmarkStatus = Literal[
    "not_run",
    "complete",
    "failed",
]


class GpuCapabilityProfile(BaseModel):
    id: str
    provider_index: int
    vendor: str
    name: str
    uuid: str | None = None

    total_vram_mb: int | None = None
    free_vram_mb: int | None = None
    reserved_vram_mb: int = 0
    allocatable_vram_mb: int = 0

    utilization_percent: int | None = None
    temperature_c: int | None = None

    supports_cuda: bool = False
    cuda_compute_capability: str | None = None

    planner_eligible: bool = False
    planning_status: PlanningStatus
    capacity_rank: int | None = None

    benchmark_status: BenchmarkStatus = "not_run"
    relative_compute_score: float | None = None
    benchmark_version: str | None = None
    benchmark_completed_at: datetime | None = None

    reasons: list[str] = Field(default_factory=list)


class HardwareCapabilitySnapshot(BaseModel):
    generated_at: datetime
    source_generated_at: datetime

    reserve_policy: str

    total_physical_vram_mb: int
    total_free_vram_mb: int
    total_allocatable_vram_mb: int

    gpus: list[GpuCapabilityProfile]
    warnings: list[str] = Field(default_factory=list)
