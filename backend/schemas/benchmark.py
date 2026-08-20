from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


BenchmarkRunStatus = Literal["complete", "failed"]


class GpuBenchmarkResult(BaseModel):
    gpu_id: str
    provider_index: int
    name: str

    benchmark_version: str
    status: BenchmarkRunStatus

    started_at: datetime
    completed_at: datetime
    duration_seconds: float

    torch_version: str | None = None
    cuda_version: str | None = None
    compute_capability: str | None = None
    dtype: str | None = None

    matrix_size: int | None = None
    iterations: int | None = None

    average_matmul_ms: float | None = None
    matmul_tflops: float | None = None
    device_copy_gbps: float | None = None

    relative_compute_score: float | None = None
    error: str | None = None


class GpuBenchmarkSuite(BaseModel):
    benchmark_version: str
    generated_at: datetime
    results: list[GpuBenchmarkResult]

    score_policy: str
    warnings: list[str] = Field(default_factory=list)
