from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field


class SystemInfo(BaseModel):
    hostname: str
    operating_system: str
    kernel: str
    architecture: str
    cpu_model: str
    physical_cpu_cores: int | None
    logical_cpu_cores: int
    ram_total_mb: int
    ram_available_mb: int
    is_wsl: bool
    wsl_distribution: str | None = None


# MULTI_VENDOR_HARDWARE_V2_4D3A
#
# Physical vendor identity only.
#
# Runtime/backend capability remains owned by Runtime Packs
# and the D1/D2 execution-domain contracts.
#
# The NVIDIA default is retained only for backwards
# compatibility with pre-D3A constructors. New provider
# implementations must always set vendor explicitly.
GpuVendor = Literal[
    "nvidia",
    "amd",
    "intel",
    "apple",
]


class GpuDevice(BaseModel):
    id: str
    provider_index: int
    vendor: GpuVendor = "nvidia"

    name: str
    uuid: str | None = None

    vram_total_mb: int | None = None
    vram_used_mb: int | None = None
    vram_free_mb: int | None = None

    gpu_utilization_percent: int | None = None
    memory_utilization_percent: int | None = None

    temperature_c: int | None = None
    power_draw_w: float | None = None
    power_limit_w: float | None = None

    pcie_bus_id: str | None = None
    pcie_generation_current: int | None = None
    pcie_generation_max: int | None = None
    pcie_width_current: int | None = None
    pcie_width_max: int | None = None

    cuda_compute_capability: str | None = None

    unavailable_metrics: dict[str, str] = Field(default_factory=dict)


class HardwareSnapshot(BaseModel):
    generated_at: datetime
    nvidia_driver_version: str | None = None
    system: SystemInfo
    gpus: list[GpuDevice]
    warnings: list[str] = Field(default_factory=list)
