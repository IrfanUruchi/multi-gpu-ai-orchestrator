from datetime import datetime, timezone

from backend.hardware.capabilities import (
    build_capability_snapshot,
    calculate_vram_reserve,
)
from backend.schemas.hardware import (
    GpuDevice,
    HardwareSnapshot,
    SystemInfo,
)


def make_system() -> SystemInfo:
    return SystemInfo(
        hostname="test-host",
        operating_system="Linux",
        kernel="test-kernel",
        architecture="x86_64",
        cpu_model="Test CPU",
        physical_cpu_cores=6,
        logical_cpu_cores=12,
        ram_total_mb=32768,
        ram_available_mb=24576,
        is_wsl=True,
        wsl_distribution="Ubuntu-24.04",
    )


def test_vram_reserve_policy() -> None:
    assert calculate_vram_reserve(6144) == 512
    assert calculate_vram_reserve(8151) == 653
    assert calculate_vram_reserve(24576) == 1024


def test_capability_snapshot_ranks_by_allocatable_vram() -> None:
    hardware = HardwareSnapshot(
        generated_at=datetime.now(timezone.utc),
        nvidia_driver_version="test-driver",
        system=make_system(),
        gpus=[
            GpuDevice(
                id="gpu-3050",
                provider_index=0,
                name="RTX 3050",
                uuid="gpu-3050",
                vram_total_mb=6144,
                vram_free_mb=5200,
                gpu_utilization_percent=5,
                temperature_c=55,
            ),
            GpuDevice(
                id="gpu-5060",
                provider_index=1,
                name="RTX 5060",
                uuid="gpu-5060",
                vram_total_mb=8151,
                vram_free_mb=7000,
                gpu_utilization_percent=3,
                temperature_c=42,
            ),
        ],
        warnings=[],
    )

    result = build_capability_snapshot(
        hardware,
        load_persisted_benchmarks=False,
    )

    profiles = {
        profile.id: profile
        for profile in result.gpus
    }

    assert profiles["gpu-5060"].reserved_vram_mb == 653
    assert profiles["gpu-5060"].allocatable_vram_mb == 6347
    assert profiles["gpu-5060"].capacity_rank == 1

    assert profiles["gpu-3050"].reserved_vram_mb == 512
    assert profiles["gpu-3050"].allocatable_vram_mb == 4688
    assert profiles["gpu-3050"].capacity_rank == 2

    assert result.total_physical_vram_mb == 14295
    assert result.total_free_vram_mb == 12200
    assert result.total_allocatable_vram_mb == 11035


def test_low_free_vram_is_constrained() -> None:
    hardware = HardwareSnapshot(
        generated_at=datetime.now(timezone.utc),
        nvidia_driver_version="test-driver",
        system=make_system(),
        gpus=[
            GpuDevice(
                id="gpu-low-memory",
                provider_index=0,
                name="Busy GPU",
                uuid="gpu-low-memory",
                vram_total_mb=6144,
                vram_free_mb=1000,
                gpu_utilization_percent=10,
                temperature_c=50,
            )
        ],
        warnings=[],
    )

    result = build_capability_snapshot(
        hardware,
        load_persisted_benchmarks=False,
    )
    profile = result.gpus[0]

    assert profile.reserved_vram_mb == 512
    assert profile.allocatable_vram_mb == 488
    assert profile.planner_eligible is True
    assert profile.planning_status == "constrained"
