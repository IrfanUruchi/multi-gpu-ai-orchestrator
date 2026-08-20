import math
from datetime import datetime, timezone

from backend.benchmarking.store import load_benchmark_suite
from backend.hardware.detector import detect_hardware
from backend.schemas.benchmark import (
    GpuBenchmarkResult,
    GpuBenchmarkSuite,
)
from backend.schemas.capabilities import (
    GpuCapabilityProfile,
    HardwareCapabilitySnapshot,
)
from backend.schemas.hardware import GpuDevice, HardwareSnapshot


MINIMUM_RESERVE_MB = 512
MAXIMUM_RESERVE_MB = 1024
RESERVE_RATIO = 0.08

CONSTRAINED_ALLOCATABLE_MB = 2048
BUSY_UTILIZATION_PERCENT = 85
HIGH_TEMPERATURE_C = 88


def calculate_vram_reserve(total_vram_mb: int) -> int:
    percentage_reserve = math.ceil(total_vram_mb * RESERVE_RATIO)

    return min(
        MAXIMUM_RESERVE_MB,
        max(MINIMUM_RESERVE_MB, percentage_reserve),
    )


def normalize_gpu(
    gpu: GpuDevice,
    benchmark: GpuBenchmarkResult | None = None,
) -> GpuCapabilityProfile:
    reasons: list[str] = []

    benchmark_status = (
        benchmark.status
        if benchmark is not None
        else "not_run"
    )

    relative_score = (
        benchmark.relative_compute_score
        if benchmark is not None
        and benchmark.status == "complete"
        else None
    )

    benchmark_version = (
        benchmark.benchmark_version
        if benchmark is not None
        else None
    )

    benchmark_completed_at = (
        benchmark.completed_at
        if benchmark is not None
        else None
    )

    if benchmark is not None and benchmark.status == "failed":
        reasons.append(
            f"GPU benchmark failed: "
            f"{benchmark.error or 'Unknown error'}"
        )

    if gpu.vram_total_mb is None or gpu.vram_free_mb is None:
        reasons.append("Required VRAM telemetry is unavailable.")

        return GpuCapabilityProfile(
            id=gpu.id,
            provider_index=gpu.provider_index,
            vendor=gpu.vendor,
            name=gpu.name,
            uuid=gpu.uuid,
            total_vram_mb=gpu.vram_total_mb,
            free_vram_mb=gpu.vram_free_mb,
            utilization_percent=gpu.gpu_utilization_percent,
            temperature_c=gpu.temperature_c,
            supports_cuda=gpu.vendor == "nvidia",
            cuda_compute_capability=gpu.cuda_compute_capability,
            planner_eligible=False,
            planning_status="unavailable",
            benchmark_status=benchmark_status,
            relative_compute_score=relative_score,
            benchmark_version=benchmark_version,
            benchmark_completed_at=benchmark_completed_at,
            reasons=reasons,
        )

    reserve_mb = calculate_vram_reserve(gpu.vram_total_mb)
    allocatable_mb = max(0, gpu.vram_free_mb - reserve_mb)

    planning_status = "ready"
    planner_eligible = allocatable_mb > 0

    if allocatable_mb <= 0:
        planning_status = "unavailable"
        planner_eligible = False
        reasons.append(
            "No VRAM remains after applying the safety reserve."
        )

    elif (
        gpu.gpu_utilization_percent is not None
        and gpu.gpu_utilization_percent
        >= BUSY_UTILIZATION_PERCENT
    ):
        planning_status = "busy"
        reasons.append(
            "Current GPU utilization is above the busy threshold."
        )

    elif allocatable_mb < CONSTRAINED_ALLOCATABLE_MB:
        planning_status = "constrained"
        reasons.append(
            "Less than 2 GiB of allocatable VRAM is "
            "currently available."
        )

    if (
        gpu.temperature_c is not None
        and gpu.temperature_c >= HIGH_TEMPERATURE_C
    ):
        planning_status = "constrained"
        reasons.append(
            "GPU temperature is above the preferred "
            "planning threshold."
        )

    if gpu.unavailable_metrics:
        reasons.append(
            "Some raw hardware telemetry is unavailable "
            "from the provider."
        )

    return GpuCapabilityProfile(
        id=gpu.id,
        provider_index=gpu.provider_index,
        vendor=gpu.vendor,
        name=gpu.name,
        uuid=gpu.uuid,
        total_vram_mb=gpu.vram_total_mb,
        free_vram_mb=gpu.vram_free_mb,
        reserved_vram_mb=reserve_mb,
        allocatable_vram_mb=allocatable_mb,
        utilization_percent=gpu.gpu_utilization_percent,
        temperature_c=gpu.temperature_c,
        supports_cuda=gpu.vendor == "nvidia",
        cuda_compute_capability=gpu.cuda_compute_capability,
        planner_eligible=planner_eligible,
        planning_status=planning_status,
        benchmark_status=benchmark_status,
        relative_compute_score=relative_score,
        benchmark_version=benchmark_version,
        benchmark_completed_at=benchmark_completed_at,
        reasons=reasons,
    )


def build_capability_snapshot(
    hardware: HardwareSnapshot | None = None,
    benchmark_suite: GpuBenchmarkSuite | None = None,
    *,
    load_persisted_benchmarks: bool = True,
) -> HardwareCapabilitySnapshot:
    source = hardware or detect_hardware()

    if benchmark_suite is None and load_persisted_benchmarks:
        benchmark_suite = load_benchmark_suite()

    benchmark_by_gpu = {
        result.gpu_id: result
        for result in (
            benchmark_suite.results
            if benchmark_suite is not None
            else []
        )
    }

    profiles = [
        normalize_gpu(
            gpu,
            benchmark_by_gpu.get(gpu.id),
        )
        for gpu in source.gpus
    ]

    ranked_profiles = sorted(
        (
            profile
            for profile in profiles
            if profile.planner_eligible
        ),
        key=lambda profile: profile.allocatable_vram_mb,
        reverse=True,
    )

    for rank, profile in enumerate(ranked_profiles, start=1):
        profile.capacity_rank = rank

    warnings = list(source.warnings)

    if benchmark_suite is None:
        warnings.append(
            "No persisted GPU benchmark results are available."
        )

    return HardwareCapabilitySnapshot(
        generated_at=datetime.now(timezone.utc),
        source_generated_at=source.generated_at,
        reserve_policy=(
            "Reserve 8% of total VRAM per GPU, with a minimum "
            "of 512 MB and maximum of 1024 MB."
        ),
        total_physical_vram_mb=sum(
            profile.total_vram_mb or 0
            for profile in profiles
        ),
        total_free_vram_mb=sum(
            profile.free_vram_mb or 0
            for profile in profiles
        ),
        total_allocatable_vram_mb=sum(
            profile.allocatable_vram_mb
            for profile in profiles
        ),
        gpus=profiles,
        warnings=warnings,
    )
