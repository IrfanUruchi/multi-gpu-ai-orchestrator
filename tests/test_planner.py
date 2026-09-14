from datetime import datetime, timezone

from backend.planner.heterogeneous import (
    plan_heterogeneous_split,
)
from backend.schemas.capabilities import (
    GpuCapabilityProfile,
    HardwareCapabilitySnapshot,
)
from backend.schemas.planner import HeterogeneousSplitRequest


def make_capabilities() -> HardwareCapabilitySnapshot:
    now = datetime.now(timezone.utc)

    return HardwareCapabilitySnapshot(
        generated_at=now,
        source_generated_at=now,
        reserve_policy="Test policy",
        total_physical_vram_mb=14295,
        total_free_vram_mb=12232,
        total_allocatable_vram_mb=11067,
        gpus=[
            GpuCapabilityProfile(
                id="gpu-3050",
                provider_index=0,
                vendor="nvidia",
                name="RTX 3050",
                uuid="gpu-3050",
                total_vram_mb=6144,
                free_vram_mb=5277,
                reserved_vram_mb=512,
                allocatable_vram_mb=4765,
                supports_cuda=True,
                planner_eligible=True,
                planning_status="ready",
                capacity_rank=2,
                benchmark_status="complete",
                relative_compute_score=37.28,
            ),
            GpuCapabilityProfile(
                id="gpu-5060",
                provider_index=1,
                vendor="nvidia",
                name="RTX 5060",
                uuid="gpu-5060",
                total_vram_mb=8151,
                free_vram_mb=6955,
                reserved_vram_mb=653,
                allocatable_vram_mb=6302,
                supports_cuda=True,
                planner_eligible=True,
                planning_status="ready",
                capacity_rank=1,
                benchmark_status="complete",
                relative_compute_score=100.0,
            ),
        ],
        warnings=[],
    )


def test_balanced_split_uses_capacity_and_performance() -> None:
    plan = plan_heterogeneous_split(
        HeterogeneousSplitRequest(
            model_vram_mb=8000,
            goal="balanced",
        ),
        make_capabilities(),
    )

    assert plan.status == "ready"
    assert plan.unallocated_model_vram_mb == 0
    assert sum(
        assignment.allocated_vram_mb
        for assignment in plan.assignments
    ) == 8000

    assignments = {
        assignment.name: assignment
        for assignment in plan.assignments
    }

    assert assignments["RTX 5060"].allocated_vram_mb == 5319
    assert assignments["RTX 3050"].allocated_vram_mb == 2681

    assert plan.cuda_visible_devices == "gpu-5060,gpu-3050"
    assert plan.tensor_split == "0.664875,0.335125"


def test_capacity_limit_forces_redistribution() -> None:
    plan = plan_heterogeneous_split(
        HeterogeneousSplitRequest(
            model_vram_mb=11000,
            goal="balanced",
        ),
        make_capabilities(),
    )

    assignments = {
        assignment.name: assignment
        for assignment in plan.assignments
    }

    assert plan.status == "ready"
    assert assignments["RTX 5060"].allocated_vram_mb == 6302
    assert assignments["RTX 3050"].allocated_vram_mb == 4698


def test_insufficient_capacity_is_reported() -> None:
    plan = plan_heterogeneous_split(
        HeterogeneousSplitRequest(
            model_vram_mb=12000,
            goal="balanced",
        ),
        make_capabilities(),
    )

    assert plan.status == "insufficient_capacity"
    assert plan.total_allocatable_vram_mb == 11067
    assert plan.unallocated_model_vram_mb == 933
    assert plan.assignments == []
