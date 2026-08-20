import math

from backend.hardware.capabilities import build_capability_snapshot
from backend.schemas.capabilities import (
    GpuCapabilityProfile,
    HardwareCapabilitySnapshot,
)
from backend.schemas.planner import (
    GpuSplitAssignment,
    HeterogeneousSplitPlan,
    HeterogeneousSplitRequest,
    PlanningGoal,
)


PLANNER_VERSION = "heterogeneous-split-v1"

GOAL_COEFFICIENTS: dict[PlanningGoal, tuple[float, float]] = {
    # capacity coefficient, performance coefficient
    "capacity": (1.0, 0.0),
    "balanced": (0.4, 0.6),
    "performance": (0.2, 0.8),
}


def _calculate_weights(
    gpus: list[GpuCapabilityProfile],
    goal: PlanningGoal,
) -> tuple[list[float], list[str]]:
    warnings: list[str] = []

    total_capacity = sum(
        gpu.allocatable_vram_mb
        for gpu in gpus
    )

    capacity_shares = [
        gpu.allocatable_vram_mb / total_capacity
        for gpu in gpus
    ]

    performance_values: list[float] = []

    for gpu in gpus:
        if (
            gpu.benchmark_status == "complete"
            and gpu.relative_compute_score is not None
            and gpu.relative_compute_score > 0
        ):
            performance_values.append(
                gpu.relative_compute_score
            )
        else:
            performance_values.append(1.0)
            warnings.append(
                f"{gpu.name} has no valid benchmark score; "
                "the planner applied a neutral fallback score."
            )

    total_performance = sum(performance_values)

    performance_shares = [
        score / total_performance
        for score in performance_values
    ]

    capacity_coefficient, performance_coefficient = (
        GOAL_COEFFICIENTS[goal]
    )

    raw_weights = [
        (
            capacity_coefficient * capacity_share
            + performance_coefficient * performance_share
        )
        for capacity_share, performance_share in zip(
            capacity_shares,
            performance_shares,
            strict=True,
        )
    ]

    weight_total = sum(raw_weights)

    normalized_weights = [
        weight / weight_total
        for weight in raw_weights
    ]

    return normalized_weights, warnings


def _allocate_with_capacity_limits(
    required_vram_mb: int,
    capacities: list[int],
    weights: list[float],
) -> list[int]:
    allocations = [0.0 for _ in capacities]
    remaining_capacities = [
        float(capacity)
        for capacity in capacities
    ]

    active = set(range(len(capacities)))
    remaining = float(required_vram_mb)

    while active and remaining > 1e-9:
        active_weight_total = sum(
            weights[index]
            for index in active
        )

        if active_weight_total <= 0:
            equal_weight = 1 / len(active)
            provisional = {
                index: remaining * equal_weight
                for index in active
            }
        else:
            provisional = {
                index: (
                    remaining
                    * weights[index]
                    / active_weight_total
                )
                for index in active
            }

        capped = [
            index
            for index in active
            if (
                provisional[index]
                >= remaining_capacities[index] - 1e-9
            )
        ]

        if not capped:
            for index in active:
                allocation = provisional[index]
                allocations[index] += allocation
                remaining_capacities[index] -= allocation

            remaining = 0
            break

        for index in capped:
            allocation = remaining_capacities[index]

            allocations[index] += allocation
            remaining -= allocation
            remaining_capacities[index] = 0
            active.remove(index)

    integer_allocations = [
        min(
            capacities[index],
            math.floor(allocation),
        )
        for index, allocation in enumerate(allocations)
    ]

    residual = (
        required_vram_mb
        - sum(integer_allocations)
    )

    while residual > 0:
        candidates = [
            index
            for index in range(len(capacities))
            if integer_allocations[index] < capacities[index]
        ]

        if not candidates:
            break

        candidates.sort(
            key=lambda index: (
                allocations[index]
                - integer_allocations[index],
                weights[index],
                capacities[index]
                - integer_allocations[index],
            ),
            reverse=True,
        )

        for index in candidates:
            if residual <= 0:
                break

            if integer_allocations[index] < capacities[index]:
                integer_allocations[index] += 1
                residual -= 1

    return integer_allocations


def plan_heterogeneous_split(
    request: HeterogeneousSplitRequest,
    capabilities: HardwareCapabilitySnapshot | None = None,
) -> HeterogeneousSplitPlan:
    snapshot = capabilities or build_capability_snapshot()

    eligible_gpus = [
        gpu
        for gpu in snapshot.gpus
        if (
            gpu.planner_eligible
            and gpu.allocatable_vram_mb > 0
        )
    ]

    if not eligible_gpus:
        return HeterogeneousSplitPlan(
            planner_version=PLANNER_VERSION,
            status="unavailable",
            goal=request.goal,
            required_vram_mb=request.model_vram_mb,
            total_allocatable_vram_mb=0,
            unused_allocatable_vram_mb=0,
            unallocated_model_vram_mb=request.model_vram_mb,
            assignments=[],
            explanation=(
                "No planner-eligible GPU currently has "
                "allocatable VRAM."
            ),
            warnings=list(snapshot.warnings),
        )

    total_allocatable = sum(
        gpu.allocatable_vram_mb
        for gpu in eligible_gpus
    )

    if request.model_vram_mb > total_allocatable:
        deficit = (
            request.model_vram_mb
            - total_allocatable
        )

        return HeterogeneousSplitPlan(
            planner_version=PLANNER_VERSION,
            status="insufficient_capacity",
            goal=request.goal,
            required_vram_mb=request.model_vram_mb,
            total_allocatable_vram_mb=total_allocatable,
            unused_allocatable_vram_mb=0,
            unallocated_model_vram_mb=deficit,
            assignments=[],
            explanation=(
                f"The requested workload exceeds safe allocatable "
                f"GPU memory by {deficit} MB."
            ),
            warnings=list(snapshot.warnings),
        )

    # Runtime-visible ordering is deliberate and independent from
    # NVML provider indexes. Fastest benchmarked GPUs are listed first.
    ordered_gpus = sorted(
        eligible_gpus,
        key=lambda gpu: (
            gpu.relative_compute_score or 0,
            gpu.allocatable_vram_mb,
        ),
        reverse=True,
    )

    weights, planner_warnings = _calculate_weights(
        ordered_gpus,
        request.goal,
    )

    capacities = [
        gpu.allocatable_vram_mb
        for gpu in ordered_gpus
    ]

    allocations = _allocate_with_capacity_limits(
        required_vram_mb=request.model_vram_mb,
        capacities=capacities,
        weights=weights,
    )

    assignments: list[GpuSplitAssignment] = []

    for gpu, weight, allocated_mb in zip(
        ordered_gpus,
        weights,
        allocations,
        strict=True,
    ):
        if allocated_mb <= 0:
            continue

        split_fraction = (
            allocated_mb / request.model_vram_mb
        )

        assignments.append(
            GpuSplitAssignment(
                gpu_id=gpu.id,
                provider_index=gpu.provider_index,
                name=gpu.name,
                allocatable_vram_mb=(
                    gpu.allocatable_vram_mb
                ),
                relative_compute_score=(
                    gpu.relative_compute_score
                ),
                planner_weight=round(weight, 6),
                allocated_vram_mb=allocated_mb,
                split_fraction=round(
                    split_fraction,
                    6,
                ),
                split_percent=round(
                    split_fraction * 100,
                    2,
                ),
            )
        )

    cuda_visible_devices = ",".join(
        assignment.gpu_id
        for assignment in assignments
    )

    tensor_split = ",".join(
        f"{assignment.split_fraction:.6f}"
        for assignment in assignments
    )

    unused_capacity = (
        total_allocatable
        - request.model_vram_mb
    )

    warnings = [
        *snapshot.warnings,
        *planner_warnings,
        (
            "The calculated memory split is continuous. "
            "Runtime adapters may adjust it to discrete "
            "transformer-layer boundaries."
        ),
    ]

    return HeterogeneousSplitPlan(
        planner_version=PLANNER_VERSION,
        status="ready",
        goal=request.goal,
        required_vram_mb=request.model_vram_mb,
        total_allocatable_vram_mb=total_allocatable,
        unused_allocatable_vram_mb=unused_capacity,
        unallocated_model_vram_mb=0,
        assignments=assignments,
        cuda_visible_devices=cuda_visible_devices,
        tensor_split=tensor_split,
        explanation=(
            "The planner combined safe allocatable VRAM with "
            "measured benchmark performance, then enforced each "
            "GPU's independent capacity limit."
        ),
        warnings=warnings,
    )
