from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from backend.runtime_selection.domain_authority import (
    ProductionDomainAuthorityError,
    select_production_execution_domain,
)


# ACTIVE_REUSE_SEMANTIC_AUTHORITY_V2_5B2A
#
# Pure active-reuse semantic compatibility.
#
# This module deliberately asks the frozen B1 production
# domain authority whether a persisted runtime is currently
# authorized.
#
# It DOES NOT duplicate B1's CUDA/CPU allow-list.
# It DOES NOT import or inspect B1 private priority tuples.
#
# Runtime authorization and persisted execution geometry
# therefore remain separate concerns:
#
#   B1:
#       may this runtime participate in current production?
#
#   B2A:
#       does this already-running runtime's immutable
#       execution contract match this request?
#
# This module intentionally has no dependency on
# backend.launch so it can be wired into the planner later
# without creating runtime_selection -> launch cycles.


RuntimeSemanticClass = Literal[
    "cpu",
    "accelerator",
]


ReuseExecutionMode = Literal[
    "cpu_only",
    "single_gpu",
    "heterogeneous_sharding",
    "hybrid_cpu_offload",
]


ReuseDecisionCode = Literal[
    "compatible",
    "runtime_not_production_authorized",
    "invalid_execution_mode",
    "execution_target_mismatch",
    "gpu_mode_mismatch",
    "explicit_device_mismatch",
    "invalid_persisted_tensor_split",
    "tensor_split_mismatch",
    "cpu_geometry_invalid",
    "accelerator_geometry_invalid",
]


@dataclass(
    frozen=True,
    slots=True,
)
class _PolicyCandidate:
    runtime_id: str
    backend: str
    device_ids: list[str]
    capability_eligible: bool = True
    production_selectable: bool = True


@dataclass(
    frozen=True,
    slots=True,
)
class ActiveReuseSemanticDecision:
    compatible: bool

    code: ReuseDecisionCode

    runtime_class: (
        RuntimeSemanticClass
        | None
    )

    execution_mode: (
        ReuseExecutionMode
        | None
    )


def _normalized_value(
    value: object,
) -> str:
    raw = getattr(
        value,
        "value",
        value,
    )

    return str(
        raw
    ).strip().lower()


def _policy_allows(
    *,
    runtime_id: str,
    semantic_class: RuntimeSemanticClass,
) -> bool:
    if semantic_class == "cpu":
        candidate = _PolicyCandidate(
            runtime_id=runtime_id,
            backend="cpu",
            device_ids=[],
        )

        target = "cpu_only"

    else:
        # Synthetic policy probe only.
        #
        # This is NOT a real physical GPU identity and never
        # leaves this pure policy query.
        candidate = _PolicyCandidate(
            runtime_id=runtime_id,
            backend="accelerator",
            device_ids=[
                "__mgai_policy_probe__",
            ],
        )

        target = "gpu_only"

    try:
        selected = (
            select_production_execution_domain(
                execution_target=target,
                eligibility={
                    runtime_id:
                        candidate,
                },
            )
        )

    except ProductionDomainAuthorityError:
        return False

    return (
        selected.runtime_id
        == runtime_id
    )


def classify_production_runtime(
    runtime_id: object,
) -> RuntimeSemanticClass | None:
    normalized = str(
        runtime_id or ""
    ).strip()

    if not normalized:
        return None

    cpu = _policy_allows(
        runtime_id=normalized,
        semantic_class="cpu",
    )

    accelerator = _policy_allows(
        runtime_id=normalized,
        semantic_class="accelerator",
    )

    # Fail closed if production policy somehow classifies a
    # runtime as BOTH or NEITHER semantic classes.
    if cpu == accelerator:
        return None

    if cpu:
        return "cpu"

    return "accelerator"


def normalize_tensor_split(
    values: list[float],
) -> list[float] | None:
    if not values:
        return []

    try:
        numeric = [
            float(value)
            for value in values
        ]

    except (
        TypeError,
        ValueError,
    ):
        return None

    if any(
        value <= 0
        for value in numeric
    ):
        return None

    total = sum(
        numeric
    )

    if total <= 0:
        return None

    normalized = [
        round(
            value / total,
            6,
        )
        for value in numeric
    ]

    if len(normalized) > 1:
        normalized[-1] = round(
            1.0
            - sum(
                normalized[:-1]
            ),
            6,
        )

    return normalized


def infer_persisted_execution_mode(
    *,
    runtime_id: object,
    persisted_execution_mode: object = None,
    gpu_devices: list[str],
    gpu_layers: object = None,
    model_block_count: int | None = None,
) -> ReuseExecutionMode | None:
    runtime_class = (
        classify_production_runtime(
            runtime_id
        )
    )

    if runtime_class is None:
        return None

    raw_mode = _normalized_value(
        persisted_execution_mode
    )

    valid_modes = {
        "cpu_only",
        "single_gpu",
        "heterogeneous_sharding",
        "hybrid_cpu_offload",
    }

    if raw_mode in valid_modes:
        if (
            runtime_class == "cpu"
            and raw_mode != "cpu_only"
        ):
            return None

        if (
            runtime_class == "accelerator"
            and raw_mode == "cpu_only"
        ):
            return None

        return raw_mode  # type: ignore[return-value]

    if runtime_class == "cpu":
        return "cpu_only"

    if (
        isinstance(
            gpu_layers,
            int,
        )
        and not isinstance(
            gpu_layers,
            bool,
        )
        and isinstance(
            model_block_count,
            int,
        )
        and not isinstance(
            model_block_count,
            bool,
        )
        and gpu_layers
        < model_block_count + 1
    ):
        return "hybrid_cpu_offload"

    if len(gpu_devices) == 1:
        return "single_gpu"

    if len(gpu_devices) >= 2:
        return "heterogeneous_sharding"

    return None


def evaluate_active_reuse_semantics(
    *,
    runtime_id: object,
    persisted_execution_mode: object,
    gpu_devices: list[str],
    stored_tensor_split: object,
    request_execution_target: object,
    request_gpu_mode: object,
    request_gpu_device_ids: (
        list[str] | None
    ) = None,
    request_tensor_split: (
        list[float] | None
    ) = None,
    gpu_layers: object = None,
    model_block_count: int | None = None,
) -> ActiveReuseSemanticDecision:
    runtime_class = (
        classify_production_runtime(
            runtime_id
        )
    )

    if runtime_class is None:
        return ActiveReuseSemanticDecision(
            compatible=False,
            code=(
                "runtime_not_production_authorized"
            ),
            runtime_class=None,
            execution_mode=None,
        )

    mode = infer_persisted_execution_mode(
        runtime_id=runtime_id,
        persisted_execution_mode=(
            persisted_execution_mode
        ),
        gpu_devices=gpu_devices,
        gpu_layers=gpu_layers,
        model_block_count=(
            model_block_count
        ),
    )

    if mode is None:
        return ActiveReuseSemanticDecision(
            compatible=False,
            code="invalid_execution_mode",
            runtime_class=runtime_class,
            execution_mode=None,
        )

    execution_target = _normalized_value(
        request_execution_target
    )

    if execution_target not in {
        "auto",
        "cpu_only",
        "gpu_only",
        "hybrid",
    }:
        raise ValueError(
            "Unknown execution target: "
            f"{execution_target!r}."
        )

    gpu_mode = _normalized_value(
        request_gpu_mode
    )

    if gpu_mode not in {
        "auto",
        "single",
        "multi",
    }:
        raise ValueError(
            "Unknown GPU mode: "
            f"{gpu_mode!r}."
        )

    # Preserve existing execution-target semantics.
    if execution_target == "cpu_only":
        if (
            runtime_class != "cpu"
            or mode != "cpu_only"
        ):
            return ActiveReuseSemanticDecision(
                compatible=False,
                code="execution_target_mismatch",
                runtime_class=runtime_class,
                execution_mode=mode,
            )

    elif execution_target == "gpu_only":
        if (
            runtime_class != "accelerator"
            or mode in {
                "cpu_only",
                "hybrid_cpu_offload",
            }
        ):
            return ActiveReuseSemanticDecision(
                compatible=False,
                code="execution_target_mismatch",
                runtime_class=runtime_class,
                execution_mode=mode,
            )

    elif execution_target == "hybrid":
        if (
            runtime_class != "accelerator"
            or mode != "hybrid_cpu_offload"
        ):
            return ActiveReuseSemanticDecision(
                compatible=False,
                code="execution_target_mismatch",
                runtime_class=runtime_class,
                execution_mode=mode,
            )

    # Preserve explicit GPU-mode semantics.
    if gpu_mode == "single":
        if (
            runtime_class != "accelerator"
            or len(gpu_devices) != 1
        ):
            return ActiveReuseSemanticDecision(
                compatible=False,
                code="gpu_mode_mismatch",
                runtime_class=runtime_class,
                execution_mode=mode,
            )

    elif gpu_mode == "multi":
        if (
            runtime_class != "accelerator"
            or len(gpu_devices) < 2
        ):
            return ActiveReuseSemanticDecision(
                compatible=False,
                code="gpu_mode_mismatch",
                runtime_class=runtime_class,
                execution_mode=mode,
            )

    # Ordered physical identity remains immutable.
    if (
        request_gpu_device_ids
        and list(
            request_gpu_device_ids
        ) != gpu_devices
    ):
        return ActiveReuseSemanticDecision(
            compatible=False,
            code="explicit_device_mismatch",
            runtime_class=runtime_class,
            execution_mode=mode,
        )

    # Preserve existing persisted-list contract exactly.
    if not isinstance(
        stored_tensor_split,
        list,
    ):
        return ActiveReuseSemanticDecision(
            compatible=False,
            code="invalid_persisted_tensor_split",
            runtime_class=runtime_class,
            execution_mode=mode,
        )

    stored_split = normalize_tensor_split(
        stored_tensor_split
    )

    if stored_split is None:
        return ActiveReuseSemanticDecision(
            compatible=False,
            code="invalid_persisted_tensor_split",
            runtime_class=runtime_class,
            execution_mode=mode,
        )

    if request_tensor_split is not None:
        requested_split = (
            normalize_tensor_split(
                request_tensor_split
            )
        )

        if (
            requested_split is None
            or requested_split
            != stored_split
        ):
            return ActiveReuseSemanticDecision(
                compatible=False,
                code="tensor_split_mismatch",
                runtime_class=runtime_class,
                execution_mode=mode,
            )

    if runtime_class == "cpu":
        if (
            gpu_devices
            or stored_split
        ):
            return ActiveReuseSemanticDecision(
                compatible=False,
                code="cpu_geometry_invalid",
                runtime_class=runtime_class,
                execution_mode=mode,
            )

    else:
        if (
            not gpu_devices
            or len(stored_split)
            != len(gpu_devices)
        ):
            return ActiveReuseSemanticDecision(
                compatible=False,
                code="accelerator_geometry_invalid",
                runtime_class=runtime_class,
                execution_mode=mode,
            )

    return ActiveReuseSemanticDecision(
        compatible=True,
        code="compatible",
        runtime_class=runtime_class,
        execution_mode=mode,
    )
