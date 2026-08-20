from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


# ACTIVE_REUSE_RESERVE_AUTHORITY_V2_5B4A3A
#
# Pure interpretation of persisted scheduler-reserve truth.
#
# This authority deliberately does NOT:
#
# - authorize runtimes
# - select runtimes
# - select GPUs
# - inspect hardware
# - inspect Runtime Packs
# - inspect Docker
# - calculate live capacity
# - import backend.launch
# - import B1
# - import B2A
#
# Authorization remains B1/B2A.
#
# This module answers only:
#
# "Which persisted values describe the immutable scheduler
# reserve of this already-serving execution contract?"


ReuseReserveSource = Literal[
    "cpu",
    "scheduler_reserve_mb",
    "legacy_cuda_fit_target_mb",
]


ReuseReserveDecisionCode = Literal[
    "ready",
    "invalid_runtime",
    "invalid_gpu_devices",
    "cpu_reserve_contract_invalid",
    "invalid_scheduler_reserve",
    "scheduler_reserve_incomplete",
    "invalid_fit_target",
    "cuda_fit_target_incomplete",
    "cuda_reserve_transport_mismatch",
    "legacy_cuda_fit_target_incomplete",
    "non_cuda_fit_target_invalid",
    "scheduler_reserve_missing",
]


@dataclass(
    frozen=True,
    slots=True,
)
class ActiveReuseReserveDecision:
    compatible: bool

    code: ReuseReserveDecisionCode

    source: (
        ReuseReserveSource
        | None
    )

    reserves: tuple[
        int,
        ...
    ]

    reasons: tuple[
        str,
        ...
    ] = ()

    @property
    def ready(
        self,
    ) -> bool:
        return self.compatible


def _decision(
    *,
    compatible: bool,
    code: ReuseReserveDecisionCode,
    source: (
        ReuseReserveSource
        | None
    ) = None,
    reserves: tuple[
        int,
        ...
    ] = (),
    reasons: tuple[
        str,
        ...
    ] = (),
) -> ActiveReuseReserveDecision:
    return ActiveReuseReserveDecision(
        compatible=compatible,
        code=code,
        source=source,
        reserves=reserves,
        reasons=reasons,
    )


def _validated_reserve_list(
    value: object,
) -> tuple[int, ...] | None:
    if not isinstance(
        value,
        list,
    ):
        return None

    result: list[
        int
    ] = []

    for item in value:
        if (
            not isinstance(
                item,
                int,
            )
            or isinstance(
                item,
                bool,
            )
            or item < 0
        ):
            return None

        result.append(
            item
        )

    return tuple(
        result
    )


def derive_active_reuse_reserve(
    *,
    runtime_id: object,
    gpu_devices: object,
    scheduler_reserve_mb: object,
    fit_target_mb: object,
) -> ActiveReuseReserveDecision:
    runtime = str(
        runtime_id or ""
    ).strip()

    if not runtime:
        return _decision(
            compatible=False,
            code="invalid_runtime",
            reasons=(
                "Persisted runtime identity is empty.",
            ),
        )

    if not isinstance(
        gpu_devices,
        list,
    ):
        return _decision(
            compatible=False,
            code="invalid_gpu_devices",
            reasons=(
                "Persisted GPU identity must be a list.",
            ),
        )

    if any(
        not isinstance(
            device_id,
            str,
        )
        or not device_id.strip()
        for device_id
        in gpu_devices
    ):
        return _decision(
            compatible=False,
            code="invalid_gpu_devices",
            reasons=(
                "Persisted GPU identities must be "
                "non-empty strings.",
            ),
        )

    neutral = _validated_reserve_list(
        scheduler_reserve_mb
    )

    if neutral is None:
        return _decision(
            compatible=False,
            code="invalid_scheduler_reserve",
            reasons=(
                "scheduler_reserve_mb must be a list "
                "of non-negative integers.",
            ),
        )

    fit_target = _validated_reserve_list(
        fit_target_mb
    )

    if fit_target is None:
        return _decision(
            compatible=False,
            code="invalid_fit_target",
            reasons=(
                "fit_target_mb must be a list of "
                "non-negative integers.",
            ),
        )

    if runtime == "llamacpp-cpu":
        if (
            gpu_devices
            or neutral
            or fit_target
        ):
            return _decision(
                compatible=False,
                code=(
                    "cpu_reserve_contract_invalid"
                ),
                reasons=(
                    "CPU active reuse cannot carry "
                    "accelerator GPU or reserve "
                    "geometry.",
                ),
            )

        return _decision(
            compatible=True,
            code="ready",
            source="cpu",
            reserves=(),
            reasons=(
                "CPU execution has no accelerator "
                "scheduler reserve.",
            ),
        )

    if not gpu_devices:
        return _decision(
            compatible=False,
            code="invalid_gpu_devices",
            reasons=(
                "Accelerator active reuse requires "
                "persisted physical GPU identities.",
            ),
        )

    # New-format accelerator contract.
    #
    # Once scheduler_reserve_mb is present, it is authoritative
    # and MUST be complete. A malformed new-format contract
    # must never be silently rescued by legacy CUDA fallback.
    if neutral:
        if len(
            neutral
        ) != len(
            gpu_devices
        ):
            return _decision(
                compatible=False,
                code=(
                    "scheduler_reserve_incomplete"
                ),
                reasons=(
                    "Persisted scheduler_reserve_mb "
                    "does not cover every ordered GPU.",
                ),
            )

        if runtime == "llamacpp-cuda":
            # Current CUDA persistence has two views of the
            # same serving contract:
            #
            # scheduler_reserve_mb
            #     scheduler safety truth
            #
            # fit_target_mb
            #     current llama.cpp execution transport
            #
            # B4A2C writes them identically. Divergence means
            # persisted scheduler truth and current execution
            # transport no longer describe one contract.
            if len(
                fit_target
            ) != len(
                gpu_devices
            ):
                return _decision(
                    compatible=False,
                    code=(
                        "cuda_fit_target_incomplete"
                    ),
                    reasons=(
                        "New-format CUDA reuse has a "
                        "complete scheduler reserve but "
                        "an incomplete fit_target_mb "
                        "execution transport.",
                    ),
                )

            if fit_target != neutral:
                return _decision(
                    compatible=False,
                    code=(
                        "cuda_reserve_transport_mismatch"
                    ),
                    reasons=(
                        "CUDA scheduler reserve and "
                        "fit-target execution transport "
                        "have drifted.",
                    ),
                )

        elif fit_target:
            # fit_target_mb is explicitly the current
            # CUDA/llama.cpp transport. Other accelerators
            # must not inherit it accidentally.
            return _decision(
                compatible=False,
                code="non_cuda_fit_target_invalid",
                reasons=(
                    "Non-CUDA accelerator reuse must "
                    "not carry the CUDA-specific "
                    "fit_target_mb transport.",
                ),
            )

        return _decision(
            compatible=True,
            code="ready",
            source="scheduler_reserve_mb",
            reserves=neutral,
            reasons=(
                "Runtime-neutral scheduler reserve is "
                "complete and authoritative.",
            ),
        )

    # No neutral reserve means this can only be a true legacy
    # CUDA persistence contract.
    if runtime == "llamacpp-cuda":
        if len(
            fit_target
        ) != len(
            gpu_devices
        ):
            return _decision(
                compatible=False,
                code=(
                    "legacy_cuda_fit_target_incomplete"
                ),
                reasons=(
                    "Legacy CUDA active reuse requires "
                    "one persisted fit_target_mb value "
                    "per ordered GPU.",
                ),
            )

        return _decision(
            compatible=True,
            code="ready",
            source=(
                "legacy_cuda_fit_target_mb"
            ),
            reserves=fit_target,
            reasons=(
                "Legacy CUDA record predates "
                "scheduler_reserve_mb; complete "
                "fit_target_mb is the compatibility "
                "reserve source.",
            ),
        )

    if fit_target:
        return _decision(
            compatible=False,
            code="non_cuda_fit_target_invalid",
            reasons=(
                "Legacy CUDA fit-target fallback is "
                "not valid for this runtime.",
            ),
        )

    return _decision(
        compatible=False,
        code="scheduler_reserve_missing",
        reasons=(
            "Accelerator active reuse has no persisted "
            "runtime-neutral scheduler reserve.",
        ),
    )
