from __future__ import annotations

from dataclasses import dataclass
from typing import (
    Literal,
    Mapping,
    Protocol,
)


# PRODUCTION_DOMAIN_AUTHORITY_V2_5B1
#
# Pure production-domain choice.
#
# This authority consumes the output of the frozen A2
# classification contract.
#
# It deliberately does NOT import backend.launch modules.
# Keeping this boundary structurally independent prevents a
# runtime_selection -> launch -> runtime_selection import
# cycle when the planner is wired in a later milestone.
#
# B1 also deliberately does NOT consume:
#
# - live/free VRAM
# - performance score
# - thermal/utilization state
# - Runtime Pack installed/ready state
# - physical-device inventory
# - explicit raw device IDs
#
# A2 already owns observational domain eligibility.
# Runtime Packs remain lifecycle/readiness authority.
# The planner remains explicit-device validation and
# placement authority.
#
# CRITICAL:
#
# Adding another launch adapter elsewhere MUST NOT silently
# activate another backend here.
#
# B1 has an explicit CURRENT production-domain allow-list.
# Future Vulkan/ROCm/SYCL activation therefore requires a
# deliberate change to this authority and its tests.


ExecutionTargetValue = Literal[
    "auto",
    "cpu_only",
    "gpu_only",
    "hybrid",
]


DomainAuthorityCode = Literal[
    "no_eligible_domain",
    "accelerator_not_production_selectable",
    "cpu_not_production_selectable",
    "unexpected_production_domain",
    "invalid_eligibility_contract",
]


class DomainEligibilityView(
    Protocol
):
    runtime_id: str
    backend: object
    device_ids: list[str]
    capability_eligible: bool
    production_selectable: bool


class ProductionDomainAuthorityError(
    RuntimeError
):
    def __init__(
        self,
        code: DomainAuthorityCode,
        message: str,
    ) -> None:
        super().__init__(
            message
        )

        self.code = code


@dataclass(
    frozen=True,
    slots=True,
)
class ProductionDomainSelection:
    execution_target: ExecutionTargetValue
    runtime_id: str
    backend: str
    device_ids: tuple[
        str,
        ...
    ]


# CURRENT explicit production policy.
#
# Do not add Vulkan/ROCm/SYCL merely because their launch
# adapter becomes technically present. Enabling a new domain
# must be a deliberate authority milestone.
_ACCELERATOR_RUNTIME_PRIORITY: tuple[
    str,
    ...,
] = (
    "llamacpp-cuda",
    "llamacpp-vulkan",
)


_CPU_RUNTIME_PRIORITY: tuple[
    str,
    ...,
] = (
    "llamacpp-cpu",
)


def _normalize_target(
    value: object,
) -> ExecutionTargetValue:
    raw = getattr(
        value,
        "value",
        value,
    )

    normalized = str(
        raw
    ).strip().lower()

    if normalized not in {
        "auto",
        "cpu_only",
        "gpu_only",
        "hybrid",
    }:
        raise ValueError(
            "Unknown execution target: "
            f"{normalized!r}."
        )

    return normalized  # type: ignore[return-value]


def _backend(
    candidate: DomainEligibilityView,
) -> str:
    raw = getattr(
        candidate.backend,
        "value",
        candidate.backend,
    )

    return str(
        raw
    ).strip().lower()


def _validate_mapping(
    eligibility: Mapping[
        str,
        DomainEligibilityView,
    ],
) -> list[
    DomainEligibilityView
]:
    values: list[
        DomainEligibilityView
    ] = []

    for key in sorted(
        eligibility
    ):
        candidate = eligibility[
            key
        ]

        runtime_id = str(
            candidate.runtime_id
        ).strip()

        if (
            not runtime_id
            or runtime_id != key
        ):
            raise ProductionDomainAuthorityError(
                "invalid_eligibility_contract",
                "Execution-domain eligibility mapping "
                "contains inconsistent runtime identity.",
            )

        if (
            candidate.production_selectable
            and not candidate.capability_eligible
        ):
            raise ProductionDomainAuthorityError(
                "invalid_eligibility_contract",
                "Execution domain "
                f"'{runtime_id}' claims production "
                "selectability without capability "
                "eligibility.",
            )

        backend = _backend(
            candidate
        )

        if not backend:
            raise ProductionDomainAuthorityError(
                "invalid_eligibility_contract",
                "Execution domain "
                f"'{runtime_id}' has no backend.",
            )

        if (
            backend != "cpu"
            and not candidate.device_ids
        ):
            raise ProductionDomainAuthorityError(
                "invalid_eligibility_contract",
                "Accelerator execution domain "
                f"'{runtime_id}' has no physical "
                "devices.",
            )

        if (
            backend == "cpu"
            and candidate.device_ids
        ):
            raise ProductionDomainAuthorityError(
                "invalid_eligibility_contract",
                "CPU execution domain "
                f"'{runtime_id}' unexpectedly contains "
                "accelerator devices.",
            )

        values.append(
            candidate
        )

    return values


def _production_choice(
    *,
    candidates: list[
        DomainEligibilityView
    ],
    priority: tuple[
        str,
        ...,
    ],
    target: ExecutionTargetValue,
) -> ProductionDomainSelection:
    selectable = [
        candidate
        for candidate in candidates
        if candidate.production_selectable
    ]

    if not selectable:
        raise AssertionError(
            "_production_choice requires at least "
            "one production-selectable candidate."
        )

    authorized_ids = set(
        priority
    )

    unexpected = [
        candidate.runtime_id
        for candidate in selectable
        if candidate.runtime_id
        not in authorized_ids
    ]

    if unexpected:
        raise ProductionDomainAuthorityError(
            "unexpected_production_domain",
            "Production-selectable execution domain(s) "
            "exist outside the explicit V2.5B1 "
            "authority policy: "
            + ", ".join(
                sorted(
                    unexpected
                )
            )
            + ".",
        )

    by_id = {
        candidate.runtime_id:
            candidate
        for candidate in selectable
    }

    chosen = next(
        (
            by_id[runtime_id]
            for runtime_id in priority
            if runtime_id in by_id
        ),
        None,
    )

    if chosen is None:
        raise ProductionDomainAuthorityError(
            "unexpected_production_domain",
            "No production-selectable execution domain "
            "matches the explicit V2.5B1 authority "
            "policy.",
        )

    return ProductionDomainSelection(
        execution_target=target,
        runtime_id=chosen.runtime_id,
        backend=_backend(
            chosen
        ),
        device_ids=tuple(
            chosen.device_ids
        ),
    )


def select_production_execution_domain(
    *,
    execution_target: object,
    eligibility: Mapping[
        str,
        DomainEligibilityView,
    ],
) -> ProductionDomainSelection:
    """
    Choose one currently-authorized production execution
    domain from frozen A2 classifications.

    This is pure runtime-domain selection only.

    It does not choose physical devices and does not consume
    placement/capacity data.
    """

    target = _normalize_target(
        execution_target
    )

    candidates = _validate_mapping(
        eligibility
    )

    accelerators = [
        candidate
        for candidate in candidates
        if _backend(
            candidate
        ) != "cpu"
    ]

    cpus = [
        candidate
        for candidate in candidates
        if _backend(
            candidate
        ) == "cpu"
    ]

    eligible_accelerators = [
        candidate
        for candidate in accelerators
        if candidate.capability_eligible
    ]

    selectable_accelerators = [
        candidate
        for candidate in eligible_accelerators
        if candidate.production_selectable
    ]

    eligible_cpus = [
        candidate
        for candidate in cpus
        if candidate.capability_eligible
    ]

    selectable_cpus = [
        candidate
        for candidate in eligible_cpus
        if candidate.production_selectable
    ]

    if target == "cpu_only":
        if selectable_cpus:
            return _production_choice(
                candidates=selectable_cpus,
                priority=_CPU_RUNTIME_PRIORITY,
                target=target,
            )

        if eligible_cpus:
            raise ProductionDomainAuthorityError(
                "cpu_not_production_selectable",
                "A CPU execution domain is capability-"
                "eligible but is not explicitly enabled "
                "by the current production authority.",
            )

        raise ProductionDomainAuthorityError(
            "no_eligible_domain",
            "No capability-eligible CPU execution "
            "domain is available.",
        )

    # GPU_ONLY and HYBRID never choose CPU.
    if target in {
        "gpu_only",
        "hybrid",
    }:
        if selectable_accelerators:
            return _production_choice(
                candidates=(
                    selectable_accelerators
                ),
                priority=(
                    _ACCELERATOR_RUNTIME_PRIORITY
                ),
                target=target,
            )

        if eligible_accelerators:
            raise ProductionDomainAuthorityError(
                "accelerator_not_production_selectable",
                "Capability-eligible accelerator "
                "execution domain(s) exist, but none "
                "are explicitly enabled by the current "
                "production domain authority.",
            )

        raise ProductionDomainAuthorityError(
            "no_eligible_domain",
            "No capability-eligible accelerator "
            "execution domain is available.",
        )

    # AUTO:
    #
    # Preserve accelerator-first intent.
    #
    # Critically, do NOT silently choose CPU merely because
    # an eligible accelerator backend exists but has not yet
    # been production-enabled. Doing so would hide missing
    # runtime/activation support on AMD/Intel systems.
    if selectable_accelerators:
        return _production_choice(
            candidates=(
                selectable_accelerators
            ),
            priority=(
                _ACCELERATOR_RUNTIME_PRIORITY
            ),
            target=target,
        )

    if eligible_accelerators:
        raise ProductionDomainAuthorityError(
            "accelerator_not_production_selectable",
            "Capability-eligible accelerator "
            "execution domain(s) exist, but none "
            "are explicitly enabled by the current "
            "production domain authority. AUTO will "
            "not silently downgrade this condition "
            "to CPU.",
        )

    if selectable_cpus:
        return _production_choice(
            candidates=selectable_cpus,
            priority=_CPU_RUNTIME_PRIORITY,
            target=target,
        )

    if eligible_cpus:
        raise ProductionDomainAuthorityError(
            "cpu_not_production_selectable",
            "A CPU execution domain is capability-"
            "eligible but is not explicitly enabled "
            "by the current production authority.",
        )

    raise ProductionDomainAuthorityError(
        "no_eligible_domain",
        "No capability-eligible execution domain "
        "is available.",
    )
