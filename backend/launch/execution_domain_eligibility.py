from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from backend.execution.models import (
    ExecutionBackend,
)
from backend.launch.execution_domain_capability import (
    derive_compatible_execution_domains,
)
from backend.launch.models import (
    ExecutionTarget,
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)
from backend.runtime_selection.authority import (
    launch_adapter_available,
    normalize_model_format,
)


# EXECUTION_DOMAIN_ELIGIBILITY_V2_5A2
#
# Pure classification only.
#
# This module deliberately separates:
#
#   capability_eligible
#
# from:
#
#   production_selectable
#
# A runtime/backend domain may be truthful and compatible
# capability evidence without being selectable by the current
# planner production contract.
#
# Example:
#
#   Vulkan on AMD/Intel:
#       capability_eligible=True
#       production_selectable=False
#
# until a later authoritative runtime-selection milestone
# explicitly enables that production choice.
#
# This module MUST NOT:
#
# - select a runtime
# - select a device
# - rank domains
# - mutate LaunchPlan
# - alter placement
# - infer backend-local device names
# - install/pull runtimes
# - mutate Docker
# - execute inference


DomainSelectionState = Literal[
    "ineligible",
    "eligible_not_production_selectable",
    "production_selectable",
]


class ExecutionDomainEligibility(BaseModel):
    runtime_id: str = Field(
        min_length=1,
    )

    backend: ExecutionBackend

    device_ids: list[str] = Field(
        default_factory=list,
    )

    vendors: list[str] = Field(
        default_factory=list,
    )

    capability_eligible: bool

    production_selectable: bool

    selection_state: DomainSelectionState

    model_format_supported: bool

    execution_target_supported: bool

    explicit_device_coverage: bool

    current_planner_launch_adapter: bool

    reasons: list[str] = Field(
        default_factory=list,
    )


def _runtime_candidate(
    *,
    capability_context: PlannerCapabilityContext,
    runtime_id: str,
) -> RuntimeCapabilityCandidate | None:
    matches = [
        candidate
        for candidate in capability_context.runtimes
        if (
            str(
                candidate.runtime_id
            ).strip()
            == runtime_id
        )
    ]

    if len(matches) != 1:
        return None

    return matches[0]


def _target_supported(
    *,
    backend: ExecutionBackend,
    execution_target: ExecutionTarget,
) -> bool:
    if (
        execution_target
        == ExecutionTarget.CPU_ONLY
    ):
        return backend == "cpu"

    if execution_target in {
        ExecutionTarget.GPU_ONLY,
        ExecutionTarget.HYBRID,
    }:
        return backend != "cpu"

    return True


def _explicit_device_coverage(
    *,
    backend: ExecutionBackend,
    domain_device_ids: list[str],
    requested_device_ids: list[str],
) -> bool:
    if not requested_device_ids:
        return True

    if backend == "cpu":
        return False

    domain_ids = set(
        domain_device_ids
    )

    return all(
        device_id in domain_ids
        for device_id
        in requested_device_ids
    )


def derive_execution_domain_eligibility(
    *,
    capability_context: PlannerCapabilityContext,
    model_format: str,
    execution_target: ExecutionTarget | str,
    requested_device_ids: (
        list[str] | None
    ) = None,
) -> dict[
    str,
    ExecutionDomainEligibility,
]:
    """
    Classify existing compatible execution-domain alternatives.

    This function does not choose among eligible domains.

    Unknown/duplicate explicit device IDs are intentionally not
    raised here. The frozen planner owns authoritative explicit
    device validation order.

    A2 merely observes whether each domain covers the requested
    physical IDs presented to it.
    """

    target = (
        execution_target
        if isinstance(
            execution_target,
            ExecutionTarget,
        )
        else ExecutionTarget(
            str(execution_target)
        )
    )

    normalized_format = (
        normalize_model_format(
            model_format
        )
    )

    requested = [
        str(device_id).strip()
        for device_id
        in (
            requested_device_ids
            or []
        )
        if str(device_id).strip()
    ]

    domains = (
        derive_compatible_execution_domains(
            capability_context=(
                capability_context
            ),
        )
    )

    results: dict[
        str,
        ExecutionDomainEligibility,
    ] = {}

    for runtime_id in sorted(
        domains
    ):
        domain = domains[
            runtime_id
        ]

        candidate = _runtime_candidate(
            capability_context=(
                capability_context
            ),
            runtime_id=runtime_id,
        )

        # D2 should already make this impossible for normal
        # evidence, but fail closed if manually-created evidence
        # becomes inconsistent.
        if candidate is None:
            continue

        supported_formats = {
            normalize_model_format(
                value
            )
            for value
            in candidate.
            supported_model_formats
            if str(value).strip()
        }

        model_format_supported = (
            normalized_format
            in supported_formats
        )

        execution_target_supported = (
            _target_supported(
                backend=domain.backend,
                execution_target=target,
            )
        )

        domain_device_ids = [
            device.device_id
            for device
            in domain.devices
        ]

        explicit_device_coverage = (
            _explicit_device_coverage(
                backend=domain.backend,
                domain_device_ids=(
                    domain_device_ids
                ),
                requested_device_ids=(
                    requested
                ),
            )
        )

        capability_eligible = all(
            (
                model_format_supported,
                execution_target_supported,
                explicit_device_coverage,
            )
        )

        current_adapter = (
            launch_adapter_available(
                runtime_id
            )
        )

        production_selectable = (
            capability_eligible
            and current_adapter
        )

        if production_selectable:
            selection_state = (
                "production_selectable"
            )

        elif capability_eligible:
            selection_state = (
                "eligible_not_production_selectable"
            )

        else:
            selection_state = (
                "ineligible"
            )

        reasons: list[str] = []

        if not model_format_supported:
            reasons.append(
                "Runtime domain does not support "
                f"model format '{normalized_format}'."
            )

        if not execution_target_supported:
            reasons.append(
                "Runtime domain does not match "
                f"execution target '{target.value}'."
            )

        if not explicit_device_coverage:
            reasons.append(
                "Runtime domain does not cover all "
                "explicitly requested physical "
                "device IDs."
            )

        if (
            capability_eligible
            and not current_adapter
        ):
            reasons.append(
                "Runtime domain is capability-eligible "
                "but its current planner launch adapter "
                "is not production-enabled."
            )

        vendors: list[str] = []

        for device in domain.devices:
            if (
                device.vendor
                not in vendors
            ):
                vendors.append(
                    device.vendor
                )

        results[
            runtime_id
        ] = ExecutionDomainEligibility(
            runtime_id=runtime_id,
            backend=domain.backend,
            device_ids=(
                domain_device_ids
            ),
            vendors=vendors,
            capability_eligible=(
                capability_eligible
            ),
            production_selectable=(
                production_selectable
            ),
            selection_state=(
                selection_state
            ),
            model_format_supported=(
                model_format_supported
            ),
            execution_target_supported=(
                execution_target_supported
            ),
            explicit_device_coverage=(
                explicit_device_coverage
            ),
            current_planner_launch_adapter=(
                current_adapter
            ),
            reasons=reasons,
        )

    return results
