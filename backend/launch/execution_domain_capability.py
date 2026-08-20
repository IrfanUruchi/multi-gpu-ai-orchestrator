from __future__ import annotations

from typing import get_args


from backend.execution.models import (
    AcceleratorVendor,
    ExecutionBackend,
    ExecutionDomain,
    ExecutionDomainDevice,
)
from backend.launch.models import (
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)


# RUNTIME_DOMAIN_CAPABILITY_DERIVATION_V2_4D2
#
# Convert trusted Runtime-Pack capability evidence into the
# typed D1 ExecutionDomain representation.
#
# This module is deliberately OBSERVATIONAL / DERIVATIONAL.
#
# It does NOT:
#
# - choose a runtime
# - choose placement
# - rank devices
# - calculate tensor splits
# - decide Runtime-Pack compatibility
# - decide readiness
# - install anything
# - bind backend-local device names
#
# Runtime Packs remain compatibility/readiness authority.
# D2 consumes PlannerCapabilityContext, whose per-device
# compatible runtime IDs were already produced by the A1
# Runtime-Pack capability bridge.


_VALID_BACKENDS = frozenset(
    get_args(
        ExecutionBackend
    )
)

_VALID_ACCELERATOR_VENDORS = (
    frozenset(
        get_args(
            AcceleratorVendor
        )
    )
)


def _normalize(
    value: str,
) -> str:
    return (
        str(value or "")
        .strip()
        .lower()
    )


def _runtime_candidate(
    *,
    capability_context: (
        PlannerCapabilityContext
    ),
    runtime_id: str,
) -> RuntimeCapabilityCandidate | None:
    normalized_runtime_id = (
        str(runtime_id or "")
        .strip()
    )

    if not normalized_runtime_id:
        return None

    matches = [
        candidate
        for candidate
        in capability_context.runtimes
        if (
            str(
                candidate.runtime_id
            ).strip()
            == normalized_runtime_id
        )
    ]

    # Fail closed if capability evidence is missing or
    # structurally ambiguous.
    if len(matches) != 1:
        return None

    return matches[0]


def derive_execution_domain_for_runtime(
    *,
    capability_context: (
        PlannerCapabilityContext
    ),
    runtime_id: str,
) -> ExecutionDomain | None:
    """
    Derive the hardware domain that a compatible runtime
    COULD operate on.

    The returned domain is a capability candidate, not a
    placement decision.

    Consequently:

    - all compatible devices are preserved in capability
      evidence order;
    - tensor_split remains empty;
    - readiness/installability do not affect compatibility
      derivation;
    - no runtime is selected automatically.
    """
    candidate = _runtime_candidate(
        capability_context=(
            capability_context
        ),
        runtime_id=runtime_id,
    )

    if candidate is None:
        return None

    if not candidate.compatible:
        return None

    normalized_runtime_id = (
        str(
            candidate.runtime_id
        ).strip()
    )

    backend = _normalize(
        candidate.backend
    )

    if backend not in _VALID_BACKENDS:
        return None

    supported_vendors = {
        _normalize(vendor)
        for vendor
        in candidate.supported_vendors
        if _normalize(vendor)
    }

    if backend == "cpu":
        if "cpu" not in supported_vendors:
            return None

        return ExecutionDomain(
            runtime_id=(
                normalized_runtime_id
            ),
            backend="cpu",
            devices=[],
            tensor_split=[],
        )

    devices: list[
        ExecutionDomainDevice
    ] = []

    for device in (
        capability_context.devices
    ):
        vendor = _normalize(
            device.vendor
        )

        if (
            vendor
            not in
            _VALID_ACCELERATOR_VENDORS
        ):
            continue

        # Runtime candidate metadata and per-device
        # capability evidence must BOTH agree.
        #
        # This is intentional defense-in-depth for manually
        # constructed / stale evidence. D2 still does not
        # recompute Runtime-Pack compatibility.
        if vendor not in supported_vendors:
            continue

        compatible_runtime_ids = {
            str(value).strip()
            for value
            in (
                device.
                compatible_runtime_ids
            )
            if str(value).strip()
        }

        if (
            normalized_runtime_id
            not in compatible_runtime_ids
        ):
            continue

        devices.append(
            ExecutionDomainDevice(
                device_id=(
                    device.device_id
                ),
                vendor=vendor,
            )
        )

    if not devices:
        return None

    return ExecutionDomain(
        runtime_id=(
            normalized_runtime_id
        ),
        backend=backend,
        devices=devices,
        # D2 is capability derivation only.
        # Placement owns geometry.
        tensor_split=[],
    )


def derive_compatible_execution_domains(
    *,
    capability_context: (
        PlannerCapabilityContext
    ),
) -> dict[str, ExecutionDomain]:
    """
    Return independent runtime-domain alternatives.

    IMPORTANT:

    This deliberately returns a mapping of ALTERNATIVE
    domains, not an ExecutionDomainTopology.

    The same physical accelerator may legitimately appear in
    several runtime alternatives, for example:

        NVIDIA GPU
            -> llamacpp-cuda
            -> llamacpp-vulkan

    Only a future runtime-selection / placement milestone may
    choose one alternative and establish exclusive ownership.
    """
    domains: dict[
        str,
        ExecutionDomain,
    ] = {}

    runtime_ids = sorted(
        {
            str(
                candidate.runtime_id
            ).strip()
            for candidate
            in capability_context.runtimes
            if str(
                candidate.runtime_id
            ).strip()
        }
    )

    for runtime_id in runtime_ids:
        domain = (
            derive_execution_domain_for_runtime(
                capability_context=(
                    capability_context
                ),
                runtime_id=runtime_id,
            )
        )

        if domain is not None:
            domains[
                runtime_id
            ] = domain

    return domains
