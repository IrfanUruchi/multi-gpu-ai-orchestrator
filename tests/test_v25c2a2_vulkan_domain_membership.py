from __future__ import annotations

import pytest

from pydantic import ValidationError

from backend.runtime_binding.isolated_probe import (
    build_isolated_runtime_probe_request,
    parse_isolated_runtime_probe_output,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.physical_runtime_correlation import (
    derive_physical_runtime_correlation,
)
from backend.runtime_binding.vulkan_domain_membership import (
    VulkanDomainMembershipEvidence,
    derive_vulkan_domain_membership,
)
from backend.runtime_binding.vulkan_domain_probe import (
    build_vulkan_domain_probe_request,
    parse_vulkan_domain_probe_output,
)


IMAGE = "test-vulkan-image"


def _access(
    *,
    physical_id: str,
    pci_bus_id: str,
    path: str,
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id=physical_id,
        vendor="amd",
        pci_bus_id=pci_bus_id,
        status="resolved",
        candidate_device_paths=[path],
        container_device_paths=[path],
    )


def _correlation(
    *,
    access: PhysicalDeviceAccessEvidence,
    image: str = IMAGE,
):
    request = build_isolated_runtime_probe_request(
        access=access,
        runtime_id="llamacpp-vulkan",
        backend="vulkan",
        image=image,
    )

    observation = parse_isolated_runtime_probe_output(
        request=request,
        output=(
            "Available devices:\n"
            "Vulkan0: Isolated GPU\n"
        ),
    )

    return derive_physical_runtime_correlation(
        access=access,
        observation=observation,
    )


def _members():
    return [
        _access(
            physical_id="gpu-a",
            pci_bus_id="0000:03:00.0",
            path="/dev/dri/renderD128",
        ),
        _access(
            physical_id="gpu-b",
            pci_bus_id="0000:04:00.0",
            path="/dev/dri/renderD129",
        ),
    ]


def _combined(
    *,
    accesses,
    output=(
        "Available devices:\n"
        "Vulkan7: Combined GPU A\n"
        "Vulkan3: Combined GPU B\n"
    ),
    image: str = IMAGE,
):
    request = build_vulkan_domain_probe_request(
        physical_accesses=accesses,
        image=image,
    )

    return parse_vulkan_domain_probe_output(
        request=request,
        output=output,
    )


def test_membership_confirms_without_positional_mapping() -> None:
    accesses = _members()

    correlations = [
        _correlation(access=access)
        for access in accesses
    ]

    evidence = derive_vulkan_domain_membership(
        correlations=correlations,
        observation=_combined(
            accesses=accesses,
        ),
    )

    assert evidence.status == "confirmed"
    assert evidence.reason is None

    assert evidence.physical_device_ids == (
        "gpu-a",
        "gpu-b",
    )

    assert evidence.container_device_paths == (
        "/dev/dri/renderD128",
        "/dev/dri/renderD129",
    )

    assert evidence.combined_runtime_device_names == (
        "Vulkan7",
        "Vulkan3",
    )

    assert [
        correlation.runtime_device_name
        for correlation in correlations
    ] == [
        "Vulkan0",
        "Vulkan0",
    ]


def test_runtime_device_count_mismatch_is_not_confirmed() -> None:
    accesses = _members()

    evidence = derive_vulkan_domain_membership(
        correlations=[
            _correlation(access=access)
            for access in accesses
        ],
        observation=_combined(
            accesses=accesses,
            output=(
                "Available devices:\n"
                "Vulkan0: Only One GPU\n"
            ),
        ),
    )

    assert evidence.status == "not_confirmed"
    assert "runtime-device count" in evidence.reason


def test_runtime_pack_image_mismatch_is_not_confirmed() -> None:
    accesses = _members()

    correlations = [
        _correlation(
            access=accesses[0],
            image="other-image",
        ),
        _correlation(
            access=accesses[1],
        ),
    ]

    evidence = derive_vulkan_domain_membership(
        correlations=correlations,
        observation=_combined(
            accesses=accesses,
        ),
    )

    assert evidence.status == "not_confirmed"
    assert "Runtime Pack image" in evidence.reason


def test_missing_correlation_is_not_confirmed() -> None:
    accesses = _members()

    evidence = derive_vulkan_domain_membership(
        correlations=[
            _correlation(
                access=accesses[0],
            ),
        ],
        observation=_combined(
            accesses=accesses,
        ),
    )

    assert evidence.status == "not_confirmed"
    assert "Correlation count" in evidence.reason


def test_manual_confirmed_shape_cannot_bypass_failure() -> None:
    accesses = _members()

    with pytest.raises(
        ValidationError,
        match="does not satisfy the evidence contract",
    ):
        VulkanDomainMembershipEvidence(
            status="confirmed",
            correlations=[
                _correlation(
                    access=accesses[0],
                ),
            ],
            observation=_combined(
                accesses=accesses,
            ),
        )


def test_not_confirmed_reason_must_match_derived_failure() -> None:
    accesses = _members()

    with pytest.raises(
        ValidationError,
        match="reason must match",
    ):
        VulkanDomainMembershipEvidence(
            status="not_confirmed",
            correlations=[
                _correlation(
                    access=accesses[0],
                ),
            ],
            observation=_combined(
                accesses=accesses,
            ),
            reason="made-up reason",
        )
