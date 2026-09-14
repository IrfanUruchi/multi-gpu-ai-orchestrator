from __future__ import annotations

import pytest

from pydantic import (
    ValidationError,
)

from backend.runtime_binding.device_probe import (
    RuntimeDeviceProbeEvidence,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.vulkan_domain_probe import (
    VulkanDomainProbeObservation,
    build_vulkan_domain_probe_request,
    parse_vulkan_domain_probe_output,
)


def _resolved(
    *,
    physical_id: str,
    pci_bus_id: str,
    path: str,
    vendor: str = "amd",
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id=physical_id,
        vendor=vendor,
        pci_bus_id=pci_bus_id,
        status="resolved",
        candidate_device_paths=[
            path,
        ],
        container_device_paths=[
            path,
        ],
    )


def _pair():
    return [
        _resolved(
            physical_id=(
                "amd-pci-0000:03:00.0"
            ),
            pci_bus_id="0000:03:00.0",
            path="/dev/dri/renderD128",
        ),
        _resolved(
            physical_id=(
                "intel-pci-0000:04:00.0"
            ),
            pci_bus_id="0000:04:00.0",
            path="/dev/dri/renderD129",
            vendor="intel",
        ),
    ]


def test_combined_domain_request_preserves_order(
) -> None:
    request = (
        build_vulkan_domain_probe_request(
            physical_accesses=_pair(),
            image="test-vulkan-image",
        )
    )

    assert request.runtime_id == (
        "llamacpp-vulkan"
    )
    assert request.backend == "vulkan"

    assert request.probe_arguments == [
        "--list-devices",
    ]

    assert request.physical_device_ids == (
        "amd-pci-0000:03:00.0",
        "intel-pci-0000:04:00.0",
    )

    assert request.container_device_paths == (
        "/dev/dri/renderD128",
        "/dev/dri/renderD129",
    )


def test_combined_domain_requires_two_members(
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        build_vulkan_domain_probe_request(
            physical_accesses=[
                _pair()[
                    0
                ],
            ],
            image="test-vulkan-image",
        )


def test_combined_domain_rejects_duplicate_physical_ids(
) -> None:
    accesses = _pair()

    duplicate = _resolved(
        physical_id=(
            accesses[
                0
            ].physical_device_id
        ),
        pci_bus_id="0000:05:00.0",
        path="/dev/dri/renderD130",
    )

    with pytest.raises(
        ValidationError,
        match="physical device IDs must be unique",
    ):
        build_vulkan_domain_probe_request(
            physical_accesses=[
                accesses[
                    0
                ],
                duplicate,
            ],
            image="test-vulkan-image",
        )


def test_combined_domain_rejects_duplicate_paths(
) -> None:
    with pytest.raises(
        ValidationError,
        match="device paths must be unique",
    ):
        build_vulkan_domain_probe_request(
            physical_accesses=[
                _resolved(
                    physical_id="gpu-a",
                    pci_bus_id="0000:03:00.0",
                    path="/dev/dri/renderD128",
                ),
                _resolved(
                    physical_id="gpu-b",
                    pci_bus_id="0000:04:00.0",
                    path="/dev/dri/renderD128",
                ),
            ],
            image="test-vulkan-image",
        )


def test_combined_domain_observes_multiple_runtime_devices(
) -> None:
    request = (
        build_vulkan_domain_probe_request(
            physical_accesses=_pair(),
            image="test-vulkan-image",
        )
    )

    observation = (
        parse_vulkan_domain_probe_output(
            request=request,
            output=(
                "Available devices:\n"
                "Vulkan0: AMD Test GPU\n"
                "Vulkan1: Intel Test GPU\n"
            ),
        )
    )

    assert [
        device.runtime_device_name
        for device
        in observation.runtime_probe.devices
    ] == [
        "Vulkan0",
        "Vulkan1",
    ]

    assert [
        device.ordinal
        for device
        in observation.runtime_probe.devices
    ] == [
        0,
        1,
    ]


def test_observation_does_not_claim_positional_mapping(
) -> None:
    request = (
        build_vulkan_domain_probe_request(
            physical_accesses=_pair(),
            image="test-vulkan-image",
        )
    )

    observation = (
        parse_vulkan_domain_probe_output(
            request=request,
            output=(
                "Available devices:\n"
                "Vulkan7: GPU A\n"
                "Vulkan3: GPU B\n"
            ),
        )
    )

    payload = observation.model_dump(
        mode="json"
    )

    assert "runtime_device_names" not in (
        payload[
            "request"
        ]
    )

    assert [
        device.runtime_device_name
        for device
        in observation.runtime_probe.devices
    ] == [
        "Vulkan7",
        "Vulkan3",
    ]


def test_zero_or_one_runtime_devices_remain_observations(
) -> None:
    request = (
        build_vulkan_domain_probe_request(
            physical_accesses=_pair(),
            image="test-vulkan-image",
        )
    )

    zero = parse_vulkan_domain_probe_output(
        request=request,
        output="Available devices:\n",
    )

    assert (
        zero.runtime_probe.devices
        == []
    )

    one = parse_vulkan_domain_probe_output(
        request=request,
        output=(
            "Available devices:\n"
            "Vulkan0: Only One Visible GPU\n"
        ),
    )

    assert len(
        one.runtime_probe.devices
    ) == 1


def test_observation_rejects_runtime_mismatch(
) -> None:
    request = (
        build_vulkan_domain_probe_request(
            physical_accesses=_pair(),
            image="test-vulkan-image",
        )
    )

    wrong = RuntimeDeviceProbeEvidence(
        runtime_id="llamacpp-cuda",
        backend="vulkan",
        devices=[],
        raw_output="Available devices:\n",
    )

    with pytest.raises(
        ValidationError,
        match="runtime ID mismatch",
    ):
        VulkanDomainProbeObservation(
            request=request,
            runtime_probe=wrong,
        )
