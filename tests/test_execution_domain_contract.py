import pytest
from pydantic import ValidationError

from backend.execution.models import (
    ExecutionDomain,
    ExecutionDomainDevice,
    ExecutionDomainTopology,
    ExecutionGroup,
    ExecutionTopology,
)


# EXECUTION_DOMAIN_CONTRACT_V2_4D1_TESTS


def test_cuda_domain_represents_same_vendor_multi_gpu(
) -> None:
    domain = ExecutionDomain(
        runtime_id="llamacpp-cuda",
        backend="cuda",
        devices=[
            ExecutionDomainDevice(
                device_id="GPU-5060",
                vendor="nvidia",
            ),
            ExecutionDomainDevice(
                device_id="GPU-3050",
                vendor="nvidia",
            ),
        ],
        tensor_split=[
            0.60,
            0.40,
        ],
    )

    assert (
        domain.runtime_id
        == "llamacpp-cuda"
    )

    assert domain.backend == "cuda"

    assert [
        device.vendor
        for device
        in domain.devices
    ] == [
        "nvidia",
        "nvidia",
    ]


def test_vulkan_domain_can_represent_amd_and_intel_together(
) -> None:
    domain = ExecutionDomain(
        runtime_id="llamacpp-vulkan",
        backend="vulkan",
        devices=[
            ExecutionDomainDevice(
                device_id="GPU-AMD",
                vendor="amd",
            ),
            ExecutionDomainDevice(
                device_id="GPU-INTEL",
                vendor="intel",
            ),
        ],
        tensor_split=[
            0.70,
            0.30,
        ],
    )

    assert domain.backend == "vulkan"

    assert {
        device.vendor
        for device
        in domain.devices
    } == {
        "amd",
        "intel",
    }


def test_cpu_domain_has_no_accelerator_devices(
) -> None:
    domain = ExecutionDomain(
        runtime_id="llamacpp-cpu",
        backend="cpu",
    )

    assert domain.devices == []
    assert domain.tensor_split == []


def test_accelerator_domain_requires_devices_and_matching_split(
) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "require at least one device"
        ),
    ):
        ExecutionDomain(
            runtime_id="llamacpp-vulkan",
            backend="vulkan",
        )

    with pytest.raises(
        ValidationError,
        match=(
            "tensor_split length"
        ),
    ):
        ExecutionDomain(
            runtime_id="llamacpp-vulkan",
            backend="vulkan",
            devices=[
                ExecutionDomainDevice(
                    device_id="GPU-A",
                    vendor="amd",
                ),
                ExecutionDomainDevice(
                    device_id="GPU-I",
                    vendor="intel",
                ),
            ],
            tensor_split=[
                1.0,
            ],
        )


def test_domain_rejects_duplicate_physical_device_ids(
) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "must be unique within"
        ),
    ):
        ExecutionDomain(
            runtime_id="llamacpp-vulkan",
            backend="vulkan",
            devices=[
                ExecutionDomainDevice(
                    device_id="GPU-X",
                    vendor="amd",
                ),
                ExecutionDomainDevice(
                    device_id="GPU-X",
                    vendor="intel",
                ),
            ],
        )


def test_topology_prevents_device_ownership_across_domains(
) -> None:
    first = ExecutionDomain(
        runtime_id="llamacpp-cuda",
        backend="cuda",
        devices=[
            ExecutionDomainDevice(
                device_id="GPU-X",
                vendor="nvidia",
            ),
        ],
    )

    second = ExecutionDomain(
        runtime_id="llamacpp-vulkan",
        backend="vulkan",
        devices=[
            ExecutionDomainDevice(
                device_id="GPU-X",
                vendor="nvidia",
            ),
        ],
    )

    with pytest.raises(
        ValidationError,
        match=(
            "appears in multiple "
            "execution domains"
        ),
    ):
        ExecutionDomainTopology(
            domains=[
                first,
                second,
            ]
        )


def test_frozen_c1_provider_group_types_remain_available(
) -> None:
    group = ExecutionGroup(
        provider="nvidia",
        runtime_id="llamacpp-cuda",
        device_ids=[
            "GPU-5060",
            "GPU-3050",
        ],
        tensor_split=[
            0.60,
            0.40,
        ],
    )

    topology = ExecutionTopology(
        groups=[
            group
        ]
    )

    assert (
        topology.groups[0].provider
        == "nvidia"
    )

    assert (
        topology.groups[0].runtime_id
        == "llamacpp-cuda"
    )
