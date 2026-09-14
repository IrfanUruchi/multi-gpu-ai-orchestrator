from __future__ import annotations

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
from backend.runtime_binding.vulkan_domain_binding import (
    derive_vulkan_runtime_binding_from_domain_membership,
)
from backend.runtime_binding.vulkan_domain_membership import (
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
):
    request = build_isolated_runtime_probe_request(
        access=access,
        runtime_id="llamacpp-vulkan",
        backend="vulkan",
        image=IMAGE,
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
    gpu_a = _access(
        physical_id="gpu-a",
        pci_bus_id="0000:03:00.0",
        path="/dev/dri/renderD128",
    )

    gpu_b = _access(
        physical_id="gpu-b",
        pci_bus_id="0000:04:00.0",
        path="/dev/dri/renderD129",
    )

    return gpu_a, gpu_b


def test_binding_preserves_independent_domain_orders() -> None:
    gpu_a, gpu_b = _members()

    # Planner / combined-domain physical order is B, A.
    combined_request = build_vulkan_domain_probe_request(
        physical_accesses=[
            gpu_b,
            gpu_a,
        ],
        image=IMAGE,
    )

    combined_observation = parse_vulkan_domain_probe_output(
        request=combined_request,
        output=(
            "Available devices:\n"
            "Vulkan9: Combined Runtime GPU First\n"
            "Vulkan2: Combined Runtime GPU Second\n"
        ),
    )

    # Correlation evidence is deliberately supplied A, B.
    correlations = [
        _correlation(access=gpu_a),
        _correlation(access=gpu_b),
    ]

    membership = derive_vulkan_domain_membership(
        correlations=correlations,
        observation=combined_observation,
    )

    assert membership.status == "confirmed"

    binding = (
        derive_vulkan_runtime_binding_from_domain_membership(
            membership=membership,
        )
    )

    assert binding is not None

    assert binding.physical_device_ids == [
        "gpu-b",
        "gpu-a",
    ]

    assert binding.container_device_paths == [
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    ]

    assert binding.runtime_device_names == [
        "Vulkan9",
        "Vulkan2",
    ]

    assert binding.docker_gpu_device_ids == []
    assert binding.environment == {}

    # Both isolated namespaces reported Vulkan0.
    # Those names MUST NOT determine the combined namespace.
    assert [
        correlation.runtime_device_name
        for correlation in correlations
    ] == [
        "Vulkan0",
        "Vulkan0",
    ]


def test_not_confirmed_membership_cannot_build_binding() -> None:
    gpu_a, gpu_b = _members()

    request = build_vulkan_domain_probe_request(
        physical_accesses=[
            gpu_a,
            gpu_b,
        ],
        image=IMAGE,
    )

    observation = parse_vulkan_domain_probe_output(
        request=request,
        output=(
            "Available devices:\n"
            "Vulkan0: Only One Combined Device\n"
        ),
    )

    membership = derive_vulkan_domain_membership(
        correlations=[
            _correlation(access=gpu_a),
            _correlation(access=gpu_b),
        ],
        observation=observation,
    )

    assert membership.status == "not_confirmed"

    assert (
        derive_vulkan_runtime_binding_from_domain_membership(
            membership=membership,
        )
        is None
    )


def test_domain_binding_uses_no_nvidia_request_or_visibility_env(
) -> None:
    gpu_a, gpu_b = _members()

    request = build_vulkan_domain_probe_request(
        physical_accesses=[
            gpu_a,
            gpu_b,
        ],
        image=IMAGE,
    )

    observation = parse_vulkan_domain_probe_output(
        request=request,
        output=(
            "Available devices:\n"
            "Vulkan4: Runtime GPU One\n"
            "Vulkan8: Runtime GPU Two\n"
        ),
    )

    membership = derive_vulkan_domain_membership(
        correlations=[
            _correlation(access=gpu_b),
            _correlation(access=gpu_a),
        ],
        observation=observation,
    )

    binding = (
        derive_vulkan_runtime_binding_from_domain_membership(
            membership=membership,
        )
    )

    assert binding is not None
    assert binding.docker_gpu_device_ids == []
    assert binding.environment == {}
    assert "CUDA_VISIBLE_DEVICES" not in binding.environment
