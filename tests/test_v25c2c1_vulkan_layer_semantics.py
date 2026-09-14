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
    derive_vulkan_domain_membership,
)
from backend.runtime_binding.vulkan_domain_probe import (
    build_vulkan_domain_probe_request,
    parse_vulkan_domain_probe_output,
)
from backend.runtime_binding.vulkan_layer_semantics import (
    VulkanRuntimeManagedLayerSemantics,
    derive_vulkan_runtime_managed_layer_semantics,
)


IMAGE = "synthetic-vulkan-image"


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


def _membership(
    *,
    complete: bool = True,
):
    gpu_a, gpu_b = _members()

    request = build_vulkan_domain_probe_request(
        physical_accesses=[
            gpu_b,
            gpu_a,
        ],
        image=IMAGE,
    )

    output = (
        (
            "Available devices:\n"
            "Vulkan9: Combined GPU One\n"
            "Vulkan2: Combined GPU Two\n"
        )
        if complete
        else (
            "Available devices:\n"
            "Vulkan9: Only One Combined GPU\n"
        )
    )

    observation = parse_vulkan_domain_probe_output(
        request=request,
        output=output,
    )

    return derive_vulkan_domain_membership(
        correlations=[
            _correlation(access=gpu_a),
            _correlation(access=gpu_b),
        ],
        observation=observation,
    )


def test_confirmed_membership_derives_runtime_managed_layer_semantics(
) -> None:
    membership = _membership()

    semantics = derive_vulkan_runtime_managed_layer_semantics(
        membership=membership,
    )

    assert semantics is not None
    assert semantics.method == "runtime_managed_layer"
    assert semantics.split_mode == "layer"
    assert semantics.fit == "on"
    assert semantics.tensor_split is None

    assert semantics.physical_device_ids == [
        "gpu-b",
        "gpu-a",
    ]

    assert semantics.container_device_paths == [
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    ]

    assert semantics.runtime_device_names == [
        "Vulkan9",
        "Vulkan2",
    ]


def test_runtime_names_remain_independent_from_isolated_names(
) -> None:
    membership = _membership()

    assert [
        item.runtime_device_name
        for item in membership.correlations
    ] == [
        "Vulkan0",
        "Vulkan0",
    ]

    semantics = derive_vulkan_runtime_managed_layer_semantics(
        membership=membership,
    )

    assert semantics is not None
    assert semantics.runtime_device_names == [
        "Vulkan9",
        "Vulkan2",
    ]


def test_unconfirmed_membership_cannot_derive_semantics(
) -> None:
    membership = _membership(
        complete=False,
    )

    assert membership.status == "not_confirmed"

    assert derive_vulkan_runtime_managed_layer_semantics(
        membership=membership,
    ) is None


def test_direct_semantics_reject_tensor_mode() -> None:
    with pytest.raises(ValidationError):
        VulkanRuntimeManagedLayerSemantics(
            membership=_membership(),
            split_mode="tensor",
        )


def test_direct_semantics_reject_fit_off() -> None:
    with pytest.raises(ValidationError):
        VulkanRuntimeManagedLayerSemantics(
            membership=_membership(),
            fit="off",
        )


def test_direct_semantics_reject_tensor_split() -> None:
    with pytest.raises(ValidationError):
        VulkanRuntimeManagedLayerSemantics(
            membership=_membership(),
            tensor_split=[
                0.6,
                0.4,
            ],
        )


def test_direct_semantics_reject_unconfirmed_membership(
) -> None:
    with pytest.raises(
        ValidationError,
        match="confirmed domain membership",
    ):
        VulkanRuntimeManagedLayerSemantics(
            membership=_membership(
                complete=False,
            ),
        )
