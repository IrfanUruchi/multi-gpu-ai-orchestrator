from __future__ import annotations

import pytest

from backend.runtime_binding.vulkan_activity_evidence import (
    VulkanMultiDevicePhysicalActivityEvidence,
    VulkanPhysicalDeviceActivityEvidence,
    derive_vulkan_multi_device_physical_activity_evidence,
)
from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionRequest,
)


WINDOW = "inference-window-c2d2b1"


def _request(
) -> VulkanMultiDeviceExecutionRequest:
    return VulkanMultiDeviceExecutionRequest(
        image="synthetic-vulkan-image",
        image_id="sha256:c2d2b1-image",
        model_path="/models/test.gguf",
        physical_device_ids=[
            "gpu-b",
            "gpu-a",
        ],
        container_device_paths=[
            "/dev/dri/renderD129",
            "/dev/dri/renderD128",
        ],

        # Runtime-local names deliberately use an independent
        # namespace and are not consumed by B1 activity evidence.
        runtime_device_names=[
            "Vulkan9",
            "Vulkan2",
        ],
        command=[
            "--model",
            "/models/test.gguf",
            "--device",
            "Vulkan9,Vulkan2",
            "--fit",
            "on",
            "--split-mode",
            "layer",
        ],
    )


def _proven(
    *,
    physical_device_id: str,
    vendor: str,
    pci_bus_id: str,
    path: str,
) -> VulkanPhysicalDeviceActivityEvidence:
    return VulkanPhysicalDeviceActivityEvidence(
        physical_device_id=physical_device_id,
        vendor=vendor,
        pci_bus_id=pci_bus_id,
        container_device_path=path,
        window_id=WINDOW,
        method=f"synthetic-{vendor}-observer",
        metric_name="execution_busy_percent",
        sample_count=8,
        status="proven",
        raw_summary="synthetic activity observed",
    )


def _all_proven(
) -> list[
    VulkanPhysicalDeviceActivityEvidence
]:
    return [
        _proven(
            physical_device_id="gpu-b",
            vendor="amd",
            pci_bus_id="0000:03:00.0",
            path="/dev/dri/renderD129",
        ),
        _proven(
            physical_device_id="gpu-a",
            vendor="intel",
            pci_bus_id="0000:04:00.0",
            path="/dev/dri/renderD128",
        ),
    ]


def test_all_selected_physical_devices_can_prove_domain_activity(
) -> None:
    evidence = (
        derive_vulkan_multi_device_physical_activity_evidence(
            request=_request(),
            window_id=WINDOW,
            device_evidence=_all_proven(),
        )
    )

    assert evidence.status == "proven"

    assert {
        item.physical_device_id
        for item in evidence.device_evidence
    } == {
        "gpu-a",
        "gpu-b",
    }


def test_missing_selected_device_is_not_proven(
) -> None:
    evidence = (
        derive_vulkan_multi_device_physical_activity_evidence(
            request=_request(),
            window_id=WINDOW,
            device_evidence=[
                _all_proven()[0],
            ],
        )
    )

    assert evidence.status == "not_proven"


def test_one_not_proven_device_keeps_domain_not_proven(
) -> None:
    values = _all_proven()

    values[1] = VulkanPhysicalDeviceActivityEvidence(
        physical_device_id="gpu-a",
        vendor="intel",
        pci_bus_id="0000:04:00.0",
        container_device_path="/dev/dri/renderD128",
        window_id=WINDOW,
        method="synthetic-intel-observer",
        metric_name="execution_busy_percent",
        sample_count=0,
        status="not_proven",
        raw_summary="no usable samples",
        reason="No trustworthy activity samples.",
    )

    evidence = (
        derive_vulkan_multi_device_physical_activity_evidence(
            request=_request(),
            window_id=WINDOW,
            device_evidence=values,
        )
    )

    assert evidence.status == "not_proven"


def test_proven_device_requires_at_least_one_sample(
) -> None:
    with pytest.raises(
        ValueError,
        match="at least one",
    ):
        VulkanPhysicalDeviceActivityEvidence(
            physical_device_id="gpu-b",
            vendor="amd",
            pci_bus_id="0000:03:00.0",
            container_device_path="/dev/dri/renderD129",
            window_id=WINDOW,
            method="synthetic-amd-observer",
            metric_name="execution_busy_percent",
            sample_count=0,
            status="proven",
            raw_summary="invalid synthetic proof",
        )


def test_not_proven_device_requires_reason(
) -> None:
    with pytest.raises(
        ValueError,
        match="requires a reason",
    ):
        VulkanPhysicalDeviceActivityEvidence(
            physical_device_id="gpu-b",
            vendor="amd",
            pci_bus_id="0000:03:00.0",
            container_device_path="/dev/dri/renderD129",
            window_id=WINDOW,
            method="synthetic-amd-observer",
            metric_name="execution_busy_percent",
            sample_count=0,
            status="not_proven",
            raw_summary="no activity",
        )


def test_unselected_physical_device_is_rejected(
) -> None:
    values = _all_proven()

    values.append(
        _proven(
            physical_device_id="gpu-z",
            vendor="amd",
            pci_bus_id="0000:05:00.0",
            path="/dev/dri/renderD130",
        )
    )

    with pytest.raises(
        ValueError,
        match="unselected physical device",
    ):
        derive_vulkan_multi_device_physical_activity_evidence(
            request=_request(),
            window_id=WINDOW,
            device_evidence=values,
        )


def test_wrong_render_path_for_physical_identity_is_rejected(
) -> None:
    values = _all_proven()

    values[0] = _proven(
        physical_device_id="gpu-b",
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        path="/dev/dri/renderD128",
    )

    with pytest.raises(
        ValueError,
        match="render-path binding",
    ):
        derive_vulkan_multi_device_physical_activity_evidence(
            request=_request(),
            window_id=WINDOW,
            device_evidence=values,
        )


def test_duplicate_physical_device_is_rejected(
) -> None:
    first = _all_proven()[0]

    with pytest.raises(
        ValueError,
        match="duplicate physical device",
    ):
        VulkanMultiDevicePhysicalActivityEvidence(
            request=_request(),
            window_id=WINDOW,
            status="not_proven",
            device_evidence=[
                first,
                first.model_copy(),
            ],
            reason="synthetic duplicate",
        )


def test_activity_from_different_inference_window_is_rejected(
) -> None:
    values = _all_proven()

    values[1] = values[1].model_copy(
        update={
            "window_id": "different-window",
        }
    )

    with pytest.raises(
        ValueError,
        match="same inference window",
    ):
        derive_vulkan_multi_device_physical_activity_evidence(
            request=_request(),
            window_id=WINDOW,
            device_evidence=values,
        )


def test_activity_contract_has_no_runtime_mapping_field(
) -> None:
    fields = (
        VulkanPhysicalDeviceActivityEvidence
        .model_fields
    )

    assert "runtime_device_name" not in fields
    assert "runtime_device_names" not in fields


def test_physical_activity_proof_does_not_assert_runtime_mapping(
) -> None:
    evidence = (
        derive_vulkan_multi_device_physical_activity_evidence(
            request=_request(),
            window_id=WINDOW,
            device_evidence=_all_proven(),
        )
    )

    assert evidence.status == "proven"

    assert evidence.request.runtime_device_names == [
        "Vulkan9",
        "Vulkan2",
    ]

    for item in evidence.device_evidence:
        dumped = item.model_dump()

        assert "runtime_device_name" not in dumped
        assert "runtime_device_names" not in dumped
