from __future__ import annotations

import pytest

from pydantic import (
    ValidationError,
)

from backend.runtime_binding.isolated_probe import (
    build_isolated_runtime_probe_request,
    parse_isolated_runtime_probe_output,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.physical_runtime_correlation import (
    PhysicalRuntimeCorrelationEvidence,
    derive_physical_runtime_correlation,
)


# PHYSICAL_RUNTIME_CORRELATION_EVIDENCE_V2_4D4D3B3_TESTS


def _resolved(
    *,
    physical_id: str = (
        "amd-pci-0000:03:00.0"
    ),
    path: str = (
        "/dev/dri/renderD128"
    ),
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id=physical_id,
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="resolved",
        candidate_device_paths=[
            path,
        ],
        container_device_paths=[
            path,
        ],
    )


def _observation(
    *,
    access: PhysicalDeviceAccessEvidence,
    output: str,
):
    request = (
        build_isolated_runtime_probe_request(
            access=access,
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
        )
    )

    return (
        parse_isolated_runtime_probe_output(
            request=request,
            output=output,
        )
    )


def test_single_isolated_runtime_device_correlates(
) -> None:
    access = _resolved()

    observation = _observation(
        access=access,
        output=(
            "Available devices:\n"
            "Vulkan0: AMD Test GPU\n"
        ),
    )

    evidence = (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )

    assert evidence.status == (
        "correlated"
    )

    assert (
        evidence.physical_device_id
        == "amd-pci-0000:03:00.0"
    )

    assert (
        evidence.runtime_device_name
        == "Vulkan0"
    )

    assert evidence.reason is None

    assert evidence.method == (
        "isolated_device_probe"
    )


def test_path_mismatch_is_uncorrelated(
) -> None:
    access = _resolved(
        path="/dev/dri/renderD128",
    )

    probe_access = _resolved(
        physical_id="other-gpu",
        path="/dev/dri/renderD129",
    )

    observation = _observation(
        access=probe_access,
        output=(
            "Available devices:\n"
            "Vulkan0: GPU\n"
        ),
    )

    evidence = (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )

    assert evidence.status == (
        "uncorrelated"
    )

    assert (
        evidence.runtime_device_name
        is None
    )

    assert "does not match" in (
        evidence.reason or ""
    )


def test_zero_runtime_devices_are_uncorrelated(
) -> None:
    access = _resolved()

    observation = _observation(
        access=access,
        output=(
            "Available devices:\n"
        ),
    )

    evidence = (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )

    assert evidence.status == (
        "uncorrelated"
    )

    assert "zero" in (
        evidence.reason or ""
    )


def test_multiple_runtime_devices_are_uncorrelated(
) -> None:
    access = _resolved()

    observation = _observation(
        access=access,
        output=(
            "Available devices:\n"
            "Vulkan0: GPU A\n"
            "Vulkan1: GPU B\n"
        ),
    )

    evidence = (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )

    assert evidence.status == (
        "uncorrelated"
    )

    assert "multiple" in (
        evidence.reason or ""
    )


def test_unavailable_physical_access_is_uncorrelated(
) -> None:
    access = PhysicalDeviceAccessEvidence(
        physical_device_id="gpu-a",
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="unavailable",
        reason="No render node.",
    )

    probe_access = _resolved()

    observation = _observation(
        access=probe_access,
        output=(
            "Available devices:\n"
            "Vulkan0: GPU\n"
        ),
    )

    evidence = (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )

    assert evidence.status == (
        "uncorrelated"
    )

    assert (
        evidence.runtime_device_name
        is None
    )


def test_ambiguous_physical_access_is_uncorrelated(
) -> None:
    access = PhysicalDeviceAccessEvidence(
        physical_device_id="gpu-a",
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="ambiguous",
        candidate_device_paths=[
            "/dev/dri/renderD128",
            "/dev/dri/renderD130",
        ],
        reason="Multiple render nodes.",
    )

    probe_access = _resolved()

    observation = _observation(
        access=probe_access,
        output=(
            "Available devices:\n"
            "Vulkan0: GPU\n"
        ),
    )

    evidence = (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )

    assert evidence.status == (
        "uncorrelated"
    )


def test_correlation_does_not_depend_on_matching_ordinals(
) -> None:
    access = _resolved(
        physical_id=(
            "amd-pci-0000:03:00.0"
        ),
        path=(
            "/dev/dri/renderD199"
        ),
    )

    observation = _observation(
        access=access,
        output=(
            "Available devices:\n"
            "Vulkan7: GPU\n"
        ),
    )

    evidence = (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )

    assert evidence.status == (
        "correlated"
    )

    assert (
        evidence.runtime_device_name
        == "Vulkan7"
    )

    assert (
        evidence.isolated_device_path
        == "/dev/dri/renderD199"
    )


def test_correlated_contract_rejects_forged_runtime_name(
) -> None:
    access = _resolved()

    observation = _observation(
        access=access,
        output=(
            "Available devices:\n"
            "Vulkan0: GPU\n"
        ),
    )

    with pytest.raises(
        ValidationError,
    ):
        PhysicalRuntimeCorrelationEvidence(
            status="correlated",
            physical_device_id=(
                access.physical_device_id
            ),
            vendor=access.vendor,
            pci_bus_id=access.pci_bus_id,
            runtime_id=(
                observation.request.runtime_id
            ),
            backend=(
                observation.request.backend
            ),
            isolated_device_path=(
                observation
                .request
                .isolated_device_path
            ),
            runtime_device_name="Vulkan99",
            physical_access=access,
            isolated_probe=observation,
        )


def test_uncorrelated_contract_cannot_select_runtime_device(
) -> None:
    access = _resolved()

    observation = _observation(
        access=access,
        output=(
            "Available devices:\n"
            "Vulkan0: GPU\n"
        ),
    )

    with pytest.raises(
        ValidationError,
    ):
        PhysicalRuntimeCorrelationEvidence(
            status="uncorrelated",
            physical_device_id=(
                access.physical_device_id
            ),
            vendor=access.vendor,
            pci_bus_id=access.pci_bus_id,
            runtime_id=(
                observation.request.runtime_id
            ),
            backend=(
                observation.request.backend
            ),
            isolated_device_path=(
                observation
                .request
                .isolated_device_path
            ),
            runtime_device_name="Vulkan0",
            reason="forced unresolved",
            physical_access=access,
            isolated_probe=observation,
        )


def test_correlation_contract_rejects_forged_physical_identity(
) -> None:
    access = _resolved()

    observation = _observation(
        access=access,
        output=(
            "Available devices:\n"
            "Vulkan0: GPU\n"
        ),
    )

    with pytest.raises(
        ValidationError,
    ):
        PhysicalRuntimeCorrelationEvidence(
            status="correlated",
            physical_device_id=(
                "amd-pci-0000:99:00.0"
            ),
            vendor=access.vendor,
            pci_bus_id=access.pci_bus_id,
            runtime_id=(
                observation.request.runtime_id
            ),
            backend=(
                observation.request.backend
            ),
            isolated_device_path=(
                observation
                .request
                .isolated_device_path
            ),
            runtime_device_name="Vulkan0",
            physical_access=access,
            isolated_probe=observation,
        )
