from __future__ import annotations

from pathlib import Path

import pytest

from pydantic import (
    ValidationError,
)

from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
    derive_linux_drm_access_evidence,
)
from backend.schemas.hardware import (
    GpuDevice,
)


# PHYSICAL_DEVICE_ACCESS_EVIDENCE_V2_4D4D3B1_TESTS


def _gpu(
    *,
    device_id: str,
    vendor: str,
    pci: str | None,
    provider_index: int = 0,
) -> GpuDevice:
    return GpuDevice(
        id=device_id,
        provider_index=provider_index,
        vendor=vendor,
        name=f"{vendor} test GPU",
        pcie_bus_id=pci,
    )


def _physical(
    root: Path,
    pci: str,
) -> Path:
    value = (
        root
        / "devices"
        / pci
    )

    value.mkdir(
        parents=True,
        exist_ok=True,
    )

    return value


def _node(
    drm_root: Path,
    *,
    name: str,
    target: Path,
) -> None:
    drm_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    node = (
        drm_root
        / name
    )

    node.mkdir()

    (
        node
        / "device"
    ).symlink_to(
        target,
        target_is_directory=True,
    )


def test_amd_pci_resolves_single_render_node(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    physical = _physical(
        tmp_path,
        "0000:03:00.0",
    )

    _node(
        drm,
        name="card0",
        target=physical,
    )

    _node(
        drm,
        name="renderD128",
        target=physical,
    )

    evidence = (
        derive_linux_drm_access_evidence(
            device=_gpu(
                device_id=(
                    "amd-pci-0000:03:00.0"
                ),
                vendor="amd",
                pci="0000:03:00.0",
            ),
            drm_root=drm,
        )
    )

    assert evidence.status == (
        "resolved"
    )

    assert (
        evidence.physical_device_id
        == "amd-pci-0000:03:00.0"
    )

    assert evidence.pci_bus_id == (
        "0000:03:00.0"
    )

    assert (
        evidence.candidate_device_paths
        == [
            "/dev/dri/renderD128",
        ]
    )

    assert (
        evidence.container_device_paths
        == [
            "/dev/dri/renderD128",
        ]
    )


def test_intel_pci_resolves_single_render_node(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    physical = _physical(
        tmp_path,
        "0000:04:00.0",
    )

    _node(
        drm,
        name="renderD129",
        target=physical,
    )

    evidence = (
        derive_linux_drm_access_evidence(
            device=_gpu(
                device_id=(
                    "intel-pci-0000:04:00.0"
                ),
                vendor="intel",
                pci="0000:04:00.0",
            ),
            drm_root=drm,
        )
    )

    assert evidence.status == (
        "resolved"
    )

    assert (
        evidence.container_device_paths
        == [
            "/dev/dri/renderD129",
        ]
    )


def test_card_node_is_not_container_access_candidate(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    physical = _physical(
        tmp_path,
        "0000:03:00.0",
    )

    _node(
        drm,
        name="card0",
        target=physical,
    )

    evidence = (
        derive_linux_drm_access_evidence(
            device=_gpu(
                device_id=(
                    "amd-pci-0000:03:00.0"
                ),
                vendor="amd",
                pci="0000:03:00.0",
            ),
            drm_root=drm,
        )
    )

    assert evidence.status == (
        "unavailable"
    )

    assert (
        evidence.candidate_device_paths
        == []
    )

    assert (
        evidence.container_device_paths
        == []
    )


def test_missing_pci_identity_is_unavailable(
    tmp_path: Path,
) -> None:
    evidence = (
        derive_linux_drm_access_evidence(
            device=_gpu(
                device_id="amd-test",
                vendor="amd",
                pci=None,
            ),
            drm_root=(
                tmp_path
                / "drm"
            ),
        )
    )

    assert evidence.status == (
        "unavailable"
    )

    assert evidence.pci_bus_id is None

    assert evidence.reason is not None


def test_missing_drm_root_is_unavailable(
    tmp_path: Path,
) -> None:
    evidence = (
        derive_linux_drm_access_evidence(
            device=_gpu(
                device_id=(
                    "amd-pci-0000:03:00.0"
                ),
                vendor="amd",
                pci="0000:03:00.0",
            ),
            drm_root=(
                tmp_path
                / "missing"
            ),
        )
    )

    assert evidence.status == (
        "unavailable"
    )

    assert (
        evidence.container_device_paths
        == []
    )


def test_no_matching_render_node_is_unavailable(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    other = _physical(
        tmp_path,
        "0000:04:00.0",
    )

    _node(
        drm,
        name="renderD129",
        target=other,
    )

    evidence = (
        derive_linux_drm_access_evidence(
            device=_gpu(
                device_id=(
                    "amd-pci-0000:03:00.0"
                ),
                vendor="amd",
                pci="0000:03:00.0",
            ),
            drm_root=drm,
        )
    )

    assert evidence.status == (
        "unavailable"
    )

    assert (
        evidence.candidate_device_paths
        == []
    )


def test_multiple_matching_render_nodes_are_ambiguous(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    physical = _physical(
        tmp_path,
        "0000:03:00.0",
    )

    _node(
        drm,
        name="renderD128",
        target=physical,
    )

    _node(
        drm,
        name="renderD130",
        target=physical,
    )

    evidence = (
        derive_linux_drm_access_evidence(
            device=_gpu(
                device_id=(
                    "amd-pci-0000:03:00.0"
                ),
                vendor="amd",
                pci="0000:03:00.0",
            ),
            drm_root=drm,
        )
    )

    assert evidence.status == (
        "ambiguous"
    )

    assert (
        evidence.candidate_device_paths
        == [
            "/dev/dri/renderD128",
            "/dev/dri/renderD130",
        ]
    )

    assert (
        evidence.container_device_paths
        == []
    )

    assert evidence.reason is not None


def test_provider_index_does_not_control_render_node(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    physical = _physical(
        tmp_path,
        "0000:03:00.0",
    )

    _node(
        drm,
        name="renderD199",
        target=physical,
    )

    evidence = (
        derive_linux_drm_access_evidence(
            device=_gpu(
                device_id=(
                    "amd-pci-0000:03:00.0"
                ),
                vendor="amd",
                pci="0000:03:00.0",
                provider_index=0,
            ),
            drm_root=drm,
        )
    )

    assert evidence.status == (
        "resolved"
    )

    assert (
        evidence.container_device_paths
        == [
            "/dev/dri/renderD199",
        ]
    )


def test_contract_fails_closed_on_invalid_status_shapes(
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        PhysicalDeviceAccessEvidence(
            physical_device_id="gpu-a",
            vendor="amd",
            pci_bus_id="0000:03:00.0",
            status="resolved",
            candidate_device_paths=[
                "/dev/dri/renderD128",
            ],
            container_device_paths=[],
        )

    with pytest.raises(
        ValidationError,
    ):
        PhysicalDeviceAccessEvidence(
            physical_device_id="gpu-a",
            vendor="amd",
            pci_bus_id="0000:03:00.0",
            status="ambiguous",
            candidate_device_paths=[
                "/dev/dri/renderD128",
            ],
            container_device_paths=[],
            reason="ambiguous",
        )
