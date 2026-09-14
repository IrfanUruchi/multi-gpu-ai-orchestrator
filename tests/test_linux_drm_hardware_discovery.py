from __future__ import annotations

from pathlib import Path


from backend.hardware.detector import (
    _provider_detectors,
)
from backend.hardware.providers.linux_drm import (
    detect_amd_linux_gpus,
    detect_intel_linux_gpus,
)
from backend.schemas.hardware import (
    SystemInfo,
)


# NATIVE_LINUX_DRM_DISCOVERY_V2_4D3B_TESTS


def make_system(
    *,
    is_wsl: bool,
) -> SystemInfo:
    return SystemInfo(
        hostname="test",
        operating_system="Linux",
        kernel=(
            "test-kernel"
        ),
        architecture="x86_64",
        cpu_model="Test CPU",
        physical_cpu_cores=4,
        logical_cpu_cores=8,
        ram_total_mb=32768,
        ram_available_mb=28000,
        is_wsl=is_wsl,
        wsl_distribution=(
            "Ubuntu"
            if is_wsl
            else None
        ),
    )


def make_drm_device(
    root: Path,
    *,
    node_names: list[str],
    device_path: str,
    vendor: str,
    device: str,
    vram_total: int | None = None,
    vram_used: int | None = None,
) -> None:
    physical = (
        root.parent
        / "devices"
        / device_path
    )

    physical.mkdir(
        parents=True,
        exist_ok=True,
    )

    (
        physical
        / "vendor"
    ).write_text(
        vendor,
        encoding="utf-8",
    )

    (
        physical
        / "device"
    ).write_text(
        device,
        encoding="utf-8",
    )

    if vram_total is not None:
        (
            physical
            / "mem_info_vram_total"
        ).write_text(
            str(vram_total),
            encoding="utf-8",
        )

    if vram_used is not None:
        (
            physical
            / "mem_info_vram_used"
        ).write_text(
            str(vram_used),
            encoding="utf-8",
        )

    root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for name in node_names:
        node = (
            root
            / name
        )

        node.mkdir()

        (
            node
            / "device"
        ).symlink_to(
            physical,
            target_is_directory=True,
        )


def detector_names(
    *,
    is_wsl: bool,
) -> list[str]:
    return [
        detector.__name__
        for detector
        in _provider_detectors(
            make_system(
                is_wsl=is_wsl
            )
        )
    ]


def test_native_linux_registers_amd_and_intel_drm_detectors(
) -> None:
    names = detector_names(
        is_wsl=False
    )

    assert (
        "_detect_nvidia_provider"
        in names
    )

    assert (
        "detect_amd_linux_gpus"
        in names
    )

    assert (
        "detect_intel_linux_gpus"
        in names
    )


def test_wsl_does_not_register_native_linux_drm_detectors(
) -> None:
    names = detector_names(
        is_wsl=True
    )

    # D3B owns only the native-Linux DRM boundary.
    #
    # Later WSL-specific providers may legitimately be
    # registered, but native DRM discovery must remain
    # excluded under WSL.
    assert (
        "_detect_nvidia_provider"
        in names
    )

    assert (
        "detect_amd_linux_gpus"
        not in names
    )

    assert (
        "detect_intel_linux_gpus"
        not in names
    )


def test_amd_drm_discovery_uses_pci_identity_and_real_vram(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    make_drm_device(
        drm,
        node_names=[
            "card0",
            "renderD128",
        ],
        device_path=(
            "0000:03:00.0"
        ),
        vendor="0x1002",
        device="0x744c",
        vram_total=(
            16
            * 1024**3
        ),
        vram_used=(
            4
            * 1024**3
        ),
    )

    result = (
        detect_amd_linux_gpus(
            drm
        )
    )

    assert len(
        result.devices
    ) == 1

    gpu = (
        result.devices[0]
    )

    assert (
        gpu.vendor
        == "amd"
    )

    assert (
        gpu.id
        == "amd-pci-0000:03:00.0"
    )

    assert (
        gpu.pcie_bus_id
        == "0000:03:00.0"
    )

    assert (
        gpu.vram_total_mb
        == 16384
    )

    assert (
        gpu.vram_used_mb
        == 4096
    )

    assert (
        gpu.vram_free_mb
        == 12288
    )


def test_card_and_render_nodes_are_deduplicated(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    make_drm_device(
        drm,
        node_names=[
            "card0",
            "renderD128",
        ],
        device_path=(
            "0000:03:00.0"
        ),
        vendor="0x1002",
        device="0x744c",
    )

    result = (
        detect_amd_linux_gpus(
            drm
        )
    )

    assert len(
        result.devices
    ) == 1


def test_intel_drm_discovery_allows_missing_optional_telemetry(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    make_drm_device(
        drm,
        node_names=[
            "card1",
            "renderD129",
        ],
        device_path=(
            "0000:04:00.0"
        ),
        vendor="0x8086",
        device="0x56a5",
    )

    result = (
        detect_intel_linux_gpus(
            drm
        )
    )

    assert len(
        result.devices
    ) == 1

    gpu = (
        result.devices[0]
    )

    assert (
        gpu.vendor
        == "intel"
    )

    assert (
        gpu.id
        == "intel-pci-0000:04:00.0"
    )

    assert (
        gpu.vram_total_mb
        is None
    )

    assert (
        gpu.vram_free_mb
        is None
    )

    assert (
        gpu.cuda_compute_capability
        is None
    )

    assert (
        "vram_total_mb"
        in gpu.unavailable_metrics
    )


def test_vendor_detectors_ignore_other_pci_vendors(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    make_drm_device(
        drm,
        node_names=[
            "card0",
        ],
        device_path=(
            "0000:01:00.0"
        ),
        vendor="0x10de",
        device="0x2d04",
    )

    assert (
        detect_amd_linux_gpus(
            drm
        ).devices
        == ()
    )

    assert (
        detect_intel_linux_gpus(
            drm
        ).devices
        == ()
    )


def test_amd_and_intel_detectors_separate_mixed_drm_inventory(
    tmp_path: Path,
) -> None:
    drm = (
        tmp_path
        / "drm"
    )

    make_drm_device(
        drm,
        node_names=[
            "card0",
            "renderD128",
        ],
        device_path=(
            "0000:03:00.0"
        ),
        vendor="0x1002",
        device="0x744c",
    )

    make_drm_device(
        drm,
        node_names=[
            "card1",
            "renderD129",
        ],
        device_path=(
            "0000:04:00.0"
        ),
        vendor="0x8086",
        device="0x56a5",
    )

    amd = (
        detect_amd_linux_gpus(
            drm
        )
    )

    intel = (
        detect_intel_linux_gpus(
            drm
        )
    )

    assert [
        gpu.vendor
        for gpu
        in amd.devices
    ] == [
        "amd"
    ]

    assert [
        gpu.vendor
        for gpu
        in intel.devices
    ] == [
        "intel"
    ]


def test_missing_drm_root_fails_softly(
    tmp_path: Path,
) -> None:
    missing = (
        tmp_path
        / "does-not-exist"
    )

    result = (
        detect_amd_linux_gpus(
            missing
        )
    )

    assert result.devices == ()

    assert result.warnings
