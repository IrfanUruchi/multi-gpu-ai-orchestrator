from __future__ import annotations

import json
from pathlib import Path


from backend.hardware.detector import (
    _provider_detectors,
)
from backend.hardware.providers.wsl_windows import (
    detect_amd_wsl_gpus,
    detect_intel_wsl_gpus,
    identity_snapshot_path,
)
from backend.schemas.hardware import (
    SystemInfo,
)


# WSL_WINDOWS_GPU_IDENTITY_V2_4D3C_TESTS


def system(
    *,
    is_wsl: bool,
) -> SystemInfo:
    return SystemInfo(
        hostname="test",
        operating_system="Linux",
        kernel="test",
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


def write_snapshot(
    path: Path,
    adapters: list[dict],
) -> None:
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "generated_at":
                    "2026-08-12T00:00:00+00:00",
                "source":
                    "windows-cim-win32_videocontroller",
                "adapters":
                    adapters,
            }
        ),
        encoding="utf-8",
    )


def adapter(
    *,
    name: str,
    pnp: str,
    vendor: str,
    device: str,
    adapter_ram: int | None = None,
) -> dict:
    value = {
        "name":
            name,

        "pnp_device_id":
            pnp,

        "pci_vendor_id":
            vendor,

        "pci_device_id":
            device,

        "pci_subsystem_id":
            None,

        "driver_version":
            "test",

        "status":
            "OK",
    }

    # Synthetic contamination attempt. The production host
    # helper never writes AdapterRAM, and the reader must
    # ignore it even if another producer does.
    if adapter_ram is not None:
        value[
            "adapter_ram"
        ] = adapter_ram

    return value


def detector_names(
    *,
    is_wsl: bool,
) -> list[str]:
    return [
        detector.__name__
        for detector
        in _provider_detectors(
            system(
                is_wsl=is_wsl
            )
        )
    ]


def test_wsl_registers_windows_identity_providers(
) -> None:
    names = detector_names(
        is_wsl=True
    )

    assert names == [
        "_detect_nvidia_provider",
        "detect_amd_wsl_gpus",
        "detect_intel_wsl_gpus",
    ]

    expected_identity = (
        Path(__file__)
        .resolve()
        .parents[1]
        / "data"
        / "wsl_gpu_identity.json"
    )

    assert (
        identity_snapshot_path()
        == expected_identity
    )


def test_native_linux_keeps_drm_providers(
) -> None:
    names = detector_names(
        is_wsl=False
    )

    assert names == [
        "_detect_nvidia_provider",
        "detect_amd_linux_gpus",
        "detect_intel_linux_gpus",
    ]


def test_amd_identity_is_derived_from_windows_pnp(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path
        / "identity.json"
    )

    write_snapshot(
        path,
        [
            adapter(
                name="AMD Radeon RX Test",
                pnp=(
                    "PCI\\VEN_1002&DEV_744C"
                    "&SUBSYS_00000000"
                ),
                vendor="1002",
                device="744C",
            )
        ],
    )

    result = (
        detect_amd_wsl_gpus(
            path
        )
    )

    assert len(
        result.devices
    ) == 1

    gpu = result.devices[0]

    assert gpu.vendor == "amd"
    assert gpu.name == "AMD Radeon RX Test"

    assert gpu.id.startswith(
        "amd-windows-pnp-"
    )

    assert gpu.uuid is None
    assert gpu.vram_total_mb is None
    assert gpu.vram_used_mb is None
    assert gpu.vram_free_mb is None


def test_intel_identity_is_derived_from_windows_pnp(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path
        / "identity.json"
    )

    write_snapshot(
        path,
        [
            adapter(
                name="Intel Arc Test",
                pnp=(
                    "PCI\\VEN_8086&DEV_56A5"
                    "&SUBSYS_00000000"
                ),
                vendor="8086",
                device="56A5",
            )
        ],
    )

    result = (
        detect_intel_wsl_gpus(
            path
        )
    )

    assert len(
        result.devices
    ) == 1

    gpu = result.devices[0]

    assert gpu.vendor == "intel"

    assert gpu.id.startswith(
        "intel-windows-pnp-"
    )


def test_windows_nvidia_identity_does_not_duplicate_nvml(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path
        / "identity.json"
    )

    write_snapshot(
        path,
        [
            adapter(
                name="NVIDIA RTX",
                pnp="PCI\\VEN_10DE&DEV_2D05",
                vendor="10DE",
                device="2D05",
            )
        ],
    )

    assert (
        detect_amd_wsl_gpus(
            path
        ).devices
        == ()
    )

    assert (
        detect_intel_wsl_gpus(
            path
        ).devices
        == ()
    )


def test_adapter_ram_is_never_used_as_vram_truth(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path
        / "identity.json"
    )

    write_snapshot(
        path,
        [
            adapter(
                name="AMD Radeon",
                pnp="PCI\\VEN_1002&DEV_744C",
                vendor="1002",
                device="744C",
                adapter_ram=(
                    4
                    * 1024**3
                ),
            )
        ],
    )

    gpu = (
        detect_amd_wsl_gpus(
            path
        )
        .devices[0]
    )

    assert gpu.vram_total_mb is None

    assert (
        "AdapterRAM"
        in gpu.unavailable_metrics[
            "vram_total_mb"
        ]
    )


def test_duplicate_pnp_identity_is_deduplicated(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path
        / "identity.json"
    )

    value = adapter(
        name="Intel Arc",
        pnp="PCI\\VEN_8086&DEV_56A5",
        vendor="8086",
        device="56A5",
    )

    write_snapshot(
        path,
        [
            value,
            dict(value),
        ],
    )

    result = (
        detect_intel_wsl_gpus(
            path
        )
    )

    assert len(
        result.devices
    ) == 1


def test_missing_snapshot_fails_softly(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path
        / "missing.json"
    )

    result = (
        detect_amd_wsl_gpus(
            path
        )
    )

    assert result.devices == ()
    assert result.warnings == ()


def test_unknown_vendor_is_ignored(
    tmp_path: Path,
) -> None:
    path = (
        tmp_path
        / "identity.json"
    )

    write_snapshot(
        path,
        [
            adapter(
                name="Unknown GPU",
                pnp="PCI\\VEN_ABCD&DEV_0001",
                vendor="ABCD",
                device="0001",
            )
        ],
    )

    assert (
        detect_amd_wsl_gpus(
            path
        ).devices
        == ()
    )

    assert (
        detect_intel_wsl_gpus(
            path
        ).devices
        == ()
    )


def test_stable_id_does_not_depend_on_adapter_order(
    tmp_path: Path,
) -> None:
    first = (
        tmp_path
        / "first.json"
    )

    second = (
        tmp_path
        / "second.json"
    )

    amd = adapter(
        name="AMD Radeon",
        pnp=(
            "PCI\\VEN_1002&DEV_744C"
            "&SUBSYS_00000000"
        ),
        vendor="1002",
        device="744C",
    )

    nvidia = adapter(
        name="NVIDIA RTX",
        pnp="PCI\\VEN_10DE&DEV_2D05",
        vendor="10DE",
        device="2D05",
    )

    write_snapshot(
        first,
        [
            amd,
            nvidia,
        ],
    )

    write_snapshot(
        second,
        [
            nvidia,
            amd,
        ],
    )

    first_id = (
        detect_amd_wsl_gpus(
            first
        ).devices[0].id
    )

    second_id = (
        detect_amd_wsl_gpus(
            second
        ).devices[0].id
    )

    assert first_id == second_id
