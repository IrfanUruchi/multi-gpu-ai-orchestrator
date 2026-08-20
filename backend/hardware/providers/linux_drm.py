from __future__ import annotations

import hashlib
import re
from pathlib import Path


from backend.hardware.providers.base import (
    GpuProviderDetection,
)
from backend.schemas.hardware import (
    GpuDevice,
    GpuVendor,
)


# NATIVE_LINUX_DRM_DISCOVERY_V2_4D3B


DEFAULT_DRM_ROOT = Path(
    "/sys/class/drm"
)


_PCI_ADDRESS = re.compile(
    r"^[0-9a-fA-F]{4}:"
    r"[0-9a-fA-F]{2}:"
    r"[0-9a-fA-F]{2}\."
    r"[0-7]$"
)


_VENDOR_BY_PCI_ID: dict[
    str,
    GpuVendor,
] = {
    "0x1002": "amd",
    "0x8086": "intel",
}


_VENDOR_DISPLAY = {
    "amd": "AMD",
    "intel": "Intel",
}


def _read_text(
    path: Path,
) -> str | None:
    try:
        value = (
            path.read_text(
                encoding="utf-8"
            )
            .strip()
        )
    except (
        OSError,
        UnicodeError,
    ):
        return None

    return value or None


def _read_nonnegative_int(
    path: Path,
) -> int | None:
    value = _read_text(
        path
    )

    if value is None:
        return None

    try:
        parsed = int(
            value,
            10,
        )
    except ValueError:
        return None

    if parsed < 0:
        return None

    return parsed


def _bytes_to_mb(
    value: int | None,
) -> int | None:
    if value is None:
        return None

    return round(
        value / 1024**2
    )


def _canonical_device_path(
    node: Path,
) -> Path | None:
    device = (
        node
        / "device"
    )

    if not device.exists():
        return None

    try:
        return device.resolve(
            strict=True
        )
    except OSError:
        return None


def _pci_bus_id(
    device_path: Path,
) -> str | None:
    candidate = (
        device_path.name
    )

    if _PCI_ADDRESS.fullmatch(
        candidate
    ):
        return candidate

    return None


def _stable_device_id(
    *,
    vendor: GpuVendor,
    device_path: Path,
) -> str:
    pci = _pci_bus_id(
        device_path
    )

    if pci is not None:
        return (
            f"{vendor}-pci-"
            f"{pci.lower()}"
        )

    # Non-PCI DRM devices still need deterministic physical
    # identity. The canonical sysfs path is used rather than
    # card/render indexes because those indexes may reorder.
    digest = hashlib.sha256(
        str(
            device_path
        ).encode(
            "utf-8"
        )
    ).hexdigest()[:16]

    return (
        f"{vendor}-drm-"
        f"{digest}"
    )


def _device_name(
    *,
    vendor: GpuVendor,
    pci_device_id: str | None,
) -> str:
    display = (
        _VENDOR_DISPLAY[
            vendor
        ]
    )

    if pci_device_id:
        return (
            f"{display} GPU "
            f"(PCI {pci_device_id})"
        )

    return (
        f"{display} GPU"
    )


def _discover_vendor(
    *,
    vendor: GpuVendor,
    drm_root: Path,
) -> GpuProviderDetection:
    if vendor not in {
        "amd",
        "intel",
    }:
        raise ValueError(
            "Native Linux DRM discovery "
            "supports AMD and Intel only."
        )

    if not drm_root.is_dir():
        return GpuProviderDetection(
            vendor=vendor,
            warnings=(
                "Linux DRM sysfs directory "
                f"'{drm_root}' is unavailable.",
            ),
        )

    physical: dict[
        str,
        Path,
    ] = {}

    # Scan both primary card nodes and render nodes.
    # They commonly point to the same underlying physical
    # device, so canonical sysfs path is the dedupe key.
    candidates = sorted(
        [
            path
            for path
            in drm_root.iterdir()
            if (
                re.fullmatch(
                    r"card[0-9]+",
                    path.name,
                )
                or re.fullmatch(
                    r"renderD[0-9]+",
                    path.name,
                )
            )
        ],
        key=lambda path: (
            path.name
        ),
    )

    expected_pci_vendor = next(
        pci_id
        for pci_id, mapped
        in _VENDOR_BY_PCI_ID.items()
        if mapped == vendor
    )

    for node in candidates:
        device_path = (
            _canonical_device_path(
                node
            )
        )

        if device_path is None:
            continue

        pci_vendor = (
            _read_text(
                device_path
                / "vendor"
            )
        )

        if (
            pci_vendor is None
            or pci_vendor.lower()
            != expected_pci_vendor
        ):
            continue

        physical[
            str(device_path)
        ] = device_path

    devices: list[
        GpuDevice
    ] = []

    for index, device_path in enumerate(
        sorted(
            physical.values(),
            key=lambda path: str(
                path
            ),
        )
    ):
        pci_device_id = (
            _read_text(
                device_path
                / "device"
            )
        )

        total_bytes = (
            _read_nonnegative_int(
                device_path
                / "mem_info_vram_total"
            )
        )

        used_bytes = (
            _read_nonnegative_int(
                device_path
                / "mem_info_vram_used"
            )
        )

        total_mb = (
            _bytes_to_mb(
                total_bytes
            )
        )

        used_mb = (
            _bytes_to_mb(
                used_bytes
            )
        )

        free_mb = None

        if (
            total_mb is not None
            and used_mb is not None
        ):
            free_mb = max(
                0,
                total_mb
                - used_mb,
            )

        unavailable: dict[
            str,
            str,
        ] = {}

        if total_mb is None:
            unavailable[
                "vram_total_mb"
            ] = (
                "DRM/sysfs did not expose "
                "mem_info_vram_total."
            )

        if used_mb is None:
            unavailable[
                "vram_used_mb"
            ] = (
                "DRM/sysfs did not expose "
                "mem_info_vram_used."
            )

        unavailable[
            "uuid"
        ] = (
            "Generic DRM/sysfs discovery does not "
            "provide a standardized vendor GPU UUID."
        )

        devices.append(
            GpuDevice(
                id=_stable_device_id(
                    vendor=vendor,
                    device_path=(
                        device_path
                    ),
                ),
                provider_index=index,
                vendor=vendor,
                name=_device_name(
                    vendor=vendor,
                    pci_device_id=(
                        pci_device_id
                    ),
                ),
                uuid=None,
                vram_total_mb=(
                    total_mb
                ),
                vram_used_mb=(
                    used_mb
                ),
                vram_free_mb=(
                    free_mb
                ),
                pcie_bus_id=(
                    _pci_bus_id(
                        device_path
                    )
                ),
                cuda_compute_capability=None,
                unavailable_metrics=(
                    unavailable
                ),
            )
        )

    return GpuProviderDetection(
        vendor=vendor,
        devices=tuple(
            devices
        ),
    )


def detect_amd_linux_gpus(
    drm_root: Path = (
        DEFAULT_DRM_ROOT
    ),
) -> GpuProviderDetection:
    return _discover_vendor(
        vendor="amd",
        drm_root=drm_root,
    )


def detect_intel_linux_gpus(
    drm_root: Path = (
        DEFAULT_DRM_ROOT
    ),
) -> GpuProviderDetection:
    return _discover_vendor(
        vendor="intel",
        drm_root=drm_root,
    )
