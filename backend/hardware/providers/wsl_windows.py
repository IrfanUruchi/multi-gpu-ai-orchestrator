from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


from backend.hardware.providers.base import (
    GpuProviderDetection,
)
from backend.schemas.hardware import (
    GpuDevice,
    GpuVendor,
)


# WSL_WINDOWS_GPU_IDENTITY_V2_4D3C


SNAPSHOT_SCHEMA_VERSION = 1

# The provider lives at:
#
#   <root>/backend/hardware/providers/wsl_windows.py
#
# parents[3] therefore resolves to:
#
#   source tree: <root>
#   container:   /app
#
# This intentionally aligns the default snapshot with the
# existing host data -> /app/data bind.
PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[3]
)

DEFAULT_IDENTITY_PATH = (
    PROJECT_ROOT
    / "data"
    / "wsl_gpu_identity.json"
)


_VENDOR_BY_PCI_ID: dict[
    str,
    GpuVendor,
] = {
    "1002": "amd",
    "8086": "intel",
}


_VENDOR_DISPLAY = {
    "amd": "AMD",
    "intel": "Intel",
}


def identity_snapshot_path(
) -> Path:
    override = os.getenv(
        "MGAI_WSL_GPU_IDENTITY_PATH",
        "",
    ).strip()

    if override:
        return Path(
            override
        )

    return DEFAULT_IDENTITY_PATH


def _normalize_hex(
    value: Any,
) -> str | None:
    if value is None:
        return None

    text = (
        str(value)
        .strip()
        .upper()
    )

    if text.startswith(
        "0X"
    ):
        text = text[2:]

    return (
        text
        if text
        else None
    )


def _normalize_pnp(
    value: Any,
) -> str | None:
    if value is None:
        return None

    text = (
        str(value)
        .strip()
        .upper()
    )

    return (
        text
        if text
        else None
    )


def _stable_id(
    *,
    vendor: GpuVendor,
    pnp_device_id: str,
) -> str:
    digest = hashlib.sha256(
        pnp_device_id.encode(
            "utf-8"
        )
    ).hexdigest()[:20]

    return (
        f"{vendor}-windows-pnp-"
        f"{digest}"
    )


def _load_snapshot(
    path: Path,
) -> tuple[
    list[dict[str, Any]],
    list[str],
]:
    # Missing identity evidence is intentionally a soft
    # condition. Existing WSL/NVIDIA users must not gain
    # warnings merely because the optional host helper has
    # not been executed.
    if not path.is_file():
        return (
            [],
            [],
        )

    try:
        payload = json.loads(
            path.read_text(
                encoding="utf-8"
            )
        )
    except (
        OSError,
        UnicodeError,
        json.JSONDecodeError,
    ) as error:
        return (
            [],
            [
                "WSL Windows GPU identity snapshot "
                f"could not be read: {error}"
            ],
        )

    if not isinstance(
        payload,
        dict,
    ):
        return (
            [],
            [
                "WSL Windows GPU identity snapshot "
                "must contain a JSON object."
            ],
        )

    if (
        payload.get(
            "schema_version"
        )
        != SNAPSHOT_SCHEMA_VERSION
    ):
        return (
            [],
            [
                "WSL Windows GPU identity snapshot "
                "uses an unsupported schema version."
            ],
        )

    adapters = payload.get(
        "adapters"
    )

    if not isinstance(
        adapters,
        list,
    ):
        return (
            [],
            [
                "WSL Windows GPU identity snapshot "
                "does not contain an adapter list."
            ],
        )

    return (
        [
            item
            for item
            in adapters
            if isinstance(
                item,
                dict,
            )
        ],
        [],
    )


def _discover_vendor(
    *,
    vendor: GpuVendor,
    path: Path,
) -> GpuProviderDetection:
    if vendor not in {
        "amd",
        "intel",
    }:
        raise ValueError(
            "WSL Windows identity discovery "
            "supports AMD and Intel only."
        )

    adapters, warnings = (
        _load_snapshot(
            path
        )
    )

    expected_pci_vendor = next(
        pci_id
        for pci_id, mapped
        in _VENDOR_BY_PCI_ID.items()
        if mapped == vendor
    )

    matching: list[
        tuple[
            str,
            dict[str, Any],
        ]
    ] = []

    seen_pnp: set[
        str
    ] = set()

    for adapter in adapters:
        pci_vendor = (
            _normalize_hex(
                adapter.get(
                    "pci_vendor_id"
                )
            )
        )

        if (
            pci_vendor
            != expected_pci_vendor
        ):
            continue

        pnp = (
            _normalize_pnp(
                adapter.get(
                    "pnp_device_id"
                )
            )
        )

        if pnp is None:
            warnings.append(
                "WSL Windows identity entry "
                f"for {vendor} has no PNP device ID "
                "and was ignored."
            )

            continue

        if pnp in seen_pnp:
            continue

        seen_pnp.add(
            pnp
        )

        matching.append(
            (
                pnp,
                adapter,
            )
        )

    matching.sort(
        key=lambda item: (
            item[0]
        )
    )

    devices: list[
        GpuDevice
    ] = []

    for index, (
        pnp,
        adapter,
    ) in enumerate(
        matching
    ):
        name = (
            str(
                adapter.get(
                    "name"
                )
                or ""
            )
            .strip()
        )

        if not name:
            device_id = (
                _normalize_hex(
                    adapter.get(
                        "pci_device_id"
                    )
                )
            )

            name = (
                f"{_VENDOR_DISPLAY[vendor]} GPU"
                + (
                    f" (PCI 0x{device_id})"
                    if device_id
                    else ""
                )
            )

        unavailable = {
            "uuid": (
                "Windows PNP identity does not provide "
                "a standardized runtime GPU UUID."
            ),
            "vram_total_mb": (
                "Windows identity discovery intentionally "
                "does not trust Win32_VideoController."
                "AdapterRAM as VRAM authority."
            ),
            "vram_used_mb": (
                "The WSL Windows identity bridge does not "
                "provide authoritative live VRAM usage."
            ),
        }

        devices.append(
            GpuDevice(
                id=_stable_id(
                    vendor=vendor,
                    pnp_device_id=pnp,
                ),
                provider_index=index,
                vendor=vendor,
                name=name,
                uuid=None,
                vram_total_mb=None,
                vram_used_mb=None,
                vram_free_mb=None,
                gpu_utilization_percent=None,
                memory_utilization_percent=None,
                temperature_c=None,
                power_draw_w=None,
                power_limit_w=None,
                pcie_bus_id=None,
                pcie_generation_current=None,
                pcie_generation_max=None,
                pcie_width_current=None,
                pcie_width_max=None,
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
        warnings=tuple(
            warnings
        ),
    )


def detect_amd_wsl_gpus(
    path: Path | None = None,
) -> GpuProviderDetection:
    return _discover_vendor(
        vendor="amd",
        path=(
            path
            or identity_snapshot_path()
        ),
    )


def detect_intel_wsl_gpus(
    path: Path | None = None,
) -> GpuProviderDetection:
    return _discover_vendor(
        vendor="intel",
        path=(
            path
            or identity_snapshot_path()
        ),
    )
