#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


# WSL_WINDOWS_GPU_IDENTITY_V2_4D3C_HOST_HELPER


SCHEMA_VERSION = 1

PROJECT_ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)

DEFAULT_OUTPUT = (
    PROJECT_ROOT
    / "data"
    / "wsl_gpu_identity.json"
)


POWERSHELL_SCRIPT = r'''
$result = foreach (
    $gpu in Get-CimInstance Win32_VideoController
) {
    $pnp = [string]$gpu.PNPDeviceID

    $vendor = $null
    $device = $null
    $subsys = $null

    if (
        $pnp -match "VEN_([0-9A-Fa-f]{4})"
    ) {
        $vendor = $Matches[1].ToUpper()
    }

    if (
        $pnp -match "DEV_([0-9A-Fa-f]{4})"
    ) {
        $device = $Matches[1].ToUpper()
    }

    if (
        $pnp -match "SUBSYS_([0-9A-Fa-f]{8})"
    ) {
        $subsys = $Matches[1].ToUpper()
    }

    [PSCustomObject]@{
        Name = [string]$gpu.Name
        PNPDeviceID = $pnp
        PciVendorId = $vendor
        PciDeviceId = $device
        PciSubsystemId = $subsys
        DriverVersion = [string]$gpu.DriverVersion
        Status = [string]$gpu.Status
    }
}

@($result) |
    ConvertTo-Json -Depth 6 -Compress
'''


def find_powershell(
) -> str:
    discovered = shutil.which(
        "powershell.exe"
    )

    if discovered:
        return discovered

    candidates = (
        "/mnt/c/Windows/System32/"
        "WindowsPowerShell/v1.0/powershell.exe",

        "/mnt/c/WINDOWS/System32/"
        "WindowsPowerShell/v1.0/powershell.exe",
    )

    for candidate in candidates:
        if Path(
            candidate
        ).is_file():
            return candidate

    raise RuntimeError(
        "powershell.exe is unavailable from "
        "the WSL host."
    )


def normalize(
    raw: Any,
) -> list[dict[str, Any]]:
    if raw is None:
        items: list[
            Any
        ] = []

    elif isinstance(
        raw,
        list,
    ):
        items = raw

    else:
        items = [
            raw
        ]

    adapters: list[
        dict[str, Any]
    ] = []

    for item in items:
        if not isinstance(
            item,
            dict,
        ):
            continue

        pnp = str(
            item.get(
                "PNPDeviceID"
            )
            or ""
        ).strip()

        vendor = str(
            item.get(
                "PciVendorId"
            )
            or ""
        ).strip().upper()

        device = str(
            item.get(
                "PciDeviceId"
            )
            or ""
        ).strip().upper()

        subsystem = str(
            item.get(
                "PciSubsystemId"
            )
            or ""
        ).strip().upper()

        if not pnp:
            continue

        adapters.append(
            {
                "name": str(
                    item.get(
                        "Name"
                    )
                    or ""
                ).strip(),
                "pnp_device_id": (
                    pnp
                ),
                "pci_vendor_id": (
                    vendor
                    or None
                ),
                "pci_device_id": (
                    device
                    or None
                ),
                "pci_subsystem_id": (
                    subsystem
                    or None
                ),
                "driver_version": (
                    str(
                        item.get(
                            "DriverVersion"
                        )
                        or ""
                    ).strip()
                    or None
                ),
                "status": (
                    str(
                        item.get(
                            "Status"
                        )
                        or ""
                    ).strip()
                    or None
                ),
            }
        )

    adapters.sort(
        key=lambda item: (
            str(
                item[
                    "pnp_device_id"
                ]
            ).upper()
        )
    )

    return adapters


def write_atomic(
    path: Path,
    payload: dict[
        str,
        Any,
    ],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temporary = (
        tempfile.mkstemp(
            prefix=(
                path.name
                + "."
            ),
            suffix=".tmp",
            dir=str(
                path.parent
            ),
        )
    )

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                payload,
                handle,
                indent=2,
                sort_keys=True,
            )

            handle.write(
                "\n"
            )

            handle.flush()

            os.fsync(
                handle.fileno()
            )

        os.replace(
            temporary,
            path,
        )

    except Exception:
        try:
            os.unlink(
                temporary
            )
        except OSError:
            pass

        raise


def main(
) -> int:
    parser = (
        argparse.ArgumentParser(
            description=(
                "Refresh the WSL Windows physical GPU "
                "identity snapshot consumed by the "
                "Multi-GPU AI Orchestrator control plane."
            )
        )
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    arguments = (
        parser.parse_args()
    )

    powershell = (
        find_powershell()
    )

    process = subprocess.run(
        [
            powershell,
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            POWERSHELL_SCRIPT,
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if process.returncode != 0:
        detail = (
            process.stderr
            or process.stdout
            or "PowerShell GPU query failed."
        ).strip()

        raise RuntimeError(
            detail
        )

    try:
        raw = json.loads(
            process.stdout
        )
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "PowerShell returned invalid GPU JSON."
        ) from error

    adapters = normalize(
        raw
    )

    payload = {
        "schema_version":
            SCHEMA_VERSION,

        "generated_at":
            datetime.now(
                timezone.utc
            ).isoformat(),

        "source":
            "windows-cim-win32_videocontroller",

        "adapters":
            adapters,
    }

    write_atomic(
        arguments.output,
        payload,
    )

    print(
        f"Wrote {len(adapters)} physical "
        f"display adapter identity record(s) to:"
    )

    print(
        f"  {arguments.output}"
    )

    print()

    for item in adapters:
        print(
            " ",
            item.get(
                "pci_vendor_id"
            ),
            item.get(
                "name"
            ),
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
