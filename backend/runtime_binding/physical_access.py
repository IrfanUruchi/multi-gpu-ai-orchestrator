from __future__ import annotations

import re

from pathlib import Path
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from backend.schemas.hardware import (
    GpuDevice,
    GpuVendor,
)


# PHYSICAL_DEVICE_ACCESS_EVIDENCE_V2_4D4D3B1
#
# This module answers one narrow question:
#
#   Which host/container device node can expose a known
#   physical accelerator?
#
# It does NOT identify runtime-local device names such as:
#
#   Vulkan0
#   Vulkan1
#   SYCL0
#
# It also does not choose hardware, select runtimes, execute
# Docker, or perform placement.


PhysicalDeviceAccessStatus = Literal[
    "resolved",
    "unavailable",
    "ambiguous",
]


PhysicalDeviceAccessSource = Literal[
    "linux-drm-sysfs",
]


_PCI_ADDRESS = re.compile(
    r"^[0-9a-fA-F]{4}:"
    r"[0-9a-fA-F]{2}:"
    r"[0-9a-fA-F]{2}\."
    r"[0-7]$"
)


_RENDER_NODE = re.compile(
    r"^renderD[0-9]+$"
)


class PhysicalDeviceAccessEvidence(
    BaseModel
):
    physical_device_id: str = Field(
        min_length=1,
    )

    vendor: GpuVendor

    pci_bus_id: str | None = None

    source: PhysicalDeviceAccessSource = (
        "linux-drm-sysfs"
    )

    status: PhysicalDeviceAccessStatus

    # All independently observed render-node candidates for
    # this physical identity.
    candidate_device_paths: list[
        str
    ] = Field(
        default_factory=list,
    )

    # Device path(s) safe to feed into RuntimeBindingPlan.
    #
    # D4D3B1 resolves exactly one render node or none.
    container_device_paths: list[
        str
    ] = Field(
        default_factory=list,
    )

    reason: str | None = None

    @field_validator(
        "physical_device_id"
    )
    @classmethod
    def normalize_physical_device_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "physical_device_id must not be empty"
            )

        return value

    @field_validator(
        "pci_bus_id"
    )
    @classmethod
    def normalize_pci_bus_id(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = value.strip().lower()

        if not value:
            return None

        if not _PCI_ADDRESS.fullmatch(
            value
        ):
            raise ValueError(
                "pci_bus_id must use canonical "
                "dddd:bb:ss.f format"
            )

        return value

    @field_validator(
        "candidate_device_paths",
        "container_device_paths",
    )
    @classmethod
    def normalize_device_paths(
        cls,
        values: list[str],
    ) -> list[str]:
        normalized: list[
            str
        ] = []

        seen: set[
            str
        ] = set()

        for value in values:
            path = str(
                value
            ).strip()

            if not path.startswith(
                "/dev/"
            ):
                raise ValueError(
                    "container access paths must "
                    "be absolute /dev paths"
                )

            if path in seen:
                raise ValueError(
                    "device access paths must be unique"
                )

            seen.add(
                path
            )

            normalized.append(
                path
            )

        return normalized

    @field_validator(
        "reason"
    )
    @classmethod
    def normalize_reason(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = value.strip()

        return value or None

    @model_validator(
        mode="after"
    )
    def validate_status_shape(
        self,
    ) -> "PhysicalDeviceAccessEvidence":
        if self.status == "resolved":
            if (
                len(
                    self.container_device_paths
                )
                != 1
            ):
                raise ValueError(
                    "resolved physical access requires "
                    "exactly one container device path"
                )

            if (
                self.container_device_paths[
                    0
                ]
                not in self.candidate_device_paths
            ):
                raise ValueError(
                    "resolved container device path "
                    "must come from observed candidates"
                )

            if self.reason is not None:
                raise ValueError(
                    "resolved evidence must not "
                    "contain a failure reason"
                )

            return self

        if self.container_device_paths:
            raise ValueError(
                "unresolved physical access must not "
                "select container device paths"
            )

        if self.reason is None:
            raise ValueError(
                "unresolved physical access requires "
                "a reason"
            )

        if (
            self.status == "unavailable"
            and self.candidate_device_paths
        ):
            raise ValueError(
                "unavailable access must have "
                "zero candidate paths"
            )

        if (
            self.status == "ambiguous"
            and len(
                self.candidate_device_paths
            )
            < 2
        ):
            raise ValueError(
                "ambiguous access requires at least "
                "two candidate paths"
            )

        return self


def _resolve_device_target(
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


def derive_linux_drm_access_evidence(
    *,
    device: GpuDevice,
    drm_root: Path = Path(
        "/sys/class/drm"
    ),
    container_dri_root: Path = Path(
        "/dev/dri"
    ),
) -> PhysicalDeviceAccessEvidence:
    """
    Resolve stable native-Linux physical PCI identity into
    volatile DRM render-node access evidence.

    Strong boundary:

    - matching is by canonical physical PCI BDF
    - render-node ordinal is never used as physical identity
    - provider_index is ignored
    - zero matches remain unavailable
    - multiple matches remain ambiguous

    This function does not execute Docker or a runtime.
    """

    pci_bus_id = (
        device.pcie_bus_id.strip().lower()
        if device.pcie_bus_id
        else None
    )

    if device.vendor not in {
        "amd",
        "intel",
    }:
        return PhysicalDeviceAccessEvidence(
            physical_device_id=device.id,
            vendor=device.vendor,
            pci_bus_id=pci_bus_id,
            status="unavailable",
            reason=(
                "Native Linux DRM access resolution "
                "currently supports AMD and Intel only."
            ),
        )

    if pci_bus_id is None:
        return PhysicalDeviceAccessEvidence(
            physical_device_id=device.id,
            vendor=device.vendor,
            pci_bus_id=None,
            status="unavailable",
            reason=(
                "Physical device has no authoritative "
                "PCI bus identity."
            ),
        )

    if not _PCI_ADDRESS.fullmatch(
        pci_bus_id
    ):
        return PhysicalDeviceAccessEvidence(
            physical_device_id=device.id,
            vendor=device.vendor,
            pci_bus_id=None,
            status="unavailable",
            reason=(
                "Physical device PCI bus identity is "
                "not canonical."
            ),
        )

    if not drm_root.is_dir():
        return PhysicalDeviceAccessEvidence(
            physical_device_id=device.id,
            vendor=device.vendor,
            pci_bus_id=pci_bus_id,
            status="unavailable",
            reason=(
                "Linux DRM sysfs root is unavailable."
            ),
        )

    candidates: list[
        str
    ] = []

    for node in sorted(
        drm_root.iterdir(),
        key=lambda path: path.name,
    ):
        if not _RENDER_NODE.fullmatch(
            node.name
        ):
            continue

        target = _resolve_device_target(
            node
        )

        if target is None:
            continue

        if (
            target.name.lower()
            != pci_bus_id
        ):
            continue

        candidates.append(
            str(
                container_dri_root
                / node.name
            )
        )

    if not candidates:
        return PhysicalDeviceAccessEvidence(
            physical_device_id=device.id,
            vendor=device.vendor,
            pci_bus_id=pci_bus_id,
            status="unavailable",
            reason=(
                "No DRM render node resolves to "
                "the physical PCI identity."
            ),
        )

    if len(
        candidates
    ) > 1:
        return PhysicalDeviceAccessEvidence(
            physical_device_id=device.id,
            vendor=device.vendor,
            pci_bus_id=pci_bus_id,
            status="ambiguous",
            candidate_device_paths=(
                candidates
            ),
            reason=(
                "Multiple DRM render nodes resolve "
                "to the same physical PCI identity."
            ),
        )

    return PhysicalDeviceAccessEvidence(
        physical_device_id=device.id,
        vendor=device.vendor,
        pci_bus_id=pci_bus_id,
        status="resolved",
        candidate_device_paths=(
            candidates
        ),
        container_device_paths=(
            candidates
        ),
    )
