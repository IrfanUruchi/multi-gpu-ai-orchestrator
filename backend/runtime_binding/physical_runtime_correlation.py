from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    model_validator,
)

from backend.execution.models import (
    ExecutionBackend,
)
from backend.runtime_binding.isolated_probe import (
    IsolatedRuntimeProbeObservation,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.schemas.hardware import (
    GpuVendor,
)


# PHYSICAL_RUNTIME_CORRELATION_EVIDENCE_V2_4D4D3B3
#
# This is the first contract allowed to assert a relationship
# between:
#
#   stable physical accelerator identity
#
# and:
#
#   runtime-local accelerator identity
#
# The only initial proof method is an isolated-device probe.
#
# No ordinal relationship is accepted as evidence.


PhysicalRuntimeCorrelationStatus = Literal[
    "correlated",
    "uncorrelated",
]


PhysicalRuntimeCorrelationMethod = Literal[
    "isolated_device_probe",
]


class PhysicalRuntimeCorrelationEvidence(
    BaseModel
):
    status: PhysicalRuntimeCorrelationStatus

    method: PhysicalRuntimeCorrelationMethod = (
        "isolated_device_probe"
    )

    physical_device_id: str = Field(
        min_length=1,
    )

    vendor: GpuVendor

    pci_bus_id: str | None = None

    runtime_id: str = Field(
        min_length=1,
    )

    backend: ExecutionBackend

    isolated_device_path: str = Field(
        min_length=1,
    )

    runtime_device_name: str | None = None

    reason: str | None = None

    # Preserve the independent source chains.
    physical_access: PhysicalDeviceAccessEvidence

    isolated_probe: IsolatedRuntimeProbeObservation

    @model_validator(
        mode="after"
    )
    def validate_evidence_consistency(
        self,
    ) -> "PhysicalRuntimeCorrelationEvidence":
        access = self.physical_access
        observation = self.isolated_probe
        request = observation.request

        if (
            self.physical_device_id
            != access.physical_device_id
        ):
            raise ValueError(
                "correlation physical device ID "
                "must match physical-access evidence"
            )

        if self.vendor != access.vendor:
            raise ValueError(
                "correlation vendor must match "
                "physical-access evidence"
            )

        if (
            self.pci_bus_id
            != access.pci_bus_id
        ):
            raise ValueError(
                "correlation PCI identity must match "
                "physical-access evidence"
            )

        if (
            self.runtime_id
            != request.runtime_id
        ):
            raise ValueError(
                "correlation runtime ID must match "
                "isolated-probe evidence"
            )

        if self.backend != request.backend:
            raise ValueError(
                "correlation backend must match "
                "isolated-probe evidence"
            )

        if (
            self.isolated_device_path
            != request.isolated_device_path
        ):
            raise ValueError(
                "correlation isolated path must match "
                "isolated-probe request"
            )

        runtime_devices = (
            observation
            .runtime_probe
            .devices
        )

        if self.status == "correlated":
            if access.status != "resolved":
                raise ValueError(
                    "correlated evidence requires "
                    "resolved physical access"
                )

            if (
                len(
                    access.container_device_paths
                )
                != 1
            ):
                raise ValueError(
                    "correlated evidence requires "
                    "exactly one physical access path"
                )

            if (
                access.container_device_paths[
                    0
                ]
                != self.isolated_device_path
            ):
                raise ValueError(
                    "correlated evidence requires "
                    "physical and isolated probe paths "
                    "to match exactly"
                )

            if len(runtime_devices) != 1:
                raise ValueError(
                    "correlated evidence requires "
                    "exactly one runtime-local device"
                )

            expected_name = (
                runtime_devices[
                    0
                ].runtime_device_name
            )

            if (
                self.runtime_device_name
                != expected_name
            ):
                raise ValueError(
                    "correlated runtime-local name "
                    "must match probe evidence"
                )

            if self.reason is not None:
                raise ValueError(
                    "correlated evidence must not "
                    "contain an unresolved reason"
                )

            return self

        if self.runtime_device_name is not None:
            raise ValueError(
                "uncorrelated evidence must not "
                "select a runtime-local device"
            )

        if (
            self.reason is None
            or not self.reason.strip()
        ):
            raise ValueError(
                "uncorrelated evidence requires "
                "a reason"
            )

        return self


def derive_physical_runtime_correlation(
    *,
    access: PhysicalDeviceAccessEvidence,
    observation: IsolatedRuntimeProbeObservation,
) -> PhysicalRuntimeCorrelationEvidence:
    """
    Derive physical/runtime correlation conservatively.

    Correlation succeeds iff:

    1. physical access is resolved
    2. exactly one physical access path is selected
    3. selected physical path equals isolated probe path
    4. isolated probe reports exactly one runtime-local device

    No provider index, physical ordinal, render ordinal,
    runtime ordinal, device-name similarity, or list-length
    zipping is used.
    """

    request = observation.request

    common = {
        "physical_device_id":
            access.physical_device_id,

        "vendor":
            access.vendor,

        "pci_bus_id":
            access.pci_bus_id,

        "runtime_id":
            request.runtime_id,

        "backend":
            request.backend,

        "isolated_device_path":
            request.isolated_device_path,

        "physical_access":
            access,

        "isolated_probe":
            observation,
    }

    if access.status != "resolved":
        return PhysicalRuntimeCorrelationEvidence(
            status="uncorrelated",
            reason=(
                "Physical device access evidence "
                "is not resolved."
            ),
            **common,
        )

    if (
        len(
            access.container_device_paths
        )
        != 1
    ):
        return PhysicalRuntimeCorrelationEvidence(
            status="uncorrelated",
            reason=(
                "Physical device access evidence "
                "does not select exactly one path."
            ),
            **common,
        )

    selected_path = (
        access.container_device_paths[
            0
        ]
    )

    if (
        selected_path
        != request.isolated_device_path
    ):
        return PhysicalRuntimeCorrelationEvidence(
            status="uncorrelated",
            reason=(
                "Resolved physical access path does "
                "not match isolated runtime probe path."
            ),
            **common,
        )

    runtime_devices = (
        observation
        .runtime_probe
        .devices
    )

    if len(runtime_devices) == 0:
        return PhysicalRuntimeCorrelationEvidence(
            status="uncorrelated",
            reason=(
                "Isolated runtime probe reported "
                "zero runtime-local devices."
            ),
            **common,
        )

    if len(runtime_devices) != 1:
        return PhysicalRuntimeCorrelationEvidence(
            status="uncorrelated",
            reason=(
                "Isolated runtime probe reported "
                "multiple runtime-local devices."
            ),
            **common,
        )

    return PhysicalRuntimeCorrelationEvidence(
        status="correlated",
        runtime_device_name=(
            runtime_devices[
                0
            ].runtime_device_name
        ),
        **common,
    )
