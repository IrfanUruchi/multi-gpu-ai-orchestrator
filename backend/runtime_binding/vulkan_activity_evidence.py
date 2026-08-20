from __future__ import annotations

import re

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionRequest,
)


# VULKAN_PHYSICAL_ACTIVITY_EVIDENCE_V2_5C2D2B1
#
# Pure provider-neutral evidence contract.
#
# C2D2B1 does NOT:
#
# - read sysfs
# - execute amdgpu_top
# - execute intel_gpu_top
# - execute Docker
# - execute inference
# - infer Vulkan runtime ordinals
# - map physical_device_ids[i] to runtime_device_names[i]
#
# Vendor-specific observers added later are responsible for
# deriving trustworthy per-device activity evidence.
#
# B1 only aggregates that evidence against the frozen C2D1
# selected physical execution domain.


ActivityEvidenceStatus = Literal[
    "proven",
    "not_proven",
]


ActivityEvidenceKind = Literal[
    "inference_window_execution_activity",
]


ActivityVendor = Literal[
    "amd",
    "intel",
]


_PCI_ADDRESS = re.compile(
    r"^[0-9a-fA-F]{4}:"
    r"[0-9a-fA-F]{2}:"
    r"[0-9a-fA-F]{2}\."
    r"[0-7]$"
)


_RENDER_PATH = re.compile(
    r"^/dev/dri/renderD[0-9]+$"
)


class VulkanPhysicalDeviceActivityEvidence(
    BaseModel
):
    physical_device_id: str = Field(
        min_length=1,
    )

    vendor: ActivityVendor

    pci_bus_id: str = Field(
        min_length=1,
    )

    container_device_path: str = Field(
        min_length=1,
    )

    window_id: str = Field(
        min_length=1,
    )

    evidence_kind: ActivityEvidenceKind = (
        "inference_window_execution_activity"
    )

    method: str = Field(
        min_length=1,
    )

    metric_name: str = Field(
        min_length=1,
    )

    sample_count: int = Field(
        ge=0,
    )

    status: ActivityEvidenceStatus

    raw_summary: str = Field(
        min_length=1,
    )

    reason: str | None = None

    @field_validator(
        "physical_device_id",
        "window_id",
        "method",
        "metric_name",
        "raw_summary",
    )
    @classmethod
    def normalize_nonempty_text(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "activity evidence text fields "
                "must not be empty"
            )

        return value

    @field_validator(
        "pci_bus_id"
    )
    @classmethod
    def normalize_pci_bus_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip().lower()

        if not _PCI_ADDRESS.fullmatch(
            value
        ):
            raise ValueError(
                "activity pci_bus_id must use "
                "canonical dddd:bb:ss.f format"
            )

        return value

    @field_validator(
        "container_device_path"
    )
    @classmethod
    def validate_render_path(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not _RENDER_PATH.fullmatch(
            value
        ):
            raise ValueError(
                "activity evidence requires one "
                "canonical DRM render-node path"
            )

        return value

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
    def validate_activity_status(
        self,
    ) -> "VulkanPhysicalDeviceActivityEvidence":
        if self.status == "proven":
            if self.sample_count < 1:
                raise ValueError(
                    "proven physical activity requires "
                    "at least one inference-window sample"
                )

            if self.reason is not None:
                raise ValueError(
                    "proven physical activity must not "
                    "contain a failure reason"
                )

            return self

        if self.reason is None:
            raise ValueError(
                "not_proven physical activity requires "
                "a reason"
            )

        return self


class VulkanMultiDevicePhysicalActivityEvidence(
    BaseModel
):
    request: VulkanMultiDeviceExecutionRequest

    window_id: str = Field(
        min_length=1,
    )

    status: ActivityEvidenceStatus

    device_evidence: list[
        VulkanPhysicalDeviceActivityEvidence
    ] = Field(
        default_factory=list,
    )

    reason: str | None = None

    @field_validator(
        "window_id"
    )
    @classmethod
    def normalize_window_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "activity window_id must not be empty"
            )

        return value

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
    def validate_domain_activity(
        self,
    ) -> "VulkanMultiDevicePhysicalActivityEvidence":
        selected_ids = list(
            self.request.physical_device_ids
        )

        selected_paths = list(
            self.request.container_device_paths
        )

        # C2D1 already freezes both collections as one selected
        # physical execution domain.
        #
        # This pairing is strictly:
        #
        #   physical ID <-> DRM render path
        #
        # Runtime-local VulkanN names are deliberately excluded.
        expected_path_by_physical_id = dict(
            zip(
                selected_ids,
                selected_paths,
                strict=True,
            )
        )

        observed_ids: list[str] = []
        observed_paths: list[str] = []

        for evidence in self.device_evidence:
            physical_id = (
                evidence.physical_device_id
            )

            if physical_id not in (
                expected_path_by_physical_id
            ):
                raise ValueError(
                    "activity evidence contains an "
                    "unselected physical device"
                )

            if (
                evidence.container_device_path
                != expected_path_by_physical_id[
                    physical_id
                ]
            ):
                raise ValueError(
                    "activity evidence changed the "
                    "physical-device/render-path binding"
                )

            if (
                evidence.window_id
                != self.window_id
            ):
                raise ValueError(
                    "all activity evidence must belong "
                    "to the same inference window"
                )

            if physical_id in observed_ids:
                raise ValueError(
                    "activity evidence contains a duplicate "
                    "physical device"
                )

            if (
                evidence.container_device_path
                in observed_paths
            ):
                raise ValueError(
                    "activity evidence contains a duplicate "
                    "render-node path"
                )

            observed_ids.append(
                physical_id
            )

            observed_paths.append(
                evidence.container_device_path
            )

        if self.status == "proven":
            if set(
                observed_ids
            ) != set(
                selected_ids
            ):
                raise ValueError(
                    "proven multi-device physical activity "
                    "requires evidence for every selected "
                    "physical device"
                )

            if not all(
                evidence.status == "proven"
                for evidence in self.device_evidence
            ):
                raise ValueError(
                    "proven multi-device physical activity "
                    "requires every per-device evidence "
                    "record to be proven"
                )

            if self.reason is not None:
                raise ValueError(
                    "proven multi-device physical activity "
                    "must not contain a failure reason"
                )

            return self

        if self.reason is None:
            raise ValueError(
                "not_proven multi-device physical activity "
                "requires a reason"
            )

        return self


def derive_vulkan_multi_device_physical_activity_evidence(
    *,
    request: VulkanMultiDeviceExecutionRequest,
    window_id: str,
    device_evidence: list[
        VulkanPhysicalDeviceActivityEvidence
    ],
) -> VulkanMultiDevicePhysicalActivityEvidence:
    selected = set(
        request.physical_device_ids
    )

    observed = {
        evidence.physical_device_id
        for evidence in device_evidence
    }

    every_selected_device_proven = (
        observed == selected
        and len(
            device_evidence
        ) == len(
            request.physical_device_ids
        )
        and all(
            evidence.status == "proven"
            for evidence in device_evidence
        )
    )

    if every_selected_device_proven:
        return VulkanMultiDevicePhysicalActivityEvidence(
            request=request,
            window_id=window_id,
            status="proven",
            device_evidence=device_evidence,
        )

    return VulkanMultiDevicePhysicalActivityEvidence(
        request=request,
        window_id=window_id,
        status="not_proven",
        device_evidence=device_evidence,
        reason=(
            "Inference-window execution activity has not "
            "been proven for every selected physical "
            "Vulkan device."
        ),
    )
