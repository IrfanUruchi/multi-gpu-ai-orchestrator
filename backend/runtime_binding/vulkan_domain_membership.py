from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    model_validator,
)

from backend.runtime_binding.physical_runtime_correlation import (
    PhysicalRuntimeCorrelationEvidence,
)
from backend.runtime_binding.vulkan_domain_probe import (
    VulkanDomainProbeObservation,
)


# VULKAN_MULTI_DEVICE_DOMAIN_MEMBERSHIP_V2_5C2A2
#
# C2A2 certifies set-level Vulkan-domain membership.
#
# Inputs:
#
# - independently proven single-device correlations
# - one combined-domain observation using the exact same
#   physical-access members and Runtime Pack image
#
# Strong boundary:
#
# This contract may prove:
#
#   {physical A, physical B}
#       -> one observed Vulkan runtime domain
#
# It MUST NOT infer:
#
#   physical A == Vulkan0
#   physical B == Vulkan1
#
# Runtime-local enumeration remains an independent namespace.


VulkanDomainMembershipStatus = Literal[
    "confirmed",
    "not_confirmed",
]


VulkanDomainMembershipMethod = Literal[
    "isolated_correlations_plus_combined_probe",
]


def _membership_failure_reason(
    *,
    correlations: list[
        PhysicalRuntimeCorrelationEvidence
    ],
    observation: VulkanDomainProbeObservation,
) -> str | None:
    request = observation.request
    selected = request.physical_accesses

    if len(correlations) != len(selected):
        return (
            "Correlation count does not match selected "
            "physical-device count."
        )

    if any(
        correlation.status != "correlated"
        for correlation
        in correlations
    ):
        return (
            "Every Vulkan domain member requires a "
            "successful isolated physical/runtime correlation."
        )

    physical_ids = [
        correlation.physical_device_id
        for correlation
        in correlations
    ]

    if len(physical_ids) != len(set(physical_ids)):
        return (
            "Domain correlations contain duplicate "
            "physical device IDs."
        )

    paths = [
        correlation.isolated_device_path
        for correlation
        in correlations
    ]

    if len(paths) != len(set(paths)):
        return (
            "Domain correlations contain duplicate "
            "isolated device paths."
        )

    selected_by_id = {
        access.physical_device_id: access
        for access
        in selected
    }

    for correlation in correlations:
        if correlation.runtime_id != request.runtime_id:
            return (
                "Correlation runtime ID does not match "
                "the combined Vulkan probe."
            )

        if correlation.backend != request.backend:
            return (
                "Correlation backend does not match "
                "the combined Vulkan probe."
            )

        if (
            correlation
            .isolated_probe
            .request
            .image
            != request.image
        ):
            return (
                "Correlation Runtime Pack image does not "
                "match the combined Vulkan probe image."
            )

        selected_access = selected_by_id.get(
            correlation.physical_device_id
        )

        if selected_access is None:
            return (
                "Correlation physical device is not a "
                "member of the combined Vulkan probe."
            )

        if (
            correlation.physical_access.model_dump(
                mode="json"
            )
            != selected_access.model_dump(
                mode="json"
            )
        ):
            return (
                "Correlation physical-access evidence does "
                "not exactly match the combined probe member."
            )

        if (
            correlation.isolated_device_path
            != selected_access.container_device_paths[0]
        ):
            return (
                "Correlation device path does not match "
                "the combined probe member path."
            )

    if (
        len(
            observation.runtime_probe.devices
        )
        != len(selected)
    ):
        return (
            "Combined Vulkan runtime-device count does not "
            "match the independently correlated member count."
        )

    # Deliberately DO NOT compare isolated runtime-local names
    # against combined runtime-local names.
    #
    # Each isolated namespace may enumerate its sole device as
    # Vulkan0 while the combined namespace may use completely
    # different names/order.
    return None


class VulkanDomainMembershipEvidence(
    BaseModel
):
    status: VulkanDomainMembershipStatus

    method: VulkanDomainMembershipMethod = (
        "isolated_correlations_plus_combined_probe"
    )

    correlations: list[
        PhysicalRuntimeCorrelationEvidence
    ]

    observation: VulkanDomainProbeObservation

    reason: str | None = None

    @model_validator(
        mode="after"
    )
    def validate_membership_shape(
        self,
    ) -> "VulkanDomainMembershipEvidence":
        failure = _membership_failure_reason(
            correlations=self.correlations,
            observation=self.observation,
        )

        if self.status == "confirmed":
            if failure is not None:
                raise ValueError(
                    "confirmed Vulkan domain membership "
                    "does not satisfy the evidence contract: "
                    + failure
                )

            if self.reason is not None:
                raise ValueError(
                    "confirmed Vulkan domain membership "
                    "must not contain a failure reason"
                )

            return self

        if (
            self.reason is None
            or not self.reason.strip()
        ):
            raise ValueError(
                "not-confirmed Vulkan domain membership "
                "requires a reason"
            )

        if failure is None:
            raise ValueError(
                "not-confirmed Vulkan domain membership "
                "requires an actual evidence failure"
            )

        if self.reason.strip() != failure:
            raise ValueError(
                "not-confirmed Vulkan domain membership "
                "reason must match the derived evidence failure"
            )

        return self

    @property
    def physical_device_ids(
        self,
    ) -> tuple[str, ...]:
        return self.observation.request.physical_device_ids

    @property
    def container_device_paths(
        self,
    ) -> tuple[str, ...]:
        return (
            self.observation
            .request
            .container_device_paths
        )

    @property
    def combined_runtime_device_names(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            device.runtime_device_name
            for device
            in self.observation.runtime_probe.devices
        )


def derive_vulkan_domain_membership(
    *,
    correlations: list[
        PhysicalRuntimeCorrelationEvidence
    ],
    observation: VulkanDomainProbeObservation,
) -> VulkanDomainMembershipEvidence:
    failure = _membership_failure_reason(
        correlations=correlations,
        observation=observation,
    )

    if failure is not None:
        return VulkanDomainMembershipEvidence(
            status="not_confirmed",
            correlations=correlations,
            observation=observation,
            reason=failure,
        )

    return VulkanDomainMembershipEvidence(
        status="confirmed",
        correlations=correlations,
        observation=observation,
    )
