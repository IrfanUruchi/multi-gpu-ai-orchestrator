from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    model_validator,
)

from backend.runtime_binding.vulkan_domain_membership import (
    VulkanDomainMembershipEvidence,
)


# VULKAN_RUNTIME_MANAGED_LAYER_SEMANTICS_V2_5C2C1
#
# This contract describes the ONLY initial multi-device Vulkan
# execution semantics MGAI is willing to represent:
#
#     split mode: layer
#     fit:        on
#     tensor split: absent
#
# It deliberately does NOT prove that inference has executed.
#
# Runtime execution proof, activation, production orchestration,
# custom split geometry, and planner enablement remain separate
# later milestones.


VulkanLayerSemanticsMethod = Literal[
    "runtime_managed_layer"
]


class VulkanRuntimeManagedLayerSemantics(
    BaseModel
):
    """
    Pure policy contract for one confirmed multi-device Vulkan
    runtime domain.

    physical_device_ids and runtime_device_names are separate
    namespaces.

    Equal cardinality does NOT establish positional identity.
    """

    method: VulkanLayerSemanticsMethod = (
        "runtime_managed_layer"
    )

    runtime_id: Literal[
        "llamacpp-vulkan"
    ] = "llamacpp-vulkan"

    backend: Literal[
        "vulkan"
    ] = "vulkan"

    split_mode: Literal[
        "layer"
    ] = "layer"

    fit: Literal[
        "on"
    ] = "on"

    # C2C1 does not allow MGAI-controlled split proportions.
    tensor_split: None = None

    membership: VulkanDomainMembershipEvidence

    @model_validator(
        mode="after"
    )
    def validate_semantics(
        self,
    ) -> "VulkanRuntimeManagedLayerSemantics":
        membership = self.membership

        if membership.status != "confirmed":
            raise ValueError(
                "runtime-managed Vulkan layer semantics "
                "require confirmed domain membership"
            )

        if membership.method != (
            "isolated_correlations_plus_combined_probe"
        ):
            raise ValueError(
                "runtime-managed Vulkan layer semantics "
                "require the frozen C2A2 membership method"
            )

        physical_ids = (
            membership.physical_device_ids
        )

        runtime_names = (
            membership.combined_runtime_device_names
        )

        if len(physical_ids) < 2:
            raise ValueError(
                "runtime-managed Vulkan layer semantics "
                "require at least two physical devices"
            )

        if len(runtime_names) != len(
            physical_ids
        ):
            raise ValueError(
                "combined Vulkan runtime cardinality must "
                "match physical-domain cardinality"
            )

        return self

    @property
    def physical_device_ids(
        self,
    ) -> list[str]:
        return list(
            self.membership.physical_device_ids
        )

    @property
    def container_device_paths(
        self,
    ) -> list[str]:
        return list(
            self.membership.container_device_paths
        )

    @property
    def runtime_device_names(
        self,
    ) -> list[str]:
        return list(
            self.membership
            .combined_runtime_device_names
        )


def derive_vulkan_runtime_managed_layer_semantics(
    *,
    membership: VulkanDomainMembershipEvidence,
) -> VulkanRuntimeManagedLayerSemantics | None:
    """
    Derive C2C1 semantics from already-confirmed C2A2 evidence.

    This function does NOT:

    - execute llama.cpp
    - authorize production activation
    - choose physical devices
    - infer physical/runtime positional identity
    - emit tensor_split
    - enable planner/projection support
    """

    if membership.status != "confirmed":
        return None

    if membership.method != (
        "isolated_correlations_plus_combined_probe"
    ):
        return None

    if len(
        membership.physical_device_ids
    ) < 2:
        return None

    if len(
        membership.combined_runtime_device_names
    ) != len(
        membership.physical_device_ids
    ):
        return None

    return VulkanRuntimeManagedLayerSemantics(
        membership=membership,
    )
