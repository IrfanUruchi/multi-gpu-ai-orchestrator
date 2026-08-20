from __future__ import annotations

from backend.runtime_binding.models import (
    RuntimeBindingPlan,
)
from backend.runtime_binding.vulkan_domain_membership import (
    VulkanDomainMembershipEvidence,
)


# VULKAN_MULTI_DEVICE_DOMAIN_BINDING_V2_5C2B1
#
# Translate already-confirmed set-level Vulkan-domain membership
# into the frozen RuntimeBindingPlan contract.
#
# Critical semantic boundary:
#
# physical_device_ids and container_device_paths describe the
# planner-selected physical-access domain.
#
# runtime_device_names describe the independently observed
# combined llama.cpp runtime namespace.
#
# Equal cardinality does NOT imply element-wise identity.
#
# This module MUST NOT infer:
#
#   physical_device_ids[i] == runtime_device_names[i]
#
# No ordinal zipping is performed here.


def derive_vulkan_runtime_binding_from_domain_membership(
    *,
    membership: VulkanDomainMembershipEvidence,
) -> RuntimeBindingPlan | None:
    if membership.status != "confirmed":
        return None

    if membership.method != (
        "isolated_correlations_plus_combined_probe"
    ):
        return None

    observation = membership.observation
    request = observation.request

    if request.runtime_id != "llamacpp-vulkan":
        return None

    if request.backend != "vulkan":
        return None

    physical_device_ids = list(
        membership.physical_device_ids
    )

    container_device_paths = list(
        membership.container_device_paths
    )

    runtime_device_names = list(
        membership.combined_runtime_device_names
    )

    if len(physical_device_ids) < 2:
        return None

    if (
        len(container_device_paths)
        != len(physical_device_ids)
    ):
        return None

    if (
        len(runtime_device_names)
        != len(physical_device_ids)
    ):
        return None

    return RuntimeBindingPlan(
        runtime_id="llamacpp-vulkan",
        backend="vulkan",

        # Planner-selected physical domain order.
        physical_device_ids=physical_device_ids,

        # Vulkan never uses Docker's NVIDIA DeviceRequest.
        docker_gpu_device_ids=[],

        # Exact physical-access paths exposed to Docker.
        container_device_paths=container_device_paths,

        # No CUDA/ROCm/SYCL visibility environment invented.
        environment={},

        # Independently observed combined runtime namespace.
        #
        # This list is NOT zipped to physical_device_ids.
        runtime_device_names=runtime_device_names,
    )
