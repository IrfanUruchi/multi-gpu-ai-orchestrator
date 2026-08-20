from __future__ import annotations

from backend.runtime_binding.models import (
    RuntimeBindingPlan,
)
from backend.runtime_binding.physical_runtime_correlation import (
    PhysicalRuntimeCorrelationEvidence,
)


# VULKAN_RUNTIME_BINDING_FROM_CORRELATION_V2_4D4D4A1
#
# This module is the ONLY initial seam allowed to translate a
# physical/runtime Vulkan correlation into RuntimeBindingPlan.
#
# Critical rule:
#
#   physical_device_id alone is NOT sufficient.
#
# A validated D4D3B3 correlated evidence object is required.
#
# This module:
#
# - does not discover hardware
# - does not run a runtime probe
# - does not choose a runtime
# - does not decide Runtime-Pack compatibility/readiness
# - does not execute Docker
# - does not alter planner placement
#
# It only translates already-proven identity evidence into
# the generic runtime-binding contract.


def derive_vulkan_runtime_binding_from_correlation(
    *,
    correlation: PhysicalRuntimeCorrelationEvidence,
) -> RuntimeBindingPlan | None:
    """
    Derive one single-GPU llama.cpp Vulkan binding from
    already-proven physical/runtime correlation evidence.

    The returned binding uses two independent coordinates:

        container_device_paths:
            Docker-visible Linux device node.

        runtime_device_names:
            llama.cpp runtime-local selector.

    No ordinal relationship between those values is assumed.
    """

    if correlation.status != "correlated":
        return None

    if correlation.method != "isolated_device_probe":
        return None

    if (
        correlation.runtime_id
        != "llamacpp-vulkan"
    ):
        return None

    if correlation.backend != "vulkan":
        return None

    physical_device_id = (
        correlation.physical_device_id
        .strip()
    )

    isolated_device_path = (
        correlation.isolated_device_path
        .strip()
    )

    runtime_device_name = (
        str(
            correlation.runtime_device_name
            or ""
        )
        .strip()
    )

    if not physical_device_id:
        return None

    if not isolated_device_path:
        return None

    if not runtime_device_name:
        return None

    # D4D4A1 is intentionally one physical accelerator only.
    #
    # Multi-device Vulkan requires a later milestone that
    # proves each physical/runtime relationship independently
    # and then constructs one ordered backend-local domain.
    return RuntimeBindingPlan(
        runtime_id="llamacpp-vulkan",
        backend="vulkan",
        physical_device_ids=[
            physical_device_id,
        ],
        # Vulkan does not use Docker's NVIDIA --gpus
        # DeviceRequest mechanism.
        docker_gpu_device_ids=[],
        # Exact independently resolved DRM access evidence.
        container_device_paths=[
            isolated_device_path,
        ],
        # No CUDA/ROCm/SYCL environment is invented.
        environment={},
        # Exact runtime-local identity proven by the isolated
        # D4D3 probe.
        runtime_device_names=[
            runtime_device_name,
        ],
    )
