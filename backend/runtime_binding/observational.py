from __future__ import annotations

from backend.execution.models import (
    ExecutionBackend,
)
from backend.runtime_binding.models import (
    RuntimeBindingPlan,
)


# RUNTIME_BINDING_OBSERVATIONAL_V2_4D4B
#
# This helper describes binding behavior that ALREADY exists.
#
# It is intentionally not consumed by production execution
# yet. D4C may route the frozen CUDA adapter through this
# contract only after exact parity has been proven.


def derive_current_runtime_binding(
    *,
    runtime_id: str,
    backend: ExecutionBackend,
    physical_device_ids: list[str],
) -> RuntimeBindingPlan | None:
    normalized_runtime = (
        str(runtime_id or "")
        .strip()
    )

    devices = [
        str(device_id)
        .strip()
        for device_id
        in physical_device_ids
        if str(
            device_id
        ).strip()
    ]

    if (
        normalized_runtime
        == "llamacpp-cuda"
        and backend
        == "cuda"
    ):
        visible = ",".join(
            devices
        )

        return RuntimeBindingPlan(
            runtime_id=(
                normalized_runtime
            ),
            backend="cuda",
            physical_device_ids=(
                devices
            ),
            docker_gpu_device_ids=(
                devices
            ),
            container_device_paths=[],
            environment={
                "CUDA_VISIBLE_DEVICES":
                    visible,
            },
            runtime_device_names=[
                f"CUDA{index}"
                for index in range(
                    len(devices)
                )
            ],
        )

    if (
        normalized_runtime
        == "llamacpp-cpu"
        and backend
        == "cpu"
    ):
        return RuntimeBindingPlan(
            runtime_id=(
                normalized_runtime
            ),
            backend="cpu",
        )

    # D4B must not invent bindings for staged backends.
    #
    # ROCm / SYCL / Vulkan remain unimplemented until
    # adapter-specific device evidence exists.
    return None
