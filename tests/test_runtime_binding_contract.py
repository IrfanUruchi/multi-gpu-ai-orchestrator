from __future__ import annotations

import pytest
from pydantic import (
    ValidationError,
)

from backend.runtime_binding.models import (
    RuntimeBindingPlan,
)
from backend.runtime_binding.observational import (
    derive_current_runtime_binding,
)


# RUNTIME_BINDING_CONTRACT_V2_4D4B_TESTS


GPU_5060 = (
    "GPU-1c08f954-f4b9-1633-42e2-2fa869f82f1f"
)

GPU_3050 = (
    "GPU-dbd6ee2f-94da-1543-6f67-a7c6c24195da"
)


def test_cuda_binding_preserves_physical_order(
) -> None:
    binding = (
        derive_current_runtime_binding(
            runtime_id=(
                "llamacpp-cuda"
            ),
            backend="cuda",
            physical_device_ids=[
                GPU_3050,
                GPU_5060,
            ],
        )
    )

    assert binding is not None

    assert (
        binding.physical_device_ids
        == [
            GPU_3050,
            GPU_5060,
        ]
    )

    assert (
        binding.docker_gpu_device_ids
        == [
            GPU_3050,
            GPU_5060,
        ]
    )


def test_cuda_binding_reproduces_visible_devices(
) -> None:
    binding = (
        derive_current_runtime_binding(
            runtime_id=(
                "llamacpp-cuda"
            ),
            backend="cuda",
            physical_device_ids=[
                GPU_5060,
                GPU_3050,
            ],
        )
    )

    assert binding is not None

    assert (
        binding.environment[
            "CUDA_VISIBLE_DEVICES"
        ]
        == (
            f"{GPU_5060},"
            f"{GPU_3050}"
        )
    )


def test_cuda_binding_maps_to_logical_cuda_order(
) -> None:
    binding = (
        derive_current_runtime_binding(
            runtime_id=(
                "llamacpp-cuda"
            ),
            backend="cuda",
            physical_device_ids=[
                GPU_5060,
                GPU_3050,
            ],
        )
    )

    assert binding is not None

    assert (
        binding.runtime_device_names
        == [
            "CUDA0",
            "CUDA1",
        ]
    )


def test_cpu_binding_contains_no_accelerator_binding(
) -> None:
    binding = (
        derive_current_runtime_binding(
            runtime_id=(
                "llamacpp-cpu"
            ),
            backend="cpu",
            physical_device_ids=[],
        )
    )

    assert binding is not None

    assert (
        binding.physical_device_ids
        == []
    )

    assert (
        binding.docker_gpu_device_ids
        == []
    )

    assert (
        binding.container_device_paths
        == []
    )

    assert (
        binding.runtime_device_names
        == []
    )


def test_staged_backends_have_no_invented_binding(
) -> None:
    for runtime_id, backend in (
        (
            "llamacpp-rocm",
            "rocm",
        ),
        (
            "llamacpp-intel",
            "sycl",
        ),
        (
            "llamacpp-vulkan",
            "vulkan",
        ),
    ):
        assert (
            derive_current_runtime_binding(
                runtime_id=runtime_id,
                backend=backend,
                physical_device_ids=[
                    "synthetic-device"
                ],
            )
            is None
        )


def test_accelerator_binding_requires_physical_devices(
) -> None:
    with pytest.raises(
        ValidationError
    ):
        RuntimeBindingPlan(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
        )


def test_runtime_device_names_must_match_physical_count(
) -> None:
    with pytest.raises(
        ValidationError
    ):
        RuntimeBindingPlan(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            physical_device_ids=[
                "gpu-a",
                "gpu-b",
            ],
            runtime_device_names=[
                "Vulkan0"
            ],
        )


def test_container_device_paths_must_be_real_dev_paths(
) -> None:
    with pytest.raises(
        ValidationError
    ):
        RuntimeBindingPlan(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            physical_device_ids=[
                "gpu-a"
            ],
            container_device_paths=[
                "dev/dri/renderD128"
            ],
        )


def test_duplicate_physical_identity_is_rejected(
) -> None:
    with pytest.raises(
        ValidationError
    ):
        RuntimeBindingPlan(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            physical_device_ids=[
                "gpu-a",
                "gpu-a",
            ],
        )
