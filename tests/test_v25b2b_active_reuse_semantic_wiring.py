from __future__ import annotations

from types import SimpleNamespace

import backend.launch.planner as planner_module

from backend.launch.models import (
    LaunchRequest,
)
from backend.launch.planner import (
    RegistryLaunchPlanner,
)


GPU_A = "GPU-A"
GPU_B = "GPU-B"


def model(
    *,
    block_count: int = 40,
):
    return SimpleNamespace(
        block_count=block_count,
    )


def instance(
    *,
    runtime_id: str = "llamacpp-cuda",
    mode: str | None = "single_gpu",
    gpus: list[str] | None = None,
    split: list[float] | None = None,
    context_size: int = 4096,
    host_port: int = 8091,
):
    if gpus is None:
        gpus = [
            GPU_A,
        ]

    if split is None:
        split = [
            1.0,
        ]

    value = {
        "runtime_id":
            runtime_id,
        "context_size":
            context_size,
        "host_port":
            host_port,
        "gpu_devices":
            gpus,
        "tensor_split":
            split,
        "gpu_layers":
            None,
    }

    if mode is not None:
        value[
            "metadata"
        ] = {
            "execution_mode":
                mode,
        }

    return value


def compatible(
    value: dict,
    request: LaunchRequest,
) -> bool:
    return (
        RegistryLaunchPlanner.
        _active_reuse_compatible(
            value,
            model=model(),
            request=request,
            context_length=4096,
        )
    )


def test_planner_delegates_semantics_to_frozen_b2a(
    monkeypatch,
) -> None:
    captured = {}

    def fake(
        **kwargs,
    ):
        captured.update(
            kwargs
        )

        return SimpleNamespace(
            compatible=True,
        )

    monkeypatch.setattr(
        planner_module,
        "evaluate_active_reuse_semantics",
        fake,
    )

    value = instance()

    request = LaunchRequest(
        model_id="mdl_test",
        gpu_device_ids=[
            GPU_A,
        ],
        tensor_split=[
            1.0,
        ],
    )

    assert compatible(
        value,
        request,
    ) is True

    assert (
        captured[
            "runtime_id"
        ]
        == "llamacpp-cuda"
    )

    assert (
        captured[
            "persisted_execution_mode"
        ]
        == "single_gpu"
    )

    assert captured[
        "gpu_devices"
    ] == [
        GPU_A,
    ]

    assert captured[
        "stored_tensor_split"
    ] == [
        1.0,
    ]

    assert captured[
        "request_gpu_device_ids"
    ] == [
        GPU_A,
    ]

    assert captured[
        "request_tensor_split"
    ] == [
        1.0,
    ]

    assert (
        captured[
            "model_block_count"
        ]
        == 40
    )


def test_existing_cuda_auto_reuse_stays_compatible(
) -> None:
    assert compatible(
        instance(),
        LaunchRequest(
            model_id="mdl_test",
        ),
    ) is True


def test_legacy_cuda_without_persisted_mode_still_infers_single_gpu(
) -> None:
    assert compatible(
        instance(
            mode=None,
        ),
        LaunchRequest(
            model_id="mdl_test",
        ),
    ) is True


def test_existing_cpu_auto_reuse_stays_compatible(
) -> None:
    assert compatible(
        instance(
            runtime_id="llamacpp-cpu",
            mode="cpu_only",
            gpus=[],
            split=[],
        ),
        LaunchRequest(
            model_id="mdl_test",
        ),
    ) is True


def test_cpu_only_still_rejects_cuda_reuse(
) -> None:
    assert compatible(
        instance(),
        LaunchRequest(
            model_id="mdl_test",
            execution_target="cpu_only",
        ),
    ) is False


def test_explicit_ordered_gpu_identity_remains_immutable(
) -> None:
    assert compatible(
        instance(
            mode="heterogeneous_sharding",
            gpus=[
                GPU_A,
                GPU_B,
            ],
            split=[
                0.6,
                0.4,
            ],
        ),
        LaunchRequest(
            model_id="mdl_test",
            gpu_device_ids=[
                GPU_B,
                GPU_A,
            ],
        ),
    ) is False


def test_explicit_tensor_geometry_remains_immutable(
) -> None:
    assert compatible(
        instance(
            mode="heterogeneous_sharding",
            gpus=[
                GPU_A,
                GPU_B,
            ],
            split=[
                0.6,
                0.4,
            ],
        ),
        LaunchRequest(
            model_id="mdl_test",
            tensor_split=[
                0.7,
                0.3,
            ],
        ),
    ) is False


def test_auto_valid_vulkan_contract_is_reusable_after_b1_authorization(
) -> None:
    # B5A intentionally advances the old B2B boundary.
    #
    # Vulkan is now production-authorized by B1, while its
    # persisted device and tensor geometry remains subject to
    # the frozen B2A semantic checks.
    assert compatible(
        instance(
            runtime_id="llamacpp-vulkan",
            mode="single_gpu",
            gpus=[
                GPU_A,
            ],
            split=[
                1.0,
            ],
        ),
        LaunchRequest(
            model_id="mdl_test",
            execution_target="auto",
            gpu_mode="auto",
        ),
    ) is True
