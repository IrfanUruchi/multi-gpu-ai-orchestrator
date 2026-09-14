from __future__ import annotations

from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
)


# CUDA_BINDING_V2_3A5_1_TESTS


def instance(
    *,
    gpu_devices: list[str],
    fit_target_mb: list[int],
    tensor_split: list[float],
    runtime_id: str = "llamacpp-cuda",
) -> RuntimeInstance:
    return RuntimeInstance.model_construct(
        instance_id="inst_test",
        runtime_id=runtime_id,
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-test",
        host_port=8091,
        gpu_devices=gpu_devices,
        tensor_split=tensor_split,
        context_size=2048,
        fit_target_mb=fit_target_mb,
        placement_authority=(
            RuntimePlacementAuthority.RUNTIME_FIT
        ),
        gpu_layers=None,
        offload_units=None,
        image=None,
        planner_id="registry-auto-v2",
    )


def test_single_gpu_uuid_becomes_cuda_visibility_boundary(
    tmp_path,
) -> None:
    value = instance(
        gpu_devices=[
            "GPU-3050"
        ],
        fit_target_mb=[
            512
        ],
        tensor_split=[
            1.0
        ],
    )

    spec = build_llamacpp_container_spec(
        value,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert spec.gpu_devices == (
        "GPU-3050",
    )

    assert spec.environment == (
        "CUDA_VISIBLE_DEVICES=GPU-3050",
    )

    index = spec.command.index(
        "--device"
    )

    assert (
        spec.command[index + 1]
        == "CUDA0"
    )


def test_multi_gpu_uuid_order_defines_cuda_ordinal_order(
    tmp_path,
) -> None:
    value = instance(
        gpu_devices=[
            "GPU-3050",
            "GPU-5060",
        ],
        fit_target_mb=[
            512,
            652,
        ],
        tensor_split=[
            0.4,
            0.6,
        ],
    )

    spec = build_llamacpp_container_spec(
        value,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert spec.environment == (
        (
            "CUDA_VISIBLE_DEVICES="
            "GPU-3050,GPU-5060"
        ),
    )

    index = spec.command.index(
        "--device"
    )

    assert (
        spec.command[index + 1]
        == "CUDA0,CUDA1"
    )


def test_cpu_runtime_has_no_cuda_visibility_environment(
    tmp_path,
) -> None:
    value = instance(
        gpu_devices=[],
        fit_target_mb=[],
        tensor_split=[],
        runtime_id="llamacpp-cpu",
    )

    spec = build_llamacpp_container_spec(
        value,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert spec.gpu_devices == ()
    assert spec.environment == ()

    assert (
        "--device"
        not in spec.command
    )
