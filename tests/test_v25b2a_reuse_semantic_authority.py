from __future__ import annotations

from backend.runtime_selection.reuse_authority import (
    classify_production_runtime,
    evaluate_active_reuse_semantics,
    infer_persisted_execution_mode,
)


GPU_A = "GPU-A"
GPU_B = "GPU-B"


def evaluate(
    *,
    runtime_id: str = "llamacpp-cuda",
    mode: str = "single_gpu",
    gpus: list[str] | None = None,
    split: object = None,
    target: str = "auto",
    gpu_mode: str = "auto",
    requested_gpus: list[str] | None = None,
    requested_split: list[float] | None = None,
    gpu_layers: object = None,
    block_count: int | None = None,
):
    if gpus is None:
        gpus = [
            GPU_A,
        ]

    if split is None:
        split = [
            1.0,
        ]

    return evaluate_active_reuse_semantics(
        runtime_id=runtime_id,
        persisted_execution_mode=mode,
        gpu_devices=gpus,
        stored_tensor_split=split,
        request_execution_target=target,
        request_gpu_mode=gpu_mode,
        request_gpu_device_ids=(
            requested_gpus
        ),
        request_tensor_split=(
            requested_split
        ),
        gpu_layers=gpu_layers,
        model_block_count=block_count,
    )


def test_classifies_cuda_as_authorized_accelerator(
) -> None:
    assert (
        classify_production_runtime(
            "llamacpp-cuda"
        )
        == "accelerator"
    )


def test_classifies_cpu_as_authorized_cpu(
) -> None:
    assert (
        classify_production_runtime(
            "llamacpp-cpu"
        )
        == "cpu"
    )


def test_vulkan_is_authorized_while_rocm_and_intel_remain_staged(
) -> None:
    assert (
        classify_production_runtime(
            "llamacpp-vulkan"
        )
        == "accelerator"
    )

    for runtime_id in (
        "llamacpp-rocm",
        "llamacpp-intel",
    ):
        assert (
            classify_production_runtime(
                runtime_id
            )
            is None
        )


def test_unknown_runtime_is_not_authorized(
) -> None:
    assert (
        classify_production_runtime(
            "mystery-runtime"
        )
        is None
    )


def test_auto_cuda_contract_is_compatible(
) -> None:
    result = evaluate()

    assert result.compatible is True
    assert result.code == "compatible"
    assert (
        result.runtime_class
        == "accelerator"
    )


def test_auto_cpu_contract_is_compatible(
) -> None:
    result = evaluate(
        runtime_id="llamacpp-cpu",
        mode="cpu_only",
        gpus=[],
        split=[],
    )

    assert result.compatible is True
    assert result.runtime_class == "cpu"


def test_cpu_only_rejects_cuda(
) -> None:
    result = evaluate(
        target="cpu_only",
    )

    assert result.compatible is False
    assert (
        result.code
        == "execution_target_mismatch"
    )


def test_gpu_only_rejects_hybrid_cuda(
) -> None:
    result = evaluate(
        mode="hybrid_cpu_offload",
        target="gpu_only",
    )

    assert result.compatible is False
    assert (
        result.code
        == "execution_target_mismatch"
    )


def test_hybrid_requires_hybrid_accelerator_contract(
) -> None:
    good = evaluate(
        mode="hybrid_cpu_offload",
        target="hybrid",
    )

    bad = evaluate(
        mode="single_gpu",
        target="hybrid",
    )

    assert good.compatible is True
    assert bad.compatible is False


def test_single_gpu_mode_requires_exactly_one_accelerator_device(
) -> None:
    good = evaluate(
        gpu_mode="single",
    )

    bad = evaluate(
        gpus=[
            GPU_A,
            GPU_B,
        ],
        split=[
            0.5,
            0.5,
        ],
        mode="heterogeneous_sharding",
        gpu_mode="single",
    )

    assert good.compatible is True
    assert bad.compatible is False
    assert bad.code == "gpu_mode_mismatch"


def test_multi_gpu_mode_requires_at_least_two_devices(
) -> None:
    good = evaluate(
        gpus=[
            GPU_A,
            GPU_B,
        ],
        split=[
            0.6,
            0.4,
        ],
        mode="heterogeneous_sharding",
        gpu_mode="multi",
    )

    bad = evaluate(
        gpu_mode="multi",
    )

    assert good.compatible is True
    assert bad.compatible is False
    assert bad.code == "gpu_mode_mismatch"


def test_explicit_device_identity_is_order_sensitive(
) -> None:
    result = evaluate(
        gpus=[
            GPU_A,
            GPU_B,
        ],
        split=[
            0.6,
            0.4,
        ],
        mode="heterogeneous_sharding",
        requested_gpus=[
            GPU_B,
            GPU_A,
        ],
    )

    assert result.compatible is False
    assert (
        result.code
        == "explicit_device_mismatch"
    )


def test_tensor_split_comparison_is_normalized(
) -> None:
    result = evaluate(
        gpus=[
            GPU_A,
            GPU_B,
        ],
        split=[
            0.6,
            0.4,
        ],
        mode="heterogeneous_sharding",
        requested_split=[
            6.0,
            4.0,
        ],
    )

    assert result.compatible is True


def test_tensor_split_mismatch_is_rejected(
) -> None:
    result = evaluate(
        gpus=[
            GPU_A,
            GPU_B,
        ],
        split=[
            0.6,
            0.4,
        ],
        mode="heterogeneous_sharding",
        requested_split=[
            0.7,
            0.3,
        ],
    )

    assert result.compatible is False
    assert (
        result.code
        == "tensor_split_mismatch"
    )


def test_cpu_geometry_must_remain_empty(
) -> None:
    result = evaluate(
        runtime_id="llamacpp-cpu",
        mode="cpu_only",
        gpus=[
            GPU_A,
        ],
        split=[],
    )

    assert result.compatible is False
    assert result.code == "cpu_geometry_invalid"


def test_accelerator_geometry_requires_one_split_per_device(
) -> None:
    result = evaluate(
        gpus=[
            GPU_A,
            GPU_B,
        ],
        split=[
            1.0,
        ],
        mode="heterogeneous_sharding",
    )

    assert result.compatible is False
    assert (
        result.code
        == "accelerator_geometry_invalid"
    )


def test_valid_vulkan_metadata_is_now_authorized_for_reuse(
) -> None:
    result = evaluate(
        runtime_id="llamacpp-vulkan",
        mode="single_gpu",
    )

    assert result.compatible is True

    assert result.code == (
        "compatible"
    )

    assert result.runtime_class == (
        "accelerator"
    )

    assert result.execution_mode == (
        "single_gpu"
    )


def test_mode_inference_preserves_legacy_cuda_behavior(
) -> None:
    single = infer_persisted_execution_mode(
        runtime_id="llamacpp-cuda",
        persisted_execution_mode=None,
        gpu_devices=[
            GPU_A,
        ],
    )

    multi = infer_persisted_execution_mode(
        runtime_id="llamacpp-cuda",
        persisted_execution_mode=None,
        gpu_devices=[
            GPU_A,
            GPU_B,
        ],
    )

    hybrid = infer_persisted_execution_mode(
        runtime_id="llamacpp-cuda",
        persisted_execution_mode=None,
        gpu_devices=[
            GPU_A,
            GPU_B,
        ],
        gpu_layers=36,
        model_block_count=40,
    )

    cpu = infer_persisted_execution_mode(
        runtime_id="llamacpp-cpu",
        persisted_execution_mode=None,
        gpu_devices=[],
    )

    assert single == "single_gpu"

    assert (
        multi
        == "heterogeneous_sharding"
    )

    assert (
        hybrid
        == "hybrid_cpu_offload"
    )

    assert cpu == "cpu_only"
