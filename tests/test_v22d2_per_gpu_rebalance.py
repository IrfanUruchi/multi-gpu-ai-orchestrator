from __future__ import annotations

from types import SimpleNamespace

from backend.launch.calibration import (
    LlamaCppPlacementCalibrator,
    compute_permanent_rebalance_split,
)
from backend.launch.models import (
    ExecutionMode,
)


def test_rebalance_moves_one_layer_equivalent(
) -> None:
    result = (
        compute_permanent_rebalance_split(
            gpu_devices=[
                "gpu-5060",
                "gpu-3050",
            ],
            current_tensor_split=[
                0.561996,
                0.438004,
            ],
            current_gpu_layers=36,
            offload_units=41,
            estimated_model_mb=11561,
            free_vram_mb={
                "gpu-5060": 620,
                "gpu-3050": 1000,
            },
            hard_targets_mb={
                "gpu-5060": 652,
                "gpu-3050": 512,
            },
        )
    )

    assert result == [
        0.534218,
        0.465782,
    ]


def test_rebalance_requires_real_receiver_spare(
) -> None:
    result = (
        compute_permanent_rebalance_split(
            gpu_devices=[
                "gpu-5060",
                "gpu-3050",
            ],
            current_tensor_split=[
                0.561996,
                0.438004,
            ],
            current_gpu_layers=36,
            offload_units=41,
            estimated_model_mb=11561,
            free_vram_mb={
                "gpu-5060": 620,
                "gpu-3050": 500,
            },
            hard_targets_mb={
                "gpu-5060": 652,
                "gpu-3050": 512,
            },
        )
    )

    # Both GPUs are below hard reserve, so redistribution
    # cannot create memory from nowhere. D1 must handle it.
    assert result is None


def test_rebalance_can_move_multiple_layer_equivalents(
) -> None:
    result = (
        compute_permanent_rebalance_split(
            gpu_devices=[
                "gpu-a",
                "gpu-b",
            ],
            current_tensor_split=[
                0.561996,
                0.438004,
            ],
            current_gpu_layers=36,
            offload_units=41,
            estimated_model_mb=11561,
            free_vram_mb={
                "gpu-a": 52,
                "gpu-b": 1512,
            },
            hard_targets_mb={
                "gpu-a": 652,
                "gpu-b": 512,
            },
        )
    )

    # ~282 MiB/unit. 600 MiB deficit needs 3 moves and
    # the receiver has enough hard-reserve spare for 3.
    assert result == [
        0.478663,
        0.521337,
    ]


class FakeAllocation(
    SimpleNamespace
):
    def model_copy(
        self,
        *,
        update,
    ):
        values = vars(self).copy()
        values.update(update)

        return FakeAllocation(
            **values
        )


class FakePlan(
    SimpleNamespace
):
    def model_copy(
        self,
        *,
        update,
    ):
        values = vars(self).copy()
        values.update(update)

        return FakePlan(
            **values
        )


def base_plan(
    *,
    recovery_attempts: int = 0,
    custom_tensor_split: bool = False,
    execution_mode=(
        ExecutionMode.
        HYBRID_CPU_OFFLOAD
    ),
):
    return FakePlan(
        runtime_id="llamacpp-cuda",
        gpu_devices=[
            "gpu-5060",
            "gpu-3050",
        ],
        execution_mode=
            execution_mode,
        custom_tensor_split=
            custom_tensor_split,
        gpu_layers=36,
        offload_units=41,
        estimated_model_mb=11561,
        tensor_split=[
            0.561996,
            0.438004,
        ],
        selected_gpus=[
            FakeAllocation(
                tensor_share=0.561996,
            ),
            FakeAllocation(
                tensor_share=0.438004,
            ),
        ],
        context_length=4096,
        recovery_attempts=
            recovery_attempts,
        calibration_profile_fingerprint=
            "placement-v2:test",
        reason="base",
    )


def rebalance_verification():
    return {
        "status": "unsafe",
        "free_vram_mb": {
            "gpu-5060": 620,
            "gpu-3050": 1000,
        },
        "hard_targets_mb": {
            "gpu-5060": 652,
            "gpu-3050": 512,
        },
    }


def both_short_verification():
    return {
        "status": "unsafe",
        "free_vram_mb": {
            "gpu-5060": 620,
            "gpu-3050": 500,
        },
        "hard_targets_mb": {
            "gpu-5060": 652,
            "gpu-3050": 512,
        },
    }


def test_d2_builder_preserves_gpu_layers_and_changes_split(
) -> None:
    calibrator = (
        LlamaCppPlacementCalibrator()
    )

    result = (
        calibrator.
        build_permanent_rebalance_plan(
            base_plan(),
            rebalance_verification(),
        )
    )

    assert result.gpu_layers == 36
    assert result.offload_units == 41

    assert result.tensor_split == [
        0.534218,
        0.465782,
    ]

    assert (
        result.selected_gpus[0].
        tensor_share
        == 0.534218
    )

    assert (
        result.selected_gpus[1].
        tensor_share
        == 0.465782
    )

    assert result.recovery_attempts == 1

    assert (
        result.calibration_source
        == "permanent_rebalance"
    )

    assert (
        result.
        calibration_profile_fingerprint
        is None
    )

    assert "--gpu-layers" in (
        result.runtime_args
    )

    index = result.runtime_args.index(
        "--gpu-layers"
    )

    assert (
        result.runtime_args[
            index + 1
        ]
        == "36"
    )


def test_no_rebalance_falls_directly_back_to_d1(
) -> None:
    calibrator = (
        LlamaCppPlacementCalibrator()
    )

    result = (
        calibrator.
        build_next_permanent_recovery_plan(
            base_plan(),
            both_short_verification(),
        )
    )

    assert (
        result.calibration_source
        == "permanent_recovery"
    )

    assert result.gpu_layers == 35

    assert result.tensor_split == [
        0.561996,
        0.438004,
    ]

    assert result.recovery_attempts == 1


def test_second_attempt_falls_back_to_d1_after_rebalance(
) -> None:
    calibrator = (
        LlamaCppPlacementCalibrator()
    )

    # Even if another receiver opportunity exists, D2 is
    # deliberately a one-shot first strategy.
    result = (
        calibrator.
        build_next_permanent_recovery_plan(
            base_plan(
                recovery_attempts=1
            ),
            rebalance_verification(),
        )
    )

    assert (
        result.calibration_source
        == "permanent_recovery"
    )

    assert result.gpu_layers == 35
    assert result.recovery_attempts == 2


def test_d2_respects_custom_split_and_gpu_only_authority(
) -> None:
    calibrator = (
        LlamaCppPlacementCalibrator()
    )

    assert (
        calibrator.
        can_rebalance_permanent(
            base_plan(
                custom_tensor_split=True
            ),
            rebalance_verification(),
        )
        is False
    )

    assert (
        calibrator.
        can_rebalance_permanent(
            base_plan(
                execution_mode=(
                    ExecutionMode.
                    HETEROGENEOUS_SHARDING
                )
            ),
            rebalance_verification(),
        )
        is False
    )
