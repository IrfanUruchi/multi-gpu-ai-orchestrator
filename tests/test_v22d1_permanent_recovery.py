from __future__ import annotations

import asyncio

from types import SimpleNamespace

from backend.launch.calibration import (
    LlamaCppPlacementCalibrator,
    compute_permanent_recovery_layers,
    permanent_hard_deficit_mb,
)
from backend.launch.models import (
    ExecutionMode,
)
from backend.launch.service import (
    PlannerLaunchService,
)


def test_hard_deficit_uses_only_hard_reserve() -> None:
    deficit = permanent_hard_deficit_mb(
        free_vram_mb={
            "gpu-5060": 620,
            "gpu-3050": 500,
        },
        hard_targets_mb={
            "gpu-5060": 652,
            "gpu-3050": 512,
        },
    )

    assert deficit == 44


def test_recovery_reduces_at_least_one_layer() -> None:
    next_layers = (
        compute_permanent_recovery_layers(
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

    assert next_layers == 35


def test_larger_deficit_can_skip_multiple_layers() -> None:
    next_layers = (
        compute_permanent_recovery_layers(
            current_gpu_layers=36,
            offload_units=41,
            estimated_model_mb=11561,
            free_vram_mb={
                "gpu-5060": 350,
                "gpu-3050": 350,
            },
            hard_targets_mb={
                "gpu-5060": 652,
                "gpu-3050": 512,
            },
        )
    )

    assert next_layers < 35


def test_recovery_scope_is_mgai_hybrid_only() -> None:
    calibrator = (
        LlamaCppPlacementCalibrator()
    )

    base = {
        "runtime_id":
            "llamacpp-cuda",
        "gpu_devices":
            ["gpu-a", "gpu-b"],
        "gpu_layers":
            36,
        "offload_units":
            41,
    }

    eligible = SimpleNamespace(
        **base,
        execution_mode=(
            ExecutionMode.
            HYBRID_CPU_OFFLOAD
        ),
        custom_tensor_split=False,
    )

    assert (
        calibrator.
        can_recover_permanent(
            eligible
        )
        is True
    )

    custom = SimpleNamespace(
        **base,
        execution_mode=(
            ExecutionMode.
            HYBRID_CPU_OFFLOAD
        ),
        custom_tensor_split=True,
    )

    assert (
        calibrator.
        can_recover_permanent(
            custom
        )
        is False
    )

    gpu_only = SimpleNamespace(
        **base,
        execution_mode=(
            ExecutionMode.
            HETEROGENEOUS_SHARDING
        ),
        custom_tensor_split=False,
    )

    assert (
        calibrator.
        can_recover_permanent(
            gpu_only
        )
        is False
    )


def test_cleanup_order_prevents_orphan_container() -> None:
    events: list[str] = []

    class FakeRuntimeAPI:
        async def stop_instance(
            self,
            instance_id: str,
        ) -> None:
            events.append(
                "stop"
            )

        async def remove_instance_container(
            self,
            instance_id: str,
        ):
            events.append(
                "remove_container"
            )
            return {}

        async def delete_instance(
            self,
            instance_id: str,
        ):
            events.append(
                "delete_record"
            )
            return {}

    service = PlannerLaunchService(
        registry=object(),
        planner=object(),
        runtime_api=FakeRuntimeAPI(),
        runtime_packs=object(),
        calibrator=object(),
    )

    asyncio.run(
        service.
        _cleanup_unverified_instance(
            "inst-test"
        )
    )

    assert events == [
        "stop",
        "remove_container",
        "delete_record",
    ]
