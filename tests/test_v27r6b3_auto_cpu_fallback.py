from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)

import pytest

from backend.launch.models import (
    ExecutionMode,
    ExecutionTarget,
    GPUInventory,
    LaunchRequest,
)
from backend.launch.planner import (
    LaunchPlannerError,
    RegistryLaunchPlanner,
)
from backend.model_registry.models import (
    ModelStatus,
    RegisteredModel,
)


def model() -> RegisteredModel:
    now = datetime.now(
        timezone.utc
    )

    return RegisteredModel(
        model_id="mdl_r6b3",
        status=ModelStatus.AVAILABLE,
        name="R6B3 AUTO CPU",
        file_name="r6b3.gguf",
        path="/models/r6b3.gguf",
        directory="/models",
        runtime_model_path="/models/r6b3.gguf",
        size_bytes=(
            1024
            * 1024
            * 1024
        ),
        modified_at=now,
        fingerprint="r6b3",
        architecture="llama",
        quantization="Q4_K_M",
        context_length=8192,
        embedding_length=2048,
        block_count=32,
    )


def inventory() -> GPUInventory:
    return GPUInventory(
        devices=[]
    )


def plan_for(
    request: LaunchRequest,
):
    return RegistryLaunchPlanner().plan(
        model=model(),
        request=request,
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )


def test_default_auto_zero_gpus_selects_cpu(
) -> None:
    plan = plan_for(
        LaunchRequest(
            model_id="mdl_r6b3",
            execution_target=(
                ExecutionTarget.AUTO
            ),
        )
    )

    assert (
        plan.requested_execution_target
        == ExecutionTarget.AUTO
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert plan.runtime_id == "llamacpp-cpu"

    assert plan.selected_gpus == []
    assert plan.gpu_devices == []
    assert plan.tensor_split == []

    assert (
        plan.estimated_cpu_offload_mb
        == plan.estimated_working_set_mb
    )


def test_gpu_only_zero_gpus_stays_fail_closed(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match="No GPUs are available",
    ):
        plan_for(
            LaunchRequest(
                model_id="mdl_r6b3",
                execution_target=(
                    ExecutionTarget.GPU_ONLY
                ),
            )
        )


def test_auto_single_zero_gpus_stays_fail_closed(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match="No GPUs are available",
    ):
        plan_for(
            LaunchRequest(
                model_id="mdl_r6b3",
                execution_target=(
                    ExecutionTarget.AUTO
                ),
                gpu_mode="single",
            )
        )


def test_auto_multi_zero_gpus_stays_fail_closed(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match="No GPUs are available",
    ):
        plan_for(
            LaunchRequest(
                model_id="mdl_r6b3",
                execution_target=(
                    ExecutionTarget.AUTO
                ),
                gpu_mode="multi",
            )
        )


def test_auto_explicit_gpu_zero_gpus_stays_fail_closed(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match="No GPUs are available",
    ):
        plan_for(
            LaunchRequest(
                model_id="mdl_r6b3",
                execution_target=(
                    ExecutionTarget.AUTO
                ),
                gpu_device_ids=[
                    "GPU-NOT-PRESENT",
                ],
            )
        )
