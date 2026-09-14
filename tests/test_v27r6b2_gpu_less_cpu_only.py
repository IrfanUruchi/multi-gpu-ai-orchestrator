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
        model_id="mdl_r6b2_cpu",
        status=ModelStatus.AVAILABLE,
        name="R6B2 CPU Test Model",
        file_name="r6b2-model.gguf",
        path="/models/r6b2-model.gguf",
        directory="/models",
        runtime_model_path=(
            "/models/r6b2-model.gguf"
        ),
        size_bytes=(
            1024
            * 1024
            * 1024
        ),
        modified_at=now,
        fingerprint="r6b2",
        architecture="llama",
        quantization="Q4_K_M",
        context_length=8192,
        embedding_length=2048,
        block_count=32,
    )


def empty_inventory() -> GPUInventory:
    return GPUInventory(
        devices=[]
    )


def test_explicit_cpu_only_accepts_empty_gpu_inventory(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_r6b2_cpu",
            execution_target=(
                ExecutionTarget.CPU_ONLY
            ),
        ),
        inventory=empty_inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert plan.gpu_devices == []
    assert plan.selected_gpus == []
    assert plan.tensor_split == []

    assert (
        plan.estimated_cpu_offload_mb
        == plan.estimated_working_set_mb
    )


def test_gpu_only_still_fails_closed_with_empty_inventory(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match="No GPUs are available",
    ):
        RegistryLaunchPlanner().plan(
            model=model(),
            request=LaunchRequest(
                model_id="mdl_r6b2_cpu",
                execution_target=(
                    ExecutionTarget.GPU_ONLY
                ),
            ),
            inventory=empty_inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
        )


def test_auto_empty_inventory_falls_back_to_cpu_after_r6b3(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_r6b2_cpu",
            execution_target=(
                ExecutionTarget.AUTO
            ),
        ),
        inventory=empty_inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.requested_execution_target
        == ExecutionTarget.AUTO
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert plan.selected_gpus == []
    assert plan.gpu_devices == []
    assert plan.tensor_split == []

    assert (
        plan.estimated_cpu_offload_mb
        == plan.estimated_working_set_mb
    )
