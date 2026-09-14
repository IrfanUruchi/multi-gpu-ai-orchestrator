from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.launch.models import (
    LaunchRequest,
)

from backend.launch.planner import (
    LaunchPlannerError,
    RegistryLaunchPlanner,
)


def _model():
    return SimpleNamespace(
        model_id="mdl_test",
        name="B4A3B Test Model",
        file_name="model.gguf",
        path="/host/models/model.gguf",
        directory="/host/models",
        runtime_model_path="/models/model.gguf",
        context_length=8192,
        block_count=40,
    )


def _device(
    device_id: str,
    *,
    total_vram_mb: int,
    performance_score: float,
):
    return SimpleNamespace(
        device_id=device_id,
        name=device_id,
        total_vram_mb=(
            total_vram_mb
        ),
        performance_score=(
            performance_score
        ),
    )


def _cuda_inventory():
    return SimpleNamespace(
        devices=[
            _device(
                "gpu-a",
                total_vram_mb=8192,
                performance_score=2.0,
            ),
            _device(
                "gpu-b",
                total_vram_mb=6144,
                performance_score=1.0,
            ),
        ]
    )


def _vulkan_inventory():
    return SimpleNamespace(
        devices=[
            _device(
                "gpu-amd",
                total_vram_mb=8192,
                performance_score=1.5,
            ),
        ]
    )


def _request():
    return LaunchRequest(
        model_id="mdl_test",
        execution_target="auto",
        conflict_policy="coexist",
    )


def _cuda_instance():
    return {
        "instance_id":
            "inst-active-cuda",

        "runtime_id":
            "llamacpp-cuda",

        "status":
            "running",

        "health":
            "healthy",

        "host_port":
            8099,

        "gpu_devices": [
            "gpu-a",
            "gpu-b",
        ],

        "tensor_split": [
            0.56,
            0.44,
        ],

        "context_size":
            4096,

        "fit_target_mb": [
            655,
            492,
        ],

        "placement_authority":
            "mgai_explicit",

        "gpu_layers":
            36,

        "offload_units":
            41,

        "metadata": {
            "execution_mode":
                "hybrid_cpu_offload",
        },
    }


def _invoke(
    instance,
    inventory,
):
    return (
        RegistryLaunchPlanner
        ._plan_from_active_reuse(
            model=_model(),
            request=_request(),
            inventory=inventory,
            instance=instance,
            context_length=4096,
            model_mb=12000,
            context_mb=128,
            runtime_overhead_mb=384,
            working_set_mb=13112,
            ram_available_mb=64000,
        )
    )


def test_new_cuda_uses_neutral_reserve(
) -> None:
    instance = _cuda_instance()

    instance[
        "scheduler_reserve_mb"
    ] = [
        655,
        492,
    ]

    plan = _invoke(
        instance,
        _cuda_inventory(),
    )

    assert [
        value.reserved_vram_mb
        for value
        in plan.selected_gpus
    ] == [
        655,
        492,
    ]


def test_legacy_cuda_keeps_fit_target_fallback(
) -> None:
    plan = _invoke(
        _cuda_instance(),
        _cuda_inventory(),
    )

    assert [
        value.reserved_vram_mb
        for value
        in plan.selected_gpus
    ] == [
        655,
        492,
    ]


def test_partial_neutral_does_not_fall_back(
) -> None:
    instance = _cuda_instance()

    instance[
        "scheduler_reserve_mb"
    ] = [
        655,
    ]

    with pytest.raises(
        LaunchPlannerError,
        match="scheduler_reserve_incomplete",
    ):
        _invoke(
            instance,
            _cuda_inventory(),
        )


def test_cuda_reserve_transport_drift_fails(
) -> None:
    instance = _cuda_instance()

    instance[
        "scheduler_reserve_mb"
    ] = [
        640,
        492,
    ]

    with pytest.raises(
        LaunchPlannerError,
        match="cuda_reserve_transport_mismatch",
    ):
        _invoke(
            instance,
            _cuda_inventory(),
        )


def test_new_cuda_requires_complete_fit_transport(
) -> None:
    instance = _cuda_instance()

    instance[
        "scheduler_reserve_mb"
    ] = [
        655,
        492,
    ]

    instance[
        "fit_target_mb"
    ] = [
        655,
    ]

    with pytest.raises(
        LaunchPlannerError,
        match="cuda_fit_target_incomplete",
    ):
        _invoke(
            instance,
            _cuda_inventory(),
        )


def test_future_vulkan_private_reconstruction_uses_neutral_reserve(
) -> None:
    instance = {
        "instance_id":
            "inst-future-vulkan",

        "runtime_id":
            "llamacpp-vulkan",

        "host_port":
            8098,

        "gpu_devices": [
            "gpu-amd",
        ],

        "tensor_split": [
            1.0,
        ],

        "context_size":
            4096,

        "scheduler_reserve_mb": [
            640,
        ],

        "fit_target_mb": [],

        "placement_authority":
            "runtime_fit",

        "gpu_layers":
            None,

        "offload_units":
            None,

        "metadata": {
            "execution_mode":
                "single_gpu",
        },
    }

    plan = _invoke(
        instance,
        _vulkan_inventory(),
    )

    assert plan.runtime_id == (
        "llamacpp-vulkan"
    )

    assert [
        value.reserved_vram_mb
        for value
        in plan.selected_gpus
    ] == [
        640,
    ]


def test_vulkan_cannot_use_legacy_cuda_fallback(
) -> None:
    instance = {
        "instance_id":
            "inst-future-vulkan",

        "runtime_id":
            "llamacpp-vulkan",

        "host_port":
            8098,

        "gpu_devices": [
            "gpu-amd",
        ],

        "tensor_split": [
            1.0,
        ],

        "scheduler_reserve_mb": [],

        "fit_target_mb": [
            640,
        ],

        "placement_authority":
            "runtime_fit",

        "metadata": {
            "execution_mode":
                "single_gpu",
        },
    }

    with pytest.raises(
        LaunchPlannerError,
        match="non_cuda_fit_target_invalid",
    ):
        _invoke(
            instance,
            _vulkan_inventory(),
        )


def test_cpu_keeps_empty_accelerator_contract(
) -> None:
    instance = {
        "instance_id":
            "inst-active-cpu",

        "runtime_id":
            "llamacpp-cpu",

        "host_port":
            8097,

        "gpu_devices": [],

        "tensor_split": [],

        "scheduler_reserve_mb": [],

        "fit_target_mb": [],

        "placement_authority":
            "runtime_fit",

        "metadata": {
            "execution_mode":
                "cpu_only",
        },
    }

    plan = _invoke(
        instance,
        SimpleNamespace(
            devices=[]
        ),
    )

    assert plan.runtime_id == (
        "llamacpp-cpu"
    )

    assert plan.selected_gpus == []
    assert plan.gpu_devices == []


def test_wiring_is_narrow_and_single_call(
) -> None:
    path = Path(
        "backend/launch/planner.py"
    )

    source = path.read_text(
        encoding="utf-8"
    )

    tree = ast.parse(
        source
    )

    imports = [
        node
        for node in tree.body
        if (
            isinstance(
                node,
                ast.ImportFrom,
            )
            and node.module
            == (
                "backend.runtime_selection."
                "reuse_reserve"
            )
        )
    ]

    assert len(imports) == 1

    assert [
        alias.name
        for alias
        in imports[0].names
    ] == [
        "derive_active_reuse_reserve"
    ]

    planner = next(
        node
        for node in tree.body
        if (
            isinstance(
                node,
                ast.ClassDef,
            )
            and node.name
            == "RegistryLaunchPlanner"
        )
    )

    target = next(
        node
        for node in planner.body
        if (
            isinstance(
                node,
                ast.FunctionDef,
            )
            and node.name
            == "_plan_from_active_reuse"
        )
    )

    calls = [
        node
        for node in ast.walk(
            target
        )
        if (
            isinstance(
                node,
                ast.Call,
            )
            and isinstance(
                node.func,
                ast.Name,
            )
            and node.func.id
            == "derive_active_reuse_reserve"
        )
    ]

    assert len(calls) == 1

    names = {
        node.id
        for node in ast.walk(
            target
        )
        if isinstance(
            node,
            ast.Name,
        )
    }

    assert "fit_target_raw" not in names
    assert "persisted_reserves" in names
