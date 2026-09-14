from __future__ import annotations

from datetime import datetime, timezone

from backend.launch.calibration import (
    capacity_weighted_split,
    estimate_initial_gpu_layers,
    reduce_gpu_layers_for_deficit,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceHealth,
    RuntimeInstanceStatus,
    RuntimePlacementAuthority,
)


def make_instance(
    *,
    authority: RuntimePlacementAuthority,
    gpu_layers: int | None,
) -> RuntimeInstance:
    now = datetime.now(
        timezone.utc
    )

    return RuntimeInstance(
        instance_id="inst_test",
        runtime_id="llamacpp-cuda",
        model_path="/models/test.gguf",
        model_name="test.gguf",
        status=RuntimeInstanceStatus.CREATED,
        health=RuntimeInstanceHealth.UNKNOWN,
        container_name="mgai-test",
        host_port=8099,
        gpu_devices=[
            "gpu-fast",
            "gpu-slow",
        ],
        tensor_split=[
            0.56,
            0.44,
        ],
        context_size=4096,
        fit_target_mb=[
            652,
            512,
        ],
        placement_authority=
            authority,
        gpu_layers=gpu_layers,
        created_at=now,
        updated_at=now,
    )


def test_capacity_weighted_split_matches_safe_vram() -> None:
    split = capacity_weighted_split(
        [
            6164,
            4906,
        ]
    )

    assert split == [
        0.55682,
        0.44318,
    ]


def test_initial_layer_estimate_matches_eagle_fixture() -> None:
    layers = estimate_initial_gpu_layers(
        offload_units=41,
        estimated_model_mb=11561,
        total_allocatable_mb=(
            6164 + 4906
        ),
        estimated_context_mb=606,
        estimated_runtime_overhead_mb=384,
    )

    assert layers == 36


def test_deficit_reduces_at_least_one_discrete_layer() -> None:
    layers = reduce_gpu_layers_for_deficit(
        current_gpu_layers=37,
        offload_units=41,
        estimated_model_mb=11561,
        total_deficit_mb=160,
    )

    assert layers == 36


def test_explicit_contract_emits_gpu_layers_and_fit_off(
    tmp_path,
) -> None:
    instance = make_instance(
        authority=(
            RuntimePlacementAuthority.
            MGAI_EXPLICIT
        ),
        gpu_layers=36,
    )

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=
            str(tmp_path),
    )

    command = list(
        spec.command
    )

    assert command[
        command.index(
            "--gpu-layers"
        ) + 1
    ] == "36"

    assert command[
        command.index(
            "--fit"
        ) + 1
    ] == "off"

    assert "--fit-target" not in command

    assert command[
        command.index(
            "--tensor-split"
        ) + 1
    ] == "0.56,0.44"


def test_runtime_fit_contract_still_emits_fit_target(
    tmp_path,
) -> None:
    instance = make_instance(
        authority=(
            RuntimePlacementAuthority.
            RUNTIME_FIT
        ),
        gpu_layers=None,
    )

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=
            str(tmp_path),
    )

    command = list(
        spec.command
    )

    assert "--gpu-layers" not in command

    assert command[
        command.index(
            "--fit"
        ) + 1
    ] == "on"

    assert command[
        command.index(
            "--fit-target"
        ) + 1
    ] == "652,512"
