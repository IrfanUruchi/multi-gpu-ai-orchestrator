from __future__ import annotations

from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


def build_instance(
    tmp_path,
):
    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "instances.json"
        )
    )

    return service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="test",
            host_port=8091,
            gpu_devices=[
                "GPU-primary",
                "GPU-secondary",
            ],
            tensor_split=[
                0.6,
                0.4,
            ],
        )
    )


def command_value(
    command: tuple[str, ...],
    flag: str,
) -> str:
    index = command.index(flag)
    return command[index + 1]


def test_default_spec_uses_autofit_and_4096(
    tmp_path,
) -> None:
    instance = build_instance(
        tmp_path
    )

    models = tmp_path / "models"
    models.mkdir()

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(models),
    )

    assert "--n-gpu-layers" not in spec.command
    assert "--fit" in spec.command

    assert command_value(
        spec.command,
        "--fit",
    ) == "on"

    assert command_value(
        spec.command,
        "--ctx-size",
    ) == "4096"

    assert command_value(
        spec.command,
        "--split-mode",
    ) == "layer"

    assert command_value(
        spec.command,
        "--tensor-split",
    ) == "0.6,0.4"


def test_custom_context_remains_supported(
    tmp_path,
) -> None:
    instance = build_instance(
        tmp_path
    )

    models = tmp_path / "models"
    models.mkdir()

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(models),
        context_size=2048,
    )

    assert command_value(
        spec.command,
        "--ctx-size",
    ) == "2048"

    assert "--n-gpu-layers" not in spec.command



# CPU_RUNTIME_V2_0A_TESTS


def test_cpu_runtime_uses_cpu_image_and_no_gpu_flags(
    tmp_path,
) -> None:
    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "cpu-instances.json"
        )
    )

    instance = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cpu",
            model_path="/models/test.gguf",
            model_name="cpu-test",
            host_port=8099,
            gpu_devices=[],
            tensor_split=[],
        )
    )

    models = tmp_path / "models"
    models.mkdir()

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(models),
    )

    assert (
        spec.image
        == "ghcr.io/ggml-org/llama.cpp:server"
    )

    assert spec.gpu_devices == ()

    assert "--device" not in spec.command
    assert "--tensor-split" not in spec.command
    assert "--split-mode" not in spec.command

    assert "--fit" in spec.command

    assert command_value(
        spec.command,
        "--fit",
    ) == "on"


def test_cpu_runtime_rejects_gpu_assignment(
    tmp_path,
) -> None:
    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "cpu-invalid.json"
        )
    )

    instance = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cpu",
            model_path="/models/test.gguf",
            model_name="cpu-invalid",
            host_port=8100,
            gpu_devices=[
                "GPU-nope"
            ],
            tensor_split=[
                1.0
            ],
        )
    )

    models = tmp_path / "models"
    models.mkdir()

    try:
        build_llamacpp_container_spec(
            instance,
            host_models_directory=str(models),
        )
    except ValueError as error:
        assert (
            "must not request GPU devices"
            in str(error)
        )
    else:
        raise AssertionError(
            "CPU runtime accepted GPU devices."
        )



# RUNTIME_EXECUTION_CONTRACT_V2_2A_TESTS


def test_persisted_context_and_fit_targets_drive_spec(
    tmp_path,
) -> None:
    store_path = (
        tmp_path / "execution-contract.json"
    )

    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            store_path
        )
    )

    created = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="planned-test",
            host_port=8111,
            gpu_devices=[
                "GPU-5060",
                "GPU-3050",
            ],
            tensor_split=[
                0.6,
                0.4,
            ],
            context_size=8192,
            fit_target_mb=[
                652,
                512,
            ],
            planner_id="registry-auto-v2",
        )
    )

    # Reload from disk to prove this is persistent
    # execution state rather than transient request state.
    reloaded = RuntimeInstanceStore(
        store_path
    ).get_instance(
        created.instance_id
    )

    assert reloaded is not None
    assert reloaded.context_size == 8192
    assert reloaded.fit_target_mb == [
        652,
        512,
    ]

    models = tmp_path / "models-v22a"
    models.mkdir()

    spec = build_llamacpp_container_spec(
        reloaded,
        host_models_directory=str(models),
    )

    assert command_value(
        spec.command,
        "--ctx-size",
    ) == "8192"

    assert command_value(
        spec.command,
        "--fit",
    ) == "on"

    assert command_value(
        spec.command,
        "--fit-target",
    ) == "652,512"

    assert command_value(
        spec.command,
        "--tensor-split",
    ) == "0.6,0.4"


def test_explicit_context_can_override_persisted_context(
    tmp_path,
) -> None:
    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "context-override.json"
        )
    )

    instance = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="context-override",
            host_port=8112,
            gpu_devices=[
                "GPU-primary"
            ],
            tensor_split=[
                1.0
            ],
            context_size=8192,
            fit_target_mb=[
                768
            ],
        )
    )

    models = tmp_path / "models-override"
    models.mkdir()

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(models),
        context_size=2048,
    )

    assert command_value(
        spec.command,
        "--ctx-size",
    ) == "2048"

    assert command_value(
        spec.command,
        "--fit-target",
    ) == "768"


def test_fit_target_count_must_match_gpu_count(
    tmp_path,
) -> None:
    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "bad-fit-target.json"
        )
    )

    instance = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="bad-fit-target",
            host_port=8113,
            gpu_devices=[
                "GPU-primary",
                "GPU-secondary",
            ],
            tensor_split=[
                0.6,
                0.4,
            ],
            fit_target_mb=[
                512
            ],
        )
    )

    models = tmp_path / "models-bad-fit"
    models.mkdir()

    try:
        build_llamacpp_container_spec(
            instance,
            host_models_directory=str(models),
        )
    except ValueError as error:
        assert (
            "one margin for each GPU device"
            in str(error)
        )
    else:
        raise AssertionError(
            "Mismatched fit targets were accepted."
        )
