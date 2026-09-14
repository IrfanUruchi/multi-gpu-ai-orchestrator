from __future__ import annotations

import subprocess

from backend.runtime_binding.models import (
    RuntimeBindingPlan,
)
from backend.runtime_instances.docker import (
    RuntimeInstanceDockerManager,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
)


# BINDING_DEVICE_PATH_THREADING_V2_4D4D2_TESTS


def _instance(
) -> RuntimeInstance:
    return RuntimeInstance.model_construct(
        instance_id="inst_d4d2",
        runtime_id="llamacpp-cuda",
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-d4d2",
        host_port=8099,
        gpu_devices=[
            "GPU-physical",
        ],
        tensor_split=[
            1.0,
        ],
        context_size=4096,
        fit_target_mb=[
            512,
        ],
        placement_authority=(
            RuntimePlacementAuthority.RUNTIME_FIT
        ),
        gpu_layers=None,
        offload_units=None,
        image=None,
        planner_id="registry-auto-v2",
    )


def _binding(
    *,
    paths: list[str],
) -> RuntimeBindingPlan:
    return RuntimeBindingPlan(
        runtime_id="llamacpp-cuda",
        backend="cuda",
        physical_device_ids=[
            "GPU-physical",
        ],
        docker_gpu_device_ids=[
            "GPU-physical",
        ],
        container_device_paths=paths,
        environment={
            "CUDA_VISIBLE_DEVICES":
                "GPU-physical",
        },
        runtime_device_names=[
            "CUDA0",
        ],
    )


def test_binding_device_path_threads_to_container_spec(
    tmp_path,
    monkeypatch,
) -> None:
    import backend.runtime_instances.llamacpp as module

    monkeypatch.setattr(
        module,
        "derive_current_runtime_binding",
        lambda **_kwargs: _binding(
            paths=[
                "/dev/dri",
            ]
        ),
    )

    spec = (
        build_llamacpp_container_spec(
            _instance(),
            host_models_directory=str(
                tmp_path
            ),
        )
    )

    assert (
        spec.container_device_paths
        == (
            "/dev/dri",
        )
    )


def test_binding_device_path_order_reaches_docker_cli(
    tmp_path,
    monkeypatch,
) -> None:
    import backend.runtime_instances.llamacpp as module

    monkeypatch.setattr(
        module,
        "derive_current_runtime_binding",
        lambda **_kwargs: _binding(
            paths=[
                "/dev/kfd",
                "/dev/dri",
            ]
        ),
    )

    spec = (
        build_llamacpp_container_spec(
            _instance(),
            host_models_directory=str(
                tmp_path
            ),
        )
    )

    assert (
        spec.container_device_paths
        == (
            "/dev/kfd",
            "/dev/dri",
        )
    )

    manager = (
        RuntimeInstanceDockerManager()
    )

    captured: dict[
        str,
        list[str],
    ] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        captured[
            "command"
        ] = list(
            command
        )

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="container-id\n",
            stderr="",
        )

    monkeypatch.setattr(
        manager,
        "_run",
        fake_run,
    )

    result = (
        manager.create_container(
            spec
        )
    )

    assert result.success

    command = captured[
        "command"
    ]

    device_values = [
        command[
            index + 1
        ]
        for index
        in range(
            len(command) - 1
        )
        if (
            command[
                index
            ]
            == "--device"
            and command[
                index + 1
            ].startswith(
                "/dev/"
            )
        )
    ]

    assert device_values == [
        "/dev/kfd",
        "/dev/dri",
    ]
