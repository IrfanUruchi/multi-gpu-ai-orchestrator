from __future__ import annotations

import subprocess

from backend.runtime_instances.docker import (
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)


def test_multiple_gpu_uuids_are_quoted(
    monkeypatch,
) -> None:
    manager = RuntimeInstanceDockerManager()

    captured: dict[str, list[str]] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        captured["command"] = command

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="container-123\n",
            stderr="",
        )

    monkeypatch.setattr(
        manager,
        "_run",
        fake_run,
    )

    spec = ManagedContainerSpec(
        image="test-image",
        container_name="mgai-test",
        host_port=8091,
        gpu_devices=(
            "GPU-primary",
            "GPU-secondary",
        ),
        command=(
            "--model",
            "/models/test.gguf",
        ),
        ipc_host=False,
        shm_size=None,
    )

    result = manager.create_container(
        spec
    )

    assert result.success is True

    command = captured["command"]
    gpu_flag_index = command.index(
        "--gpus"
    )

    assert command[gpu_flag_index + 1] == (
        '"device=GPU-primary,'
        'GPU-secondary"'
    )
