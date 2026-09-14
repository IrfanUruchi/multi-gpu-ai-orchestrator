from __future__ import annotations

import subprocess

from backend.runtime_instances.docker import (
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)


# CONTAINER_DEVICE_PASSTHROUGH_V2_4D4D1_TESTS


def _capture(
    spec: ManagedContainerSpec,
) -> list[str]:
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

    manager._run = fake_run

    result = (
        manager.create_container(
            spec
        )
    )

    assert result.success

    return captured[
        "command"
    ]


def test_dri_device_is_emitted(
) -> None:
    command = _capture(
        ManagedContainerSpec(
            image="test-image",
            container_name=(
                "mgai-dri"
            ),
            host_port=8090,
            container_device_paths=(
                "/dev/dri",
            ),
        )
    )

    index = command.index(
        "--device"
    )

    assert (
        command[index + 1]
        == "/dev/dri"
    )


def test_multiple_device_paths_preserve_order(
) -> None:
    command = _capture(
        ManagedContainerSpec(
            image="test-image",
            container_name=(
                "mgai-rocm"
            ),
            host_port=8091,
            container_device_paths=(
                "/dev/kfd",
                "/dev/dri",
            ),
        )
    )

    pairs = [
        (
            command[index],
            command[index + 1],
        )
        for index
        in range(
            len(command) - 1
        )
        if command[index]
        == "--device"
    ]

    assert pairs == [
        (
            "--device",
            "/dev/kfd",
        ),
        (
            "--device",
            "/dev/dri",
        ),
    ]


def test_device_paths_do_not_create_gpu_request(
) -> None:
    command = _capture(
        ManagedContainerSpec(
            image="test-image",
            container_name=(
                "mgai-vulkan"
            ),
            host_port=8092,
            container_device_paths=(
                "/dev/dri",
            ),
        )
    )

    assert "--device" in command
    assert "--gpus" not in command


def test_cuda_gpu_request_remains_independent(
) -> None:
    command = _capture(
        ManagedContainerSpec(
            image="test-image",
            container_name=(
                "mgai-cuda"
            ),
            host_port=8093,
            gpu_devices=(
                "GPU-primary",
                "GPU-secondary",
            ),
        )
    )

    assert "--device" not in command

    index = command.index(
        "--gpus"
    )

    assert command[
        index + 1
    ] == (
        '"device='
        'GPU-primary,'
        'GPU-secondary"'
    )


def test_gpu_and_linux_devices_can_coexist(
) -> None:
    command = _capture(
        ManagedContainerSpec(
            image="test-image",
            container_name=(
                "mgai-combined"
            ),
            host_port=8094,
            gpu_devices=(
                "GPU-primary",
            ),
            container_device_paths=(
                "/dev/dri",
            ),
        )
    )

    gpu_index = command.index(
        "--gpus"
    )

    device_index = command.index(
        "--device"
    )

    assert gpu_index < device_index

    assert (
        command[
            gpu_index + 1
        ]
        == '"device=GPU-primary"'
    )

    assert (
        command[
            device_index + 1
        ]
        == "/dev/dri"
    )
