from __future__ import annotations

import subprocess

import pytest

from backend.runtime_binding.isolated_probe import (
    IsolatedRuntimeProbeRequest,
)
from backend.runtime_binding.isolated_probe_executor import (
    IsolatedVulkanProbeExecutionError,
    IsolatedVulkanProbeExecutor,
)


# ISOLATED_VULKAN_PROBE_EXECUTOR_V2_4D4D4A3B1_TESTS


IMAGE = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server-vulkan"
)

PATH = (
    "/dev/dri/renderD199"
)

NAME = (
    "mgai-probe-test"
)


def _request(
    *,
    runtime_id: str = "llamacpp-vulkan",
    backend: str = "vulkan",
) -> IsolatedRuntimeProbeRequest:
    return IsolatedRuntimeProbeRequest(
        runtime_id=runtime_id,
        backend=backend,
        image=IMAGE,
        isolated_device_path=PATH,
    )


class FakeRunner:
    def __init__(
        self,
        outcomes,
    ) -> None:
        self.outcomes = list(
            outcomes
        )

        self.calls: list[
            tuple[
                list[str],
                dict,
            ]
        ] = []

    def __call__(
        self,
        command,
        **kwargs,
    ):
        self.calls.append(
            (
                list(command),
                dict(kwargs),
            )
        )

        if not self.outcomes:
            return subprocess.CompletedProcess(
                args=command,
                returncode=0,
                stdout="",
                stderr="",
            )

        outcome = self.outcomes.pop(
            0
        )

        if isinstance(
            outcome,
            BaseException,
        ):
            raise outcome

        return outcome


def _success(
    output: str,
    *,
    stderr: str = "",
):
    return subprocess.CompletedProcess(
        args=[],
        returncode=0,
        stdout=output,
        stderr=stderr,
    )


def _executor(
    runner: FakeRunner,
) -> IsolatedVulkanProbeExecutor:
    return IsolatedVulkanProbeExecutor(
        runner=runner,
        name_factory=lambda: NAME,
        timeout_seconds=5,
        cleanup_timeout_seconds=2,
    )


def test_single_device_probe_returns_runtime_observation(
) -> None:
    runner = FakeRunner(
        [
            _success(
                (
                    "Available devices:\n"
                    "Vulkan7: Synthetic GPU\n"
                )
            ),
            _success(""),
        ]
    )

    observation = _executor(
        runner
    ).execute(
        request=_request(),
    )

    assert (
        observation
        .runtime_probe
        .devices[
            0
        ]
        .runtime_device_name
        == "Vulkan7"
    )

    assert len(
        observation.runtime_probe.devices
    ) == 1


def test_probe_command_has_strict_ephemeral_shape(
) -> None:
    runner = FakeRunner(
        [
            _success(
                "Available devices:\n"
            ),
            _success(""),
        ]
    )

    _executor(
        runner
    ).execute(
        request=_request(),
    )

    command = runner.calls[
        0
    ][0]

    assert command == [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network",
        "none",
        "--name",
        NAME,
        "--label",
        "mgai.probe=true",
        "--device",
        PATH,
        IMAGE,
        "--list-devices",
    ]

    forbidden = {
        "--gpus",
        "-p",
        "--publish",
        "--volume",
        "-v",
        "--env",
        "-e",
        "--ipc",
        "--shm-size",
    }

    assert not (
        forbidden
        & set(
            command
        )
    )


def test_probe_output_may_arrive_on_stderr(
) -> None:
    runner = FakeRunner(
        [
            _success(
                "",
                stderr=(
                    "Available devices:\n"
                    "Vulkan3: GPU\n"
                ),
            ),
            _success(""),
        ]
    )

    observation = _executor(
        runner
    ).execute(
        request=_request(),
    )

    assert (
        observation
        .runtime_probe
        .devices[
            0
        ]
        .runtime_device_name
        == "Vulkan3"
    )


def test_zero_runtime_devices_remain_valid_observation(
) -> None:
    runner = FakeRunner(
        [
            _success(
                "Available devices:\n"
            ),
            _success(""),
        ]
    )

    observation = _executor(
        runner
    ).execute(
        request=_request(),
    )

    assert (
        observation.runtime_probe.devices
        == []
    )


def test_multiple_runtime_devices_remain_valid_observation(
) -> None:
    runner = FakeRunner(
        [
            _success(
                (
                    "Available devices:\n"
                    "Vulkan0: GPU A\n"
                    "Vulkan1: GPU B\n"
                )
            ),
            _success(""),
        ]
    )

    observation = _executor(
        runner
    ).execute(
        request=_request(),
    )

    assert len(
        observation.runtime_probe.devices
    ) == 2


def test_nonzero_probe_exit_raises_and_cleanup_is_attempted(
) -> None:
    runner = FakeRunner(
        [
            subprocess.CompletedProcess(
                args=[],
                returncode=42,
                stdout="",
                stderr="probe failed",
            ),
            _success(""),
        ]
    )

    with pytest.raises(
        IsolatedVulkanProbeExecutionError,
        match="probe failed",
    ):
        _executor(
            runner
        ).execute(
            request=_request(),
        )

    assert runner.calls[
        -1
    ][0] == [
        "docker",
        "rm",
        "-f",
        NAME,
    ]


def test_probe_timeout_attempts_forced_cleanup(
) -> None:
    runner = FakeRunner(
        [
            subprocess.TimeoutExpired(
                cmd=[
                    "docker",
                    "run",
                ],
                timeout=5,
            ),
            _success(""),
        ]
    )

    with pytest.raises(
        IsolatedVulkanProbeExecutionError,
        match="timed out",
    ):
        _executor(
            runner
        ).execute(
            request=_request(),
        )

    assert runner.calls[
        -1
    ][0] == [
        "docker",
        "rm",
        "-f",
        NAME,
    ]


def test_missing_docker_attempts_cleanup_and_preserves_error(
) -> None:
    runner = FakeRunner(
        [
            FileNotFoundError(
                "docker"
            ),
            FileNotFoundError(
                "docker"
            ),
        ]
    )

    with pytest.raises(
        IsolatedVulkanProbeExecutionError,
        match="Docker CLI",
    ):
        _executor(
            runner
        ).execute(
            request=_request(),
        )

    assert len(
        runner.calls
    ) == 2

    assert runner.calls[
        1
    ][0] == [
        "docker",
        "rm",
        "-f",
        NAME,
    ]


def test_non_vulkan_request_is_rejected_before_docker(
) -> None:
    runner = FakeRunner(
        []
    )

    with pytest.raises(
        ValueError,
        match="llamacpp-vulkan",
    ):
        _executor(
            runner
        ).execute(
            request=_request(
                runtime_id="llamacpp-rocm",
                backend="rocm",
            ),
        )

    assert runner.calls == []


def test_parser_failure_occurs_only_after_cleanup_attempt(
) -> None:
    runner = FakeRunner(
        [
            _success(
                "this is not a device listing\n"
            ),
            _success(""),
        ]
    )

    with pytest.raises(
        ValueError,
    ):
        _executor(
            runner
        ).execute(
            request=_request(),
        )

    assert runner.calls[
        1
    ][0] == [
        "docker",
        "rm",
        "-f",
        NAME,
    ]
