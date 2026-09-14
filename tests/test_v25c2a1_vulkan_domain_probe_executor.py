from __future__ import annotations

import subprocess

import pytest

from backend.runtime_binding.device_probe import (
    RuntimeDeviceProbeParseError,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.vulkan_domain_probe import (
    build_vulkan_domain_probe_request,
)
from backend.runtime_binding.vulkan_domain_probe_executor import (
    VulkanDomainProbeExecutionError,
    VulkanDomainProbeExecutor,
)


def _resolved(
    *,
    physical_id: str,
    pci_bus_id: str,
    path: str,
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id=physical_id,
        vendor="amd",
        pci_bus_id=pci_bus_id,
        status="resolved",
        candidate_device_paths=[path],
        container_device_paths=[path],
    )


def _request():
    return build_vulkan_domain_probe_request(
        physical_accesses=[
            _resolved(
                physical_id="gpu-a",
                pci_bus_id="0000:03:00.0",
                path="/dev/dri/renderD128",
            ),
            _resolved(
                physical_id="gpu-b",
                pci_bus_id="0000:04:00.0",
                path="/dev/dri/renderD129",
            ),
        ],
        image="test-vulkan-image",
    )


def _completed(
    *,
    returncode: int = 0,
    stdout: str = "",
    stderr: str = "",
) -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess(
        args=["docker"],
        returncode=returncode,
        stdout=stdout,
        stderr=stderr,
    )


class RecordingRunner:
    def __init__(self, results) -> None:
        self.results = list(results)
        self.calls: list[list[str]] = []

    def __call__(
        self,
        command,
        *,
        check,
        capture_output,
        text,
        timeout,
    ):
        assert check is False
        assert capture_output is True
        assert text is True
        assert timeout > 0

        self.calls.append(list(command))

        result = self.results.pop(0)

        if isinstance(result, BaseException):
            raise result

        return result


def test_executor_exposes_all_paths_in_order_and_parses() -> None:
    runner = RecordingRunner(
        [
            _completed(
                stdout=(
                    "Available devices:\n"
                    "Vulkan0: GPU A\n"
                    "Vulkan1: GPU B\n"
                )
            ),
            _completed(),
        ]
    )

    executor = VulkanDomainProbeExecutor(
        runner=runner,
        name_factory=lambda: "mgai-domain-probe-test",
    )

    observation = executor.execute(
        request=_request(),
    )

    assert runner.calls[0] == [
        "docker",
        "run",
        "--rm",
        "--pull=never",
        "--network",
        "none",
        "--name",
        "mgai-domain-probe-test",
        "--label",
        "mgai.probe=true",
        "--device",
        "/dev/dri/renderD128",
        "--device",
        "/dev/dri/renderD129",
        "test-vulkan-image",
        "--list-devices",
    ]

    assert "--gpus" not in runner.calls[0]

    assert runner.calls[1] == [
        "docker",
        "rm",
        "-f",
        "mgai-domain-probe-test",
    ]

    assert [
        device.runtime_device_name
        for device in observation.runtime_probe.devices
    ] == [
        "Vulkan0",
        "Vulkan1",
    ]


def test_nonzero_probe_still_cleans_up() -> None:
    runner = RecordingRunner(
        [
            _completed(
                returncode=2,
                stderr="probe exploded",
            ),
            _completed(),
        ]
    )

    executor = VulkanDomainProbeExecutor(
        runner=runner,
        name_factory=lambda: "mgai-domain-probe-failure",
    )

    with pytest.raises(
        VulkanDomainProbeExecutionError,
        match="probe exploded",
    ):
        executor.execute(request=_request())

    assert runner.calls[-1] == [
        "docker",
        "rm",
        "-f",
        "mgai-domain-probe-failure",
    ]


def test_timeout_still_attempts_cleanup() -> None:
    runner = RecordingRunner(
        [
            subprocess.TimeoutExpired(
                cmd=["docker"],
                timeout=30,
            ),
            _completed(),
        ]
    )

    executor = VulkanDomainProbeExecutor(
        runner=runner,
        name_factory=lambda: "mgai-domain-probe-timeout",
    )

    with pytest.raises(
        VulkanDomainProbeExecutionError,
        match="timed out",
    ):
        executor.execute(request=_request())

    assert runner.calls[-1] == [
        "docker",
        "rm",
        "-f",
        "mgai-domain-probe-timeout",
    ]


def test_parser_failure_happens_after_cleanup() -> None:
    runner = RecordingRunner(
        [
            _completed(stdout="not valid list output"),
            _completed(),
        ]
    )

    executor = VulkanDomainProbeExecutor(
        runner=runner,
        name_factory=lambda: "mgai-domain-probe-parser",
    )

    with pytest.raises(
        RuntimeDeviceProbeParseError,
    ):
        executor.execute(request=_request())

    assert runner.calls[-1] == [
        "docker",
        "rm",
        "-f",
        "mgai-domain-probe-parser",
    ]


def test_invalid_container_name_fails_before_docker() -> None:
    runner = RecordingRunner([])

    executor = VulkanDomainProbeExecutor(
        runner=runner,
        name_factory=lambda: "wrong-prefix",
    )

    with pytest.raises(
        ValueError,
        match="mgai-domain-probe-",
    ):
        executor.execute(request=_request())

    assert runner.calls == []
