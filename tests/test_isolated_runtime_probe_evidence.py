from __future__ import annotations

import subprocess

import pytest

from pydantic import (
    ValidationError,
)

from backend.runtime_binding.device_probe import (
    RuntimeDeviceProbeEvidence,
)
from backend.runtime_binding.isolated_probe import (
    IsolatedRuntimeProbeObservation,
    IsolatedRuntimeProbeRequest,
    build_isolated_probe_container_spec,
    build_isolated_runtime_probe_request,
    parse_isolated_runtime_probe_output,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_instances.docker import (
    RuntimeInstanceDockerManager,
)


# ISOLATED_RUNTIME_PROBE_EVIDENCE_V2_4D4D3B2_TESTS


def _resolved_access(
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id=(
            "amd-pci-0000:03:00.0"
        ),
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="resolved",
        candidate_device_paths=[
            "/dev/dri/renderD128",
        ],
        container_device_paths=[
            "/dev/dri/renderD128",
        ],
    )


def test_resolved_access_builds_isolated_probe_request(
) -> None:
    request = (
        build_isolated_runtime_probe_request(
            access=_resolved_access(),
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image=(
                "ghcr.io/ggml-org/"
                "llama.cpp:server-vulkan"
            ),
        )
    )

    assert (
        request.isolated_device_path
        == "/dev/dri/renderD128"
    )

    assert request.probe_arguments == [
        "--list-devices",
    ]


def test_request_does_not_contain_physical_identity(
) -> None:
    request = (
        build_isolated_runtime_probe_request(
            access=_resolved_access(),
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
        )
    )

    payload = request.model_dump(
        mode="json"
    )

    assert (
        "physical_device_id"
        not in payload
    )

    assert (
        "pci_bus_id"
        not in payload
    )

    assert (
        "vendor"
        not in payload
    )


def test_unavailable_access_is_rejected(
) -> None:
    access = PhysicalDeviceAccessEvidence(
        physical_device_id="gpu-a",
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="unavailable",
        reason="No render node.",
    )

    with pytest.raises(
        ValueError,
        match="resolved",
    ):
        build_isolated_runtime_probe_request(
            access=access,
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
        )


def test_ambiguous_access_is_rejected(
) -> None:
    access = PhysicalDeviceAccessEvidence(
        physical_device_id="gpu-a",
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="ambiguous",
        candidate_device_paths=[
            "/dev/dri/renderD128",
            "/dev/dri/renderD130",
        ],
        reason="Multiple render nodes.",
    )

    with pytest.raises(
        ValueError,
        match="resolved",
    ):
        build_isolated_runtime_probe_request(
            access=access,
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
        )


def test_probe_request_is_restricted_to_list_devices(
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        IsolatedRuntimeProbeRequest(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
            isolated_device_path=(
                "/dev/dri/renderD128"
            ),
            probe_arguments=[
                "--server",
            ],
        )


def test_container_spec_exposes_only_isolated_path(
) -> None:
    request = (
        build_isolated_runtime_probe_request(
            access=_resolved_access(),
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
        )
    )

    spec = (
        build_isolated_probe_container_spec(
            request=request,
            container_name=(
                "mgai-isolated-probe"
            ),
            host_port=8099,
        )
    )

    assert spec.gpu_devices == ()

    assert (
        spec.container_device_paths
        == (
            "/dev/dri/renderD128",
        )
    )

    assert spec.command == (
        "--list-devices",
    )


def test_generated_docker_cli_has_device_without_gpus(
    monkeypatch,
) -> None:
    request = (
        build_isolated_runtime_probe_request(
            access=_resolved_access(),
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
        )
    )

    spec = (
        build_isolated_probe_container_spec(
            request=request,
            container_name=(
                "mgai-isolated-probe"
            ),
            host_port=8099,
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

    assert "--gpus" not in command

    index = command.index(
        "--device"
    )

    assert (
        command[
            index + 1
        ]
        == "/dev/dri/renderD128"
    )

    assert command[-1] == (
        "--list-devices"
    )


def test_single_runtime_device_observation_is_preserved(
) -> None:
    request = (
        build_isolated_runtime_probe_request(
            access=_resolved_access(),
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
        )
    )

    observation = (
        parse_isolated_runtime_probe_output(
            request=request,
            output=(
                "Available devices:\n"
                "Vulkan0: Test GPU\n"
            ),
        )
    )

    assert len(
        observation.runtime_probe.devices
    ) == 1

    assert (
        observation
        .runtime_probe
        .devices[
            0
        ]
        .runtime_device_name
        == "Vulkan0"
    )


def test_zero_and_multiple_runtime_devices_are_observations_not_failures(
) -> None:
    request = (
        build_isolated_runtime_probe_request(
            access=_resolved_access(),
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="test-image",
        )
    )

    zero = (
        parse_isolated_runtime_probe_output(
            request=request,
            output=(
                "Available devices:\n"
            ),
        )
    )

    assert (
        zero.runtime_probe.devices
        == []
    )

    multiple = (
        parse_isolated_runtime_probe_output(
            request=request,
            output=(
                "Available devices:\n"
                "Vulkan0: GPU A\n"
                "Vulkan1: GPU B\n"
            ),
        )
    )

    assert [
        device.runtime_device_name
        for device
        in multiple.runtime_probe.devices
    ] == [
        "Vulkan0",
        "Vulkan1",
    ]


def test_observation_fails_closed_on_runtime_or_backend_mismatch(
) -> None:
    request = IsolatedRuntimeProbeRequest(
        runtime_id="llamacpp-vulkan",
        backend="vulkan",
        image="test-image",
        isolated_device_path=(
            "/dev/dri/renderD128"
        ),
    )

    with pytest.raises(
        ValidationError,
    ):
        IsolatedRuntimeProbeObservation(
            request=request,
            runtime_probe=(
                RuntimeDeviceProbeEvidence(
                    runtime_id=(
                        "different-runtime"
                    ),
                    backend="vulkan",
                    devices=[],
                    raw_output=(
                        "Available devices:\n"
                    ),
                    warnings=[
                        "Runtime reported zero devices.",
                    ],
                )
            ),
        )

    with pytest.raises(
        ValidationError,
    ):
        IsolatedRuntimeProbeObservation(
            request=request,
            runtime_probe=(
                RuntimeDeviceProbeEvidence(
                    runtime_id=(
                        "llamacpp-vulkan"
                    ),
                    backend="cuda",
                    devices=[],
                    raw_output=(
                        "Available devices:\n"
                    ),
                    warnings=[
                        "Runtime reported zero devices.",
                    ],
                )
            ),
        )
