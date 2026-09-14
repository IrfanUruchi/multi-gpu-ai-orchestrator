from __future__ import annotations

import sys

import pytest

from pydantic import (
    ValidationError,
)

from backend.execution.models import (
    ExecutionDomain,
)

from backend.native_worker_command_executor import (
    NativeWorkerCommandExecutor,
)

from backend.native_worker_launch_spec import (
    NativeWorkerEnvironmentVariable,
    NativeWorkerExecutionDomainSnapshot,
    NativeWorkerLaunchSpecification,
)

from backend.native_worker_processes import (
    NativeWorkerProcessRecord,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)


def _domain(
    *,
    runtime_id: str = (
        "runtime-native-test"
    ),
) -> ExecutionDomain:
    # C1 consumes a genuinely validated execution-domain object.
    #
    # CPU is intentionally used as the provider-neutral unit-test
    # fixture because the frozen ExecutionDomain contract permits
    # CPU domains with no accelerator devices or tensor split.
    #
    # Accelerator-domain behavior remains owned by the upstream
    # execution-domain contract and must not be bypassed here.
    return ExecutionDomain(
        runtime_id=runtime_id,
        backend="cpu",
    )


def _spec(
    *,
    process_id: str = "proc-c1-001",
    runtime_id: str = (
        "runtime-native-test"
    ),
    executable: str = (
        "/usr/bin/native-test"
    ),
    arguments=(
        "--port",
        "8080",
    ),
    cwd: str | None = None,
    environment=None,
) -> NativeWorkerLaunchSpecification:
    return (
        NativeWorkerLaunchSpecification(
            process_id=process_id,
            runtime_id=runtime_id,
            execution_domain=_domain(
                runtime_id=runtime_id
            ),
            executable=executable,
            arguments=arguments,
            cwd=cwd,
            environment=environment,
        )
    )


def test_launch_spec_normalizes_identity_and_executable() -> None:
    spec = (
        NativeWorkerLaunchSpecification(
            process_id=" proc-c1 ",
            runtime_id=" runtime-c1 ",
            execution_domain=_domain(
                runtime_id="runtime-c1"
            ),
            executable=(
                " /usr/bin/native-test "
            ),
        )
    )

    assert spec.process_id == (
        "proc-c1"
    )

    assert spec.runtime_id == (
        "runtime-c1"
    )

    assert spec.executable == (
        "/usr/bin/native-test"
    )


def test_launch_spec_is_frozen() -> None:
    spec = _spec()

    with pytest.raises(
        ValidationError,
        match="frozen",
    ):
        spec.process_id = (  # type: ignore[misc]
            "changed"
        )


def test_arguments_are_canonical_tuple() -> None:
    spec = (
        NativeWorkerLaunchSpecification(
            process_id="proc-c1",
            runtime_id="runtime-c1",
            execution_domain=_domain(
                runtime_id="runtime-c1"
            ),
            executable="/bin/test",
            arguments=[
                "--alpha",
                "beta",
            ],
        )
    )

    assert spec.arguments == (
        "--alpha",
        "beta",
    )

    assert isinstance(
        spec.arguments,
        tuple,
    )


def test_launch_spec_rejects_empty_argument() -> None:
    with pytest.raises(
        ValidationError,
        match="empty entries",
    ):
        _spec(
            arguments=(
                "--alpha",
                "",
            )
        )


def test_launch_spec_rejects_blank_cwd() -> None:
    with pytest.raises(
        ValidationError,
        match="cwd must not be empty",
    ):
        _spec(
            cwd="   "
        )


def test_launch_spec_rejects_runtime_domain_mismatch() -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "must match execution domain"
        ),
    ):
        NativeWorkerLaunchSpecification(
            process_id="proc-c1",
            runtime_id="runtime-a",
            execution_domain=_domain(
                runtime_id="runtime-b"
            ),
            executable="/bin/test",
        )


def test_environment_variable_normalizes_name() -> None:
    item = NativeWorkerEnvironmentVariable(
        name=" MGAI_TEST ",
        value=" value preserved ",
    )

    assert item.name == "MGAI_TEST"

    assert item.value == (
        " value preserved "
    )


def test_environment_variable_rejects_equals_in_name() -> None:
    with pytest.raises(
        ValidationError,
        match="must not contain '='",
    ):
        NativeWorkerEnvironmentVariable(
            name="BROKEN=KEY",
            value="1",
        )


def test_launch_spec_rejects_duplicate_environment_names() -> None:
    with pytest.raises(
        ValidationError,
        match="must be unique",
    ):
        _spec(
            environment=(
                NativeWorkerEnvironmentVariable(
                    name="MGAI_TEST",
                    value="1",
                ),
                NativeWorkerEnvironmentVariable(
                    name=" MGAI_TEST ",
                    value="2",
                ),
            )
        )


def test_to_process_request_preserves_exact_launch_geometry() -> None:
    spec = _spec(
        executable=(
            "/opt/mgai/native-server"
        ),
        arguments=(
            "--model",
            "/models/test.gguf",
            "--port",
            "8080",
        ),
        cwd="/opt/mgai",
        environment=(
            NativeWorkerEnvironmentVariable(
                name="MGAI_MODE",
                value="test",
            ),
            NativeWorkerEnvironmentVariable(
                name="DEVICE",
                value="device-0",
            ),
        ),
    )

    request = (
        spec.to_process_launch_request()
    )

    assert request.process_id == (
        spec.process_id
    )

    assert request.runtime_id == (
        spec.runtime_id
    )

    assert request.argv == [
        "/opt/mgai/native-server",
        "--model",
        "/models/test.gguf",
        "--port",
        "8080",
    ]

    assert request.cwd == (
        "/opt/mgai"
    )

    assert request.env == {
        "MGAI_MODE": "test",
        "DEVICE": "device-0",
    }


def test_none_environment_means_inherit() -> None:
    spec = _spec(
        environment=None
    )

    request = (
        spec.to_process_launch_request()
    )

    assert request.env is None


def test_empty_environment_means_explicit_empty_environment() -> None:
    spec = _spec(
        environment=()
    )

    request = (
        spec.to_process_launch_request()
    )

    assert request.env == {}


def test_shell_like_arguments_remain_literal_argv() -> None:
    literal = (
        "$(echo-not-shell); rm -rf nope"
    )

    spec = _spec(
        arguments=(
            "--literal",
            literal,
        )
    )

    request = (
        spec.to_process_launch_request()
    )

    assert request.argv == [
        "/usr/bin/native-test",
        "--literal",
        literal,
    ]


def test_execution_domain_is_explicit_launch_truth() -> None:
    domain = _domain(
        runtime_id="runtime-c1"
    )

    spec = (
        NativeWorkerLaunchSpecification(
            process_id="proc-c1",
            runtime_id="runtime-c1",
            execution_domain=domain,
            executable="/bin/test",
        )
    )

    assert isinstance(
        spec.execution_domain,
        NativeWorkerExecutionDomainSnapshot,
    )

    assert (
        spec.execution_domain.runtime_id
        == domain.runtime_id
    )

    assert (
        spec.execution_domain.backend
        == domain.backend
    )

    assert (
        spec.execution_domain.runtime_id
        == spec.runtime_id
    )

    assert spec.execution_domain is not domain


def test_c1_request_satisfies_b3_launch_resolver_socket() -> None:
    calls = []

    class Manager:
        def start(
            self,
            request,
        ):
            calls.append(
                request
            )

            return (
                NativeWorkerProcessRecord(
                    process_id=(
                        request.process_id
                    ),
                    runtime_id=(
                        request.runtime_id
                    ),
                    status="running",
                    created_at=(
                        "2026-08-20T00:00:00Z"
                    ),
                    updated_at=(
                        "2026-08-20T00:00:00Z"
                    ),
                    started_at=(
                        "2026-08-20T00:00:00Z"
                    ),
                    pid=42001,
                )
            )

    command = NativeWorkerCommand(
        protocol_version="1",
        request_id="req-c1-b3",
        worker_id="worker-c1",
        runtime_id=(
            "runtime-native-test"
        ),
        action="start",
        parameters={
            "process_id":
                "proc-c1-b3",
        },
    )

    spec = _spec(
        process_id="proc-c1-b3",
        runtime_id=(
            command.runtime_id
        ),
        executable=sys.executable,
        arguments=(
            "-c",
            "pass",
        ),
    )

    def resolver(
        received_command,
    ):
        assert received_command == (
            command
        )

        return (
            spec
            .to_process_launch_request()
        )

    executor = NativeWorkerCommandExecutor(
        process_manager=Manager(),  # type: ignore[arg-type]
        launch_resolver=resolver,
    )

    result = executor.execute(
        command
    )

    assert result.status == (
        "completed"
    )

    assert len(calls) == 1

    assert calls[0].argv == [
        sys.executable,
        "-c",
        "pass",
    ]


def test_environment_model_is_frozen() -> None:
    item = NativeWorkerEnvironmentVariable(
        name="MGAI_TEST",
        value="1",
    )

    with pytest.raises(
        ValidationError,
        match="frozen",
    ):
        item.value = "2"  # type: ignore[misc]



def test_execution_domain_input_is_snapshotted_without_aliasing() -> None:
    from backend.execution.models import (
        ExecutionDomainDevice,
    )

    domain = ExecutionDomain(
        runtime_id="runtime-c1-snapshot",
        backend="vulkan",
        devices=[
            ExecutionDomainDevice(
                device_id="GPU-A",
                vendor="amd",
            ),
        ],
        tensor_split=[
            1.0,
        ],
    )

    spec = NativeWorkerLaunchSpecification(
        process_id="proc-c1-snapshot",
        runtime_id="runtime-c1-snapshot",
        execution_domain=domain,
        executable="/bin/test",
    )

    assert spec.execution_domain is not domain

    assert (
        spec.execution_domain.devices
        is not domain.devices
    )

    assert (
        spec.execution_domain.tensor_split
        is not domain.tensor_split
    )

    assert [
        device.device_id
        for device
        in spec.execution_domain.devices
    ] == [
        "GPU-A",
    ]

    assert (
        spec.execution_domain.tensor_split
        == (
            1.0,
        )
    )


def test_execution_domain_snapshot_uses_immutable_tuples() -> None:
    from backend.execution.models import (
        ExecutionDomainDevice,
    )

    domain = ExecutionDomain(
        runtime_id="runtime-c1-tuples",
        backend="vulkan",
        devices=[
            ExecutionDomainDevice(
                device_id="GPU-A",
                vendor="amd",
            ),
            ExecutionDomainDevice(
                device_id="GPU-I",
                vendor="intel",
            ),
        ],
        tensor_split=[
            0.7,
            0.3,
        ],
    )

    spec = NativeWorkerLaunchSpecification(
        process_id="proc-c1-tuples",
        runtime_id="runtime-c1-tuples",
        execution_domain=domain,
        executable="/bin/test",
    )

    assert isinstance(
        spec.execution_domain.devices,
        tuple,
    )

    assert isinstance(
        spec.execution_domain.tensor_split,
        tuple,
    )

    assert (
        spec.execution_domain.tensor_split
        == (
            0.7,
            0.3,
        )
    )


def test_nested_execution_domain_snapshot_rejects_mutation() -> None:
    from backend.execution.models import (
        ExecutionDomainDevice,
    )

    domain = ExecutionDomain(
        runtime_id="runtime-c1-frozen",
        backend="vulkan",
        devices=[
            ExecutionDomainDevice(
                device_id="GPU-A",
                vendor="amd",
            ),
        ],
        tensor_split=[
            1.0,
        ],
    )

    spec = NativeWorkerLaunchSpecification(
        process_id="proc-c1-frozen",
        runtime_id="runtime-c1-frozen",
        execution_domain=domain,
        executable="/bin/test",
    )

    with pytest.raises(
        AttributeError,
    ):
        spec.execution_domain.devices.append(  # type: ignore[attr-defined]
            "invalid"
        )

    with pytest.raises(
        AttributeError,
    ):
        spec.execution_domain.tensor_split.append(  # type: ignore[attr-defined]
            0.5
        )

    with pytest.raises(
        ValidationError,
        match="frozen",
    ):
        spec.execution_domain.devices[
            0
        ].device_id = "GPU-MUTATED"  # type: ignore[misc]


def test_external_domain_mutation_cannot_change_c1_launch_truth() -> None:
    from backend.execution.models import (
        ExecutionDomainDevice,
    )

    domain = ExecutionDomain(
        runtime_id="runtime-c1-external",
        backend="vulkan",
        devices=[
            ExecutionDomainDevice(
                device_id="GPU-A",
                vendor="amd",
            ),
        ],
        tensor_split=[
            1.0,
        ],
    )

    spec = NativeWorkerLaunchSpecification(
        process_id="proc-c1-external",
        runtime_id="runtime-c1-external",
        execution_domain=domain,
        executable="/bin/test",
    )

    domain.devices[
        0
    ].device_id = "GPU-EXTERNAL"

    domain.devices.append(
        ExecutionDomainDevice(
            device_id="GPU-B",
            vendor="intel",
        )
    )

    domain.tensor_split.append(
        0.5
    )

    assert [
        device.device_id
        for device
        in spec.execution_domain.devices
    ] == [
        "GPU-A",
    ]

    assert (
        spec.execution_domain.tensor_split
        == (
            1.0,
        )
    )
