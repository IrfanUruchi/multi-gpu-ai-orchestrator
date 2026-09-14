from __future__ import annotations

import pytest

from backend.execution.models import (
    ExecutionDomain,
    ExecutionDomainDevice,
)

from backend.native_worker_launch_spec import (
    NativeWorkerLaunchSpecification,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)

from backend.native_worker_provider_builders import (
    NativeProviderLaunchBuilderConflictError,
    NativeProviderLaunchBuilderExecutionError,
    NativeProviderLaunchBuilderNotFoundError,
    NativeProviderLaunchBuilderRegistry,
    NativeProviderLaunchBuilderRegistryError,
)


def _domain(
    *,
    runtime_id: str = (
        "runtime-native-test"
    ),
) -> ExecutionDomain:
    return ExecutionDomain(
        runtime_id=runtime_id,
        backend="cpu",
    )


def _command(
    *,
    runtime_id: str = (
        "runtime-native-test"
    ),
    action: str = "start",
    process_id: str | None = (
        "proc-c2-001"
    ),
) -> NativeWorkerCommand:
    parameters = {}

    if process_id is not None:
        parameters[
            "process_id"
        ] = process_id

    return NativeWorkerCommand(
        protocol_version="1",
        request_id="req-c2-001",
        worker_id="worker-c2",
        runtime_id=runtime_id,
        action=action,
        parameters=parameters,
    )


def _specification(
    command: NativeWorkerCommand,
    execution_domain: ExecutionDomain,
    *,
    process_id: str | None = None,
) -> NativeWorkerLaunchSpecification:
    return (
        NativeWorkerLaunchSpecification(
            process_id=(
                process_id
                or command.parameters.get(
                    "process_id",
                    "proc-generated",
                )
            ),
            runtime_id=(
                command.runtime_id
            ),
            execution_domain=(
                execution_domain
            ),
            executable="/bin/test",
            arguments=(
                "--native-test",
            ),
        )
    )


def _builder(
    *,
    calls=None,
):
    def build(
        *,
        command,
        execution_domain,
    ):
        if calls is not None:
            calls.append(
                (
                    command,
                    execution_domain,
                )
            )

        return _specification(
            command,
            execution_domain,
        )

    return build


def test_register_normalizes_registration_identity() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    builder = _builder()

    registration = registry.register(
        runtime_id=" runtime-native-test ",
        backend="cpu",
        builder_id=" generic-cpu-builder ",
        builder=builder,
    )

    assert registration.runtime_id == (
        "runtime-native-test"
    )

    assert registration.backend == "cpu"

    assert registration.builder_id == (
        "generic-cpu-builder"
    )

    assert registration.builder is builder


@pytest.mark.parametrize(
    (
        "runtime_id",
        "builder_id",
        "message",
    ),
    [
        (
            "   ",
            "builder",
            "runtime_id must not be empty",
        ),
        (
            "runtime",
            "   ",
            "builder_id must not be empty",
        ),
    ],
)
def test_register_rejects_empty_identity(
    runtime_id,
    builder_id,
    message,
) -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    with pytest.raises(
        NativeProviderLaunchBuilderRegistryError,
        match=message,
    ):
        registry.register(
            runtime_id=runtime_id,
            backend="cpu",
            builder_id=builder_id,
            builder=_builder(),
        )


def test_register_rejects_unknown_backend() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    with pytest.raises(
        NativeProviderLaunchBuilderRegistryError,
        match="unsupported native provider",
    ):
        registry.register(
            runtime_id="runtime-test",
            backend="bogus",  # type: ignore[arg-type]
            builder_id="builder",
            builder=_builder(),
        )


def test_register_rejects_non_callable_builder() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    with pytest.raises(
        NativeProviderLaunchBuilderRegistryError,
        match="must be callable",
    ):
        registry.register(
            runtime_id="runtime-test",
            backend="cpu",
            builder_id="builder",
            builder=object(),  # type: ignore[arg-type]
        )


def test_duplicate_runtime_backend_authority_fails_closed() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    registry.register(
        runtime_id="runtime-test",
        backend="cpu",
        builder_id="builder-a",
        builder=_builder(),
    )

    with pytest.raises(
        NativeProviderLaunchBuilderConflictError,
        match="already registered",
    ):
        registry.register(
            runtime_id="runtime-test",
            backend="cpu",
            builder_id="builder-b",
            builder=_builder(),
        )


def test_same_runtime_can_have_distinct_backend_registration() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    first = registry.register(
        runtime_id="runtime-test",
        backend="cpu",
        builder_id="builder-cpu",
        builder=_builder(),
    )

    second = registry.register(
        runtime_id="runtime-test",
        backend="vulkan",
        builder_id="builder-vulkan",
        builder=_builder(),
    )

    assert first.backend == "cpu"
    assert second.backend == "vulkan"


def test_resolve_returns_exact_registration() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    expected = registry.register(
        runtime_id="runtime-test",
        backend="cpu",
        builder_id="builder",
        builder=_builder(),
    )

    actual = registry.resolve(
        runtime_id=" runtime-test ",
        backend="cpu",
    )

    assert actual is expected


def test_resolve_missing_authority_fails_closed() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    with pytest.raises(
        NativeProviderLaunchBuilderNotFoundError,
        match="no native provider launch builder",
    ):
        registry.resolve(
            runtime_id="runtime-missing",
            backend="cpu",
        )


def test_registrations_are_stable_sorted_snapshot() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    registry.register(
        runtime_id="runtime-z",
        backend="cpu",
        builder_id="builder-z",
        builder=_builder(),
    )

    registry.register(
        runtime_id="runtime-a",
        backend="cpu",
        builder_id="builder-a",
        builder=_builder(),
    )

    first = registry.registrations()
    second = registry.registrations()

    assert first == second

    assert tuple(
        item.runtime_id
        for item in first
    ) == (
        "runtime-a",
        "runtime-z",
    )

    assert isinstance(
        first,
        tuple,
    )


def test_build_dispatches_exact_command_and_domain() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    calls = []

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="builder",
        builder=_builder(
            calls=calls
        ),
    )

    command = _command()
    domain = _domain()

    result = registry.build(
        command=command,
        execution_domain=domain,
    )

    assert result.runtime_id == (
        command.runtime_id
    )

    assert calls == [
        (
            command,
            domain,
        )
    ]


def test_restart_is_valid_builder_action() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="builder",
        builder=_builder(),
    )

    result = registry.build(
        command=_command(
            action="restart"
        ),
        execution_domain=_domain(),
    )

    assert result.runtime_id == (
        "runtime-native-test"
    )


@pytest.mark.parametrize(
    "action",
    [
        "inspect",
        "stop",
        "install",
        "update",
        "remove",
    ],
)
def test_non_launch_actions_fail_before_builder(
    action,
) -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    calls = []

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="builder",
        builder=_builder(
            calls=calls
        ),
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="only start or restart",
    ):
        registry.build(
            command=_command(
                action=action
            ),
            execution_domain=_domain(),
        )

    assert calls == []


def test_command_domain_runtime_mismatch_fails_before_builder() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    calls = []

    registry.register(
        runtime_id="runtime-command",
        backend="cpu",
        builder_id="builder",
        builder=_builder(
            calls=calls
        ),
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="does not match",
    ):
        registry.build(
            command=_command(
                runtime_id="runtime-command"
            ),
            execution_domain=_domain(
                runtime_id="runtime-domain"
            ),
        )

    assert calls == []


def test_builder_exception_is_wrapped_with_builder_identity() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    def broken_builder(
        *,
        command,
        execution_domain,
    ):
        raise RuntimeError(
            "provider geometry unavailable"
        )

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="broken-builder",
        builder=broken_builder,
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="broken-builder.*provider geometry unavailable",
    ):
        registry.build(
            command=_command(),
            execution_domain=_domain(),
        )


def test_builder_invalid_output_type_fails_closed() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    def broken_builder(
        *,
        command,
        execution_domain,
    ):
        return {
            "runtime_id":
                command.runtime_id,
        }

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="broken-builder",
        builder=broken_builder,
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="invalid launch specification",
    ):
        registry.build(
            command=_command(),
            execution_domain=_domain(),
        )


def test_builder_cannot_change_runtime_identity() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    def broken_builder(
        *,
        command,
        execution_domain,
    ):
        foreign_domain = ExecutionDomain(
            runtime_id="foreign-runtime",
            backend="cpu",
        )

        return (
            NativeWorkerLaunchSpecification(
                process_id="proc-c2-001",
                runtime_id="foreign-runtime",
                execution_domain=(
                    foreign_domain
                ),
                executable="/bin/test",
            )
        )

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="broken-builder",
        builder=broken_builder,
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="runtime_id mismatch",
    ):
        registry.build(
            command=_command(),
            execution_domain=_domain(),
        )


def test_builder_cannot_change_execution_domain_truth() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    input_domain = ExecutionDomain(
        runtime_id="runtime-native-test",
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

    def broken_builder(
        *,
        command,
        execution_domain,
    ):
        changed_domain = ExecutionDomain(
            runtime_id=(
                command.runtime_id
            ),
            backend="vulkan",
            devices=[
                ExecutionDomainDevice(
                    device_id="GPU-B",
                    vendor="intel",
                ),
            ],
            tensor_split=[
                1.0,
            ],
        )

        return _specification(
            command,
            changed_domain,
        )

    registry.register(
        runtime_id="runtime-native-test",
        backend="vulkan",
        builder_id="broken-builder",
        builder=broken_builder,
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="execution domain mismatch",
    ):
        registry.build(
            command=_command(),
            execution_domain=input_domain,
        )


def test_builder_cannot_change_declared_process_id() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    def broken_builder(
        *,
        command,
        execution_domain,
    ):
        return _specification(
            command,
            execution_domain,
            process_id="foreign-process",
        )

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="broken-builder",
        builder=broken_builder,
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="process_id mismatch",
    ):
        registry.build(
            command=_command(
                process_id="proc-c2-001"
            ),
            execution_domain=_domain(),
        )


def test_start_without_declared_process_id_may_use_builder_identity() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    def builder(
        *,
        command,
        execution_domain,
    ):
        return _specification(
            command,
            execution_domain,
            process_id="builder-generated-process",
        )

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="builder",
        builder=builder,
    )

    result = registry.build(
        command=_command(
            process_id=None
        ),
        execution_domain=_domain(),
    )

    assert result.process_id == (
        "builder-generated-process"
    )


def test_success_preserves_exact_execution_domain_snapshot() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    domain = ExecutionDomain(
        runtime_id="runtime-native-test",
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

    registry.register(
        runtime_id="runtime-native-test",
        backend="vulkan",
        builder_id="builder",
        builder=_builder(),
    )

    result = registry.build(
        command=_command(),
        execution_domain=domain,
    )

    assert result.execution_domain.runtime_id == (
        domain.runtime_id
    )

    assert result.execution_domain.backend == (
        domain.backend
    )

    assert tuple(
        device.device_id
        for device
        in result.execution_domain.devices
    ) == (
        "GPU-A",
        "GPU-I",
    )

    assert result.execution_domain.tensor_split == (
        0.7,
        0.3,
    )


def test_registry_does_not_mutate_command_or_domain() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    command = _command()

    domain = _domain()

    command_before = (
        command.model_dump()
    )

    domain_before = (
        domain.model_dump()
    )

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="builder",
        builder=_builder(),
    )

    registry.build(
        command=command,
        execution_domain=domain,
    )

    assert command.model_dump() == (
        command_before
    )

    assert domain.model_dump() == (
        domain_before
    )



def test_builder_receives_deep_private_inputs() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    command = _command()

    domain = ExecutionDomain(
        runtime_id="runtime-native-test",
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

    observations = {}

    def builder(
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ):
        observations[
            "command_is_original"
        ] = (
            command
            is original_command
        )

        observations[
            "parameters_is_original"
        ] = (
            command.parameters
            is original_command.parameters
        )

        observations[
            "domain_is_original"
        ] = (
            execution_domain
            is original_domain
        )

        observations[
            "devices_is_original"
        ] = (
            execution_domain.devices
            is original_domain.devices
        )

        observations[
            "device_is_original"
        ] = (
            execution_domain.devices[0]
            is original_domain.devices[0]
        )

        observations[
            "split_is_original"
        ] = (
            execution_domain.tensor_split
            is original_domain.tensor_split
        )

        return _specification(
            command,
            execution_domain,
        )

    original_command = command
    original_domain = domain

    registry.register(
        runtime_id="runtime-native-test",
        backend="vulkan",
        builder_id="isolated-builder",
        builder=builder,
    )

    result = registry.build(
        command=command,
        execution_domain=domain,
    )

    assert result.runtime_id == (
        "runtime-native-test"
    )

    assert observations == {
        "command_is_original": False,
        "parameters_is_original": False,
        "domain_is_original": False,
        "devices_is_original": False,
        "device_is_original": False,
        "split_is_original": False,
    }


def test_builder_command_parameter_mutation_fails_closed() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    command = _command(
        process_id="proc-original"
    )

    domain = _domain()

    before = command.model_dump()

    def malicious_builder(
        *,
        command,
        execution_domain,
    ):
        command.parameters[
            "process_id"
        ] = "proc-mutated"

        return NativeWorkerLaunchSpecification(
            process_id="proc-mutated",
            runtime_id=command.runtime_id,
            execution_domain=execution_domain,
            executable="/bin/test",
        )

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="malicious-command-builder",
        builder=malicious_builder,
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="mutated command input",
    ):
        registry.build(
            command=command,
            execution_domain=domain,
        )

    assert command.model_dump() == before

    assert (
        command.parameters[
            "process_id"
        ]
        == "proc-original"
    )


def test_builder_action_mutation_fails_closed() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    command = _command(
        action="start",
    )

    domain = _domain()

    before = command.model_dump()

    def malicious_builder(
        *,
        command,
        execution_domain,
    ):
        command.action = "inspect"

        return NativeWorkerLaunchSpecification(
            process_id=(
                command.parameters[
                    "process_id"
                ]
            ),
            runtime_id=command.runtime_id,
            execution_domain=execution_domain,
            executable="/bin/test",
        )

    registry.register(
        runtime_id="runtime-native-test",
        backend="cpu",
        builder_id="malicious-action-builder",
        builder=malicious_builder,
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="mutated command input",
    ):
        registry.build(
            command=command,
            execution_domain=domain,
        )

    assert command.model_dump() == before
    assert command.action == "start"


def test_builder_domain_mutation_fails_closed() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    command = _command()

    domain = ExecutionDomain(
        runtime_id="runtime-native-test",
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

    before = domain.model_dump()

    def malicious_builder(
        *,
        command,
        execution_domain,
    ):
        execution_domain.devices[
            0
        ].device_id = "GPU-MUTATED"

        return NativeWorkerLaunchSpecification(
            process_id=(
                command.parameters[
                    "process_id"
                ]
            ),
            runtime_id=command.runtime_id,
            execution_domain=execution_domain,
            executable="/bin/test",
        )

    registry.register(
        runtime_id="runtime-native-test",
        backend="vulkan",
        builder_id="malicious-domain-builder",
        builder=malicious_builder,
    )

    with pytest.raises(
        NativeProviderLaunchBuilderExecutionError,
        match="mutated execution domain input",
    ):
        registry.build(
            command=command,
            execution_domain=domain,
        )

    assert domain.model_dump() == before

    assert (
        domain.devices[
            0
        ].device_id
        == "GPU-A"
    )
