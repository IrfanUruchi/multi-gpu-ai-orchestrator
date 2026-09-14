from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)

import pytest

from pydantic import (
    ValidationError,
)

from backend.execution.models import (
    ExecutionDomain,
    ExecutionDomainDevice,
)

from backend.native_worker import (
    NativeWorkerIdentity,
    NativeWorkerInventory,
    NativeWorkerRuntimeCapability,
    NativeWorkerRuntimeState,
)

from backend.native_worker_launch_context import (
    NativeWorkerLaunchContext,
    NativeWorkerLaunchContextError,
    NativeWorkerLaunchInputs,
    NativeWorkerRuntimeLaunchSnapshot,
    build_native_worker_launch_context,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)

from backend.native_worker_registry import (
    NativeWorkerRecord,
)


NOW = datetime(
    2026,
    8,
    20,
    10,
    0,
    0,
    tzinfo=timezone.utc,
)


def _runtime_state(
    *,
    runtime_id: str = (
        "runtime-native-test"
    ),
    status: str = "ready",
    backend: str = "metal",
    executable_path: str | None = (
        "/opt/native/llama-server"
    ),
) -> NativeWorkerRuntimeState:
    capability = (
        NativeWorkerRuntimeCapability(
            runtime_id=runtime_id,
            provider="apple",
            backend=backend,
            supported_model_formats=[
                "gguf",
            ],
        )
    )

    kwargs = {
        "capability": capability,
        "status": status,
        "executable_path":
            executable_path,
        "version": "runtime-v1",
    }

    if status == "error":
        kwargs[
            "error"
        ] = "runtime failure"

    return NativeWorkerRuntimeState(
        **kwargs
    )


def _worker(
    *,
    worker_id: str = (
        "worker-native-test"
    ),
    runtime_state: (
        NativeWorkerRuntimeState
        | None
    ) = None,
) -> NativeWorkerRecord:
    identity = NativeWorkerIdentity(
        worker_id=worker_id,
        platform="macos",
        architecture="arm64",
    )

    inventory = NativeWorkerInventory(
        identity=identity,
        runtimes=[
            runtime_state
            or _runtime_state()
        ],
    )

    return NativeWorkerRecord(
        identity=identity,
        inventory=inventory,
        registered_at=NOW,
        last_heartbeat_at=NOW,
        last_sequence=1,
    )


def _domain(
    *,
    runtime_id: str = (
        "runtime-native-test"
    ),
    backend: str = "metal",
) -> ExecutionDomain:
    if backend == "cpu":
        return ExecutionDomain(
            runtime_id=runtime_id,
            backend="cpu",
        )

    return ExecutionDomain(
        runtime_id=runtime_id,
        backend=backend,
        devices=[
            ExecutionDomainDevice(
                device_id="DEVICE-0",
                vendor="apple",
            ),
        ],
        tensor_split=[
            1.0,
        ],
    )


def _command(
    *,
    worker_id: str = (
        "worker-native-test"
    ),
    runtime_id: str = (
        "runtime-native-test"
    ),
    action: str = "start",
    parameters: dict[
        str,
        str,
    ] | None = None,
) -> NativeWorkerCommand:
    return NativeWorkerCommand(
        protocol_version="1",
        request_id="req-c3-001",
        worker_id=worker_id,
        runtime_id=runtime_id,
        action=action,
        parameters=(
            parameters
            if parameters is not None
            else {
                "process_id":
                    "proc-c3-001",
            }
        ),
    )


def _inputs(
    *,
    model_format: str = "gguf",
) -> NativeWorkerLaunchInputs:
    return NativeWorkerLaunchInputs(
        model_path=(
            "/worker/models/"
            "model.gguf"
        ),
        model_name="model",
        model_format=model_format,
        context_size=8192,
        listen_host="127.0.0.1",
        listen_port=8080,
        parallel=1,
    )


def test_launch_inputs_normalize_text_and_format() -> None:
    inputs = NativeWorkerLaunchInputs(
        model_path=" /worker/model.gguf ",
        model_name=" model ",
        model_format=" GGUF ",
        context_size=8192,
        listen_host=" 127.0.0.1 ",
        listen_port=8080,
    )

    assert inputs.model_path == (
        "/worker/model.gguf"
    )

    assert inputs.model_name == "model"

    assert inputs.model_format == "gguf"

    assert inputs.listen_host == (
        "127.0.0.1"
    )


@pytest.mark.parametrize(
    "field,value",
    [
        (
            "model_path",
            "   ",
        ),
        (
            "model_name",
            "   ",
        ),
        (
            "listen_host",
            "   ",
        ),
    ],
)
def test_launch_inputs_reject_empty_text(
    field,
    value,
) -> None:
    payload = _inputs().model_dump()
    payload[field] = value

    with pytest.raises(
        ValidationError,
        match="must not be empty",
    ):
        NativeWorkerLaunchInputs(
            **payload
        )


@pytest.mark.parametrize(
    "field",
    [
        "model_path",
        "model_name",
        "model_format",
        "listen_host",
    ],
)
def test_launch_inputs_reject_nul(
    field,
) -> None:
    payload = _inputs().model_dump()
    payload[field] = "bad\x00value"

    with pytest.raises(
        ValidationError,
        match="must not contain NUL",
    ):
        NativeWorkerLaunchInputs(
            **payload
        )


@pytest.mark.parametrize(
    "field,value",
    [
        (
            "context_size",
            0,
        ),
        (
            "listen_port",
            0,
        ),
        (
            "listen_port",
            65536,
        ),
        (
            "parallel",
            0,
        ),
        (
            "parallel",
            65,
        ),
    ],
)
def test_launch_inputs_reject_invalid_numeric_geometry(
    field,
    value,
) -> None:
    payload = _inputs().model_dump()
    payload[field] = value

    with pytest.raises(
        ValidationError,
    ):
        NativeWorkerLaunchInputs(
            **payload
        )


@pytest.mark.parametrize(
    "status",
    [
        "ready",
        "running",
        "stopped",
    ],
)
def test_installed_runtime_states_are_launch_capable(
    status,
) -> None:
    state = _runtime_state(
        status=status
    )

    snapshot = (
        NativeWorkerRuntimeLaunchSnapshot
        .from_runtime_state(
            state
        )
    )

    assert snapshot.status == status

    assert snapshot.executable_path == (
        "/opt/native/llama-server"
    )


def test_not_installed_runtime_is_not_launch_capable() -> None:
    state = _runtime_state(
        status="not_installed",
        executable_path=None,
    )

    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="not in a launch-capable",
    ):
        (
            NativeWorkerRuntimeLaunchSnapshot
            .from_runtime_state(
                state
            )
        )


def test_error_runtime_is_not_launch_capable() -> None:
    state = _runtime_state(
        status="error",
        executable_path=None,
    )

    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="not in a launch-capable",
    ):
        (
            NativeWorkerRuntimeLaunchSnapshot
            .from_runtime_state(
                state
            )
        )


def test_context_uses_worker_reported_executable() -> None:
    context = (
        build_native_worker_launch_context(
            command=_command(),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )
    )

    assert context.runtime.executable_path == (
        "/opt/native/llama-server"
    )

    assert context.runtime.version == (
        "runtime-v1"
    )


def test_context_preserves_exact_worker_local_launch_inputs() -> None:
    inputs = _inputs()

    context = (
        build_native_worker_launch_context(
            command=_command(),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=inputs,
        )
    )

    assert context.launch == inputs

    assert context.launch.model_path == (
        "/worker/models/model.gguf"
    )

    assert context.launch.context_size == (
        8192
    )

    assert context.launch.listen_port == (
        8080
    )


def test_command_worker_must_match_registry_record() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="worker_id.*does not match",
    ):
        build_native_worker_launch_context(
            command=_command(
                worker_id="worker-other"
            ),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )


def test_command_domain_runtime_mismatch_fails_closed() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="runtime_id.*execution domain",
    ):
        build_native_worker_launch_context(
            command=_command(
                runtime_id="runtime-command"
            ),
            execution_domain=_domain(
                runtime_id="runtime-domain"
            ),
            worker_record=_worker(
                runtime_state=(
                    _runtime_state(
                        runtime_id=(
                            "runtime-command"
                        )
                    )
                )
            ),
            launch_inputs=_inputs(),
        )


def test_requested_runtime_must_exist_on_worker() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="exactly one requested runtime state",
    ):
        build_native_worker_launch_context(
            command=_command(
                runtime_id="runtime-missing"
            ),
            execution_domain=_domain(
                runtime_id="runtime-missing"
            ),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )


def test_runtime_backend_must_match_execution_domain() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="backend.*execution domain",
    ):
        build_native_worker_launch_context(
            command=_command(),
            execution_domain=_domain(
                backend="cpu"
            ),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )


def test_model_format_must_be_supported_by_runtime() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="model format.*not supported",
    ):
        build_native_worker_launch_context(
            command=_command(),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(
                model_format="safetensors"
            ),
        )


def test_launch_geometry_cannot_be_smuggled_through_command_parameters() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="must not be supplied through command parameters",
    ):
        build_native_worker_launch_context(
            command=_command(
                parameters={
                    "process_id":
                        "proc-c3-001",
                    "model_path":
                        "/untrusted/model.gguf",
                }
            ),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )


def test_blank_declared_process_id_fails_closed() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="process_id.*must not be empty",
    ):
        build_native_worker_launch_context(
            command=_command(
                parameters={
                    "process_id":
                        "   ",
                }
            ),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )


def test_restart_requires_process_id() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="restart.*requires process_id",
    ):
        build_native_worker_launch_context(
            command=_command(
                action="restart",
                parameters={},
            ),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )


def test_start_may_omit_declared_process_id() -> None:
    context = (
        build_native_worker_launch_context(
            command=_command(
                action="start",
                parameters={},
            ),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )
    )

    assert (
        context.declared_process_id
        is None
    )


def test_declared_process_id_is_preserved() -> None:
    context = (
        build_native_worker_launch_context(
            command=_command(
                parameters={
                    "process_id":
                        " proc-c3 ",
                }
            ),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )
    )

    assert context.declared_process_id == (
        "proc-c3"
    )


def test_non_launch_action_fails_closed() -> None:
    with pytest.raises(
        NativeWorkerLaunchContextError,
        match="only start or restart",
    ):
        build_native_worker_launch_context(
            command=_command(
                action="inspect",
            ),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )


def test_runtime_state_is_snapshotted_without_alias() -> None:
    worker = _worker()

    context = (
        build_native_worker_launch_context(
            command=_command(),
            execution_domain=_domain(),
            worker_record=worker,
            launch_inputs=_inputs(),
        )
    )

    state = (
        worker.inventory.runtimes[
            0
        ]
    )

    state.executable_path = (
        "/mutated/llama-server"
    )

    state.capability.supported_model_formats.append(
        "safetensors"
    )

    assert context.runtime.executable_path == (
        "/opt/native/llama-server"
    )

    assert (
        context.runtime.supported_model_formats
        == (
            "gguf",
        )
    )


def test_execution_domain_is_snapshotted_without_alias() -> None:
    domain = _domain()

    context = (
        build_native_worker_launch_context(
            command=_command(),
            execution_domain=domain,
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )
    )

    domain.devices[
        0
    ].device_id = "MUTATED"

    domain.tensor_split.append(
        0.5
    )

    assert (
        context.execution_domain.devices[
            0
        ].device_id
        == "DEVICE-0"
    )

    assert (
        context.execution_domain.tensor_split
        == (
            1.0,
        )
    )


def test_launch_inputs_are_frozen() -> None:
    inputs = _inputs()

    with pytest.raises(
        ValidationError,
        match="frozen",
    ):
        inputs.listen_port = 9999  # type: ignore[misc]


def test_runtime_snapshot_is_frozen() -> None:
    snapshot = (
        NativeWorkerRuntimeLaunchSnapshot
        .from_runtime_state(
            _runtime_state()
        )
    )

    with pytest.raises(
        ValidationError,
        match="frozen",
    ):
        snapshot.executable_path = (  # type: ignore[misc]
            "/mutated"
        )


def test_launch_context_is_frozen() -> None:
    context = (
        build_native_worker_launch_context(
            command=_command(),
            execution_domain=_domain(),
            worker_record=_worker(),
            launch_inputs=_inputs(),
        )
    )

    assert isinstance(
        context,
        NativeWorkerLaunchContext,
    )

    with pytest.raises(
        ValidationError,
        match="frozen",
    ):
        context.runtime_id = (  # type: ignore[misc]
            "mutated"
        )
