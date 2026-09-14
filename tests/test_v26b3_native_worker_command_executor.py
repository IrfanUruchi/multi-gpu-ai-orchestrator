from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)

from pathlib import Path
import sys

import pytest

from backend.native_worker_command_executor import (
    NativeWorkerCommandExecutionError,
    NativeWorkerCommandExecutor,
)

from backend.native_worker_host_process import (
    SubprocessNativeWorkerSpawner,
)

from backend.native_worker_processes import (
    NativeWorkerProcessError,
    NativeWorkerProcessLaunchRequest,
    NativeWorkerProcessManager,
    NativeWorkerProcessRecord,
    NativeWorkerProcessStore,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
    validate_native_worker_command_result,
)


NOW = datetime(
    2026,
    8,
    20,
    9,
    45,
    0,
    tzinfo=timezone.utc,
)


def _command(
    *,
    action: str,
    parameters: (
        dict[str, str]
        | None
    ) = None,
    request_id: str = "req-b3-001",
    runtime_id: str = (
        "runtime-native-test"
    ),
) -> NativeWorkerCommand:
    return NativeWorkerCommand(
        protocol_version="1",
        request_id=request_id,
        worker_id="worker-b3",
        runtime_id=runtime_id,
        action=action,
        parameters=parameters or {},
    )


def _record(
    *,
    process_id: str = "proc-b3-001",
    runtime_id: str = (
        "runtime-native-test"
    ),
    status: str = "running",
    pid: int | None = 33001,
    exit_code: int | None = None,
    error: str | None = None,
) -> NativeWorkerProcessRecord:
    return NativeWorkerProcessRecord(
        process_id=process_id,
        runtime_id=runtime_id,
        status=status,
        created_at=NOW,
        updated_at=NOW,
        started_at=(
            NOW
            if pid is not None
            else None
        ),
        stopped_at=(
            NOW
            if status
            in {
                "stopped",
                "error",
                "interrupted",
            }
            else None
        ),
        pid=pid,
        exit_code=exit_code,
        error=error,
    )


class RecordingManager:
    def __init__(self) -> None:
        self.calls = []

        self.inspect_record = (
            _record()
        )

        self.start_record = (
            _record()
        )

        self.stop_record = (
            _record(
                status="stopped",
                pid=33001,
                exit_code=0,
            )
        )

        self.restart_record = (
            _record(
                pid=33002,
            )
        )

        self.failure: (
            BaseException
            | None
        ) = None

    def _maybe_fail(self) -> None:
        if self.failure is not None:
            raise self.failure

    def inspect(
        self,
        process_id,
    ):
        self.calls.append(
            (
                "inspect",
                process_id,
            )
        )

        self._maybe_fail()

        return self.inspect_record

    def start(
        self,
        request,
    ):
        self.calls.append(
            (
                "start",
                request,
            )
        )

        self._maybe_fail()

        return self.start_record

    def stop(
        self,
        process_id,
        timeout=10.0,
    ):
        self.calls.append(
            (
                "stop",
                process_id,
                timeout,
            )
        )

        self._maybe_fail()

        return self.stop_record

    def restart(
        self,
        request,
        timeout=10.0,
    ):
        self.calls.append(
            (
                "restart",
                request,
                timeout,
            )
        )

        self._maybe_fail()

        return self.restart_record


def _launch_request(
    command: NativeWorkerCommand,
) -> NativeWorkerProcessLaunchRequest:
    process_id = (
        command.parameters.get(
            "process_id",
            "proc-b3-001",
        )
    )

    return (
        NativeWorkerProcessLaunchRequest(
            process_id=process_id,
            runtime_id=command.runtime_id,
            argv=[
                sys.executable,
                "-c",
                "pass",
            ],
        )
    )


def test_executor_rejects_invalid_stop_timeout() -> None:
    manager = RecordingManager()

    with pytest.raises(
        NativeWorkerCommandExecutionError,
        match="stop_timeout must be positive",
    ):
        NativeWorkerCommandExecutor(
            process_manager=manager,  # type: ignore[arg-type]
            stop_timeout=0,
        )

    with pytest.raises(
        NativeWorkerCommandExecutionError,
        match="stop_timeout must be positive",
    ):
        NativeWorkerCommandExecutor(
            process_manager=manager,  # type: ignore[arg-type]
            stop_timeout=True,
        )


def test_inspect_requires_process_id() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    command = _command(
        action="inspect"
    )

    result = executor.execute(
        command
    )

    assert result.status == "error"

    assert (
        "requires process_id"
        in result.error
    )

    assert manager.calls == []

    assert (
        validate_native_worker_command_result(
            command=command,
            result=result,
        )
        == result
    )


def test_inspect_rejects_unknown_lifecycle_parameters() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    result = executor.execute(
        _command(
            action="inspect",
            parameters={
                "process_id":
                    "proc-b3-001",
                "model_path":
                    "/models/test.gguf",
            },
        )
    )

    assert result.status == "error"

    assert (
        "unsupported native-worker "
        "lifecycle parameters"
        in result.error
    )

    assert manager.calls == []


def test_inspect_preserves_protocol_identity() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    command = _command(
        action="inspect",
        parameters={
            "process_id":
                "proc-b3-001",
        },
        request_id="req-b3-inspect",
    )

    result = executor.execute(
        command
    )

    assert result.status == "completed"
    assert result.error is None

    assert result.protocol_version == (
        command.protocol_version
    )

    assert result.request_id == (
        command.request_id
    )

    assert result.worker_id == (
        command.worker_id
    )

    assert result.runtime_id == (
        command.runtime_id
    )

    assert result.action == (
        command.action
    )

    assert result.details[
        "process_id"
    ] == "proc-b3-001"

    assert result.details[
        "process_status"
    ] == "running"

    assert result.details[
        "pid"
    ] == "33001"

    assert manager.calls == [
        (
            "inspect",
            "proc-b3-001",
        )
    ]


def test_stop_preflights_runtime_and_uses_timeout() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        stop_timeout=3.5,
    )

    result = executor.execute(
        _command(
            action="stop",
            parameters={
                "process_id":
                    "proc-b3-001",
            },
        )
    )

    assert result.status == "completed"

    assert result.details[
        "process_status"
    ] == "stopped"

    assert result.details[
        "exit_code"
    ] == "0"

    assert manager.calls == [
        (
            "inspect",
            "proc-b3-001",
        ),
        (
            "stop",
            "proc-b3-001",
            3.5,
        ),
    ]


def test_stop_runtime_mismatch_fails_before_stop() -> None:
    manager = RecordingManager()

    manager.inspect_record = (
        _record(
            runtime_id="different-runtime",
        )
    )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    result = executor.execute(
        _command(
            action="stop",
            parameters={
                "process_id":
                    "proc-b3-001",
            },
        )
    )

    assert result.status == "error"

    assert (
        "runtime_id mismatch"
        in result.error
    )

    assert manager.calls == [
        (
            "inspect",
            "proc-b3-001",
        )
    ]


def test_start_uses_injected_launch_resolver() -> None:
    manager = RecordingManager()

    resolved = []

    def resolver(command):
        resolved.append(
            command
        )

        return _launch_request(
            command
        )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=resolver,
    )

    command = _command(
        action="start",
        parameters={
            "process_id":
                "proc-b3-001",
            "model_path":
                "/models/test.gguf",
        },
    )

    result = executor.execute(
        command
    )

    assert result.status == "completed"

    assert resolved == [
        command
    ]

    assert len(manager.calls) == 1

    name, request = (
        manager.calls[0]
    )

    assert name == "start"

    assert request.process_id == (
        "proc-b3-001"
    )

    assert request.runtime_id == (
        command.runtime_id
    )


def test_start_without_resolver_fails_closed() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    result = executor.execute(
        _command(
            action="start",
            parameters={
                "process_id":
                    "proc-b3-001",
            },
        )
    )

    assert result.status == "error"

    assert (
        "requires a launch resolver"
        in result.error
    )

    assert manager.calls == []


def test_start_rejects_resolved_runtime_mismatch() -> None:
    manager = RecordingManager()

    def resolver(command):
        return (
            NativeWorkerProcessLaunchRequest(
                process_id="proc-b3-001",
                runtime_id="wrong-runtime",
                argv=[
                    sys.executable,
                    "-c",
                    "pass",
                ],
            )
        )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=resolver,
    )

    result = executor.execute(
        _command(
            action="start",
            parameters={
                "process_id":
                    "proc-b3-001",
            },
        )
    )

    assert result.status == "error"

    assert (
        "runtime_id mismatch"
        in result.error
    )

    assert manager.calls == []


def test_start_rejects_declared_process_id_mismatch() -> None:
    manager = RecordingManager()

    def resolver(command):
        return (
            NativeWorkerProcessLaunchRequest(
                process_id="different-process",
                runtime_id=command.runtime_id,
                argv=[
                    sys.executable,
                    "-c",
                    "pass",
                ],
            )
        )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=resolver,
    )

    result = executor.execute(
        _command(
            action="start",
            parameters={
                "process_id":
                    "proc-b3-001",
            },
        )
    )

    assert result.status == "error"

    assert (
        "process_id mismatch"
        in result.error
    )

    assert manager.calls == []


def test_restart_requires_process_id() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=_launch_request,
    )

    result = executor.execute(
        _command(
            action="restart"
        )
    )

    assert result.status == "error"

    assert (
        "requires process_id"
        in result.error
    )

    assert manager.calls == []


def test_restart_preflights_and_resolves_launch() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=_launch_request,
        stop_timeout=2.25,
    )

    command = _command(
        action="restart",
        parameters={
            "process_id":
                "proc-b3-001",
            "model_path":
                "/models/test.gguf",
        },
    )

    result = executor.execute(
        command
    )

    assert result.status == "completed"

    assert len(manager.calls) == 2

    assert manager.calls[0] == (
        "inspect",
        "proc-b3-001",
    )

    name, request, timeout = (
        manager.calls[1]
    )

    assert name == "restart"

    assert request.process_id == (
        "proc-b3-001"
    )

    assert timeout == 2.25


@pytest.mark.parametrize(
    "action",
    [
        "install",
        "update",
        "remove",
    ],
)
def test_runtime_mutation_actions_fail_closed(
    action,
) -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=_launch_request,
    )

    result = executor.execute(
        _command(
            action=action
        )
    )

    assert result.status == "error"

    assert result.error is not None

    assert (
        "not executable by V2.6B3"
        in result.error
    )

    assert manager.calls == []


def test_process_manager_error_becomes_protocol_error_result() -> None:
    manager = RecordingManager()

    manager.failure = (
        NativeWorkerProcessError(
            "process evidence unavailable"
        )
    )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    command = _command(
        action="inspect",
        parameters={
            "process_id":
                "proc-b3-001",
        },
    )

    result = executor.execute(
        command
    )

    assert result.status == "error"

    assert result.error == (
        "process evidence unavailable"
    )

    assert (
        validate_native_worker_command_result(
            command=command,
            result=result,
        )
        == result
    )


def test_launch_resolver_exception_becomes_protocol_error_result() -> None:
    manager = RecordingManager()

    def resolver(command):
        raise RuntimeError(
            "launch specification unavailable"
        )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=resolver,
    )

    result = executor.execute(
        _command(
            action="start"
        )
    )

    assert result.status == "error"

    assert result.error == (
        "launch specification unavailable"
    )

    assert manager.calls == []


def test_executor_never_emits_accepted_status() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    completed = executor.execute(
        _command(
            action="inspect",
            parameters={
                "process_id":
                    "proc-b3-001",
            },
        )
    )

    failed = executor.execute(
        _command(
            action="install"
        )
    )

    assert completed.status == (
        "completed"
    )

    assert failed.status == "error"

    assert completed.status != (
        "accepted"
    )

    assert failed.status != (
        "accepted"
    )


def test_real_command_to_b2_start_inspect_stop(
    tmp_path: Path,
) -> None:
    process_id = (
        "proc-b3-real-001"
    )

    manager = NativeWorkerProcessManager(
        store=(
            NativeWorkerProcessStore(
                tmp_path
                / "processes.json"
            )
        ),
        spawner=(
            SubprocessNativeWorkerSpawner()
        ),
    )

    def resolver(
        command: NativeWorkerCommand,
    ):
        return (
            NativeWorkerProcessLaunchRequest(
                process_id=(
                    command.parameters[
                        "process_id"
                    ]
                ),
                runtime_id=(
                    command.runtime_id
                ),
                argv=[
                    sys.executable,
                    "-c",
                    (
                        "import time;"
                        "time.sleep(30)"
                    ),
                ],
            )
        )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,
        launch_resolver=resolver,
        stop_timeout=2.0,
    )

    try:
        start_command = _command(
            action="start",
            request_id=(
                "req-b3-real-start"
            ),
            parameters={
                "process_id":
                    process_id,
            },
        )

        started = executor.execute(
            start_command
        )

        assert started.status == (
            "completed"
        )

        assert started.details[
            "process_id"
        ] == process_id

        assert started.details[
            "process_status"
        ] == "running"

        inspect_command = _command(
            action="inspect",
            request_id=(
                "req-b3-real-inspect"
            ),
            parameters={
                "process_id":
                    process_id,
            },
        )

        inspected = executor.execute(
            inspect_command
        )

        assert inspected.status == (
            "completed"
        )

        assert inspected.details[
            "process_status"
        ] == "running"

        stop_command = _command(
            action="stop",
            request_id=(
                "req-b3-real-stop"
            ),
            parameters={
                "process_id":
                    process_id,
            },
        )

        stopped = executor.execute(
            stop_command
        )

        assert stopped.status == (
            "completed"
        )

        assert stopped.details[
            "process_status"
        ] == "stopped"

    finally:
        handle = manager._handles.get(
            process_id
        )

        if handle is not None:
            if handle.poll() is None:
                handle.kill()

            handle.wait(
                timeout=5.0
            )


def test_real_natural_exit_flows_through_command_bridge(
    tmp_path: Path,
) -> None:
    process_id = (
        "proc-b3-real-exit"
    )

    manager = NativeWorkerProcessManager(
        store=(
            NativeWorkerProcessStore(
                tmp_path
                / "processes.json"
            )
        ),
        spawner=(
            SubprocessNativeWorkerSpawner()
        ),
    )

    def resolver(
        command: NativeWorkerCommand,
    ):
        return (
            NativeWorkerProcessLaunchRequest(
                process_id=process_id,
                runtime_id=(
                    command.runtime_id
                ),
                argv=[
                    sys.executable,
                    "-c",
                    (
                        "import sys;"
                        "sys.exit(7)"
                    ),
                ],
            )
        )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,
        launch_resolver=resolver,
    )

    started = executor.execute(
        _command(
            action="start",
            request_id=(
                "req-b3-exit-start"
            ),
            parameters={
                "process_id":
                    process_id,
            },
        )
    )

    assert started.status == (
        "completed"
    )

    handle = manager._handles[
        process_id
    ]

    assert handle.wait(
        timeout=5.0
    ) == 7

    inspected = executor.execute(
        _command(
            action="inspect",
            request_id=(
                "req-b3-exit-inspect"
            ),
            parameters={
                "process_id":
                    process_id,
            },
        )
    )

    assert inspected.status == (
        "completed"
    )

    assert inspected.details[
        "process_status"
    ] == "stopped"

    assert inspected.details[
        "exit_code"
    ] == "7"



def test_a5_acknowledged_command_accepts_b3_completed_result(
    tmp_path: Path,
) -> None:
    from backend.native_worker_commands import (
        NativeWorkerCommandStore,
    )

    from backend.native_worker_protocol import (
        NativeWorkerCommandResult,
    )

    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        action="inspect",
        request_id="req-b3-a5-completed",
        parameters={
            "process_id":
                "proc-b3-001",
        },
    )

    queued = store.enqueue(
        command
    )

    assert queued.status == "queued"

    delivered = store.claim_next(
        command.worker_id
    )

    assert delivered is not None
    assert delivered.status == "delivered"
    assert delivered.command == command

    accepted = (
        NativeWorkerCommandResult(
            protocol_version=(
                command.protocol_version
            ),
            request_id=(
                command.request_id
            ),
            worker_id=(
                command.worker_id
            ),
            runtime_id=(
                command.runtime_id
            ),
            action=command.action,
            status="accepted",
        )
    )

    acknowledged = store.submit_result(
        accepted
    )

    assert (
        acknowledged.status
        == "acknowledged"
    )

    assert (
        acknowledged.acknowledged_at
        is not None
    )

    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    terminal = executor.execute(
        delivered.command
    )

    assert terminal.status == "completed"

    completed = store.submit_result(
        terminal
    )

    assert completed.status == "completed"
    assert completed.result == terminal

    assert (
        completed.acknowledged_at
        is not None
    )

    assert (
        validate_native_worker_command_result(
            command=command,
            result=terminal,
        )
        == terminal
    )


def test_a5_acknowledged_command_accepts_b3_error_result(
    tmp_path: Path,
) -> None:
    from backend.native_worker_commands import (
        NativeWorkerCommandStore,
    )

    from backend.native_worker_protocol import (
        NativeWorkerCommandResult,
    )

    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        action="install",
        request_id="req-b3-a5-error",
    )

    store.enqueue(
        command
    )

    delivered = store.claim_next(
        command.worker_id
    )

    assert delivered is not None
    assert delivered.status == "delivered"

    accepted = (
        NativeWorkerCommandResult(
            protocol_version=(
                command.protocol_version
            ),
            request_id=(
                command.request_id
            ),
            worker_id=(
                command.worker_id
            ),
            runtime_id=(
                command.runtime_id
            ),
            action=command.action,
            status="accepted",
        )
    )

    acknowledged = store.submit_result(
        accepted
    )

    assert (
        acknowledged.status
        == "acknowledged"
    )

    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    terminal = executor.execute(
        delivered.command
    )

    assert terminal.status == "error"
    assert terminal.error is not None

    failed = store.submit_result(
        terminal
    )

    assert failed.status == "error"
    assert failed.result == terminal

    assert (
        failed.acknowledged_at
        is not None
    )

    assert (
        validate_native_worker_command_result(
            command=command,
            result=terminal,
        )
        == terminal
    )


def test_inspect_process_error_state_is_completed_command() -> None:
    manager = RecordingManager()

    manager.inspect_record = (
        _record(
            status="error",
            pid=None,
            error="runtime process failed",
        )
    )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    command = _command(
        action="inspect",
        parameters={
            "process_id":
                "proc-b3-001",
        },
    )

    result = executor.execute(
        command
    )

    # Inspect itself succeeded. The underlying process state is
    # separately represented in result details.
    assert result.status == "completed"
    assert result.error is None

    assert result.details[
        "process_status"
    ] == "error"

    assert result.details[
        "process_error"
    ] == "runtime process failed"


def test_restart_runtime_mismatch_fails_before_resolver() -> None:
    manager = RecordingManager()

    manager.inspect_record = (
        _record(
            runtime_id="foreign-runtime",
        )
    )

    resolver_calls = []

    def resolver(command):
        resolver_calls.append(
            command
        )

        return _launch_request(
            command
        )

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=resolver,
    )

    result = executor.execute(
        _command(
            action="restart",
            parameters={
                "process_id":
                    "proc-b3-001",
            },
        )
    )

    assert result.status == "error"

    assert (
        "runtime_id mismatch"
        in result.error
    )

    assert resolver_calls == []

    assert manager.calls == [
        (
            "inspect",
            "proc-b3-001",
        )
    ]


def test_launch_resolver_invalid_type_fails_closed() -> None:
    manager = RecordingManager()

    def resolver(command):
        return {
            "process_id":
                "proc-b3-001",
        }

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
        launch_resolver=resolver,  # type: ignore[arg-type]
    )

    result = executor.execute(
        _command(
            action="start",
            parameters={
                "process_id":
                    "proc-b3-001",
            },
        )
    )

    assert result.status == "error"

    assert (
        "returned invalid launch request"
        in result.error
    )

    assert manager.calls == []


def test_stop_rejects_foreign_parameters_before_b1() -> None:
    manager = RecordingManager()

    executor = NativeWorkerCommandExecutor(
        process_manager=manager,  # type: ignore[arg-type]
    )

    result = executor.execute(
        _command(
            action="stop",
            parameters={
                "process_id":
                    "proc-b3-001",
                "model_path":
                    "/models/not-stop-authority.gguf",
            },
        )
    )

    assert result.status == "error"

    assert (
        "unsupported native-worker "
        "lifecycle parameters"
        in result.error
    )

    assert manager.calls == []
