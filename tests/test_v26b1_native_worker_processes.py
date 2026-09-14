from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)

from backend.native_worker_processes import (
    NativeWorkerProcessRecord,
)


NOW = datetime(
    2026,
    8,
    18,
    11,
    0,
    0,
    tzinfo=timezone.utc,
)


def test_starting_process_contains_no_runtime_evidence() -> None:
    record = NativeWorkerProcessRecord(
        process_id="proc-b1-001",
        runtime_id="llamacpp-metal-native",
        status="starting",
        created_at=NOW,
        updated_at=NOW,
    )

    assert record.status == "starting"
    assert record.pid is None
    assert record.started_at is None
    assert record.stopped_at is None
    assert record.exit_code is None
    assert record.error is None

import pytest


def test_starting_process_rejects_pid_evidence() -> None:
    with pytest.raises(
        ValueError,
        match="starting process must not expose runtime evidence",
    ):
        NativeWorkerProcessRecord(
            process_id="proc-b1-002",
            runtime_id="llamacpp-metal-native",
            status="starting",
            pid=1234,
            created_at=NOW,
            updated_at=NOW,
        )

import pytest




def test_running_process_requires_spawn_evidence() -> None:
    record = NativeWorkerProcessRecord(
        process_id="proc-b1-003",
        runtime_id="llamacpp-metal-native",
        status="running",
        pid=4321,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )

    assert record.status == "running"
    assert record.pid == 4321
    assert record.started_at == NOW
    assert record.stopped_at is None
    assert record.exit_code is None
    assert record.error is None


def test_running_process_rejects_missing_pid() -> None:
    with pytest.raises(
        ValueError,
        match="active process requires pid and started_at",
    ):
        NativeWorkerProcessRecord(
            process_id="proc-b1-004",
            runtime_id="llamacpp-metal-native",
            status="running",
            created_at=NOW,
            updated_at=NOW,
            started_at=NOW,
        )


def test_running_process_rejects_terminal_evidence() -> None:
    with pytest.raises(
        ValueError,
        match="active process must not expose terminal evidence",
    ):
        NativeWorkerProcessRecord(
            process_id="proc-b1-005",
            runtime_id="llamacpp-metal-native",
            status="running",
            pid=4321,
            created_at=NOW,
            updated_at=NOW,
            started_at=NOW,
            exit_code=0,
        )




def test_stopped_process_requires_terminal_evidence() -> None:
    stopped_at = NOW.replace(second=5)

    record = NativeWorkerProcessRecord(
        process_id="proc-b1-006",
        runtime_id="llamacpp-metal-native",
        status="stopped",
        pid=4321,
        created_at=NOW,
        updated_at=stopped_at,
        started_at=NOW,
        stopped_at=stopped_at,
        exit_code=0,
    )

    assert record.status == "stopped"
    assert record.pid == 4321
    assert record.started_at == NOW
    assert record.stopped_at == stopped_at
    assert record.exit_code == 0
    assert record.error is None


def test_stopped_process_rejects_missing_exit_code() -> None:
    stopped_at = NOW.replace(second=5)

    with pytest.raises(
        ValueError,
        match="stopped process requires pid, started_at, and exit_code",
    ):
        NativeWorkerProcessRecord(
            process_id="proc-b1-007",
            runtime_id="llamacpp-metal-native",
            status="stopped",
            pid=4321,
            created_at=NOW,
            updated_at=stopped_at,
            started_at=NOW,
            stopped_at=stopped_at,
        )


def test_error_process_allows_spawn_failure_without_pid() -> None:
    failed_at = NOW.replace(second=2)

    record = NativeWorkerProcessRecord(
        process_id="proc-b1-008",
        runtime_id="llamacpp-metal-native",
        status="error",
        created_at=NOW,
        updated_at=failed_at,
        stopped_at=failed_at,
        error="failed to spawn native process",
    )

    assert record.status == "error"
    assert record.pid is None
    assert record.started_at is None
    assert record.stopped_at == failed_at
    assert record.exit_code is None
    assert record.error == "failed to spawn native process"


def test_error_process_with_pid_requires_started_at() -> None:
    failed_at = NOW.replace(second=3)

    with pytest.raises(
        ValueError,
        match="error process with pid requires started_at",
    ):
        NativeWorkerProcessRecord(
            process_id="proc-b1-009",
            runtime_id="llamacpp-metal-native",
            status="error",
            pid=4321,
            created_at=NOW,
            updated_at=failed_at,
            stopped_at=failed_at,
            error="native process failed after spawn",
        )


def test_interrupted_process_preserves_known_spawn_evidence() -> None:
    interrupted_at = NOW.replace(second=4)

    record = NativeWorkerProcessRecord(
        process_id="proc-b1-010",
        runtime_id="llamacpp-metal-native",
        status="interrupted",
        pid=4321,
        created_at=NOW,
        updated_at=interrupted_at,
        started_at=NOW,
    )

    assert record.status == "interrupted"
    assert record.pid == 4321
    assert record.started_at == NOW
    assert record.stopped_at is None
    assert record.exit_code is None
    assert record.error is None


def test_interrupted_process_rejects_terminal_evidence() -> None:
    interrupted_at = NOW.replace(second=4)

    with pytest.raises(
        ValueError,
        match="interrupted process must not claim terminal evidence",
    ):
        NativeWorkerProcessRecord(
            process_id="proc-b1-011",
            runtime_id="llamacpp-metal-native",
            status="interrupted",
            pid=4321,
            created_at=NOW,
            updated_at=interrupted_at,
            started_at=NOW,
            stopped_at=interrupted_at,
            exit_code=0,
        )


def test_interrupted_process_with_pid_requires_started_at() -> None:
    interrupted_at = NOW.replace(second=4)

    with pytest.raises(
        ValueError,
        match="interrupted process with pid requires started_at",
    ):
        NativeWorkerProcessRecord(
            process_id="proc-b1-012",
            runtime_id="llamacpp-metal-native",
            status="interrupted",
            pid=4321,
            created_at=NOW,
            updated_at=interrupted_at,
        )


from backend.native_worker_processes import (
    NativeWorkerProcessStore,
    NativeWorkerProcessError,
)


def test_process_store_missing_file_is_empty(
    tmp_path,
) -> None:
    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    assert store.list_processes() == []
    assert store.get_process("missing") is None


def test_process_store_invalid_json_fails_closed(
    tmp_path,
) -> None:
    path = tmp_path / "processes.json"
    path.write_text("{not-json", encoding="utf-8")

    store = NativeWorkerProcessStore(path)

    with pytest.raises(
        NativeWorkerProcessError,
        match="contains invalid JSON",
    ):
        store.list_processes()


def test_process_store_invalid_record_fails_closed(
    tmp_path,
) -> None:
    path = tmp_path / "processes.json"
    path.write_text(
        "[{\"process_id\": \"broken\"}]",
        encoding="utf-8",
    )

    store = NativeWorkerProcessStore(path)

    with pytest.raises(
        NativeWorkerProcessError,
        match="invalid process record",
    ):
        store.list_processes()


def test_process_store_save_reload_round_trip(
    tmp_path,
) -> None:
    path = tmp_path / "processes.json"
    store = NativeWorkerProcessStore(path)

    record = NativeWorkerProcessRecord(
        process_id="proc-b1-020",
        runtime_id="llamacpp-metal-native",
        status="running",
        pid=5555,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )

    store.save_process(record)

    restarted = NativeWorkerProcessStore(path)
    loaded = restarted.get_process(record.process_id)

    assert loaded == record
    assert restarted.list_processes() == [record]


def test_process_store_replaces_existing_process_id(
    tmp_path,
) -> None:
    path = tmp_path / "processes.json"
    store = NativeWorkerProcessStore(path)

    first = NativeWorkerProcessRecord(
        process_id="proc-b1-021",
        runtime_id="llamacpp-metal-native",
        status="running",
        pid=5555,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )

    stopped_at = NOW.replace(second=6)

    replacement = NativeWorkerProcessRecord(
        process_id="proc-b1-021",
        runtime_id="llamacpp-metal-native",
        status="stopped",
        pid=5555,
        created_at=NOW,
        updated_at=stopped_at,
        started_at=NOW,
        stopped_at=stopped_at,
        exit_code=0,
    )

    store.save_process(first)
    store.save_process(replacement)

    records = store.list_processes()

    assert records == [replacement]
    assert store.get_process("proc-b1-021") == replacement


def test_restart_recovery_running_becomes_interrupted(
    tmp_path,
) -> None:
    recovered_at = NOW.replace(second=10)
    store = NativeWorkerProcessStore(
        tmp_path / "processes.json",
        clock=lambda: recovered_at,
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-030",
        runtime_id="runtime-native-test",
        status="running",
        pid=6001,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )

    recovered = store._recover_record_after_restart(
        running
    )

    assert recovered.status == "interrupted"
    assert recovered.pid == 6001
    assert recovered.started_at == NOW
    assert recovered.updated_at == recovered_at
    assert recovered.stopped_at is None
    assert recovered.exit_code is None
    assert recovered.error is None


def test_restart_recovery_starting_becomes_interrupted(
    tmp_path,
) -> None:
    recovered_at = NOW.replace(second=11)
    store = NativeWorkerProcessStore(
        tmp_path / "processes.json",
        clock=lambda: recovered_at,
    )

    starting = NativeWorkerProcessRecord(
        process_id="proc-b1-031",
        runtime_id="runtime-native-test",
        status="starting",
        created_at=NOW,
        updated_at=NOW,
    )

    recovered = store._recover_record_after_restart(
        starting
    )

    assert recovered.status == "interrupted"
    assert recovered.pid is None
    assert recovered.started_at is None
    assert recovered.updated_at == recovered_at
    assert recovered.stopped_at is None
    assert recovered.exit_code is None
    assert recovered.error is None


def test_restart_recovery_stopping_becomes_interrupted(
    tmp_path,
) -> None:
    recovered_at = NOW.replace(second=12)
    store = NativeWorkerProcessStore(
        tmp_path / "processes.json",
        clock=lambda: recovered_at,
    )

    stopping = NativeWorkerProcessRecord(
        process_id="proc-b1-032",
        runtime_id="runtime-native-test",
        status="stopping",
        pid=6002,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )

    recovered = store._recover_record_after_restart(
        stopping
    )

    assert recovered.status == "interrupted"
    assert recovered.pid == 6002
    assert recovered.started_at == NOW
    assert recovered.updated_at == recovered_at
    assert recovered.stopped_at is None
    assert recovered.exit_code is None
    assert recovered.error is None


def test_restart_recovery_preserves_terminal_states(
    tmp_path,
) -> None:
    store = NativeWorkerProcessStore(
        tmp_path / "processes.json",
        clock=lambda: NOW.replace(second=20),
    )

    stopped_at = NOW.replace(second=5)

    records = [
        NativeWorkerProcessRecord(
            process_id="proc-b1-040",
            runtime_id="runtime-native-test",
            status="stopped",
            pid=7001,
            created_at=NOW,
            updated_at=stopped_at,
            started_at=NOW,
            stopped_at=stopped_at,
            exit_code=0,
        ),
        NativeWorkerProcessRecord(
            process_id="proc-b1-041",
            runtime_id="runtime-native-test",
            status="error",
            created_at=NOW,
            updated_at=stopped_at,
            stopped_at=stopped_at,
            error="spawn failed",
        ),
        NativeWorkerProcessRecord(
            process_id="proc-b1-042",
            runtime_id="runtime-native-test",
            status="interrupted",
            pid=7002,
            created_at=NOW,
            updated_at=stopped_at,
            started_at=NOW,
        ),
    ]

    for record in records:
        assert store._recover_record_after_restart(record) == record


def test_restart_recovery_persists_interrupted_state(
    tmp_path,
) -> None:
    path = tmp_path / "processes.json"
    recovered_at = NOW.replace(second=30)

    store = NativeWorkerProcessStore(
        path,
        clock=lambda: recovered_at,
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-050",
        runtime_id="runtime-native-test",
        status="running",
        pid=8001,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )

    store.save_process(running)

    recovered = store.recover_after_restart()

    assert len(recovered) == 1
    assert recovered[0].status == "interrupted"
    assert recovered[0].pid == 8001
    assert recovered[0].updated_at == recovered_at
    assert recovered[0].stopped_at is None
    assert recovered[0].exit_code is None

    restarted = NativeWorkerProcessStore(path)
    persisted = restarted.get_process("proc-b1-050")

    assert persisted is not None
    assert persisted.status == "interrupted"
    assert persisted.pid == 8001
    assert persisted.updated_at == recovered_at
    assert persisted.stopped_at is None
    assert persisted.exit_code is None


def test_process_store_non_list_payload_fails_closed(
    tmp_path,
) -> None:
    path = tmp_path / "processes.json"
    path.write_text(
        "{\"process_id\": \"wrong-shape\"}",
        encoding="utf-8",
    )

    store = NativeWorkerProcessStore(path)

    with pytest.raises(
        NativeWorkerProcessError,
        match="must contain a JSON list",
    ):
        store.list_processes()


def test_process_stores_for_same_path_share_lock(
    tmp_path,
) -> None:
    path = tmp_path / "processes.json"

    first = NativeWorkerProcessStore(path)
    second = NativeWorkerProcessStore(path)

    assert first._lock is second._lock


def test_process_launch_request_accepts_valid_command() -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessLaunchRequest,
    )

    request = NativeWorkerProcessLaunchRequest(
        process_id="proc-b1-060",
        runtime_id="runtime-native-test",
        argv=["llama-server", "--port", "8080"],
        cwd="/tmp",
        env={"TEST_MODE": "1"},
    )

    assert request.process_id == "proc-b1-060"
    assert request.argv == ["llama-server", "--port", "8080"]


def test_process_launch_request_rejects_empty_argv() -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessLaunchRequest,
    )

    with pytest.raises(ValueError):
        NativeWorkerProcessLaunchRequest(
            process_id="proc-b1-061",
            runtime_id="runtime-native-test",
            argv=[],
        )


def test_process_launch_request_rejects_empty_argv_entry() -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessLaunchRequest,
    )

    with pytest.raises(
        ValueError,
        match="argv entries must not be empty",
    ):
        NativeWorkerProcessLaunchRequest(
            process_id="proc-b1-062",
            runtime_id="runtime-native-test",
            argv=["llama-server", ""],
        )


def test_process_launch_request_rejects_blank_cwd() -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessLaunchRequest,
    )

    with pytest.raises(
        ValueError,
        match="cwd must not be empty",
    ):
        NativeWorkerProcessLaunchRequest(
            process_id="proc-b1-063",
            runtime_id="runtime-native-test",
            argv=["llama-server"],
            cwd="   ",
        )


def test_process_manager_rejects_start_for_running_record(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessConflictError,
        NativeWorkerProcessManager,
    )

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-070",
        runtime_id="runtime-native-test",
        status="running",
        pid=9001,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: NOW,
    )

    with pytest.raises(
        NativeWorkerProcessConflictError,
        match="cannot be started from status running",
    ):
        manager._assert_start_allowed("proc-b1-070")


def test_process_manager_rejects_start_for_interrupted_record(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessConflictError,
        NativeWorkerProcessManager,
    )

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    interrupted = NativeWorkerProcessRecord(
        process_id="proc-b1-071",
        runtime_id="runtime-native-test",
        status="interrupted",
        pid=9002,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(interrupted)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: NOW,
    )

    with pytest.raises(
        NativeWorkerProcessConflictError,
        match="cannot be started from status interrupted",
    ):
        manager._assert_start_allowed("proc-b1-071")


def test_process_manager_rejects_start_when_handle_exists(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessConflictError,
        NativeWorkerProcessManager,
    )

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: NOW,
    )

    manager._handles["proc-b1-072"] = object()

    with pytest.raises(
        NativeWorkerProcessConflictError,
        match="already has a managed handle",
    ):
        manager._assert_start_allowed("proc-b1-072")


def test_process_manager_start_persists_starting_then_running(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessLaunchRequest,
        NativeWorkerProcessManager,
    )

    saved_statuses = []

    class RecordingStore(NativeWorkerProcessStore):
        def save_process(self, record):
            saved_statuses.append(record.status)
            return super().save_process(record)

    class FakeHandle:
        pid = 9101

    spawned = []

    def fake_spawner(argv, *, cwd=None, env=None):
        spawned.append((argv, cwd, env))
        return FakeHandle()

    store = RecordingStore(
        tmp_path / "processes.json"
    )
    manager = NativeWorkerProcessManager(
        store=store,
        spawner=fake_spawner,
        clock=lambda: NOW,
    )

    request = NativeWorkerProcessLaunchRequest(
        process_id="proc-b1-080",
        runtime_id="runtime-native-test",
        argv=["native-server", "--port", "8080"],
        cwd="/tmp",
        env={"MODE": "test"},
    )

    result = manager.start(request)

    assert saved_statuses == ["starting", "running"]
    assert spawned == [(
        ["native-server", "--port", "8080"],
        "/tmp",
        {"MODE": "test"},
    )]
    assert result.status == "running"
    assert result.pid == 9101
    assert result.started_at == NOW
    assert manager._handles["proc-b1-080"].pid == 9101
    assert store.get_process("proc-b1-080") == result


def test_process_manager_start_spawn_failure_persists_error(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessLaunchRequest,
        NativeWorkerProcessManager,
        NativeWorkerProcessError,
    )

    saved_statuses = []

    class RecordingStore(NativeWorkerProcessStore):
        def save_process(self, record):
            saved_statuses.append(record.status)
            return super().save_process(record)

    def failing_spawner(argv, *, cwd=None, env=None):
        raise OSError("spawn exploded")

    store = RecordingStore(
        tmp_path / "processes.json"
    )
    manager = NativeWorkerProcessManager(
        store=store,
        spawner=failing_spawner,
        clock=lambda: NOW,
    )

    request = NativeWorkerProcessLaunchRequest(
        process_id="proc-b1-081",
        runtime_id="runtime-native-test",
        argv=["native-server"],
    )

    with pytest.raises(
        NativeWorkerProcessError,
        match="Could not start process proc-b1-081: spawn exploded",
    ):
        manager.start(request)

    assert saved_statuses == ["starting", "error"]

    persisted = store.get_process("proc-b1-081")
    assert persisted is not None
    assert persisted.status == "error"
    assert persisted.pid is None
    assert persisted.started_at is None
    assert persisted.stopped_at == NOW
    assert persisted.exit_code is None
    assert persisted.error == "spawn exploded"
    assert "proc-b1-081" not in manager._handles


def test_process_manager_start_rejects_invalid_spawned_pid(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessLaunchRequest,
        NativeWorkerProcessManager,
        NativeWorkerProcessError,
    )

    class InvalidHandle:
        pid = 0

    def fake_spawner(argv, *, cwd=None, env=None):
        return InvalidHandle()

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )
    manager = NativeWorkerProcessManager(
        store=store,
        spawner=fake_spawner,
        clock=lambda: NOW,
    )

    request = NativeWorkerProcessLaunchRequest(
        process_id="proc-b1-082",
        runtime_id="runtime-native-test",
        argv=["native-server"],
    )

    with pytest.raises(Exception):
        manager.start(request)

    persisted = store.get_process("proc-b1-082")
    assert persisted is not None
    assert persisted.status == "error"
    assert persisted.pid is None
    assert persisted.started_at is None
    assert persisted.stopped_at == NOW
    assert persisted.exit_code is None
    assert persisted.error == "spawned process returned invalid pid"
    assert "proc-b1-082" not in manager._handles


def test_process_manager_inspect_keeps_running_process(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessManager,
    )

    class RunningHandle:
        pid = 9201

        def poll(self):
            return None

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-090",
        runtime_id="runtime-native-test",
        status="running",
        pid=9201,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: NOW,
    )
    manager._handles["proc-b1-090"] = RunningHandle()

    inspected = manager.inspect("proc-b1-090")

    assert inspected == running
    assert store.get_process("proc-b1-090") == running
    assert "proc-b1-090" in manager._handles


def test_process_manager_inspect_persists_stopped_exit_code(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessManager,
    )

    stopped_at = NOW.replace(second=40)

    class ExitedHandle:
        pid = 9202

        def poll(self):
            return 7

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-091",
        runtime_id="runtime-native-test",
        status="running",
        pid=9202,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: stopped_at,
    )
    manager._handles["proc-b1-091"] = ExitedHandle()

    inspected = manager.inspect("proc-b1-091")

    assert inspected.status == "stopped"
    assert inspected.pid == 9202
    assert inspected.started_at == NOW
    assert inspected.stopped_at == stopped_at
    assert inspected.exit_code == 7
    assert inspected.error is None
    assert store.get_process("proc-b1-091") == inspected
    assert "proc-b1-091" not in manager._handles


def test_process_manager_inspect_rejects_active_state_without_handle(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessError,
        NativeWorkerProcessManager,
    )

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-092",
        runtime_id="runtime-native-test",
        status="running",
        pid=9203,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: NOW,
    )

    with pytest.raises(
        NativeWorkerProcessError,
        match="active persisted state but no managed handle",
    ):
        manager.inspect("proc-b1-092")




def test_process_manager_stop_graceful_persists_stopping_then_stopped(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessManager,
    )

    events = []
    saved_statuses = []
    stopped_at = NOW.replace(second=50)

    class RecordingStore(NativeWorkerProcessStore):
        def save_process(self, record):
            saved_statuses.append(record.status)
            return super().save_process(record)

    class FakeHandle:
        pid = 9301

        def terminate(self):
            events.append("terminate")

        def wait(self, timeout=None):
            events.append(("wait", timeout))
            return 0

    store = RecordingStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-100",
        runtime_id="runtime-native-test",
        status="running",
        pid=9301,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)
    saved_statuses.clear()

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: stopped_at,
    )
    manager._handles["proc-b1-100"] = FakeHandle()

    result = manager.stop(
        "proc-b1-100",
        timeout=3.5,
    )

    assert saved_statuses == ["stopping", "stopped"]
    assert events == ["terminate", ("wait", 3.5)]
    assert result.status == "stopped"
    assert result.pid == 9301
    assert result.started_at == NOW
    assert result.stopped_at == stopped_at
    assert result.exit_code == 0
    assert result.error is None
    assert store.get_process("proc-b1-100") == result
    assert "proc-b1-100" not in manager._handles


def test_process_manager_stop_timeout_kills_then_waits(
    tmp_path,
) -> None:
    import subprocess

    from backend.native_worker_processes import (
        NativeWorkerProcessManager,
    )

    events = []
    stopped_at = NOW.replace(second=55)

    class TimeoutHandle:
        pid = 9302

        def terminate(self):
            events.append("terminate")

        def kill(self):
            events.append("kill")

        def wait(self, timeout=None):
            events.append(("wait", timeout))
            if timeout is not None:
                raise subprocess.TimeoutExpired(
                    cmd="native-server",
                    timeout=timeout,
                )
            return -9

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-101",
        runtime_id="runtime-native-test",
        status="running",
        pid=9302,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: stopped_at,
    )
    manager._handles["proc-b1-101"] = TimeoutHandle()

    result = manager.stop(
        "proc-b1-101",
        timeout=2.0,
    )

    assert events == [
        "terminate",
        ("wait", 2.0),
        "kill",
        ("wait", None),
    ]
    assert result.status == "stopped"
    assert result.exit_code == -9
    assert result.stopped_at == stopped_at
    assert store.get_process("proc-b1-101") == result
    assert "proc-b1-101" not in manager._handles


def test_process_manager_stop_terminate_failure_becomes_interrupted(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessError,
        NativeWorkerProcessManager,
    )

    class BrokenTerminateHandle:
        pid = 9303

        def terminate(self):
            raise OSError("terminate failed")

        def wait(self, timeout=None):
            raise AssertionError("wait must not be called")

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-102",
        runtime_id="runtime-native-test",
        status="running",
        pid=9303,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: NOW.replace(second=56),
    )
    manager._handles["proc-b1-102"] = BrokenTerminateHandle()

    with pytest.raises(
        NativeWorkerProcessError,
        match="Could not stop process proc-b1-102",
    ):
        manager.stop("proc-b1-102")

    persisted = store.get_process("proc-b1-102")
    assert persisted is not None
    assert persisted.status == "interrupted"
    assert persisted.pid == 9303
    assert persisted.started_at == NOW
    assert persisted.stopped_at is None
    assert persisted.exit_code is None
    assert persisted.error is None
    assert "proc-b1-102" in manager._handles


def test_process_manager_stop_invalid_exit_code_becomes_interrupted(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessError,
        NativeWorkerProcessManager,
    )

    class InvalidExitHandle:
        pid = 9304

        def terminate(self):
            pass

        def wait(self, timeout=None):
            return True

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-103",
        runtime_id="runtime-native-test",
        status="running",
        pid=9304,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: NOW.replace(second=57),
    )
    manager._handles["proc-b1-103"] = InvalidExitHandle()

    with pytest.raises(
        NativeWorkerProcessError,
        match="invalid exit code",
    ):
        manager.stop("proc-b1-103")

    persisted = store.get_process("proc-b1-103")
    assert persisted is not None
    assert persisted.status == "interrupted"
    assert persisted.pid == 9304
    assert persisted.started_at == NOW
    assert persisted.stopped_at is None
    assert persisted.exit_code is None
    assert "proc-b1-103" in manager._handles


def test_process_manager_restart_stops_then_starts_new_process(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessLaunchRequest,
        NativeWorkerProcessManager,
    )

    saved_statuses = []
    events = []

    class RecordingStore(NativeWorkerProcessStore):
        def save_process(self, record):
            saved_statuses.append(record.status)
            return super().save_process(record)

    class OldHandle:
        pid = 9401

        def terminate(self):
            events.append("terminate-old")

        def wait(self, timeout=None):
            events.append(("wait-old", timeout))
            return 0

    class NewHandle:
        pid = 9402

    def fake_spawner(argv, *, cwd=None, env=None):
        events.append(("spawn-new", argv))
        return NewHandle()

    store = RecordingStore(
        tmp_path / "processes.json"
    )
    running = NativeWorkerProcessRecord(
        process_id="proc-b1-110",
        runtime_id="runtime-native-test",
        status="running",
        pid=9401,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)
    saved_statuses.clear()

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=fake_spawner,
        clock=lambda: NOW.replace(second=58),
    )
    manager._handles["proc-b1-110"] = OldHandle()

    request = NativeWorkerProcessLaunchRequest(
        process_id="proc-b1-110",
        runtime_id="runtime-native-test",
        argv=["native-server", "--restart-test"],
    )

    result = manager.restart(
        request,
        timeout=4.0,
    )

    assert saved_statuses == [
        "stopping",
        "stopped",
        "starting",
        "running",
    ]
    assert events == [
        "terminate-old",
        ("wait-old", 4.0),
        ("spawn-new", ["native-server", "--restart-test"]),
    ]
    assert result.status == "running"
    assert result.pid == 9402
    assert manager._handles["proc-b1-110"].pid == 9402
    assert store.get_process("proc-b1-110") == result


def test_process_manager_restart_aborts_if_stop_is_interrupted(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessError,
        NativeWorkerProcessLaunchRequest,
        NativeWorkerProcessManager,
    )

    spawn_calls = []

    class BrokenHandle:
        pid = 9403

        def terminate(self):
            raise OSError("cannot signal old process")

        def wait(self, timeout=None):
            raise AssertionError("wait must not be called")

    def fake_spawner(argv, *, cwd=None, env=None):
        spawn_calls.append(argv)
        raise AssertionError("spawner must not be called")

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )
    running = NativeWorkerProcessRecord(
        process_id="proc-b1-111",
        runtime_id="runtime-native-test",
        status="running",
        pid=9403,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )
    store.save_process(running)

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=fake_spawner,
        clock=lambda: NOW.replace(second=59),
    )
    manager._handles["proc-b1-111"] = BrokenHandle()

    request = NativeWorkerProcessLaunchRequest(
        process_id="proc-b1-111",
        runtime_id="runtime-native-test",
        argv=["native-server"],
    )

    with pytest.raises(
        NativeWorkerProcessError,
        match="Could not stop process proc-b1-111",
    ):
        manager.restart(request)

    assert spawn_calls == []

    persisted = store.get_process("proc-b1-111")
    assert persisted is not None
    assert persisted.status == "interrupted"
    assert persisted.pid == 9403
    assert persisted.stopped_at is None
    assert persisted.exit_code is None
    assert manager._handles["proc-b1-111"].pid == 9403


def test_decode_bounded_output_preserves_small_utf8() -> None:
    from backend.native_worker_processes import (
        _decode_bounded_output,
    )

    text, truncated = _decode_bounded_output(
        b"hello native worker",
        max_bytes=64,
    )

    assert text == "hello native worker"
    assert truncated is False


def test_decode_bounded_output_keeps_tail_when_truncated() -> None:
    from backend.native_worker_processes import (
        _decode_bounded_output,
    )

    text, truncated = _decode_bounded_output(
        b"abcdefghij",
        max_bytes=4,
    )

    assert text == "ghij"
    assert truncated is True


def test_decode_bounded_output_replaces_invalid_utf8() -> None:
    from backend.native_worker_processes import (
        _decode_bounded_output,
    )

    text, truncated = _decode_bounded_output(
        b"good\xffbad",
        max_bytes=64,
    )

    assert text == "good\ufffdbad"
    assert truncated is False


def test_build_process_output_tracks_stream_truncation_independently() -> None:
    from backend.native_worker_processes import (
        _build_process_output,
    )

    output = _build_process_output(
        "proc-b1-120",
        b"abcdefghij",
        b"err",
        max_bytes=4,
        captured_at=NOW,
    )

    assert output.process_id == "proc-b1-120"
    assert output.stdout == "ghij"
    assert output.stdout_truncated is True
    assert output.stderr == "err"
    assert output.stderr_truncated is False
    assert output.captured_at == NOW


def test_capture_process_output_reads_both_streams() -> None:
    from backend.native_worker_processes import (
        _capture_process_output,
    )

    class FakeOutput:
        def read_stdout(self):
            return b"stdout-data"

        def read_stderr(self):
            return b"stderr-data"

    class FakeHandle:
        pid = 9501
        output = FakeOutput()

    result = _capture_process_output(
        "proc-b1-121",
        FakeHandle(),
        max_bytes=64,
        captured_at=NOW,
    )

    assert result.stdout == "stdout-data"
    assert result.stderr == "stderr-data"
    assert result.stdout_truncated is False
    assert result.stderr_truncated is False
    assert result.captured_at == NOW


def test_capture_process_output_rejects_non_bytes_stdout() -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessError,
        _capture_process_output,
    )

    class BadOutput:
        def read_stdout(self):
            return "not-bytes"

        def read_stderr(self):
            return b"stderr"

    class FakeHandle:
        pid = 9502
        output = BadOutput()

    with pytest.raises(
        NativeWorkerProcessError,
        match="stdout source must return bytes",
    ):
        _capture_process_output(
            "proc-b1-122",
            FakeHandle(),
            max_bytes=64,
            captured_at=NOW,
        )




def test_capture_process_output_rejects_non_bytes_stderr() -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessError,
        _capture_process_output,
    )

    class BadOutput:
        def read_stdout(self):
            return b"stdout"

        def read_stderr(self):
            return "not-bytes"

    class FakeHandle:
        pid = 9503
        output = BadOutput()

    with pytest.raises(
        NativeWorkerProcessError,
        match="stderr source must return bytes",
    ):
        _capture_process_output(
            "proc-b1-123",
            FakeHandle(),
            max_bytes=64,
            captured_at=NOW,
        )


def test_bounded_tail_buffer_preserves_truncation_sentinel() -> None:
    from backend.native_worker_processes import (
        _BoundedTailBuffer,
        _decode_bounded_output,
    )

    buffer = _BoundedTailBuffer(max_bytes=4)
    buffer.append(b"abcdefghij")

    raw = buffer.read()
    assert raw == b"fghij"

    text, truncated = _decode_bounded_output(
        raw,
        max_bytes=4,
    )

    assert text == "ghij"
    assert truncated is True



def test_process_manager_inspect_invalid_exit_code_becomes_interrupted(
    tmp_path,
) -> None:
    from backend.native_worker_processes import (
        NativeWorkerProcessError,
        NativeWorkerProcessManager,
    )

    class InvalidPollHandle:
        pid = 9601

        def poll(self):
            # bool is an int subclass and therefore needs the
            # explicit bool rejection in process evidence.
            return True

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    running = NativeWorkerProcessRecord(
        process_id="proc-b1-120",
        runtime_id="runtime-native-test",
        status="running",
        pid=9601,
        created_at=NOW,
        updated_at=NOW,
        started_at=NOW,
    )

    store.save_process(
        running
    )

    interrupted_at = NOW.replace(
        second=59
    )

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=lambda *args, **kwargs: None,
        clock=lambda: interrupted_at,
    )

    manager._handles[
        "proc-b1-120"
    ] = InvalidPollHandle()

    with pytest.raises(
        NativeWorkerProcessError,
        match="invalid exit code",
    ):
        manager.inspect(
            "proc-b1-120"
        )

    persisted = store.get_process(
        "proc-b1-120"
    )

    assert persisted is not None
    assert persisted.status == "interrupted"
    assert persisted.pid == 9601
    assert persisted.started_at == NOW
    assert persisted.updated_at == interrupted_at
    assert persisted.stopped_at is None
    assert persisted.exit_code is None
    assert persisted.error is None

    # Handle remains owned because the process did not return
    # trustworthy terminal evidence.
    assert (
        manager._handles[
            "proc-b1-120"
        ].pid
        == 9601
    )
