from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)

import io
import os
from pathlib import Path
import subprocess
import sys

import pytest

from backend.native_worker_host_process import (
    SubprocessNativeWorkerProcessHandle,
    SubprocessNativeWorkerSpawner,
)

from backend.native_worker_processes import (
    NativeWorkerProcessError,
    NativeWorkerProcessLaunchRequest,
    NativeWorkerProcessManager,
    NativeWorkerProcessStore,
    _capture_process_output,
)


NOW = datetime(
    2026,
    8,
    20,
    9,
    30,
    0,
    tzinfo=timezone.utc,
)


def test_spawner_rejects_command_string() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    with pytest.raises(
        NativeWorkerProcessError,
        match="argv must be a list",
    ):
        spawner(  # type: ignore[arg-type]
            "echo unsafe"
        )


def test_spawner_rejects_invalid_argv_entries() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    with pytest.raises(
        NativeWorkerProcessError,
        match="non-empty strings",
    ):
        spawner(
            [
                sys.executable,
                "",
            ]
        )


def test_spawner_rejects_invalid_output_bound() -> None:
    with pytest.raises(
        NativeWorkerProcessError,
        match="max_output_bytes must be positive",
    ):
        SubprocessNativeWorkerSpawner(
            max_output_bytes=0
        )

    with pytest.raises(
        NativeWorkerProcessError,
        match="max_output_bytes must be positive",
    ):
        SubprocessNativeWorkerSpawner(
            max_output_bytes=True
        )


def test_spawner_invokes_popen_shell_free(
    monkeypatch,
) -> None:
    calls = []

    class FakeProcess:
        pid = 32101

        def __init__(self) -> None:
            self.stdout = io.BytesIO(b"")
            self.stderr = io.BytesIO(b"")

        def poll(self):
            return 0

        def terminate(self):
            return None

        def kill(self):
            return None

        def wait(self, timeout=None):
            return 0

    def fake_popen(
        argv,
        **kwargs,
    ):
        calls.append(
            (
                argv,
                kwargs,
            )
        )

        return FakeProcess()

    monkeypatch.setattr(
        "backend.native_worker_host_process."
        "subprocess.Popen",
        fake_popen,
    )

    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    handle = spawner(
        [
            "native-server",
            "literal;echo-not-a-shell",
        ],
        cwd="/tmp",
        env={
            "MGAI_TEST": "1",
        },
    )

    assert isinstance(
        handle,
        SubprocessNativeWorkerProcessHandle,
    )

    assert handle.wait() == 0

    assert len(calls) == 1

    argv, kwargs = calls[0]

    assert argv == [
        "native-server",
        "literal;echo-not-a-shell",
    ]

    assert kwargs["shell"] is False
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["stdout"] is subprocess.PIPE
    assert kwargs["stderr"] is subprocess.PIPE
    assert kwargs["cwd"] == "/tmp"

    assert kwargs["env"] == {
        "MGAI_TEST": "1",
    }


def test_real_subprocess_captures_stdout_and_stderr() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner(
            max_output_bytes=4096
        )
    )

    handle = spawner(
        [
            sys.executable,
            "-c",
            (
                "import sys;"
                "sys.stdout.write('hello-b2\\n');"
                "sys.stdout.flush();"
                "sys.stderr.write('error-b2\\n');"
                "sys.stderr.flush()"
            ),
        ]
    )

    assert handle.pid > 0
    assert handle.wait(timeout=5.0) == 0
    assert handle.poll() == 0

    assert (
        handle.output.read_stdout()
        == b"hello-b2\n"
    )

    assert (
        handle.output.read_stderr()
        == b"error-b2\n"
    )


def test_real_subprocess_preserves_literal_argv() -> None:
    literal = (
        "$(printf shell-was-used)"
        "; echo nope"
    )

    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    handle = spawner(
        [
            sys.executable,
            "-c",
            (
                "import sys;"
                "sys.stdout.write(sys.argv[1])"
            ),
            literal,
        ]
    )

    assert handle.wait(timeout=5.0) == 0

    assert (
        handle.output.read_stdout().decode(
            "utf-8"
        )
        == literal
    )


def test_real_subprocess_respects_cwd(
    tmp_path: Path,
) -> None:
    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    handle = spawner(
        [
            sys.executable,
            "-c",
            (
                "import os,sys;"
                "sys.stdout.write(os.getcwd())"
            ),
        ],
        cwd=str(tmp_path),
    )

    assert handle.wait(timeout=5.0) == 0

    observed = (
        handle.output.read_stdout()
        .decode("utf-8")
    )

    assert (
        Path(observed).resolve()
        == tmp_path.resolve()
    )


def test_real_subprocess_receives_exact_environment() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    env = {
        "MGAI_V26B2_TEST": "present",
    }

    handle = spawner(
        [
            sys.executable,
            "-c",
            (
                "import os,sys;"
                "sys.stdout.write("
                "os.environ.get("
                "'MGAI_V26B2_TEST','missing'"
                "))"
            ),
        ],
        env=env,
    )

    assert handle.wait(timeout=5.0) == 0

    assert (
        handle.output.read_stdout()
        == b"present"
    )


def test_real_output_uses_b1_bounded_tail_contract() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner(
            max_output_bytes=8
        )
    )

    handle = spawner(
        [
            sys.executable,
            "-c",
            (
                "import sys;"
                "sys.stdout.write("
                "'0123456789ABCDEF'"
                ");"
                "sys.stderr.write("
                "'abcdefghijklmnop'"
                ")"
            ),
        ]
    )

    assert handle.wait(timeout=5.0) == 0

    # B1's bounded buffer retains max+1 bytes so the later
    # capture stage can prove truncation rather than guessing.
    assert (
        handle.output.read_stdout()
        == b"789ABCDEF"
    )

    assert (
        handle.output.read_stderr()
        == b"hijklmnop"
    )

    captured = _capture_process_output(
        "proc-b2-output",
        handle,
        max_bytes=8,
        captured_at=NOW,
    )

    assert captured.stdout == "89ABCDEF"
    assert captured.stderr == "ijklmnop"

    assert (
        captured.stdout_truncated
        is True
    )

    assert (
        captured.stderr_truncated
        is True
    )


def test_b1_manager_can_start_and_stop_real_host_process(
    tmp_path: Path,
) -> None:
    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=(
            SubprocessNativeWorkerSpawner()
        ),
    )

    request = (
        NativeWorkerProcessLaunchRequest(
            process_id="proc-b2-real-001",
            runtime_id="runtime-native-test",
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

    running = manager.start(
        request
    )

    assert running.status == "running"
    assert running.pid is not None
    assert running.pid > 0

    inspected = manager.inspect(
        request.process_id
    )

    assert inspected.status == "running"
    assert inspected.pid == running.pid

    stopped = manager.stop(
        request.process_id,
        timeout=5.0,
    )

    assert stopped.status == "stopped"

    assert isinstance(
        stopped.exit_code,
        int,
    )

    assert not isinstance(
        stopped.exit_code,
        bool,
    )

    assert (
        request.process_id
        not in manager._handles
    )


def test_real_spawn_failure_flows_into_b1_error_state(
    tmp_path: Path,
) -> None:
    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=(
            SubprocessNativeWorkerSpawner()
        ),
        clock=lambda: NOW,
    )

    request = (
        NativeWorkerProcessLaunchRequest(
            process_id="proc-b2-real-002",
            runtime_id="runtime-native-test",
            argv=[
                sys.executable,
                "-c",
                "pass",
            ],
            cwd=str(
                tmp_path
                / "does-not-exist"
            ),
        )
    )

    with pytest.raises(
        NativeWorkerProcessError,
        match=(
            "Could not start process "
            "proc-b2-real-002"
        ),
    ):
        manager.start(
            request
        )

    persisted = store.get_process(
        request.process_id
    )

    assert persisted is not None
    assert persisted.status == "error"
    assert persisted.pid is None
    assert persisted.started_at is None
    assert persisted.stopped_at == NOW
    assert persisted.error


def test_real_process_natural_exit_is_observed_by_b1(
    tmp_path: Path,
) -> None:
    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=(
            SubprocessNativeWorkerSpawner()
        ),
    )

    request = (
        NativeWorkerProcessLaunchRequest(
            process_id="proc-b2-real-003",
            runtime_id="runtime-native-test",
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

    running = manager.start(
        request
    )

    handle = manager._handles[
        request.process_id
    ]

    assert handle.wait(
        timeout=5.0
    ) == 7

    observed = manager.inspect(
        request.process_id
    )

    assert observed.status == "stopped"
    assert observed.exit_code == 7

    assert (
        request.process_id
        not in manager._handles
    )



def test_spawner_rejects_blank_cwd() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    with pytest.raises(
        NativeWorkerProcessError,
        match=(
            "cwd must be a non-empty string"
        ),
    ):
        spawner(
            [
                sys.executable,
                "-c",
                "pass",
            ],
            cwd="   ",
        )


def test_spawner_rejects_invalid_environment() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    with pytest.raises(
        NativeWorkerProcessError,
        match="env keys",
    ):
        spawner(
            [
                sys.executable,
                "-c",
                "pass",
            ],
            env={
                "BROKEN=KEY": "value",
            },
        )

    with pytest.raises(
        NativeWorkerProcessError,
        match="env values",
    ):
        spawner(
            [
                sys.executable,
                "-c",
                "pass",
            ],
            env={
                "MGAI_TEST": 123,
            },  # type: ignore[dict-item]
        )


def test_large_stdout_and_stderr_do_not_deadlock() -> None:
    max_bytes = 1024

    spawner = (
        SubprocessNativeWorkerSpawner(
            max_output_bytes=max_bytes
        )
    )

    handle = spawner(
        [
            sys.executable,
            "-c",
            (
                "import sys;"
                "sys.stdout.buffer.write("
                "b'A' * (256 * 1024)"
                ");"
                "sys.stdout.buffer.flush();"
                "sys.stderr.buffer.write("
                "b'B' * (256 * 1024)"
                ");"
                "sys.stderr.buffer.flush()"
            ),
        ]
    )

    assert handle.wait(
        timeout=10.0
    ) == 0

    stdout = (
        handle.output.read_stdout()
    )

    stderr = (
        handle.output.read_stderr()
    )

    # Frozen B1 retains max+1 bytes as a truncation sentinel.
    assert len(stdout) == (
        max_bytes + 1
    )

    assert len(stderr) == (
        max_bytes + 1
    )

    assert stdout == (
        b"A" * (max_bytes + 1)
    )

    assert stderr == (
        b"B" * (max_bytes + 1)
    )

    captured = _capture_process_output(
        "proc-b2-large-output",
        handle,
        max_bytes=max_bytes,
        captured_at=NOW,
    )

    assert captured.stdout == (
        "A" * max_bytes
    )

    assert captured.stderr == (
        "B" * max_bytes
    )

    assert (
        captured.stdout_truncated
        is True
    )

    assert (
        captured.stderr_truncated
        is True
    )


def test_wait_timeout_preserves_live_process_ownership() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    handle = spawner(
        [
            sys.executable,
            "-c",
            (
                "import time;"
                "time.sleep(30)"
            ),
        ]
    )

    try:
        with pytest.raises(
            subprocess.TimeoutExpired
        ):
            handle.wait(
                timeout=0.05
            )

        assert handle.poll() is None
        assert handle.pid > 0

    finally:
        if handle.poll() is None:
            handle.kill()

        exit_code = handle.wait(
            timeout=5.0
        )

        assert isinstance(
            exit_code,
            int,
        )

        assert not isinstance(
            exit_code,
            bool,
        )


def test_repeated_wait_and_output_reads_are_stable() -> None:
    spawner = (
        SubprocessNativeWorkerSpawner()
    )

    handle = spawner(
        [
            sys.executable,
            "-c",
            (
                "import sys;"
                "sys.stdout.write('stable-out');"
                "sys.stderr.write('stable-err')"
            ),
        ]
    )

    first = handle.wait(
        timeout=5.0
    )

    second = handle.wait(
        timeout=5.0
    )

    assert first == 0
    assert second == 0
    assert handle.poll() == 0

    stdout_first = (
        handle.output.read_stdout()
    )

    stderr_first = (
        handle.output.read_stderr()
    )

    stdout_second = (
        handle.output.read_stdout()
    )

    stderr_second = (
        handle.output.read_stderr()
    )

    assert stdout_first == (
        b"stable-out"
    )

    assert stderr_first == (
        b"stable-err"
    )

    assert (
        stdout_second
        == stdout_first
    )

    assert (
        stderr_second
        == stderr_first
    )


@pytest.mark.skipif(
    os.name != "posix",
    reason=(
        "Real SIGTERM/SIGKILL fallback "
        "requires POSIX semantics."
    ),
)
def test_real_manager_timeout_forces_kill_on_posix(
    tmp_path: Path,
) -> None:
    import signal
    import time

    store = NativeWorkerProcessStore(
        tmp_path / "processes.json"
    )

    manager = NativeWorkerProcessManager(
        store=store,
        spawner=(
            SubprocessNativeWorkerSpawner()
        ),
    )

    request = (
        NativeWorkerProcessLaunchRequest(
            process_id=(
                "proc-b2-real-kill-001"
            ),
            runtime_id=(
                "runtime-native-test"
            ),
            argv=[
                sys.executable,
                "-c",
                (
                    "import signal,sys,time;"
                    "signal.signal("
                    "signal.SIGTERM,"
                    "signal.SIG_IGN"
                    ");"
                    "sys.stdout.write("
                    "'READY\\n'"
                    ");"
                    "sys.stdout.flush();"
                    "time.sleep(30)"
                ),
            ],
        )
    )

    running = manager.start(
        request
    )

    assert running.status == "running"

    handle = manager._handles[
        request.process_id
    ]

    deadline = (
        time.monotonic()
        + 5.0
    )

    while (
        b"READY\n"
        not in handle.output.read_stdout()
    ):
        if (
            time.monotonic()
            >= deadline
        ):
            try:
                handle.kill()
                handle.wait(
                    timeout=5.0
                )
            finally:
                raise AssertionError(
                    "child never confirmed "
                    "SIGTERM-ignore readiness"
                )

        if handle.poll() is not None:
            raise AssertionError(
                "child exited before readiness"
            )

        time.sleep(
            0.01
        )

    stopped = manager.stop(
        request.process_id,
        timeout=0.10,
    )

    assert stopped.status == "stopped"

    assert stopped.exit_code == (
        -signal.SIGKILL
    )

    assert (
        request.process_id
        not in manager._handles
    )

    assert handle.poll() == (
        -signal.SIGKILL
    )
