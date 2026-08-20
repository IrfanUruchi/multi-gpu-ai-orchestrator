from __future__ import annotations

from collections.abc import Callable
from datetime import (
    datetime,
    timezone,
)
import json
import os
import subprocess
import tempfile

from pathlib import Path
from threading import (
    Lock,
    RLock,
)
from typing import (
    Literal,
    Protocol,
)

from pydantic import (
    BaseModel,
    Field,
    model_validator,
)


# NATIVE_WORKER_PROCESS_LIFECYCLE_V2_6B1
# Provider-neutral managed native-process authority.
# Metal-specific launch semantics are deliberately deferred.


Clock = Callable[
    [],
    datetime,
]


def utc_now() -> datetime:
    return datetime.now(
        timezone.utc
    )


NativeWorkerProcessStatus = Literal[
    "starting",
    "running",
    "stopping",
    "stopped",
    "error",
    "interrupted",
]


class NativeWorkerProcessError(RuntimeError):
    pass


class NativeWorkerProcessRecord(BaseModel):
    process_id: str = Field(min_length=1)
    runtime_id: str = Field(min_length=1)
    status: NativeWorkerProcessStatus
    pid: int | None = Field(default=None, gt=0)
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    stopped_at: datetime | None = None
    exit_code: int | None = None
    error: str | None = None

    @model_validator(mode="after")
    def validate_process_state(
        self,
    ) -> "NativeWorkerProcessRecord":
        if self.updated_at < self.created_at:
            raise ValueError(
                "process updated_at precedes created_at"
            )

        if self.started_at is not None and self.started_at < self.created_at:
            raise ValueError(
                "process started_at precedes created_at"
            )

        if (
            self.stopped_at is not None
            and self.started_at is not None
            and self.stopped_at < self.started_at
        ):
            raise ValueError(
                "process stopped_at precedes started_at"
            )

        if self.status == "starting":
            if (
                self.pid is not None
                or self.started_at is not None
                or self.stopped_at is not None
                or self.exit_code is not None
            ):
                raise ValueError(
                    "starting process must not expose runtime evidence"
                )

        if self.status in {"running", "stopping"}:
            if self.pid is None or self.started_at is None:
                raise ValueError(
                    "active process requires pid and started_at"
                )

            if self.stopped_at is not None or self.exit_code is not None:
                raise ValueError(
                    "active process must not expose terminal evidence"
                )

        if self.status in {"stopped", "error"}:
            if self.stopped_at is None:
                raise ValueError(
                    "terminal process requires stopped_at"
                )

        if self.status == "stopped":
            if (
                self.pid is None
                or self.started_at is None
                or self.exit_code is None
            ):
                raise ValueError(
                    "stopped process requires pid, started_at, and exit_code"
                )

        if (
            self.status == "error"
            and self.pid is not None
            and self.started_at is None
        ):
            raise ValueError(
                "error process with pid requires started_at"
            )

        if self.status == "error":
            if self.error is None:
                raise ValueError(
                    "error process requires error text"
                )
        elif self.error is not None:
            raise ValueError(
                "process error text is only valid when status=error"
            )

        if self.status == "interrupted":
            if self.stopped_at is not None or self.exit_code is not None:
                raise ValueError(
                    "interrupted process must not claim terminal evidence"
                )

            if self.pid is not None and self.started_at is None:
                raise ValueError(
                    "interrupted process with pid requires started_at"
                )

        return self


_PROCESS_STORE_LOCKS_GUARD = Lock()

_PROCESS_STORE_LOCKS: dict[
    Path,
    RLock,
] = {}


def _shared_process_store_lock(
    path: Path,
) -> RLock:
    canonical_path = (
        path.expanduser().resolve()
    )

    with _PROCESS_STORE_LOCKS_GUARD:
        lock = _PROCESS_STORE_LOCKS.get(
            canonical_path
        )

        if lock is None:
            lock = RLock()

            _PROCESS_STORE_LOCKS[
                canonical_path
            ] = lock

        return lock


class NativeWorkerProcessStore:
    def __init__(
        self,
        path: str | Path | None = None,
        clock: Clock = utc_now,
    ) -> None:
        self.path = Path(
            path
            or os.getenv(
                "MGAI_NATIVE_WORKER_PROCESS_STATE_PATH",
                "data/native_worker_processes.json",
            )
        )

        self._lock = (
            _shared_process_store_lock(
                self.path
            )
        )

        self.clock = clock

    def _load_unlocked(
        self,
    ) -> list[NativeWorkerProcessRecord]:
        if not self.path.exists():
            return []

        try:
            raw = self.path.read_text(
                encoding="utf-8"
            )
        except OSError as error:
            raise NativeWorkerProcessError(
                f"Could not read native-worker process store: {error}"
            ) from error

        if not raw.strip():
            return []

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as error:
            raise NativeWorkerProcessError(
                "Native-worker process store contains invalid JSON."
            ) from error

        if not isinstance(payload, list):
            raise NativeWorkerProcessError(
                "Native-worker process store must contain a JSON list."
            )

        try:
            return [
                NativeWorkerProcessRecord.model_validate(item)
                for item in payload
            ]
        except Exception as error:
            raise NativeWorkerProcessError(
                "Native-worker process store contains an invalid process record."
            ) from error

    def list_processes(
        self,
    ) -> list[NativeWorkerProcessRecord]:
        with self._lock:
            return self._load_unlocked()

    def get_process(
        self,
        process_id: str,
    ) -> NativeWorkerProcessRecord | None:
        normalized = str(process_id).strip()

        with self._lock:
            for record in self._load_unlocked():
                if record.process_id == normalized:
                    return record

        return None

    def _write_unlocked(
        self,
        records: list[NativeWorkerProcessRecord],
    ) -> None:
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = [
            record.model_dump(mode="json")
            for record in records
        ]

        serialized = json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=f".{self.path.name}.",
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(handle.name)
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())

            os.replace(
                temporary_path,
                self.path,
            )
            temporary_path = None

        except OSError as error:
            raise NativeWorkerProcessError(
                f"Could not write native-worker process store: {error}"
            ) from error

        finally:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(missing_ok=True)
                except OSError:
                    pass

    def save_process(
        self,
        record: NativeWorkerProcessRecord,
    ) -> NativeWorkerProcessRecord:
        with self._lock:
            records = self._load_unlocked()

            replaced = False

            for index, existing in enumerate(records):
                if existing.process_id == record.process_id:
                    records[index] = record
                    replaced = True
                    break

            if not replaced:
                records.append(record)

            self._write_unlocked(records)

        return record

    def _recover_record_after_restart(
        self,
        record: NativeWorkerProcessRecord,
    ) -> NativeWorkerProcessRecord:
        if record.status not in {
            "starting",
            "running",
            "stopping",
        }:
            return record

        recovered_at = self.clock()

        if recovered_at < record.updated_at:
            recovered_at = record.updated_at

        if (
            record.started_at is not None
            and recovered_at < record.started_at
        ):
            recovered_at = record.started_at

        return record.model_copy(
            update={
                "status": "interrupted",
                "updated_at": recovered_at,
                "stopped_at": None,
                "exit_code": None,
                "error": None,
            }
        )

    def recover_after_restart(
        self,
    ) -> list[NativeWorkerProcessRecord]:
        with self._lock:
            records = self._load_unlocked()

            recovered = [
                self._recover_record_after_restart(record)
                for record in records
            ]

            if recovered != records:
                self._write_unlocked(recovered)

            return recovered


class NativeWorkerProcessHandle(Protocol):
    
    @property
    def output(self) -> NativeWorkerProcessOutputSource:
        ...

    @property
    def pid(self) -> int:
        ...

    def poll(self) -> int | None:
        ...

    def terminate(self) -> None:
        ...

    def kill(self) -> None:
        ...

    def wait(
        self,
        timeout: float | None = None,
    ) -> int:
        ...


class NativeWorkerProcessSpawner(Protocol):
    def __call__(
        self,
        argv: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> NativeWorkerProcessHandle:
        ...


class NativeWorkerProcessLaunchRequest(BaseModel):
    process_id: str = Field(min_length=1)
    runtime_id: str = Field(min_length=1)
    argv: list[str] = Field(min_length=1)
    cwd: str | None = None
    env: dict[str, str] | None = None

    @model_validator(mode="after")
    def validate_launch_request(
        self,
    ) -> "NativeWorkerProcessLaunchRequest":
        if any(not argument for argument in self.argv):
            raise ValueError(
                "process argv entries must not be empty"
            )

        if self.cwd is not None and not self.cwd.strip():
            raise ValueError(
                "process cwd must not be empty"
            )

        return self


class NativeWorkerProcessConflictError(
    NativeWorkerProcessError
):
    pass


class NativeWorkerProcessManager:
    def __init__(
        self,
        store: NativeWorkerProcessStore,
        spawner: NativeWorkerProcessSpawner,
        clock: Clock = utc_now,
    ) -> None:
        self.store = store
        self.spawner = spawner
        self.clock = clock
        self._handles: dict[
            str,
            NativeWorkerProcessHandle,
        ] = {}
        self._lock = RLock()

    def _assert_start_allowed(
        self,
        process_id: str,
    ) -> None:
        if process_id in self._handles:
            raise NativeWorkerProcessConflictError(
                f"Process {process_id} already has a managed handle."
            )

        existing = self.store.get_process(process_id)

        if existing is not None and existing.status in {
            "starting",
            "running",
            "stopping",
            "interrupted",
        }:
            raise NativeWorkerProcessConflictError(
                f"Process {process_id} cannot be started from status "
                f"{existing.status}."
            )



    def start(
        self,
        request: NativeWorkerProcessLaunchRequest,
    ) -> NativeWorkerProcessRecord:
        with self._lock:
            self._assert_start_allowed(
                request.process_id
            )

            created_at = self.clock()

            starting = NativeWorkerProcessRecord(
                process_id=request.process_id,
                runtime_id=request.runtime_id,
                status="starting",
                created_at=created_at,
                updated_at=created_at,
            )
            self.store.save_process(starting)

            try:
                handle = self.spawner(
                    list(request.argv),
                    cwd=request.cwd,
                    env=(
                        dict(request.env)
                        if request.env is not None
                        else None
                    ),
                )
            except Exception as error:
                failed_at = self.clock()
                if failed_at < created_at:
                    failed_at = created_at

                error_text = (
                    str(error).strip()
                    or error.__class__.__name__
                )

                failed = NativeWorkerProcessRecord(
                    process_id=request.process_id,
                    runtime_id=request.runtime_id,
                    status="error",
                    created_at=created_at,
                    updated_at=failed_at,
                    stopped_at=failed_at,
                    error=error_text,
                )
                self.store.save_process(failed)

                raise NativeWorkerProcessError(
                    f"Could not start process {request.process_id}: "
                    f"{error_text}"
                ) from error

            pid = getattr(handle, "pid", None)

            if (
                not isinstance(pid, int)
                or isinstance(pid, bool)
                or pid <= 0
            ):
                terminate = getattr(handle, "terminate", None)
                if callable(terminate):
                    try:
                        terminate()
                    except Exception:
                        pass

                failed_at = self.clock()
                if failed_at < created_at:
                    failed_at = created_at

                error_text = "spawned process returned invalid pid"
                failed = NativeWorkerProcessRecord(
                    process_id=request.process_id,
                    runtime_id=request.runtime_id,
                    status="error",
                    created_at=created_at,
                    updated_at=failed_at,
                    stopped_at=failed_at,
                    error=error_text,
                )
                self.store.save_process(failed)

                raise NativeWorkerProcessError(
                    f"Could not start process {request.process_id}: "
                    f"{error_text}"
                )

            started_at = self.clock()
            if started_at < created_at:
                started_at = created_at

            running = NativeWorkerProcessRecord(
                process_id=request.process_id,
                runtime_id=request.runtime_id,
                status="running",
                pid=pid,
                created_at=created_at,
                updated_at=started_at,
                started_at=started_at,
            )

            self._handles[request.process_id] = handle
            self.store.save_process(running)

            return running

    def inspect(
        self,
        process_id: str,
    ) -> NativeWorkerProcessRecord:
        normalized = str(process_id).strip()
        if not normalized:
            raise NativeWorkerProcessError(
                "process_id must not be empty"
            )

        with self._lock:
            record = self.store.get_process(normalized)
            if record is None:
                raise NativeWorkerProcessError(
                    f"Unknown process {normalized}."
                )

            handle = self._handles.get(normalized)
            if handle is None:
                if record.status in {
                    "starting",
                    "running",
                    "stopping",
                }:
                    raise NativeWorkerProcessError(
                        f"Process {normalized} has active persisted state "
                        "but no managed handle."
                    )
                return record

            if record.status not in {"running", "stopping"}:
                raise NativeWorkerProcessError(
                    f"Process {normalized} has a managed handle from "
                    f"invalid status {record.status}."
                )

            exit_code = handle.poll()
            if exit_code is None:
                return record

            if (
                not isinstance(exit_code, int)
                or isinstance(exit_code, bool)
            ):
                interrupted_at = self.clock()
                if interrupted_at < record.updated_at:
                    interrupted_at = record.updated_at

                interrupted = record.model_copy(
                    update={
                        "status": "interrupted",
                        "updated_at": interrupted_at,
                        "stopped_at": None,
                        "exit_code": None,
                        "error": None,
                    }
                )
                self.store.save_process(interrupted)

                raise NativeWorkerProcessError(
                    f"Process {normalized} returned invalid exit code."
                )

            stopped_at = self.clock()
            if stopped_at < record.updated_at:
                stopped_at = record.updated_at
            if (
                record.started_at is not None
                and stopped_at < record.started_at
            ):
                stopped_at = record.started_at

            stopped = NativeWorkerProcessRecord(
                process_id=record.process_id,
                runtime_id=record.runtime_id,
                status="stopped",
                pid=record.pid,
                created_at=record.created_at,
                updated_at=stopped_at,
                started_at=record.started_at,
                stopped_at=stopped_at,
                exit_code=exit_code,
            )

            self.store.save_process(stopped)
            self._handles.pop(normalized, None)
            return stopped

    def stop(
        self,
        process_id: str,
        timeout: float = 10.0,
    ) -> NativeWorkerProcessRecord:
        normalized = str(process_id).strip()
        if not normalized:
            raise NativeWorkerProcessError(
                "process_id must not be empty"
            )

        if (
            isinstance(timeout, bool)
            or not isinstance(timeout, (int, float))
            or timeout <= 0
        ):
            raise NativeWorkerProcessError(
                "stop timeout must be positive"
            )

        with self._lock:
            record = self.store.get_process(normalized)
            if record is None:
                raise NativeWorkerProcessError(
                    f"Unknown process {normalized}."
                )

            if record.status not in {"running", "stopping"}:
                raise NativeWorkerProcessConflictError(
                    f"Process {normalized} cannot be stopped from status "
                    f"{record.status}."
                )

            handle = self._handles.get(normalized)
            if handle is None:
                raise NativeWorkerProcessError(
                    f"Process {normalized} has active persisted state "
                    "but no managed handle."
                )

            handle_pid = getattr(handle, "pid", None)
            if handle_pid != record.pid:
                raise NativeWorkerProcessError(
                    f"Process {normalized} managed handle PID does not "
                    "match persisted PID."
                )

            stopping_at = self.clock()
            if stopping_at < record.updated_at:
                stopping_at = record.updated_at

            stopping = record.model_copy(
                update={
                    "status": "stopping",
                    "updated_at": stopping_at,
                }
            )
            self.store.save_process(stopping)

            try:
                handle.terminate()

                try:
                    exit_code = handle.wait(
                        timeout=float(timeout)
                    )
                except subprocess.TimeoutExpired:
                    handle.kill()
                    exit_code = handle.wait()
            except Exception as error:
                interrupted_at = self.clock()
                if interrupted_at < stopping.updated_at:
                    interrupted_at = stopping.updated_at

                interrupted = stopping.model_copy(
                    update={
                        "status": "interrupted",
                        "updated_at": interrupted_at,
                        "stopped_at": None,
                        "exit_code": None,
                        "error": None,
                    }
                )
                self.store.save_process(interrupted)

                error_text = (
                    str(error).strip()
                    or error.__class__.__name__
                )
                raise NativeWorkerProcessError(
                    f"Could not stop process {normalized}: "
                    f"{error_text}"
                ) from error

            if (
                not isinstance(exit_code, int)
                or isinstance(exit_code, bool)
            ):
                interrupted_at = self.clock()
                if interrupted_at < stopping.updated_at:
                    interrupted_at = stopping.updated_at

                interrupted = stopping.model_copy(
                    update={
                        "status": "interrupted",
                        "updated_at": interrupted_at,
                        "stopped_at": None,
                        "exit_code": None,
                        "error": None,
                    }
                )
                self.store.save_process(interrupted)

                raise NativeWorkerProcessError(
                    f"Process {normalized} returned invalid exit code."
                )

            stopped_at = self.clock()
            if stopped_at < stopping.updated_at:
                stopped_at = stopping.updated_at

            stopped = stopping.model_copy(
                update={
                    "status": "stopped",
                    "updated_at": stopped_at,
                    "stopped_at": stopped_at,
                    "exit_code": exit_code,
                }
            )
            self.store.save_process(stopped)
            self._handles.pop(normalized, None)

            return stopped

    def restart(
        self,
        request: NativeWorkerProcessLaunchRequest,
        timeout: float = 10.0,
    ) -> NativeWorkerProcessRecord:
        with self._lock:
            self.stop(
                request.process_id,
                timeout=timeout,
            )

            return self.start(request)


class NativeWorkerProcessOutput(BaseModel):
    process_id: str = Field(min_length=1)
    stdout: str = ""
    stderr: str = ""
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    captured_at: datetime




def _decode_bounded_output(
    data: bytes,
    max_bytes: int,
) -> tuple[str, bool]:
    if (
        isinstance(max_bytes, bool)
        or not isinstance(max_bytes, int)
        or max_bytes <= 0
    ):
        raise NativeWorkerProcessError(
            "output max_bytes must be positive"
        )

    truncated = len(data) > max_bytes
    selected = (
        data[-max_bytes:]
        if truncated
        else data
    )

    return (
        selected.decode(
            "utf-8",
            errors="replace",
        ),
        truncated,
    )


def _build_process_output(
    process_id: str,
    stdout_data: bytes,
    stderr_data: bytes,
    *,
    max_bytes: int,
    captured_at: datetime,
) -> NativeWorkerProcessOutput:
    stdout, stdout_truncated = _decode_bounded_output(
        stdout_data,
        max_bytes,
    )
    stderr, stderr_truncated = _decode_bounded_output(
        stderr_data,
        max_bytes,
    )

    return NativeWorkerProcessOutput(
        process_id=process_id,
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=stdout_truncated,
        stderr_truncated=stderr_truncated,
        captured_at=captured_at,
    )


class NativeWorkerProcessOutputSource(Protocol):
    def read_stdout(self) -> bytes:
        ...

    def read_stderr(self) -> bytes:
        ...


def _capture_process_output(
    process_id: str,
    handle: NativeWorkerProcessHandle,
    *,
    max_bytes: int,
    captured_at: datetime,
) -> NativeWorkerProcessOutput:
    stdout_data = handle.output.read_stdout()
    stderr_data = handle.output.read_stderr()

    if not isinstance(stdout_data, bytes):
        raise NativeWorkerProcessError(
            "process stdout source must return bytes"
        )

    if not isinstance(stderr_data, bytes):
        raise NativeWorkerProcessError(
            "process stderr source must return bytes"
        )

    return _build_process_output(
        process_id,
        stdout_data,
        stderr_data,
        max_bytes=max_bytes,
        captured_at=captured_at,
    )


class _BoundedTailBuffer:
    def __init__(
        self,
        max_bytes: int,
    ) -> None:
        if (
            isinstance(max_bytes, bool)
            or not isinstance(max_bytes, int)
            or max_bytes <= 0
        ):
            raise NativeWorkerProcessError(
                "output max_bytes must be positive"
            )

        self.max_bytes = max_bytes
        self._data = bytearray()
        self._lock = Lock()

    def append(
        self,
        data: bytes,
    ) -> None:
        if not isinstance(data, bytes):
            raise NativeWorkerProcessError(
                "output buffer accepts bytes only"
            )

        if not data:
            return

        with self._lock:
            self._data.extend(data)

            keep = self.max_bytes + 1
            if len(self._data) > keep:
                del self._data[:-keep]

    def read(self) -> bytes:
        with self._lock:
            return bytes(self._data)


def _drain_output_stream(
    stream,
    buffer: _BoundedTailBuffer,
    chunk_size: int = 65536,
) -> None:
    if (
        isinstance(chunk_size, bool)
        or not isinstance(chunk_size, int)
        or chunk_size <= 0
    ):
        raise NativeWorkerProcessError(
            "output chunk_size must be positive"
        )

    while True:
        chunk = stream.read(chunk_size)

        if chunk == b"":
            return

        if not isinstance(chunk, bytes):
            raise NativeWorkerProcessError(
                "output stream must return bytes"
            )

        buffer.append(chunk)
