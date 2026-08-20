from __future__ import annotations

from collections.abc import Mapping
import subprocess

from threading import (
    Lock,
    Thread,
)

from typing import (
    BinaryIO,
)

from backend.native_worker_processes import (
    NativeWorkerProcessError,
    NativeWorkerProcessOutputSource,
    _BoundedTailBuffer,
    _drain_output_stream,
)


# NATIVE_WORKER_HOST_PROCESS_ADAPTER_V2_6B2
#
# Concrete provider-neutral host process adapter.
#
# This layer turns the frozen B1 process-spawner Protocol into
# real host subprocess authority.
#
# It deliberately does NOT:
# - construct Metal commands
# - construct ROCm commands
# - construct SYCL commands
# - construct Vulkan commands
# - mutate Runtime Packs
# - authorize inference
# - expose process control over HTTP


DEFAULT_NATIVE_WORKER_OUTPUT_MAX_BYTES = (
    1024 * 1024
)


class _SubprocessOutputSource:
    def __init__(
        self,
        *,
        stdout_buffer: _BoundedTailBuffer,
        stderr_buffer: _BoundedTailBuffer,
        drain_errors: list[
            tuple[
                str,
                BaseException,
            ]
        ],
        drain_error_lock: Lock,
    ) -> None:
        self._stdout_buffer = (
            stdout_buffer
        )

        self._stderr_buffer = (
            stderr_buffer
        )

        self._drain_errors = (
            drain_errors
        )

        self._drain_error_lock = (
            drain_error_lock
        )

    def _raise_drain_error(
        self,
    ) -> None:
        with self._drain_error_lock:
            if not self._drain_errors:
                return

            stream_name, error = (
                self._drain_errors[0]
            )

        error_text = (
            str(error).strip()
            or error.__class__.__name__
        )

        raise NativeWorkerProcessError(
            "Could not drain native-worker "
            f"{stream_name}: {error_text}"
        ) from error

    def read_stdout(
        self,
    ) -> bytes:
        self._raise_drain_error()

        return (
            self._stdout_buffer.read()
        )

    def read_stderr(
        self,
    ) -> bytes:
        self._raise_drain_error()

        return (
            self._stderr_buffer.read()
        )


def _record_drain_error(
    *,
    stream_name: str,
    error: BaseException,
    drain_errors: list[
        tuple[
            str,
            BaseException,
        ]
    ],
    drain_error_lock: Lock,
) -> None:
    with drain_error_lock:
        drain_errors.append(
            (
                stream_name,
                error,
            )
        )


def _close_stream(
    stream: BinaryIO,
) -> None:
    try:
        stream.close()
    except Exception:
        pass


def _drain_stream_guarded(
    *,
    stream_name: str,
    stream: BinaryIO,
    buffer: _BoundedTailBuffer,
    drain_errors: list[
        tuple[
            str,
            BaseException,
        ]
    ],
    drain_error_lock: Lock,
) -> None:
    try:
        _drain_output_stream(
            stream,
            buffer,
        )

    except BaseException as error:
        _record_drain_error(
            stream_name=stream_name,
            error=error,
            drain_errors=(
                drain_errors
            ),
            drain_error_lock=(
                drain_error_lock
            ),
        )

    finally:
        _close_stream(
            stream
        )


class SubprocessNativeWorkerProcessHandle:
    def __init__(
        self,
        *,
        process: subprocess.Popen[bytes],
        output: NativeWorkerProcessOutputSource,
        output_threads: tuple[
            Thread,
            Thread,
        ],
    ) -> None:
        self._process = process
        self._output = output
        self._output_threads = (
            output_threads
        )

    @property
    def output(
        self,
    ) -> NativeWorkerProcessOutputSource:
        return self._output

    @property
    def pid(
        self,
    ) -> int:
        return self._process.pid

    def _join_output_threads(
        self,
    ) -> None:
        for thread in self._output_threads:
            thread.join()

    def poll(
        self,
    ) -> int | None:
        exit_code = (
            self._process.poll()
        )

        if exit_code is not None:
            self._join_output_threads()

        return exit_code

    def terminate(
        self,
    ) -> None:
        self._process.terminate()

    def kill(
        self,
    ) -> None:
        self._process.kill()

    def wait(
        self,
        timeout: float | None = None,
    ) -> int:
        exit_code = self._process.wait(
            timeout=timeout
        )

        self._join_output_threads()

        return exit_code


class SubprocessNativeWorkerSpawner:
    def __init__(
        self,
        *,
        max_output_bytes: int = (
            DEFAULT_NATIVE_WORKER_OUTPUT_MAX_BYTES
        ),
    ) -> None:
        if (
            isinstance(
                max_output_bytes,
                bool,
            )
            or not isinstance(
                max_output_bytes,
                int,
            )
            or max_output_bytes <= 0
        ):
            raise NativeWorkerProcessError(
                "native-worker output "
                "max_output_bytes must be positive"
            )

        self.max_output_bytes = (
            max_output_bytes
        )

    @staticmethod
    def _validate_argv(
        argv: list[str],
    ) -> list[str]:
        # The concrete host boundary intentionally refuses command
        # strings. Native execution is argv-only and shell-free.
        if not isinstance(
            argv,
            list,
        ):
            raise NativeWorkerProcessError(
                "native-worker process argv "
                "must be a list"
            )

        if not argv:
            raise NativeWorkerProcessError(
                "native-worker process argv "
                "must not be empty"
            )

        normalized: list[str] = []

        for argument in argv:
            if (
                not isinstance(
                    argument,
                    str,
                )
                or not argument
            ):
                raise NativeWorkerProcessError(
                    "native-worker process argv "
                    "entries must be non-empty strings"
                )

            normalized.append(
                argument
            )

        return normalized

    @staticmethod
    def _validate_cwd(
        cwd: str | None,
    ) -> str | None:
        if cwd is None:
            return None

        if (
            not isinstance(cwd, str)
            or not cwd.strip()
        ):
            raise NativeWorkerProcessError(
                "native-worker process cwd "
                "must be a non-empty string"
            )

        return cwd

    @staticmethod
    def _validate_env(
        env: dict[str, str] | None,
    ) -> dict[str, str] | None:
        if env is None:
            return None

        if not isinstance(
            env,
            dict,
        ):
            raise NativeWorkerProcessError(
                "native-worker process env "
                "must be a dictionary"
            )

        normalized: dict[
            str,
            str,
        ] = {}

        for key, value in env.items():
            if (
                not isinstance(key, str)
                or not key
                or "=" in key
            ):
                raise NativeWorkerProcessError(
                    "native-worker process env keys "
                    "must be non-empty strings "
                    "without '='"
                )

            if not isinstance(
                value,
                str,
            ):
                raise NativeWorkerProcessError(
                    "native-worker process env values "
                    "must be strings"
                )

            normalized[key] = value

        return normalized

    def __call__(
        self,
        argv: list[str],
        *,
        cwd: str | None = None,
        env: dict[str, str] | None = None,
    ) -> SubprocessNativeWorkerProcessHandle:
        normalized_argv = (
            self._validate_argv(
                argv
            )
        )

        normalized_cwd = (
            self._validate_cwd(
                cwd
            )
        )

        normalized_env = (
            self._validate_env(
                env
            )
        )

        process = subprocess.Popen(
            normalized_argv,
            cwd=normalized_cwd,
            env=normalized_env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            shell=False,
            bufsize=0,
        )

        if (
            process.stdout is None
            or process.stderr is None
        ):
            try:
                process.kill()
            except Exception:
                pass

            try:
                process.wait()
            except Exception:
                pass

            raise NativeWorkerProcessError(
                "native-worker process did not "
                "expose stdout/stderr pipes"
            )

        stdout_buffer = _BoundedTailBuffer(
            self.max_output_bytes
        )

        stderr_buffer = _BoundedTailBuffer(
            self.max_output_bytes
        )

        drain_errors: list[
            tuple[
                str,
                BaseException,
            ]
        ] = []

        drain_error_lock = Lock()

        output = _SubprocessOutputSource(
            stdout_buffer=stdout_buffer,
            stderr_buffer=stderr_buffer,
            drain_errors=drain_errors,
            drain_error_lock=(
                drain_error_lock
            ),
        )

        stdout_thread = Thread(
            target=_drain_stream_guarded,
            kwargs={
                "stream_name": "stdout",
                "stream": process.stdout,
                "buffer": stdout_buffer,
                "drain_errors": drain_errors,
                "drain_error_lock": (
                    drain_error_lock
                ),
            },
            name=(
                "mgai-native-worker-"
                f"{process.pid}-stdout"
            ),
            daemon=True,
        )

        stderr_thread = Thread(
            target=_drain_stream_guarded,
            kwargs={
                "stream_name": "stderr",
                "stream": process.stderr,
                "buffer": stderr_buffer,
                "drain_errors": drain_errors,
                "drain_error_lock": (
                    drain_error_lock
                ),
            },
            name=(
                "mgai-native-worker-"
                f"{process.pid}-stderr"
            ),
            daemon=True,
        )

        started_threads: list[
            Thread
        ] = []

        try:
            for thread in (
                stdout_thread,
                stderr_thread,
            ):
                thread.start()
                started_threads.append(
                    thread
                )

        except Exception:
            try:
                process.kill()
            except Exception:
                pass

            try:
                process.wait()
            except Exception:
                pass

            _close_stream(
                process.stdout
            )

            _close_stream(
                process.stderr
            )

            for thread in started_threads:
                thread.join()

            raise

        return (
            SubprocessNativeWorkerProcessHandle(
                process=process,
                output=output,
                output_threads=(
                    stdout_thread,
                    stderr_thread,
                ),
            )
        )
