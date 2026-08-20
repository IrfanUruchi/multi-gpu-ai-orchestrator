from __future__ import annotations

from typing import Protocol

from backend.native_worker_processes import (
    NativeWorkerProcessLaunchRequest,
    NativeWorkerProcessManager,
    NativeWorkerProcessRecord,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
    NativeWorkerCommandResult,
    validate_native_worker_command_result,
)


# NATIVE_WORKER_COMMAND_EXECUTION_BRIDGE_V2_6B3
#
# Provider-neutral command -> managed-process execution bridge.
#
# Ownership:
#
# A5:
#   command delivery / acknowledgement
#
# B3:
#   command execution semantics
#
# B1:
#   managed process lifecycle truth
#
# B2:
#   concrete host subprocess authority
#
# Provider-specific launch construction remains outside B3.


class NativeWorkerCommandExecutionError(
    RuntimeError
):
    pass


class NativeWorkerLaunchResolver(
    Protocol
):
    def __call__(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerProcessLaunchRequest:
        ...


class NativeWorkerCommandExecutor:
    def __init__(
        self,
        *,
        process_manager: NativeWorkerProcessManager,
        launch_resolver: (
            NativeWorkerLaunchResolver
            | None
        ) = None,
        stop_timeout: float = 10.0,
    ) -> None:
        if (
            isinstance(
                stop_timeout,
                bool,
            )
            or not isinstance(
                stop_timeout,
                (int, float),
            )
            or stop_timeout <= 0
        ):
            raise (
                NativeWorkerCommandExecutionError(
                    "native-worker command "
                    "stop_timeout must be positive"
                )
            )

        self.process_manager = (
            process_manager
        )

        self.launch_resolver = (
            launch_resolver
        )

        self.stop_timeout = float(
            stop_timeout
        )

    @staticmethod
    def _result(
        command: NativeWorkerCommand,
        *,
        status: str,
        details: (
            dict[str, str]
            | None
        ) = None,
        error: str | None = None,
    ) -> NativeWorkerCommandResult:
        result = NativeWorkerCommandResult(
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
            status=status,
            details=details or {},
            error=error,
        )

        return (
            validate_native_worker_command_result(
                command=command,
                result=result,
            )
        )

    @classmethod
    def _error_result(
        cls,
        command: NativeWorkerCommand,
        error: BaseException,
    ) -> NativeWorkerCommandResult:
        message = (
            str(error).strip()
            or error.__class__.__name__
        )

        return cls._result(
            command,
            status="error",
            error=message,
        )

    @staticmethod
    def _record_details(
        record: NativeWorkerProcessRecord,
    ) -> dict[str, str]:
        details = {
            "process_id":
                record.process_id,
            "process_status":
                record.status,
        }

        if record.pid is not None:
            details["pid"] = str(
                record.pid
            )

        if record.exit_code is not None:
            details["exit_code"] = str(
                record.exit_code
            )

        if record.error is not None:
            details["process_error"] = (
                record.error
            )

        return details

    @staticmethod
    def _normalize_process_id(
        raw: str,
    ) -> str:
        normalized = str(raw).strip()

        if not normalized:
            raise (
                NativeWorkerCommandExecutionError(
                    "native-worker lifecycle "
                    "process_id must not be empty"
                )
            )

        return normalized

    @classmethod
    def _require_process_id(
        cls,
        command: NativeWorkerCommand,
        *,
        strict_parameters: bool,
    ) -> str:
        if strict_parameters:
            unsupported = sorted(
                set(command.parameters)
                - {"process_id"}
            )

            if unsupported:
                raise (
                    NativeWorkerCommandExecutionError(
                        "unsupported native-worker "
                        "lifecycle parameters: "
                        + ", ".join(
                            unsupported
                        )
                    )
                )

        raw = command.parameters.get(
            "process_id"
        )

        if raw is None:
            raise (
                NativeWorkerCommandExecutionError(
                    "native-worker lifecycle "
                    "command requires process_id"
                )
            )

        return cls._normalize_process_id(
            raw
        )

    @staticmethod
    def _assert_runtime_identity(
        *,
        command: NativeWorkerCommand,
        record: NativeWorkerProcessRecord,
    ) -> None:
        if (
            record.runtime_id
            != command.runtime_id
        ):
            raise (
                NativeWorkerCommandExecutionError(
                    "native-worker process "
                    "runtime_id mismatch"
                )
            )

    def _resolve_launch(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerProcessLaunchRequest:
        resolver = self.launch_resolver

        if resolver is None:
            raise (
                NativeWorkerCommandExecutionError(
                    "native-worker start/restart "
                    "requires a launch resolver"
                )
            )

        request = resolver(
            command
        )

        if not isinstance(
            request,
            NativeWorkerProcessLaunchRequest,
        ):
            raise (
                NativeWorkerCommandExecutionError(
                    "native-worker launch resolver "
                    "returned invalid launch request"
                )
            )

        if (
            request.runtime_id
            != command.runtime_id
        ):
            raise (
                NativeWorkerCommandExecutionError(
                    "native-worker launch request "
                    "runtime_id mismatch"
                )
            )

        declared_process_id = (
            command.parameters.get(
                "process_id"
            )
        )

        if declared_process_id is not None:
            normalized = (
                self._normalize_process_id(
                    declared_process_id
                )
            )

            if (
                normalized
                != request.process_id
            ):
                raise (
                    NativeWorkerCommandExecutionError(
                        "native-worker launch request "
                        "process_id mismatch"
                    )
                )

        return request

    def _inspect(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerProcessRecord:
        process_id = (
            self._require_process_id(
                command,
                strict_parameters=True,
            )
        )

        record = (
            self.process_manager.inspect(
                process_id
            )
        )

        self._assert_runtime_identity(
            command=command,
            record=record,
        )

        return record

    def _stop(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerProcessRecord:
        process_id = (
            self._require_process_id(
                command,
                strict_parameters=True,
            )
        )

        # Preflight runtime ownership before performing a
        # destructive lifecycle operation.
        existing = (
            self.process_manager.inspect(
                process_id
            )
        )

        self._assert_runtime_identity(
            command=command,
            record=existing,
        )

        stopped = (
            self.process_manager.stop(
                process_id,
                timeout=self.stop_timeout,
            )
        )

        self._assert_runtime_identity(
            command=command,
            record=stopped,
        )

        return stopped

    def _start(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerProcessRecord:
        request = (
            self._resolve_launch(
                command
            )
        )

        started = (
            self.process_manager.start(
                request
            )
        )

        self._assert_runtime_identity(
            command=command,
            record=started,
        )

        return started

    def _restart(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerProcessRecord:
        process_id = (
            self._require_process_id(
                command,
                strict_parameters=False,
            )
        )

        # Restart is destructive, so verify the currently owned
        # process belongs to the command runtime before stopping it.
        existing = (
            self.process_manager.inspect(
                process_id
            )
        )

        self._assert_runtime_identity(
            command=command,
            record=existing,
        )

        request = (
            self._resolve_launch(
                command
            )
        )

        if request.process_id != process_id:
            raise (
                NativeWorkerCommandExecutionError(
                    "native-worker restart "
                    "process_id mismatch"
                )
            )

        restarted = (
            self.process_manager.restart(
                request,
                timeout=self.stop_timeout,
            )
        )

        self._assert_runtime_identity(
            command=command,
            record=restarted,
        )

        return restarted

    def execute(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerCommandResult:
        try:
            if command.action in {
                "install",
                "update",
                "remove",
            }:
                raise (
                    NativeWorkerCommandExecutionError(
                        "native-worker command action "
                        f"{command.action!r} is not "
                        "executable by V2.6B3"
                    )
                )

            if command.action == "inspect":
                record = self._inspect(
                    command
                )

            elif command.action == "stop":
                record = self._stop(
                    command
                )

            elif command.action == "start":
                record = self._start(
                    command
                )

            elif command.action == "restart":
                record = self._restart(
                    command
                )

            else:
                raise (
                    NativeWorkerCommandExecutionError(
                        "unsupported native-worker "
                        "command action "
                        f"{command.action!r}"
                    )
                )

            return self._result(
                command,
                status="completed",
                details=(
                    self._record_details(
                        record
                    )
                ),
            )

        except Exception as error:
            return self._error_result(
                command,
                error,
            )
