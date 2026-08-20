from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    model_validator,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
    NativeWorkerCommandResult,
    validate_native_worker_command_result,
)


# NATIVE_WORKER_COMMAND_DELIVERY_V2_6A5
#
# Persistent control-plane authority for native-worker command
# delivery and acknowledgement.
#
# A5 deliberately does NOT:
#
# - execute commands
# - launch native processes
# - install runtimes
# - alter Runtime Packs
# - activate Metal


NativeWorkerCommandStatus = Literal[
    "queued",
    "delivered",
    "acknowledged",
    "completed",
    "error",
    "interrupted",
]


def utc_now() -> datetime:
    return datetime.now(
        timezone.utc
    )


class NativeWorkerCommandQueueError(
    RuntimeError
):
    pass


class NativeWorkerCommandNotFoundError(
    NativeWorkerCommandQueueError
):
    pass


class NativeWorkerCommandConflictError(
    NativeWorkerCommandQueueError
):
    pass


class NativeWorkerQueuedCommand(BaseModel):
    command: NativeWorkerCommand

    status: NativeWorkerCommandStatus = "queued"

    created_at: datetime
    updated_at: datetime

    delivery_count: int = Field(
        default=0,
        ge=0,
    )

    delivered_at: datetime | None = None
    acknowledged_at: datetime | None = None

    result: NativeWorkerCommandResult | None = None

    @model_validator(
        mode="after"
    )
    def validate_command_state(
        self,
    ) -> "NativeWorkerQueuedCommand":
        if self.updated_at < self.created_at:
            raise ValueError(
                "command updated_at precedes created_at"
            )

        if self.status == "queued":
            if (
                self.delivery_count != 0
                or self.delivered_at is not None
                or self.acknowledged_at is not None
                or self.result is not None
            ):
                raise ValueError(
                    "queued command contains delivery state"
                )

        if self.status in {
            "delivered",
            "acknowledged",
            "completed",
            "error",
        }:
            if (
                self.delivery_count < 1
                or self.delivered_at is None
            ):
                raise ValueError(
                    "delivered command requires "
                    "delivery evidence"
                )

        if self.status in {
            "acknowledged",
            "completed",
            "error",
        }:
            if self.acknowledged_at is None:
                raise ValueError(
                    "acknowledged command requires "
                    "acknowledgement timestamp"
                )

        if (
            self.delivered_at is not None
            and self.delivered_at < self.created_at
        ):
            raise ValueError(
                "command delivered_at precedes created_at"
            )

        if (
            self.acknowledged_at is not None
            and self.delivered_at is not None
            and self.acknowledged_at < self.delivered_at
        ):
            raise ValueError(
                "command acknowledgement precedes delivery"
            )

        if self.status in {
            "completed",
            "error",
        }:
            if self.result is None:
                raise ValueError(
                    "terminal command requires result"
                )

        if (
            self.status == "completed"
            and self.result is not None
            and self.result.status != "completed"
        ):
            raise ValueError(
                "completed command requires "
                "completed result"
            )

        if (
            self.status == "error"
            and self.result is not None
            and self.result.status != "error"
        ):
            raise ValueError(
                "error command requires error result"
            )

        if (
            self.status
            not in {
                "completed",
                "error",
            }
            and self.result is not None
        ):
            raise ValueError(
                "non-terminal command must not "
                "contain result"
            )

        return self


import json
import os
import threading

from pathlib import Path


class NativeWorkerCommandStore:
    def __init__(
        self,
        path: str | Path | None = None,
    ) -> None:
        self._lock = threading.RLock()

        self._commands: dict[
            str,
            NativeWorkerQueuedCommand,
        ] = {}

        self._state_path = Path(
            path
            or os.getenv(
                "MGAI_NATIVE_WORKER_COMMAND_STATE_PATH",
                "/app/data/native_worker_commands.json",
            )
        )

        self._load_commands()

    def _load_commands(
        self,
    ) -> None:
        try:
            payload = json.loads(
                self._state_path.read_text(
                    encoding="utf-8"
                )
            )
        except (
            FileNotFoundError,
            json.JSONDecodeError,
            OSError,
        ):
            payload = {}

        commands = payload.get(
            "commands",
            [],
        )

        if not isinstance(
            commands,
            list,
        ):
            commands = []

        recovered = False

        for item in commands:
            if not isinstance(
                item,
                dict,
            ):
                continue

            try:
                record = (
                    NativeWorkerQueuedCommand
                    .model_validate(item)
                )
            except ValueError:
                continue

            if record.status in {
                "delivered",
                "acknowledged",
            }:
                recovered = True
                record = record.model_copy(
                    update={
                        "status": "interrupted",
                        "updated_at": utc_now(),
                    }
                )

            self._commands[
                record.command.request_id
            ] = record

        if recovered:
            self._persist_commands()

    def _persist_commands(
        self,
    ) -> None:
        self._state_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = (
            self._state_path
            .with_suffix(".tmp")
        )

        temporary.write_text(
            json.dumps(
                {
                    "commands": [
                        record.model_dump(
                            mode="json"
                        )
                        for record
                        in self._commands.values()
                    ]
                },
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )

        temporary.replace(
            self._state_path
        )

    def enqueue(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerQueuedCommand:
        request_id = command.request_id

        with self._lock:
            existing = self._commands.get(
                request_id
            )

            if existing is not None:
                if existing.command != command:
                    raise NativeWorkerCommandConflictError(
                        "native-worker command request_id "
                        "already belongs to a different command"
                    )

                return existing

            now = utc_now()

            record = NativeWorkerQueuedCommand(
                command=command,
                status="queued",
                created_at=now,
                updated_at=now,
            )

            self._commands[
                request_id
            ] = record

            self._persist_commands()

            return record

    def get(
        self,
        request_id: str,
    ) -> NativeWorkerQueuedCommand:
        with self._lock:
            record = self._commands.get(
                request_id
            )

            if record is None:
                raise NativeWorkerCommandNotFoundError(
                    "native-worker command was not found"
                )

            return record

    def claim_next(
        self,
        worker_id: str,
    ) -> NativeWorkerQueuedCommand | None:
        with self._lock:
            candidates = [
                record
                for record
                in self._commands.values()
                if (
                    record.status == "queued"
                    and record.command.worker_id
                    == worker_id
                )
            ]

            if not candidates:
                return None

            record = min(
                candidates,
                key=lambda item: (
                    item.created_at,
                    item.command.request_id,
                ),
            )

            now = utc_now()

            updated = (
                NativeWorkerQueuedCommand
                .model_validate(
                    {
                        **record.model_dump(),
                        "status": "delivered",
                        "updated_at": now,
                        "delivery_count": (
                            record.delivery_count + 1
                        ),
                        "delivered_at": now,
                    }
                )
            )

            self._commands[
                updated.command.request_id
            ] = updated

            self._persist_commands()

            return updated

    def submit_result(
        self,
        result: NativeWorkerCommandResult,
    ) -> NativeWorkerQueuedCommand:
        with self._lock:
            record = self._commands.get(
                result.request_id
            )

            if record is None:
                raise NativeWorkerCommandNotFoundError(
                    "native-worker command was not found"
                )

            validate_native_worker_command_result(
                command=record.command,
                result=result,
            )

            if result.status != "accepted":
                return self._submit_terminal_result(
                    record=record,
                    result=result,
                )

            if record.status == "acknowledged":
                return record

            if record.status != "delivered":
                raise NativeWorkerCommandConflictError(
                    "native-worker command is not "
                    "awaiting acknowledgement"
                )

            now = utc_now()

            updated = (
                NativeWorkerQueuedCommand
                .model_validate(
                    {
                        **record.model_dump(),
                        "status": "acknowledged",
                        "updated_at": now,
                        "acknowledged_at": now,
                    }
                )
            )

            self._commands[
                updated.command.request_id
            ] = updated

            self._persist_commands()

            return updated

    def _submit_terminal_result(
        self,
        *,
        record: NativeWorkerQueuedCommand,
        result: NativeWorkerCommandResult,
    ) -> NativeWorkerQueuedCommand:
        if result.status not in {
            "completed",
            "error",
        }:
            raise NativeWorkerCommandConflictError(
                "native-worker result status is not terminal"
            )

        if record.status in {
            "completed",
            "error",
        }:
            if record.result == result:
                return record

            raise NativeWorkerCommandConflictError(
                "native-worker command already has "
                "a different terminal result"
            )

        if record.status != "acknowledged":
            raise NativeWorkerCommandConflictError(
                "native-worker command is not "
                "awaiting terminal result"
            )

        now = utc_now()

        updated = (
            NativeWorkerQueuedCommand
            .model_validate(
                {
                    **record.model_dump(),
                    "status": result.status,
                    "updated_at": now,
                    "result": result,
                }
            )
        )

        self._commands[
            updated.command.request_id
        ] = updated

        self._persist_commands()

        return updated
