from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from backend.native_worker import (
    NativeWorkerInventory,
)


# NATIVE_WORKER_CONTROL_PLANE_PROTOCOL_V2_6A2
#
# Provider-neutral control-plane message contract for native
# workers.
#
# This module deliberately does NOT:
#
# - open sockets
# - expose HTTP routes
# - authenticate workers
# - install runtimes
# - start or stop processes
# - select runtimes
# - select devices
# - alter Runtime Packs
# - alter production launch adapters
# - activate Metal
#
# A1 remains native-worker runtime-state authority.
# Later milestones own transport, authentication, lifecycle,
# process execution, and Metal-specific behavior.


NativeWorkerProtocolVersion = Literal[
    "1",
]


NativeWorkerCommandAction = Literal[
    "install",
    "update",
    "remove",
    "start",
    "stop",
    "restart",
    "inspect",
]


NativeWorkerCommandResultStatus = Literal[
    "accepted",
    "completed",
    "error",
]


class NativeWorkerProtocolError(
    RuntimeError
):
    pass


class NativeWorkerProtocolEnvelope(
    BaseModel
):
    protocol_version: NativeWorkerProtocolVersion = "1"

    request_id: str = Field(
        min_length=1,
    )

    worker_id: str = Field(
        min_length=1,
    )

    @field_validator(
        "request_id",
        "worker_id",
    )
    @classmethod
    def normalize_protocol_identity(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "native-worker protocol identity "
                "must not be empty"
            )

        return value


class NativeWorkerRegistration(
    NativeWorkerProtocolEnvelope
):
    inventory: NativeWorkerInventory

    @model_validator(
        mode="after"
    )
    def validate_worker_identity(
        self,
    ) -> "NativeWorkerRegistration":
        if (
            self.inventory.identity.worker_id
            != self.worker_id
        ):
            raise ValueError(
                "registration worker_id does not match "
                "inventory identity"
            )

        return self


class NativeWorkerHeartbeat(
    NativeWorkerProtocolEnvelope
):
    sequence: int = Field(
        ge=0,
    )

    inventory: NativeWorkerInventory

    @model_validator(
        mode="after"
    )
    def validate_worker_identity(
        self,
    ) -> "NativeWorkerHeartbeat":
        if (
            self.inventory.identity.worker_id
            != self.worker_id
        ):
            raise ValueError(
                "heartbeat worker_id does not match "
                "inventory identity"
            )

        return self


class NativeWorkerCommand(
    NativeWorkerProtocolEnvelope
):
    runtime_id: str = Field(
        min_length=1,
    )

    action: NativeWorkerCommandAction

    parameters: dict[
        str,
        str,
    ] = Field(
        default_factory=dict,
    )

    @field_validator(
        "runtime_id"
    )
    @classmethod
    def normalize_runtime_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "native-worker command runtime_id "
                "must not be empty"
            )

        return value

    @field_validator(
        "parameters"
    )
    @classmethod
    def validate_parameters(
        cls,
        values: dict[str, str],
    ) -> dict[str, str]:
        normalized: dict[
            str,
            str,
        ] = {}

        for raw_key, raw_value in (
            values.items()
        ):
            key = str(
                raw_key
            ).strip()

            if not key:
                raise ValueError(
                    "native-worker command parameter "
                    "keys must not be empty"
                )

            if key in normalized:
                raise ValueError(
                    "native-worker command parameter "
                    "keys must remain unique after "
                    "normalization"
                )

            normalized[
                key
            ] = str(
                raw_value
            )

        return normalized


class NativeWorkerCommandResult(
    NativeWorkerProtocolEnvelope
):
    runtime_id: str = Field(
        min_length=1,
    )

    action: NativeWorkerCommandAction

    status: NativeWorkerCommandResultStatus

    details: dict[
        str,
        str,
    ] = Field(
        default_factory=dict,
    )

    error: str | None = None

    @field_validator(
        "runtime_id"
    )
    @classmethod
    def normalize_runtime_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "native-worker result runtime_id "
                "must not be empty"
            )

        return value

    @field_validator(
        "error"
    )
    @classmethod
    def normalize_error(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = value.strip()

        return value or None

    @model_validator(
        mode="after"
    )
    def validate_result_status(
        self,
    ) -> "NativeWorkerCommandResult":
        if self.status == "error":
            if self.error is None:
                raise ValueError(
                    "error command result requires "
                    "an error message"
                )

            return self

        if self.error is not None:
            raise ValueError(
                "non-error command result must not "
                "contain error text"
            )

        return self


def validate_native_worker_command_result(
    *,
    command: NativeWorkerCommand,
    result: NativeWorkerCommandResult,
) -> NativeWorkerCommandResult:
    """
    Fail closed unless one command result belongs exactly to the
    command that the control plane issued.

    This validates protocol/request/worker/runtime/action identity.
    It does not decide whether the operation itself succeeded.
    """

    checks = (
        (
            "protocol_version",
            command.protocol_version,
            result.protocol_version,
        ),
        (
            "request_id",
            command.request_id,
            result.request_id,
        ),
        (
            "worker_id",
            command.worker_id,
            result.worker_id,
        ),
        (
            "runtime_id",
            command.runtime_id,
            result.runtime_id,
        ),
        (
            "action",
            command.action,
            result.action,
        ),
    )

    for (
        field_name,
        expected,
        observed,
    ) in checks:
        if observed != expected:
            raise NativeWorkerProtocolError(
                "native-worker command result "
                f"{field_name} mismatch"
            )

    return result
