from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from backend.execution.models import (
    ExecutionDomain,
    ExecutionDomainDevice,
)

from backend.native_worker_commands import (
    NativeWorkerQueuedCommand,
)

from backend.native_worker_launch_context import (
    NativeWorkerLaunchInputs,
)

from backend.native_worker_launch_spec import (
    NativeWorkerExecutionDomainSnapshot,
)

from backend.native_worker_metal_wiring import (
    NativeMetalLaunchBinding,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
    NativeWorkerCommandAction,
)


# CROSS_HOST_NATIVE_LAUNCH_AUTHORITY_ENVELOPE_V2_6C6A
#
# V2.6C6A defines only the immutable JSON-safe authority that may
# accompany an already-claimed A5 command across a host boundary.
#
# It deliberately does NOT:
#
# - modify NativeWorkerCommand
# - place launch geometry in command.parameters
# - execute an HTTP request
# - claim commands
# - acknowledge commands
# - execute B3
# - execute subprocesses
# - transfer model bytes
# - derive worker-local filesystem paths
# - probe a filesystem
#
# C6B will own worker-agent composition and actual transport use.


NativeWorkerLaunchAuthorityAction = Literal[
    "start",
    "restart",
]


class NativeWorkerLaunchAuthorityError(
    RuntimeError
):
    pass


class NativeWorkerLaunchAuthorityEnvelope(
    BaseModel
):
    """
    Frozen cross-host launch authority.

    This object contains launch metadata only.

    It does not contain an executable binary, model contents,
    Docker paths, or provider execution state.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    protocol_version: Literal[
        "1"
    ] = "1"

    request_id: str = Field(
        min_length=1,
    )

    worker_id: str = Field(
        min_length=1,
    )

    runtime_id: str = Field(
        min_length=1,
    )

    action: NativeWorkerLaunchAuthorityAction

    process_id: str = Field(
        min_length=1,
    )

    execution_domain: (
        NativeWorkerExecutionDomainSnapshot
    )

    launch_inputs: NativeWorkerLaunchInputs

    @field_validator(
        "request_id",
        "worker_id",
        "runtime_id",
        "process_id",
    )
    @classmethod
    def normalize_identity(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "native launch authority identity "
                "must not be empty"
            )

        return value

    @model_validator(
        mode="after"
    )
    def validate_authority(
        self,
    ) -> "NativeWorkerLaunchAuthorityEnvelope":
        if (
            self.runtime_id
            != self.execution_domain.runtime_id
        ):
            raise ValueError(
                "native launch authority runtime_id "
                "does not match execution domain"
            )

        return self

    def to_execution_domain(
        self,
    ) -> ExecutionDomain:
        """
        Reconstruct a private mutable ExecutionDomain for downstream
        frozen C5/C4 validation.

        Mutation of the returned object cannot alter this envelope.
        """

        return ExecutionDomain(
            runtime_id=(
                self.execution_domain.runtime_id
            ),
            backend=(
                self.execution_domain.backend
            ),
            devices=[
                ExecutionDomainDevice(
                    device_id=(
                        device.device_id
                    ),
                    vendor=(
                        device.vendor
                    ),
                )
                for device
                in self.execution_domain.devices
            ],
            tensor_split=list(
                self.execution_domain.tensor_split
            ),
        )

    def launch_inputs_copy(
        self,
    ) -> NativeWorkerLaunchInputs:
        return self.launch_inputs.model_copy(
            deep=True
        )


def _normalized_command_process_id(
    command: NativeWorkerCommand,
) -> str:
    unsupported = (
        set(
            command.parameters
        )
        - {
            "process_id",
        }
    )

    if unsupported:
        raise (
            NativeWorkerLaunchAuthorityError(
                "native launch authority command "
                "contains foreign launch parameters"
            )
        )

    raw = command.parameters.get(
        "process_id"
    )

    if raw is None:
        raise (
            NativeWorkerLaunchAuthorityError(
                "native launch authority requires "
                "upstream process_id"
            )
        )

    process_id = str(
        raw
    ).strip()

    if not process_id:
        raise (
            NativeWorkerLaunchAuthorityError(
                "native launch authority process_id "
                "must not be empty"
            )
        )

    return process_id


def validate_native_worker_launch_authority(
    *,
    command: NativeWorkerCommand,
    authority: NativeWorkerLaunchAuthorityEnvelope,
) -> NativeWorkerLaunchAuthorityEnvelope:
    if not isinstance(
        command,
        NativeWorkerCommand,
    ):
        raise (
            NativeWorkerLaunchAuthorityError(
                "native launch authority requires "
                "NativeWorkerCommand"
            )
        )

    if not isinstance(
        authority,
        NativeWorkerLaunchAuthorityEnvelope,
    ):
        raise (
            NativeWorkerLaunchAuthorityError(
                "invalid native launch authority envelope"
            )
        )

    if command.action not in {
        "start",
        "restart",
    }:
        raise (
            NativeWorkerLaunchAuthorityError(
                "native launch authority applies only "
                "to start or restart"
            )
        )

    process_id = (
        _normalized_command_process_id(
            command
        )
    )

    checks = (
        (
            "protocol_version",
            command.protocol_version,
            authority.protocol_version,
        ),
        (
            "request_id",
            command.request_id,
            authority.request_id,
        ),
        (
            "worker_id",
            command.worker_id,
            authority.worker_id,
        ),
        (
            "runtime_id",
            command.runtime_id,
            authority.runtime_id,
        ),
        (
            "action",
            command.action,
            authority.action,
        ),
        (
            "process_id",
            process_id,
            authority.process_id,
        ),
    )

    for (
        field_name,
        expected,
        observed,
    ) in checks:
        if observed != expected:
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native launch authority "
                    f"{field_name} mismatch"
                )
            )

    return authority


def build_native_worker_launch_authority_envelope(
    *,
    command: NativeWorkerCommand,
    binding: NativeMetalLaunchBinding,
) -> NativeWorkerLaunchAuthorityEnvelope:
    """
    Project the frozen C5 Metal binding into the C6A wire model.

    C5 remains launch-binding authority.
    C6A does not reselect or recompute any launch geometry.
    """

    if not isinstance(
        binding,
        NativeMetalLaunchBinding,
    ):
        raise (
            NativeWorkerLaunchAuthorityError(
                "native launch authority requires "
                "NativeMetalLaunchBinding"
            )
        )

    process_id = (
        _normalized_command_process_id(
            command
        )
    )

    checks = (
        (
            "request_id",
            command.request_id,
            binding.request_id,
        ),
        (
            "worker_id",
            command.worker_id,
            binding.worker_id,
        ),
        (
            "runtime_id",
            command.runtime_id,
            binding.runtime_id,
        ),
        (
            "action",
            command.action,
            binding.action,
        ),
        (
            "process_id",
            process_id,
            binding.process_id,
        ),
    )

    for (
        field_name,
        expected,
        observed,
    ) in checks:
        if observed != expected:
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native Metal binding "
                    f"{field_name} mismatch"
                )
            )

    authority = (
        NativeWorkerLaunchAuthorityEnvelope(
            protocol_version=(
                command.protocol_version
            ),
            request_id=(
                binding.request_id
            ),
            worker_id=(
                binding.worker_id
            ),
            runtime_id=(
                binding.runtime_id
            ),
            action=binding.action,
            process_id=(
                binding.process_id
            ),
            execution_domain=(
                binding.execution_domain.model_copy(
                    deep=True
                )
            ),
            launch_inputs=(
                binding.launch_inputs.model_copy(
                    deep=True
                )
            ),
        )
    )

    return (
        validate_native_worker_launch_authority(
            command=command,
            authority=authority,
        )
    )


class NativeWorkerCommandSnapshot(
    BaseModel
):
    """
    Deeply immutable cross-host snapshot of one A5 command.

    A5 remains the local mutable command model.

    C6A freezes command parameters as canonical tuple pairs so the
    wire object cannot be mutated after validation.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    protocol_version: Literal[
        "1"
    ] = "1"

    request_id: str = Field(
        min_length=1,
    )

    worker_id: str = Field(
        min_length=1,
    )

    runtime_id: str = Field(
        min_length=1,
    )

    action: NativeWorkerCommandAction

    parameters: tuple[
        tuple[
            str,
            str,
        ],
        ...,
    ] = ()

    @field_validator(
        "request_id",
        "worker_id",
        "runtime_id",
    )
    @classmethod
    def normalize_identity(
        cls,
        value: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native command snapshot identity "
                "must not be empty"
            )

        return normalized

    @model_validator(
        mode="after"
    )
    def validate_parameters(
        self,
    ) -> "NativeWorkerCommandSnapshot":
        observed_keys: list[
            str
        ] = []

        for (
            key,
            _value,
        ) in self.parameters:
            if (
                not key
                or key != key.strip()
            ):
                raise ValueError(
                    "native command snapshot parameter "
                    "keys must be normalized"
                )

            if key in observed_keys:
                raise ValueError(
                    "native command snapshot parameter "
                    "keys must be unique"
                )

            observed_keys.append(
                key
            )

        canonical = tuple(
            sorted(
                self.parameters,
                key=lambda item: (
                    item[
                        0
                    ],
                ),
            )
        )

        if (
            self.parameters
            != canonical
        ):
            raise ValueError(
                "native command snapshot parameters "
                "must use canonical ordering"
            )

        return self

    @classmethod
    def from_command(
        cls,
        command: NativeWorkerCommand,
    ) -> "NativeWorkerCommandSnapshot":
        if not isinstance(
            command,
            NativeWorkerCommand,
        ):
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native command snapshot requires "
                    "NativeWorkerCommand"
                )
            )

        # Revalidate current state so a caller cannot mutate an A5
        # model into an invalid shape immediately before snapshot.
        try:
            validated = (
                NativeWorkerCommand
                .model_validate(
                    command.model_dump()
                )
            )

        except ValueError as error:
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native command snapshot received "
                    "invalid A5 command state"
                )
            ) from error

        return cls(
            protocol_version=(
                validated.protocol_version
            ),
            request_id=(
                validated.request_id
            ),
            worker_id=(
                validated.worker_id
            ),
            runtime_id=(
                validated.runtime_id
            ),
            action=(
                validated.action
            ),
            parameters=tuple(
                sorted(
                    validated.parameters.items(),
                    key=lambda item: (
                        item[
                            0
                        ],
                    ),
                )
            ),
        )

    def to_command(
        self,
    ) -> NativeWorkerCommand:
        """
        Reconstruct a private mutable A5 command for the future
        worker execution boundary.

        The returned command shares no mutable authority with this
        transport snapshot.
        """

        command = NativeWorkerCommand(
            protocol_version=(
                self.protocol_version
            ),
            request_id=(
                self.request_id
            ),
            worker_id=(
                self.worker_id
            ),
            runtime_id=(
                self.runtime_id
            ),
            action=(
                self.action
            ),
            parameters=dict(
                self.parameters
            ),
        )

        observed = (
            NativeWorkerCommandSnapshot
            .from_command(
                command
            )
        )

        if observed != self:
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native command snapshot cannot "
                    "reconstruct command exactly"
                )
            )

        return command


class NativeWorkerQueuedCommandSnapshot(
    BaseModel
):
    """
    Deeply immutable transport snapshot of the exact delivered A5
    queue state.

    The mutable NativeWorkerQueuedCommand object is never retained.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    command: NativeWorkerCommandSnapshot

    status: Literal[
        "delivered"
    ] = "delivered"

    created_at: datetime
    updated_at: datetime

    delivery_count: int = Field(
        ge=1,
    )

    delivered_at: datetime

    acknowledged_at: None = None
    result: None = None

    @model_validator(
        mode="after"
    )
    def validate_delivery_state(
        self,
    ) -> "NativeWorkerQueuedCommandSnapshot":
        if (
            self.updated_at
            < self.created_at
        ):
            raise ValueError(
                "native queued-command snapshot "
                "updated_at precedes created_at"
            )

        if (
            self.delivered_at
            < self.created_at
        ):
            raise ValueError(
                "native queued-command snapshot "
                "delivered_at precedes created_at"
            )

        if (
            self.updated_at
            < self.delivered_at
        ):
            raise ValueError(
                "native queued-command snapshot "
                "updated_at precedes delivered_at"
            )

        return self

    @classmethod
    def from_queued_command(
        cls,
        queued_command: NativeWorkerQueuedCommand,
    ) -> "NativeWorkerQueuedCommandSnapshot":
        if not isinstance(
            queued_command,
            NativeWorkerQueuedCommand,
        ):
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native queued-command snapshot "
                    "requires NativeWorkerQueuedCommand"
                )
            )

        # Revalidate the caller-owned mutable A5 queue object before
        # taking authority from it.
        try:
            validated = (
                NativeWorkerQueuedCommand
                .model_validate(
                    queued_command.model_dump()
                )
            )

        except ValueError as error:
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native queued-command snapshot "
                    "received invalid A5 queue state"
                )
            ) from error

        if (
            validated.status
            != "delivered"
        ):
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native queued-command snapshot "
                    "requires delivered A5 command"
                )
            )

        if (
            validated.delivered_at
            is None
        ):
            raise (
                NativeWorkerLaunchAuthorityError(
                    "delivered A5 command is missing "
                    "delivery timestamp"
                )
            )

        if (
            validated.acknowledged_at
            is not None
            or validated.result
            is not None
        ):
            raise (
                NativeWorkerLaunchAuthorityError(
                    "delivered A5 command already "
                    "contains later lifecycle state"
                )
            )

        return cls(
            command=(
                NativeWorkerCommandSnapshot
                .from_command(
                    validated.command
                )
            ),
            status="delivered",
            created_at=(
                validated.created_at
            ),
            updated_at=(
                validated.updated_at
            ),
            delivery_count=(
                validated.delivery_count
            ),
            delivered_at=(
                validated.delivered_at
            ),
            acknowledged_at=None,
            result=None,
        )


class NativeWorkerCommandDeliveryEnvelope(
    BaseModel
):
    """
    Additive C6A claim-response wrapper.

    Frozen A5 schemas remain untouched.

    The mutable A5 claim result is converted to an immutable C6A
    transport snapshot before being retained.

    Start/restart deliveries require launch authority.
    Other command actions must not carry launch authority.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    queued_command: (
        NativeWorkerQueuedCommandSnapshot
    )

    launch_authority: (
        NativeWorkerLaunchAuthorityEnvelope
        | None
    ) = None

    @field_validator(
        "queued_command",
        mode="before",
    )
    @classmethod
    def snapshot_queued_command(
        cls,
        value,
    ):
        if isinstance(
            value,
            NativeWorkerQueuedCommand,
        ):
            try:
                return (
                    NativeWorkerQueuedCommandSnapshot
                    .from_queued_command(
                        value
                    )
                )

            except (
                NativeWorkerLaunchAuthorityError
            ) as error:
                raise ValueError(
                    str(
                        error
                    )
                ) from error

        return value

    @model_validator(
        mode="after"
    )
    def validate_delivery(
        self,
    ) -> "NativeWorkerCommandDeliveryEnvelope":
        command = (
            self.queued_command
            .command
            .to_command()
        )

        if command.action in {
            "start",
            "restart",
        }:
            if (
                self.launch_authority
                is None
            ):
                raise ValueError(
                    "native start/restart delivery "
                    "requires launch authority"
                )

            validate_native_worker_launch_authority(
                command=command,
                authority=(
                    self.launch_authority
                ),
            )

            return self

        if (
            self.launch_authority
            is not None
        ):
            raise ValueError(
                "non-launch native command must not "
                "carry launch authority"
            )

        return self


def build_native_worker_command_delivery_envelope(
    *,
    queued_command: NativeWorkerQueuedCommand,
    binding: NativeMetalLaunchBinding | None = None,
) -> NativeWorkerCommandDeliveryEnvelope:
    if not isinstance(
        queued_command,
        NativeWorkerQueuedCommand,
    ):
        raise (
            NativeWorkerLaunchAuthorityError(
                "native delivery requires "
                "NativeWorkerQueuedCommand"
            )
        )

    queued_snapshot = (
        NativeWorkerQueuedCommandSnapshot
        .from_queued_command(
            queued_command
        )
    )

    command = (
        queued_snapshot
        .command
        .to_command()
    )

    if command.action in {
        "start",
        "restart",
    }:
        if binding is None:
            raise (
                NativeWorkerLaunchAuthorityError(
                    "native start/restart delivery "
                    "requires C5 launch binding"
                )
            )

        authority = (
            build_native_worker_launch_authority_envelope(
                command=command,
                binding=binding,
            )
        )

        return (
            NativeWorkerCommandDeliveryEnvelope(
                queued_command=(
                    queued_snapshot
                ),
                launch_authority=(
                    authority
                ),
            )
        )

    if binding is not None:
        raise (
            NativeWorkerLaunchAuthorityError(
                "non-launch native delivery must not "
                "carry C5 launch binding"
            )
        )

    return (
        NativeWorkerCommandDeliveryEnvelope(
            queued_command=(
                queued_snapshot
            ),
            launch_authority=None,
        )
    )
