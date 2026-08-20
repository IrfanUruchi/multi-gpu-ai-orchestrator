from __future__ import annotations

from typing import (
    Literal,
    Protocol,
)

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from backend.execution.models import (
    ExecutionBackend,
    ExecutionDomain,
    ExecutionProvider,
)

from backend.native_worker import (
    NativeWorkerRuntimeState,
)

from backend.native_worker_launch_spec import (
    NativeWorkerExecutionDomainSnapshot,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)

from backend.native_worker_registry import (
    NativeWorkerRecord,
)


# NATIVE_WORKER_LAUNCH_CONTEXT_AUTHORITY_V2_6C3
#
# C3 combines already-authoritative worker runtime state,
# lifecycle-command identity, execution-domain truth, and
# explicitly supplied worker-local launch inputs.
#
# C3 does NOT:
#
# - select a worker
# - select a runtime
# - select an execution domain
# - derive a remote model path
# - assume shared filesystems
# - construct provider-specific argv
# - execute processes
# - mutate Runtime Packs


class NativeWorkerLaunchContextError(
    RuntimeError
):
    pass


class NativeWorkerLaunchInputs(
    BaseModel
):
    """
    Provider-neutral semantic inputs for one native server launch.

    model_path is explicitly the path visible to the native worker.
    C3 never derives it from a control-plane or Docker path.
    """

    model_config = ConfigDict(
        frozen=True,
    )

    model_path: str = Field(
        min_length=1,
    )

    model_name: str = Field(
        min_length=1,
    )

    model_format: str = Field(
        min_length=1,
    )

    context_size: int = Field(
        ge=1,
    )

    listen_host: str = Field(
        min_length=1,
    )

    listen_port: int = Field(
        ge=1,
        le=65535,
    )

    parallel: int = Field(
        default=1,
        ge=1,
        le=64,
    )

    @field_validator(
        "model_path",
        "model_name",
        "listen_host",
    )
    @classmethod
    def normalize_text(
        cls,
        value: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native launch input text "
                "must not be empty"
            )

        if "\x00" in normalized:
            raise ValueError(
                "native launch input text "
                "must not contain NUL"
            )

        return normalized

    @field_validator(
        "model_format",
    )
    @classmethod
    def normalize_model_format(
        cls,
        value: str,
    ) -> str:
        normalized = (
            str(value)
            .strip()
            .lower()
        )

        if not normalized:
            raise ValueError(
                "native launch model_format "
                "must not be empty"
            )

        if "\x00" in normalized:
            raise ValueError(
                "native launch model_format "
                "must not contain NUL"
            )

        return normalized


class NativeWorkerRuntimeLaunchSnapshot(
    BaseModel
):
    """
    Immutable snapshot of worker-reported runtime launch truth.
    """

    model_config = ConfigDict(
        frozen=True,
    )

    runtime_id: str = Field(
        min_length=1,
    )

    provider: ExecutionProvider

    backend: ExecutionBackend

    status: Literal[
        "ready",
        "running",
        "stopped",
    ]

    executable_path: str = Field(
        min_length=1,
    )

    version: str | None = None

    supported_model_formats: tuple[
        str,
        ...,
    ] = Field(
        min_length=1,
    )

    @field_validator(
        "runtime_id",
        "executable_path",
    )
    @classmethod
    def normalize_required_text(
        cls,
        value: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native runtime launch truth "
                "must not contain empty identity"
            )

        if "\x00" in normalized:
            raise ValueError(
                "native runtime launch truth "
                "must not contain NUL"
            )

        return normalized

    @field_validator(
        "version",
    )
    @classmethod
    def normalize_version(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        normalized = str(
            value
        ).strip()

        if not normalized:
            return None

        if "\x00" in normalized:
            raise ValueError(
                "native runtime version "
                "must not contain NUL"
            )

        return normalized

    @field_validator(
        "supported_model_formats",
    )
    @classmethod
    def normalize_formats(
        cls,
        values: tuple[
            str,
            ...,
        ],
    ) -> tuple[
        str,
        ...,
    ]:
        normalized: list[str] = []

        for value in values:
            item = (
                str(value)
                .strip()
                .lower()
            )

            if (
                item
                and item not in normalized
            ):
                normalized.append(
                    item
                )

        if not normalized:
            raise ValueError(
                "native runtime launch truth "
                "requires model formats"
            )

        return tuple(
            normalized
        )

    @classmethod
    def from_runtime_state(
        cls,
        state: NativeWorkerRuntimeState,
    ) -> "NativeWorkerRuntimeLaunchSnapshot":
        if state.status not in {
            "ready",
            "running",
            "stopped",
        }:
            raise NativeWorkerLaunchContextError(
                "native runtime is not in a "
                "launch-capable installed state"
            )

        executable = (
            state.executable_path
        )

        if executable is None:
            raise NativeWorkerLaunchContextError(
                "launch-capable native runtime "
                "requires executable_path"
            )

        return cls(
            runtime_id=(
                state.capability.runtime_id
            ),
            provider=(
                state.capability.provider
            ),
            backend=(
                state.capability.backend
            ),
            status=state.status,
            executable_path=executable,
            version=state.version,
            supported_model_formats=tuple(
                state.capability
                .supported_model_formats
            ),
        )


class NativeWorkerLaunchContext(
    BaseModel
):
    """
    Deeply immutable authority consumed by future native
    provider-specific launch builders.
    """

    model_config = ConfigDict(
        frozen=True,
    )

    request_id: str = Field(
        min_length=1,
    )

    worker_id: str = Field(
        min_length=1,
    )

    runtime_id: str = Field(
        min_length=1,
    )

    action: Literal[
        "start",
        "restart",
    ]

    declared_process_id: (
        str
        | None
    ) = None

    execution_domain: (
        NativeWorkerExecutionDomainSnapshot
    )

    runtime: (
        NativeWorkerRuntimeLaunchSnapshot
    )

    launch: NativeWorkerLaunchInputs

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
                "native launch context identity "
                "must not be empty"
            )

        return normalized

    @field_validator(
        "declared_process_id",
    )
    @classmethod
    def normalize_process_id(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native launch context process_id "
                "must not be empty"
            )

        return normalized

    @model_validator(
        mode="after"
    )
    def validate_authority_coherence(
        self,
    ) -> "NativeWorkerLaunchContext":
        if (
            self.runtime_id
            != self.execution_domain.runtime_id
        ):
            raise ValueError(
                "native launch context runtime_id "
                "does not match execution domain"
            )

        if (
            self.runtime_id
            != self.runtime.runtime_id
        ):
            raise ValueError(
                "native launch context runtime_id "
                "does not match runtime state"
            )

        if (
            self.runtime.backend
            != self.execution_domain.backend
        ):
            raise ValueError(
                "native launch context backend "
                "does not match execution domain"
            )

        if (
            self.launch.model_format
            not in self.runtime
            .supported_model_formats
        ):
            raise ValueError(
                "native launch model format "
                "is not supported by runtime"
            )

        if (
            self.action == "restart"
            and self.declared_process_id
            is None
        ):
            raise ValueError(
                "native launch restart context "
                "requires process_id"
            )

        return self


class NativeWorkerLaunchContextResolver(
    Protocol
):
    """
    Injection seam for future C4+ provider builders.

    A provider builder may resolve this context, but does not own
    worker/runtime/domain selection itself.
    """

    def __call__(
        self,
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> NativeWorkerLaunchContext:
        ...


def build_native_worker_launch_context(
    *,
    command: NativeWorkerCommand,
    execution_domain: ExecutionDomain,
    worker_record: NativeWorkerRecord,
    launch_inputs: NativeWorkerLaunchInputs,
) -> NativeWorkerLaunchContext:
    """
    Build one immutable native-worker launch context from
    pre-existing authorities.
    """

    if command.action not in {
        "start",
        "restart",
    }:
        raise NativeWorkerLaunchContextError(
            "native launch context supports "
            "only start or restart"
        )

    unsupported_parameters = (
        set(command.parameters)
        - {
            "process_id",
        }
    )

    if unsupported_parameters:
        raise NativeWorkerLaunchContextError(
            "native launch geometry must not "
            "be supplied through command parameters: "
            + ", ".join(
                sorted(
                    unsupported_parameters
                )
            )
        )

    if (
        command.worker_id
        != worker_record.identity.worker_id
    ):
        raise NativeWorkerLaunchContextError(
            "native launch command worker_id "
            "does not match worker registry record"
        )

    if (
        command.runtime_id
        != execution_domain.runtime_id
    ):
        raise NativeWorkerLaunchContextError(
            "native launch command runtime_id "
            "does not match execution domain"
        )

    matching_states = [
        state
        for state
        in worker_record.inventory.runtimes
        if (
            state.capability.runtime_id
            == command.runtime_id
        )
    ]

    if len(matching_states) != 1:
        raise NativeWorkerLaunchContextError(
            "native worker does not expose "
            "exactly one requested runtime state"
        )

    state = matching_states[0]

    runtime = (
        NativeWorkerRuntimeLaunchSnapshot
        .from_runtime_state(
            state
        )
    )

    if (
        runtime.backend
        != execution_domain.backend
    ):
        raise NativeWorkerLaunchContextError(
            "native runtime backend "
            "does not match execution domain"
        )

    if (
        launch_inputs.model_format
        not in runtime.supported_model_formats
    ):
        raise NativeWorkerLaunchContextError(
            "native launch model format "
            "is not supported by runtime"
        )

    raw_process_id = (
        command.parameters.get(
            "process_id"
        )
    )

    process_id: str | None

    if raw_process_id is None:
        process_id = None
    else:
        process_id = str(
            raw_process_id
        ).strip()

        if not process_id:
            raise NativeWorkerLaunchContextError(
                "native launch process_id "
                "must not be empty"
            )

    if (
        command.action == "restart"
        and process_id is None
    ):
        raise NativeWorkerLaunchContextError(
            "native launch restart "
            "requires process_id"
        )

    return NativeWorkerLaunchContext(
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        declared_process_id=process_id,
        execution_domain=(
            NativeWorkerExecutionDomainSnapshot
            .from_execution_domain(
                execution_domain
            )
        ),
        runtime=runtime,
        launch=launch_inputs,
    )
