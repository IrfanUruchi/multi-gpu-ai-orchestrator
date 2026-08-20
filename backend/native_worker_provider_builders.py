from __future__ import annotations

from dataclasses import (
    dataclass,
)

from threading import (
    RLock,
)

from typing import (
    Protocol,
    get_args,
)

from backend.execution.models import (
    ExecutionBackend,
    ExecutionDomain,
)

from backend.native_worker_launch_spec import (
    NativeWorkerExecutionDomainSnapshot,
    NativeWorkerLaunchSpecification,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)


# NATIVE_PROVIDER_LAUNCH_BUILDER_REGISTRY_V2_6C2
#
# Provider-neutral registration and dispatch authority for
# native launch builders.
#
# This layer does NOT:
#
# - select a runtime
# - select an execution domain
# - select physical devices
# - construct provider-specific flags itself
# - execute processes
# - mutate Runtime Packs
#
# A registered builder consumes already selected command/domain
# truth and must return one validated C1 launch specification.


class NativeProviderLaunchBuilderRegistryError(
    RuntimeError
):
    pass


class NativeProviderLaunchBuilderConflictError(
    NativeProviderLaunchBuilderRegistryError
):
    pass


class NativeProviderLaunchBuilderNotFoundError(
    NativeProviderLaunchBuilderRegistryError
):
    pass


class NativeProviderLaunchBuilderExecutionError(
    NativeProviderLaunchBuilderRegistryError
):
    pass


class NativeProviderLaunchBuilder(
    Protocol
):
    def __call__(
        self,
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> NativeWorkerLaunchSpecification:
        ...


@dataclass(
    frozen=True,
)
class NativeProviderLaunchBuilderRegistration:
    runtime_id: str
    backend: ExecutionBackend
    builder_id: str
    builder: NativeProviderLaunchBuilder


@dataclass(
    frozen=True,
)
class NativeProviderLaunchAuthoritySnapshot:
    """
    Immutable authority captured before provider code executes.

    Provider callbacks must never be able to move the validation
    baseline used for runtime, action, process, or execution-domain
    identity checks.
    """

    runtime_id: str
    action: str
    process_id: str | None
    execution_domain: NativeWorkerExecutionDomainSnapshot


class NativeProviderLaunchBuilderRegistry:
    def __init__(
        self,
    ) -> None:
        self._registrations: dict[
            tuple[
                str,
                ExecutionBackend,
            ],
            NativeProviderLaunchBuilderRegistration,
        ] = {}

        self._lock = RLock()

    @staticmethod
    def _normalize_identity(
        value: str,
        *,
        field_name: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise (
                NativeProviderLaunchBuilderRegistryError(
                    f"{field_name} must not be empty"
                )
            )

        return normalized

    @staticmethod
    def _normalize_backend(
        backend: str,
    ) -> ExecutionBackend:
        normalized = str(
            backend
        ).strip()

        valid = set(
            get_args(
                ExecutionBackend
            )
        )

        if normalized not in valid:
            raise (
                NativeProviderLaunchBuilderRegistryError(
                    "unsupported native provider "
                    f"execution backend {normalized!r}"
                )
            )

        return normalized  # type: ignore[return-value]

    def register(
        self,
        *,
        runtime_id: str,
        backend: ExecutionBackend,
        builder_id: str,
        builder: NativeProviderLaunchBuilder,
    ) -> NativeProviderLaunchBuilderRegistration:
        runtime = self._normalize_identity(
            runtime_id,
            field_name="runtime_id",
        )

        normalized_backend = (
            self._normalize_backend(
                backend
            )
        )

        identifier = (
            self._normalize_identity(
                builder_id,
                field_name="builder_id",
            )
        )

        if not callable(
            builder
        ):
            raise (
                NativeProviderLaunchBuilderRegistryError(
                    "native provider launch builder "
                    "must be callable"
                )
            )

        key = (
            runtime,
            normalized_backend,
        )

        with self._lock:
            if key in self._registrations:
                raise (
                    NativeProviderLaunchBuilderConflictError(
                        "native provider launch builder "
                        "authority is already registered for "
                        f"runtime {runtime!r} and backend "
                        f"{normalized_backend!r}"
                    )
                )

            registration = (
                NativeProviderLaunchBuilderRegistration(
                    runtime_id=runtime,
                    backend=normalized_backend,
                    builder_id=identifier,
                    builder=builder,
                )
            )

            self._registrations[
                key
            ] = registration

            return registration

    def resolve(
        self,
        *,
        runtime_id: str,
        backend: ExecutionBackend,
    ) -> NativeProviderLaunchBuilderRegistration:
        runtime = self._normalize_identity(
            runtime_id,
            field_name="runtime_id",
        )

        normalized_backend = (
            self._normalize_backend(
                backend
            )
        )

        key = (
            runtime,
            normalized_backend,
        )

        with self._lock:
            registration = (
                self._registrations.get(
                    key
                )
            )

        if registration is None:
            raise (
                NativeProviderLaunchBuilderNotFoundError(
                    "no native provider launch builder "
                    "is registered for runtime "
                    f"{runtime!r} and backend "
                    f"{normalized_backend!r}"
                )
            )

        return registration

    def registrations(
        self,
    ) -> tuple[
        NativeProviderLaunchBuilderRegistration,
        ...,
    ]:
        with self._lock:
            registrations = tuple(
                self._registrations.values()
            )

        return tuple(
            sorted(
                registrations,
                key=lambda item: (
                    item.runtime_id,
                    item.backend,
                    item.builder_id,
                ),
            )
        )

    @staticmethod
    def _assert_command_domain_identity(
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> None:
        if (
            command.runtime_id
            != execution_domain.runtime_id
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch command "
                    "runtime_id does not match "
                    "execution domain runtime_id"
                )
            )

    @staticmethod
    def _assert_launch_action(
        command: NativeWorkerCommand,
    ) -> None:
        if command.action not in {
            "start",
            "restart",
        }:
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch builders "
                    "may execute only start or restart commands"
                )
            )

    @staticmethod
    def _capture_authority(
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> NativeProviderLaunchAuthoritySnapshot:
        NativeProviderLaunchBuilderRegistry._assert_launch_action(
            command
        )

        (
            NativeProviderLaunchBuilderRegistry
            ._assert_command_domain_identity(
                command=command,
                execution_domain=execution_domain,
            )
        )

        declared = (
            command.parameters.get(
                "process_id"
            )
        )

        process_id: str | None

        if declared is None:
            process_id = None
        else:
            process_id = str(
                declared
            ).strip()

            if not process_id:
                raise (
                    NativeProviderLaunchBuilderExecutionError(
                        "native provider launch command "
                        "process_id must not be empty"
                    )
                )

        return (
            NativeProviderLaunchAuthoritySnapshot(
                runtime_id=command.runtime_id,
                action=str(command.action),
                process_id=process_id,
                execution_domain=(
                    NativeWorkerExecutionDomainSnapshot
                    .from_execution_domain(
                        execution_domain
                    )
                ),
            )
        )

    @staticmethod
    def _assert_builder_inputs_unchanged(
        *,
        command_before: dict[str, object],
        execution_domain_before: dict[str, object],
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> None:
        if (
            command.model_dump()
            != command_before
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch builder "
                    "mutated command input"
                )
            )

        if (
            execution_domain.model_dump()
            != execution_domain_before
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch builder "
                    "mutated execution domain input"
                )
            )

    @staticmethod
    def _assert_caller_inputs_unchanged(
        *,
        command_before: dict[str, object],
        execution_domain_before: dict[str, object],
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> None:
        if (
            command.model_dump()
            != command_before
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch caller "
                    "command changed during build"
                )
            )

        if (
            execution_domain.model_dump()
            != execution_domain_before
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch caller "
                    "execution domain changed during build"
                )
            )

    @staticmethod
    def _assert_output_identity(
        *,
        authority: NativeProviderLaunchAuthoritySnapshot,
        specification: NativeWorkerLaunchSpecification,
    ) -> None:
        if (
            specification.runtime_id
            != authority.runtime_id
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch specification "
                    "runtime_id mismatch"
                )
            )

        if (
            specification.execution_domain
            != authority.execution_domain
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch specification "
                    "execution domain mismatch"
                )
            )

        if (
            authority.process_id is not None
            and specification.process_id
            != authority.process_id
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch specification "
                    "process_id mismatch"
                )
            )

    def build(
        self,
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> NativeWorkerLaunchSpecification:
        authority = (
            self._capture_authority(
                command=command,
                execution_domain=execution_domain,
            )
        )

        registration = self.resolve(
            runtime_id=(
                authority.runtime_id
            ),
            backend=(
                authority.execution_domain.backend
            ),
        )

        caller_command_before = (
            command.model_dump()
        )

        caller_domain_before = (
            execution_domain.model_dump()
        )

        builder_command = (
            command.model_copy(
                deep=True
            )
        )

        builder_domain = (
            execution_domain.model_copy(
                deep=True
            )
        )

        builder_command_before = (
            builder_command.model_dump()
        )

        builder_domain_before = (
            builder_domain.model_dump()
        )

        try:
            specification = (
                registration.builder(
                    command=builder_command,
                    execution_domain=builder_domain,
                )
            )

        except Exception as error:
            message = (
                str(error).strip()
                or error.__class__.__name__
            )

            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch builder "
                    f"{registration.builder_id!r} failed: "
                    f"{message}"
                )
            ) from error

        self._assert_caller_inputs_unchanged(
            command_before=(
                caller_command_before
            ),
            execution_domain_before=(
                caller_domain_before
            ),
            command=command,
            execution_domain=execution_domain,
        )

        self._assert_builder_inputs_unchanged(
            command_before=(
                builder_command_before
            ),
            execution_domain_before=(
                builder_domain_before
            ),
            command=builder_command,
            execution_domain=builder_domain,
        )

        if not isinstance(
            specification,
            NativeWorkerLaunchSpecification,
        ):
            raise (
                NativeProviderLaunchBuilderExecutionError(
                    "native provider launch builder "
                    f"{registration.builder_id!r} returned "
                    "an invalid launch specification"
                )
            )

        self._assert_output_identity(
            authority=authority,
            specification=specification,
        )

        return specification
