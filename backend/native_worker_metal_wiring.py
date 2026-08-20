from __future__ import annotations

from dataclasses import dataclass
from threading import RLock
from typing import Protocol

from backend.execution.models import (
    ExecutionDomain,
    ExecutionDomainDevice,
)

from backend.native_worker_launch_context import (
    NativeWorkerLaunchInputs,
    build_native_worker_launch_context,
)

from backend.native_worker_launch_spec import (
    NativeWorkerExecutionDomainSnapshot,
)

from backend.native_worker_metal_llamacpp import (
    METAL_BACKEND,
    METAL_LLAMA_CPP_RUNTIME_ID,
    MetalNativeLlamaCppLaunchBuilder,
)

from backend.native_worker_processes import (
    NativeWorkerProcessLaunchRequest,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)

from backend.native_worker_provider_builders import (
    NativeProviderLaunchBuilderRegistry,
)

from backend.native_worker_registry import (
    NativeWorkerRecord,
)


# NATIVE_METAL_LAUNCH_WIRING_AUTHORITY_V2_6C5
#
# C5 owns the provider-specific production wiring between already
# authoritative native launch inputs and the frozen C1-C4 stack.
#
# C5 does NOT:
#
# - put launch geometry into command.parameters
# - derive a worker-local model path from a Docker/container path
# - select a worker
# - select an execution domain
# - discover a runtime executable
# - install a runtime
# - execute a subprocess
# - execute Docker
# - mutate Runtime Packs
# - execute inference
#
# The binding is keyed by request_id because request identity already
# belongs to the native-worker command protocol. A binding must match
# command worker/runtime/action/process identity exactly.


class NativeMetalLaunchWiringError(
    RuntimeError
):
    pass


class NativeMetalLaunchBindingConflictError(
    NativeMetalLaunchWiringError
):
    pass


class NativeMetalLaunchBindingNotFoundError(
    NativeMetalLaunchWiringError
):
    pass


class NativeMetalWorkerRecordResolver(
    Protocol
):
    def __call__(
        self,
        *,
        worker_id: str,
    ) -> NativeWorkerRecord | None:
        ...


@dataclass(
    frozen=True,
)
class NativeMetalLaunchBinding:
    request_id: str
    worker_id: str
    runtime_id: str
    action: str
    process_id: str

    execution_domain: (
        NativeWorkerExecutionDomainSnapshot
    )

    launch_inputs: NativeWorkerLaunchInputs


class NativeMetalLaunchBindingStore:
    def __init__(
        self,
    ) -> None:
        self._bindings: dict[
            str,
            NativeMetalLaunchBinding,
        ] = {}

        self._lock = RLock()

    @staticmethod
    def _normalize_process_id(
        command: NativeWorkerCommand,
    ) -> str:
        raw = command.parameters.get(
            "process_id"
        )

        if raw is None:
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch binding "
                    "requires upstream process_id"
                )
            )

        process_id = str(
            raw
        ).strip()

        if not process_id:
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch process_id "
                    "must not be empty"
                )
            )

        return process_id

    @staticmethod
    def _assert_command_shape(
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> None:
        if command.action not in {
            "start",
            "restart",
        }:
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch binding "
                    "supports only start or restart"
                )
            )

        if (
            command.runtime_id
            != METAL_LLAMA_CPP_RUNTIME_ID
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch binding "
                    "requires runtime "
                    f"{METAL_LLAMA_CPP_RUNTIME_ID!r}"
                )
            )

        if (
            execution_domain.runtime_id
            != command.runtime_id
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal command runtime "
                    "does not match execution domain"
                )
            )

        if (
            execution_domain.backend
            != METAL_BACKEND
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch binding "
                    "requires metal execution backend"
                )
            )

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
                NativeMetalLaunchWiringError(
                    "native Metal launch geometry "
                    "must not be supplied through "
                    "command parameters"
                )
            )

    @classmethod
    def _capture(
        cls,
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
        launch_inputs: NativeWorkerLaunchInputs,
    ) -> NativeMetalLaunchBinding:
        cls._assert_command_shape(
            command=command,
            execution_domain=execution_domain,
        )

        if not isinstance(
            launch_inputs,
            NativeWorkerLaunchInputs,
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch binding "
                    "requires NativeWorkerLaunchInputs"
                )
            )

        process_id = (
            cls._normalize_process_id(
                command
            )
        )

        return NativeMetalLaunchBinding(
            request_id=(
                str(
                    command.request_id
                ).strip()
            ),
            worker_id=(
                str(
                    command.worker_id
                ).strip()
            ),
            runtime_id=(
                str(
                    command.runtime_id
                ).strip()
            ),
            action=str(
                command.action
            ).strip(),
            process_id=process_id,
            execution_domain=(
                NativeWorkerExecutionDomainSnapshot
                .from_execution_domain(
                    execution_domain
                )
            ),
            launch_inputs=(
                launch_inputs.model_copy(
                    deep=True
                )
            ),
        )

    def bind(
        self,
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
        launch_inputs: NativeWorkerLaunchInputs,
    ) -> NativeMetalLaunchBinding:
        candidate = self._capture(
            command=command,
            execution_domain=execution_domain,
            launch_inputs=launch_inputs,
        )

        with self._lock:
            existing = self._bindings.get(
                candidate.request_id
            )

            if existing is None:
                self._bindings[
                    candidate.request_id
                ] = candidate

                return candidate

            if existing == candidate:
                return existing

            raise (
                NativeMetalLaunchBindingConflictError(
                    "native Metal request_id already "
                    "has different launch authority"
                )
            )

    def get(
        self,
        request_id: str,
    ) -> NativeMetalLaunchBinding | None:
        normalized = str(
            request_id
        ).strip()

        with self._lock:
            return self._bindings.get(
                normalized
            )

    @classmethod
    def _assert_command_identity(
        cls,
        *,
        command: NativeWorkerCommand,
        binding: NativeMetalLaunchBinding,
    ) -> None:
        process_id = (
            cls._normalize_process_id(
                command
            )
        )

        checks = (
            (
                "request_id",
                binding.request_id,
                str(
                    command.request_id
                ).strip(),
            ),
            (
                "worker_id",
                binding.worker_id,
                str(
                    command.worker_id
                ).strip(),
            ),
            (
                "runtime_id",
                binding.runtime_id,
                str(
                    command.runtime_id
                ).strip(),
            ),
            (
                "action",
                binding.action,
                str(
                    command.action
                ).strip(),
            ),
            (
                "process_id",
                binding.process_id,
                process_id,
            ),
        )

        for (
            field_name,
            expected,
            observed,
        ) in checks:
            if observed != expected:
                raise (
                    NativeMetalLaunchBindingConflictError(
                        "native Metal launch binding "
                        f"{field_name} mismatch"
                    )
                )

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
                NativeMetalLaunchBindingConflictError(
                    "native Metal launch command "
                    "contains foreign parameters"
                )
            )

    def require_for_command(
        self,
        command: NativeWorkerCommand,
    ) -> NativeMetalLaunchBinding:
        request_id = str(
            command.request_id
        ).strip()

        with self._lock:
            binding = self._bindings.get(
                request_id
            )

        if binding is None:
            raise (
                NativeMetalLaunchBindingNotFoundError(
                    "native Metal launch binding "
                    "was not found"
                )
            )

        self._assert_command_identity(
            command=command,
            binding=binding,
        )

        return binding


@dataclass(
    frozen=True,
)
class NativeMetalProductionLaunchResolver:
    bindings: NativeMetalLaunchBindingStore

    worker_resolver: (
        NativeMetalWorkerRecordResolver
    )

    @staticmethod
    def _execution_domain(
        binding: NativeMetalLaunchBinding,
    ) -> ExecutionDomain:
        snapshot = binding.execution_domain

        return ExecutionDomain(
            runtime_id=(
                snapshot.runtime_id
            ),
            backend=snapshot.backend,
            devices=[
                ExecutionDomainDevice(
                    device_id=(
                        device.device_id
                    ),
                    vendor=device.vendor,
                )
                for device
                in snapshot.devices
            ],
            tensor_split=list(
                snapshot.tensor_split
            ),
        )

    def _worker(
        self,
        *,
        worker_id: str,
    ) -> NativeWorkerRecord:
        record = self.worker_resolver(
            worker_id=worker_id
        )

        if not isinstance(
            record,
            NativeWorkerRecord,
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch worker "
                    "record was not found"
                )
            )

        if (
            record.identity.worker_id
            != worker_id
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch worker "
                    "identity mismatch"
                )
            )

        return record

    def __call__(
        self,
        command: NativeWorkerCommand,
    ) -> NativeWorkerProcessLaunchRequest:
        binding = (
            self.bindings
            .require_for_command(
                command
            )
        )

        execution_domain = (
            self._execution_domain(
                binding
            )
        )

        worker_record = self._worker(
            worker_id=binding.worker_id
        )

        def context_resolver(
            *,
            command: NativeWorkerCommand,
            execution_domain: ExecutionDomain,
        ):
            inner_binding = (
                self.bindings
                .require_for_command(
                    command
                )
            )

            observed_domain = (
                NativeWorkerExecutionDomainSnapshot
                .from_execution_domain(
                    execution_domain
                )
            )

            if (
                observed_domain
                != inner_binding.execution_domain
            ):
                raise (
                    NativeMetalLaunchWiringError(
                        "native Metal launch execution "
                        "domain changed after binding"
                    )
                )

            if (
                inner_binding
                != binding
            ):
                raise (
                    NativeMetalLaunchWiringError(
                        "native Metal launch authority "
                        "changed during resolution"
                    )
                )

            return (
                build_native_worker_launch_context(
                    command=command,
                    execution_domain=(
                        execution_domain
                    ),
                    worker_record=worker_record,
                    launch_inputs=(
                        inner_binding
                        .launch_inputs
                        .model_copy(
                            deep=True
                        )
                    ),
                )
            )

        def identity_resolver(
            *,
            worker_id: str,
        ):
            if (
                worker_id
                != worker_record
                .identity.worker_id
            ):
                raise (
                    NativeMetalLaunchWiringError(
                        "native Metal identity request "
                        "does not match bound worker"
                    )
                )

            return (
                worker_record
                .identity
                .model_copy(
                    deep=True
                )
            )

        builder = (
            MetalNativeLlamaCppLaunchBuilder(
                context_resolver=(
                    context_resolver
                ),
                identity_resolver=(
                    identity_resolver
                ),
            )
        )

        registry = (
            NativeProviderLaunchBuilderRegistry()
        )

        registry.register(
            runtime_id=(
                METAL_LLAMA_CPP_RUNTIME_ID
            ),
            backend=METAL_BACKEND,
            builder_id=(
                "v2.6c5-metal-native-llamacpp"
            ),
            builder=builder,
        )

        specification = registry.build(
            command=command,
            execution_domain=(
                execution_domain
            ),
        )

        request = (
            specification
            .to_process_launch_request()
        )

        if not isinstance(
            request,
            NativeWorkerProcessLaunchRequest,
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal launch projection "
                    "returned invalid process request"
                )
            )

        if (
            request.runtime_id
            != binding.runtime_id
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal projected runtime "
                    "identity mismatch"
                )
            )

        if (
            request.process_id
            != binding.process_id
        ):
            raise (
                NativeMetalLaunchWiringError(
                    "native Metal projected process "
                    "identity mismatch"
                )
            )

        return request
