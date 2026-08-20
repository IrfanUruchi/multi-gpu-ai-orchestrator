from __future__ import annotations

from dataclasses import (
    dataclass,
)

from typing import (
    Protocol,
)

from backend.execution.models import (
    ExecutionDomain,
)

from backend.native_worker import (
    NativeWorkerIdentity,
)

from backend.native_worker_launch_context import (
    NativeWorkerLaunchContext,
    NativeWorkerLaunchContextResolver,
)

from backend.native_worker_launch_spec import (
    NativeWorkerExecutionDomainSnapshot,
    NativeWorkerLaunchSpecification,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)


# METAL_NATIVE_LLAMACPP_LAUNCH_BUILDER_V2_6C4
#
# Provider-specific argv construction for the already-selected
# native Apple Metal llama.cpp runtime.
#
# C4 consumes frozen upstream authority. It does NOT:
#
# - select Metal
# - select Apple hardware
# - select the worker
# - select the execution domain
# - discover an executable
# - derive a worker-local model path
# - install llama.cpp
# - execute a process
# - mutate Runtime Packs


METAL_LLAMA_CPP_RUNTIME_ID = (
    "llamacpp-metal-native"
)

METAL_PROVIDER = "apple"
METAL_BACKEND = "metal"

METAL_PLATFORM = "macos"
METAL_ARCHITECTURE = "arm64"

METAL_MODEL_FORMAT = "gguf"


class MetalNativeLlamaCppLaunchBuilderError(
    RuntimeError
):
    pass


class MetalNativeWorkerIdentityResolver(
    Protocol
):
    """
    Resolve already-registered worker identity for C4
    compatibility validation.

    C4 does not discover host identity itself.
    """

    def __call__(
        self,
        *,
        worker_id: str,
    ) -> NativeWorkerIdentity:
        ...


@dataclass(
    frozen=True,
)
class MetalNativeLlamaCppLaunchBuilder:
    context_resolver: (
        NativeWorkerLaunchContextResolver
    )

    identity_resolver: (
        MetalNativeWorkerIdentityResolver
    )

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
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp launch builder "
                    "supports only start or restart"
                )
            )

        if (
            command.runtime_id
            != METAL_LLAMA_CPP_RUNTIME_ID
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp launch builder "
                    "requires runtime "
                    f"{METAL_LLAMA_CPP_RUNTIME_ID!r}"
                )
            )

        if (
            execution_domain.runtime_id
            != command.runtime_id
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp command runtime "
                    "does not match execution domain"
                )
            )

        if (
            execution_domain.backend
            != METAL_BACKEND
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp launch builder "
                    "requires metal execution backend"
                )
            )

        unsupported_parameters = (
            set(
                command.parameters
            )
            - {
                "process_id",
            }
        )

        if unsupported_parameters:
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp launch geometry "
                    "must not be supplied through "
                    "command parameters"
                )
            )

    @staticmethod
    def _assert_context_identity(
        *,
        command: NativeWorkerCommand,
        expected_domain: (
            NativeWorkerExecutionDomainSnapshot
        ),
        context: NativeWorkerLaunchContext,
    ) -> None:
        if (
            context.request_id
            != command.request_id
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal launch context request_id "
                    "does not match command"
                )
            )

        if (
            context.worker_id
            != command.worker_id
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal launch context worker_id "
                    "does not match command"
                )
            )

        if (
            context.runtime_id
            != command.runtime_id
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal launch context runtime_id "
                    "does not match command"
                )
            )

        if (
            context.action
            != command.action
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal launch context action "
                    "does not match command"
                )
            )

        if (
            context.execution_domain
            != expected_domain
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal launch context execution "
                    "domain does not match input domain"
                )
            )

        declared = (
            command.parameters.get(
                "process_id"
            )
        )

        if declared is None:
            if (
                context.declared_process_id
                is not None
            ):
                raise (
                    MetalNativeLlamaCppLaunchBuilderError(
                        "Metal launch context must not "
                        "introduce process_id absent "
                        "from command"
                    )
                )

        else:
            normalized = str(
                declared
            ).strip()

            if not normalized:
                raise (
                    MetalNativeLlamaCppLaunchBuilderError(
                        "Metal llama.cpp process_id "
                        "must not be empty"
                    )
                )

            if (
                context.declared_process_id
                != normalized
            ):
                raise (
                    MetalNativeLlamaCppLaunchBuilderError(
                        "Metal launch context process_id "
                        "does not match command"
                    )
                )

    @staticmethod
    def _assert_worker_identity(
        identity: NativeWorkerIdentity,
        *,
        expected_worker_id: str,
    ) -> None:
        if not isinstance(
            identity,
            NativeWorkerIdentity,
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal worker identity resolver "
                    "returned invalid identity"
                )
            )

        if (
            identity.worker_id
            != expected_worker_id
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal worker identity does not "
                    "match launch context worker"
                )
            )

        platform = str(
            identity.platform
        ).strip().lower()

        architecture = str(
            identity.architecture
        ).strip().lower()

        if platform != METAL_PLATFORM:
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp requires "
                    "macos worker platform"
                )
            )

        if architecture != METAL_ARCHITECTURE:
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp requires "
                    "arm64 worker architecture"
                )
            )

    @staticmethod
    def _assert_metal_context(
        context: NativeWorkerLaunchContext,
    ) -> None:
        if (
            context.runtime.runtime_id
            != METAL_LLAMA_CPP_RUNTIME_ID
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp runtime-state "
                    "identity mismatch"
                )
            )

        if (
            context.runtime.provider
            != METAL_PROVIDER
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp runtime provider "
                    "must be apple"
                )
            )

        if (
            context.runtime.backend
            != METAL_BACKEND
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp runtime backend "
                    "must be metal"
                )
            )

        if (
            context.launch.model_format
            != METAL_MODEL_FORMAT
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp launch requires "
                    "GGUF model format"
                )
            )

        if (
            METAL_MODEL_FORMAT
            not in context.runtime
            .supported_model_formats
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal llama.cpp runtime does not "
                    "advertise GGUF support"
                )
            )

        devices = (
            context.execution_domain.devices
        )

        if len(devices) != 1:
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "V2.6C4 Metal launch scope "
                    "requires exactly one Apple device"
                )
            )

        if (
            devices[0].vendor
            != METAL_PROVIDER
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal execution domain device "
                    "must be Apple hardware"
                )
            )

        split = (
            context.execution_domain
            .tensor_split
        )

        if split not in {
            (),
            (
                1.0,
            ),
        }:
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "V2.6C4 single-device Metal "
                    "launch does not support custom "
                    "tensor-split geometry"
                )
            )

        if (
            context.declared_process_id
            is None
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "V2.6C4 Metal launch requires "
                    "an upstream-declared process_id"
                )
            )

    @staticmethod
    def _arguments(
        context: NativeWorkerLaunchContext,
    ) -> tuple[
        str,
        ...,
    ]:
        launch = context.launch

        return (
            "--host",
            launch.listen_host,
            "--port",
            str(
                launch.listen_port
            ),
            "--model",
            launch.model_path,
            "--alias",
            launch.model_name,
            "--ctx-size",
            str(
                launch.context_size
            ),
            "--parallel",
            str(
                launch.parallel
            ),
            "--n-gpu-layers",
            "all",
        )

    def __call__(
        self,
        *,
        command: NativeWorkerCommand,
        execution_domain: ExecutionDomain,
    ) -> NativeWorkerLaunchSpecification:
        self._assert_command_shape(
            command=command,
            execution_domain=execution_domain,
        )

        expected_domain = (
            NativeWorkerExecutionDomainSnapshot
            .from_execution_domain(
                execution_domain
            )
        )

        # The C3 resolver is an injected authority seam.
        # Give it private copies so it cannot mutate C4 inputs.
        resolved = self.context_resolver(
            command=(
                command.model_copy(
                    deep=True
                )
            ),
            execution_domain=(
                execution_domain.model_copy(
                    deep=True
                )
            ),
        )

        if not isinstance(
            resolved,
            NativeWorkerLaunchContext,
        ):
            raise (
                MetalNativeLlamaCppLaunchBuilderError(
                    "Metal launch context resolver "
                    "returned invalid context"
                )
            )

        self._assert_context_identity(
            command=command,
            expected_domain=expected_domain,
            context=resolved,
        )

        self._assert_metal_context(
            resolved
        )

        identity = (
            self.identity_resolver(
                worker_id=(
                    resolved.worker_id
                ),
            )
        )

        self._assert_worker_identity(
            identity,
            expected_worker_id=(
                resolved.worker_id
            ),
        )

        return (
            NativeWorkerLaunchSpecification(
                process_id=(
                    resolved
                    .declared_process_id
                ),
                runtime_id=(
                    resolved.runtime_id
                ),
                execution_domain=(
                    execution_domain
                ),
                executable=(
                    resolved.runtime
                    .executable_path
                ),
                arguments=(
                    self._arguments(
                        resolved
                    )
                ),
                cwd=None,
                environment=None,
            )
        )
