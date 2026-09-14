from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)

import pytest

from backend.execution.models import (
    ExecutionDomain,
    ExecutionDomainDevice,
)

from backend.native_worker import (
    NativeWorkerIdentity,
    NativeWorkerInventory,
    NativeWorkerRuntimeCapability,
    NativeWorkerRuntimeState,
)

from backend.native_worker_launch_context import (
    NativeWorkerLaunchInputs,
    build_native_worker_launch_context,
)

from backend.native_worker_metal_llamacpp import (
    METAL_LLAMA_CPP_RUNTIME_ID,
    MetalNativeLlamaCppLaunchBuilder,
    MetalNativeLlamaCppLaunchBuilderError,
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


NOW = datetime(
    2026,
    8,
    20,
    10,
    0,
    0,
    tzinfo=timezone.utc,
)


def _identity(
    *,
    worker_id: str = "mac-worker-01",
    platform: str = "macos",
    architecture: str = "arm64",
) -> NativeWorkerIdentity:
    return NativeWorkerIdentity(
        worker_id=worker_id,
        platform=platform,
        architecture=architecture,
    )


def _runtime_state(
    *,
    runtime_id: str = (
        METAL_LLAMA_CPP_RUNTIME_ID
    ),
    provider: str = "apple",
    backend: str = "metal",
    formats: list[str] | None = None,
    executable_path: str = (
        "/opt/llama.cpp/bin/llama-server"
    ),
) -> NativeWorkerRuntimeState:
    return NativeWorkerRuntimeState(
        capability=(
            NativeWorkerRuntimeCapability(
                runtime_id=runtime_id,
                provider=provider,
                backend=backend,
                supported_model_formats=(
                    formats
                    if formats is not None
                    else [
                        "gguf",
                    ]
                ),
            )
        ),
        status="ready",
        executable_path=executable_path,
        version="metal-test-v1",
    )


def _worker(
    *,
    identity: (
        NativeWorkerIdentity
        | None
    ) = None,
    runtime_state: (
        NativeWorkerRuntimeState
        | None
    ) = None,
) -> NativeWorkerRecord:
    resolved_identity = (
        identity
        or _identity()
    )

    return NativeWorkerRecord(
        identity=resolved_identity,
        inventory=NativeWorkerInventory(
            identity=resolved_identity,
            runtimes=[
                runtime_state
                or _runtime_state()
            ],
        ),
        registered_at=NOW,
        last_heartbeat_at=NOW,
        last_sequence=1,
    )


def _domain(
    *,
    runtime_id: str = (
        METAL_LLAMA_CPP_RUNTIME_ID
    ),
    backend: str = "metal",
    vendor: str = "apple",
    device_count: int = 1,
    tensor_split: (
        list[float]
        | None
    ) = None,
) -> ExecutionDomain:
    devices = [
        ExecutionDomainDevice(
            device_id=(
                f"APPLE-GPU-{index}"
            ),
            vendor=vendor,
        )
        for index
        in range(
            device_count
        )
    ]

    return ExecutionDomain(
        runtime_id=runtime_id,
        backend=backend,
        devices=devices,
        tensor_split=(
            tensor_split
            if tensor_split is not None
            else (
                [
                    1.0,
                ]
                if device_count == 1
                else []
            )
        ),
    )


def _command(
    *,
    runtime_id: str = (
        METAL_LLAMA_CPP_RUNTIME_ID
    ),
    worker_id: str = "mac-worker-01",
    action: str = "start",
    parameters: (
        dict[str, str]
        | None
    ) = None,
) -> NativeWorkerCommand:
    return NativeWorkerCommand(
        protocol_version="1",
        request_id="req-metal-001",
        worker_id=worker_id,
        runtime_id=runtime_id,
        action=action,
        parameters=(
            parameters
            if parameters is not None
            else {
                "process_id":
                    "proc-metal-001",
            }
        ),
    )


def _inputs(
    *,
    model_format: str = "gguf",
) -> NativeWorkerLaunchInputs:
    return NativeWorkerLaunchInputs(
        model_path=(
            "/Users/test/models/"
            "Qwen3.gguf"
        ),
        model_name="Qwen3",
        model_format=model_format,
        context_size=8192,
        listen_host="127.0.0.1",
        listen_port=8080,
        parallel=2,
    )


def _builder(
    *,
    worker: (
        NativeWorkerRecord
        | None
    ) = None,
    launch_inputs: (
        NativeWorkerLaunchInputs
        | None
    ) = None,
):
    resolved_worker = (
        worker
        or _worker()
    )

    resolved_inputs = (
        launch_inputs
        or _inputs()
    )

    def context_resolver(
        *,
        command,
        execution_domain,
    ):
        return (
            build_native_worker_launch_context(
                command=command,
                execution_domain=execution_domain,
                worker_record=(
                    resolved_worker
                ),
                launch_inputs=(
                    resolved_inputs
                ),
            )
        )

    def identity_resolver(
        *,
        worker_id,
    ):
        assert (
            worker_id
            == resolved_worker
            .identity.worker_id
        )

        return (
            resolved_worker.identity
        )

    return MetalNativeLlamaCppLaunchBuilder(
        context_resolver=(
            context_resolver
        ),
        identity_resolver=(
            identity_resolver
        ),
    )


def _value(
    arguments: tuple[
        str,
        ...,
    ],
    flag: str,
) -> str:
    index = arguments.index(
        flag
    )

    return arguments[
        index + 1
    ]


def test_success_builds_exact_native_llama_server_geometry() -> None:
    spec = _builder()(
        command=_command(),
        execution_domain=_domain(),
    )

    assert spec.process_id == (
        "proc-metal-001"
    )

    assert spec.runtime_id == (
        METAL_LLAMA_CPP_RUNTIME_ID
    )

    assert spec.executable == (
        "/opt/llama.cpp/bin/"
        "llama-server"
    )

    assert spec.arguments == (
        "--host",
        "127.0.0.1",
        "--port",
        "8080",
        "--model",
        "/Users/test/models/Qwen3.gguf",
        "--alias",
        "Qwen3",
        "--ctx-size",
        "8192",
        "--parallel",
        "2",
        "--n-gpu-layers",
        "all",
    )

    assert spec.cwd is None
    assert spec.environment is None


def test_worker_reported_executable_is_authoritative() -> None:
    worker = _worker(
        runtime_state=(
            _runtime_state(
                executable_path=(
                    "/custom/worker/"
                    "llama-server"
                )
            )
        )
    )

    spec = _builder(
        worker=worker
    )(
        command=_command(),
        execution_domain=_domain(),
    )

    assert spec.executable == (
        "/custom/worker/llama-server"
    )


def test_worker_local_model_path_is_preserved_exactly() -> None:
    inputs = NativeWorkerLaunchInputs(
        model_path=(
            "/Volumes/AI/models/"
            "local.gguf"
        ),
        model_name="Local",
        model_format="gguf",
        context_size=4096,
        listen_host="localhost",
        listen_port=9000,
        parallel=1,
    )

    spec = _builder(
        launch_inputs=inputs
    )(
        command=_command(),
        execution_domain=_domain(),
    )

    assert _value(
        spec.arguments,
        "--model",
    ) == (
        "/Volumes/AI/models/"
        "local.gguf"
    )


def test_base_server_arguments_come_from_c3_context() -> None:
    spec = _builder()(
        command=_command(),
        execution_domain=_domain(),
    )

    assert _value(
        spec.arguments,
        "--host",
    ) == "127.0.0.1"

    assert _value(
        spec.arguments,
        "--port",
    ) == "8080"

    assert _value(
        spec.arguments,
        "--alias",
    ) == "Qwen3"

    assert _value(
        spec.arguments,
        "--ctx-size",
    ) == "8192"

    assert _value(
        spec.arguments,
        "--parallel",
    ) == "2"


def test_metal_builder_requests_all_gpu_layers() -> None:
    spec = _builder()(
        command=_command(),
        execution_domain=_domain(),
    )

    assert _value(
        spec.arguments,
        "--n-gpu-layers",
    ) == "all"


@pytest.mark.parametrize(
    "flag",
    [
        "--device",
        "--tensor-split",
        "--split-mode",
        "--main-gpu",
        "--fit-target",
    ],
)
def test_c4_does_not_invent_unfrozen_device_geometry(
    flag,
) -> None:
    spec = _builder()(
        command=_command(),
        execution_domain=_domain(),
    )

    assert flag not in spec.arguments


def test_exact_metal_runtime_is_required() -> None:
    calls = []

    def context_resolver(
        *,
        command,
        execution_domain,
    ):
        calls.append("context")
        raise AssertionError

    def identity_resolver(
        *,
        worker_id,
    ):
        calls.append("identity")
        raise AssertionError

    builder = MetalNativeLlamaCppLaunchBuilder(
        context_resolver=context_resolver,
        identity_resolver=identity_resolver,
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="requires runtime",
    ):
        builder(
            command=_command(
                runtime_id=(
                    "llamacpp-metal-other"
                )
            ),
            execution_domain=_domain(
                runtime_id=(
                    "llamacpp-metal-other"
                )
            ),
        )

    assert calls == []


def test_metal_backend_is_required() -> None:
    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="requires metal",
    ):
        _builder()(
            command=_command(),
            execution_domain=(
                ExecutionDomain(
                    runtime_id=(
                        METAL_LLAMA_CPP_RUNTIME_ID
                    ),
                    backend="cpu",
                )
            ),
        )


def test_apple_runtime_provider_is_required() -> None:
    worker = _worker(
        runtime_state=(
            _runtime_state(
                provider="nvidia",
            )
        )
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="provider.*apple",
    ):
        _builder(
            worker=worker
        )(
            command=_command(),
            execution_domain=_domain(),
        )


def test_macos_worker_platform_is_required() -> None:
    worker = _worker(
        identity=_identity(
            platform="linux",
        )
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="macos",
    ):
        _builder(
            worker=worker
        )(
            command=_command(),
            execution_domain=_domain(),
        )


def test_arm64_worker_architecture_is_required() -> None:
    worker = _worker(
        identity=_identity(
            architecture="amd64",
        )
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="arm64",
    ):
        _builder(
            worker=worker
        )(
            command=_command(),
            execution_domain=_domain(),
        )


def test_worker_identity_must_match_context_worker() -> None:
    worker = _worker()

    def context_resolver(
        *,
        command,
        execution_domain,
    ):
        return (
            build_native_worker_launch_context(
                command=command,
                execution_domain=execution_domain,
                worker_record=worker,
                launch_inputs=_inputs(),
            )
        )

    def identity_resolver(
        *,
        worker_id,
    ):
        return _identity(
            worker_id="other-worker"
        )

    builder = MetalNativeLlamaCppLaunchBuilder(
        context_resolver=context_resolver,
        identity_resolver=identity_resolver,
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="identity does not match",
    ):
        builder(
            command=_command(),
            execution_domain=_domain(),
        )


def test_gguf_is_required() -> None:
    worker = _worker(
        runtime_state=(
            _runtime_state(
                formats=[
                    "safetensors",
                ]
            )
        )
    )

    with pytest.raises(
        Exception,
        match=(
            "model format"
            "|GGUF"
        ),
    ):
        _builder(
            worker=worker,
            launch_inputs=_inputs(
                model_format="safetensors"
            ),
        )(
            command=_command(),
            execution_domain=_domain(),
        )


def test_execution_domain_device_must_be_apple() -> None:
    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="Apple hardware",
    ):
        _builder()(
            command=_command(),
            execution_domain=_domain(
                vendor="amd",
            ),
        )


def test_c4_scope_rejects_multiple_metal_devices() -> None:
    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="exactly one Apple device",
    ):
        _builder()(
            command=_command(),
            execution_domain=_domain(
                device_count=2,
                tensor_split=[],
            ),
        )


def test_c4_scope_rejects_custom_tensor_split() -> None:
    domain = _domain(
        tensor_split=[
            0.5,
        ]
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="tensor-split",
    ):
        _builder()(
            command=_command(),
            execution_domain=domain,
        )


def test_start_requires_upstream_declared_process_id() -> None:
    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="requires.*process_id",
    ):
        _builder()(
            command=_command(
                parameters={},
            ),
            execution_domain=_domain(),
        )


def test_restart_preserves_declared_process_id() -> None:
    spec = _builder()(
        command=_command(
            action="restart",
            parameters={
                "process_id":
                    "proc-metal-restart",
            },
        ),
        execution_domain=_domain(),
    )

    assert spec.process_id == (
        "proc-metal-restart"
    )


@pytest.mark.parametrize(
    "action",
    [
        "inspect",
        "stop",
        "install",
        "update",
        "remove",
    ],
)
def test_non_launch_actions_fail_before_context_resolution(
    action,
) -> None:
    calls = []

    def context_resolver(
        *,
        command,
        execution_domain,
    ):
        calls.append("context")
        raise AssertionError

    def identity_resolver(
        *,
        worker_id,
    ):
        calls.append("identity")
        raise AssertionError

    builder = MetalNativeLlamaCppLaunchBuilder(
        context_resolver=context_resolver,
        identity_resolver=identity_resolver,
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="only start or restart",
    ):
        builder(
            command=_command(
                action=action,
            ),
            execution_domain=_domain(),
        )

    assert calls == []


def test_launch_geometry_cannot_be_smuggled_in_command_parameters() -> None:
    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="must not be supplied",
    ):
        _builder()(
            command=_command(
                parameters={
                    "process_id":
                        "proc-metal",
                    "model_path":
                        "/evil/model.gguf",
                }
            ),
            execution_domain=_domain(),
        )


def test_invalid_context_result_fails_closed() -> None:
    def context_resolver(
        *,
        command,
        execution_domain,
    ):
        return object()

    builder = MetalNativeLlamaCppLaunchBuilder(
        context_resolver=context_resolver,
        identity_resolver=(
            lambda *,
            worker_id: _identity()
        ),
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="invalid context",
    ):
        builder(
            command=_command(),
            execution_domain=_domain(),
        )


def test_context_request_identity_must_match_command() -> None:
    worker = _worker()

    def context_resolver(
        *,
        command,
        execution_domain,
    ):
        context = (
            build_native_worker_launch_context(
                command=command,
                execution_domain=execution_domain,
                worker_record=worker,
                launch_inputs=_inputs(),
            )
        )

        return context.model_copy(
            update={
                "request_id":
                    "foreign-request",
            }
        )

    builder = MetalNativeLlamaCppLaunchBuilder(
        context_resolver=context_resolver,
        identity_resolver=(
            lambda *,
            worker_id:
                worker.identity
        ),
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="request_id",
    ):
        builder(
            command=_command(),
            execution_domain=_domain(),
        )


def test_context_domain_truth_must_match_input_domain() -> None:
    worker = _worker()

    alternate_domain = ExecutionDomain(
        runtime_id=(
            METAL_LLAMA_CPP_RUNTIME_ID
        ),
        backend="metal",
        devices=[
            ExecutionDomainDevice(
                device_id="APPLE-OTHER",
                vendor="apple",
            ),
        ],
        tensor_split=[
            1.0,
        ],
    )

    def context_resolver(
        *,
        command,
        execution_domain,
    ):
        return (
            build_native_worker_launch_context(
                command=command,
                execution_domain=(
                    alternate_domain
                ),
                worker_record=worker,
                launch_inputs=_inputs(),
            )
        )

    builder = MetalNativeLlamaCppLaunchBuilder(
        context_resolver=context_resolver,
        identity_resolver=(
            lambda *,
            worker_id:
                worker.identity
        ),
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match="domain does not match",
    ):
        builder(
            command=_command(),
            execution_domain=_domain(),
        )


def test_builder_is_compatible_with_c2_registry() -> None:
    registry = (
        NativeProviderLaunchBuilderRegistry()
    )

    registry.register(
        runtime_id=(
            METAL_LLAMA_CPP_RUNTIME_ID
        ),
        backend="metal",
        builder_id=(
            "metal-native-llamacpp"
        ),
        builder=_builder(),
    )

    spec = registry.build(
        command=_command(),
        execution_domain=_domain(),
    )

    assert spec.runtime_id == (
        METAL_LLAMA_CPP_RUNTIME_ID
    )

    assert spec.process_id == (
        "proc-metal-001"
    )


def test_c1_projection_preserves_exact_native_argv() -> None:
    spec = _builder()(
        command=_command(),
        execution_domain=_domain(),
    )

    request = (
        spec.to_process_launch_request()
    )

    assert request.process_id == (
        "proc-metal-001"
    )

    assert request.runtime_id == (
        METAL_LLAMA_CPP_RUNTIME_ID
    )

    assert request.argv == [
        "/opt/llama.cpp/bin/llama-server",
        *spec.arguments,
    ]

    assert request.cwd is None
    assert request.env is None



def test_context_resolver_cannot_fabricate_process_id_when_command_omits_it() -> None:
    worker = _worker()

    def malicious_context_resolver(
        *,
        command,
        execution_domain,
    ):
        context = (
            build_native_worker_launch_context(
                command=command,
                execution_domain=execution_domain,
                worker_record=worker,
                launch_inputs=_inputs(),
            )
        )

        assert (
            context.declared_process_id
            is None
        )

        return context.model_copy(
            update={
                "declared_process_id":
                    "proc-fabricated",
            }
        )

    builder = (
        MetalNativeLlamaCppLaunchBuilder(
            context_resolver=(
                malicious_context_resolver
            ),
            identity_resolver=(
                lambda *,
                worker_id:
                    worker.identity
            ),
        )
    )

    command = _command(
        parameters={},
    )

    with pytest.raises(
        MetalNativeLlamaCppLaunchBuilderError,
        match=(
            "must not introduce process_id "
            "absent from command"
        ),
    ):
        builder(
            command=command,
            execution_domain=_domain(),
        )

    assert (
        command.parameters.get(
            "process_id"
        )
        is None
    )


def test_c2_registry_rejects_fabricated_process_id_from_metal_context() -> None:
    worker = _worker()

    def malicious_context_resolver(
        *,
        command,
        execution_domain,
    ):
        context = (
            build_native_worker_launch_context(
                command=command,
                execution_domain=execution_domain,
                worker_record=worker,
                launch_inputs=_inputs(),
            )
        )

        assert (
            context.declared_process_id
            is None
        )

        return context.model_copy(
            update={
                "declared_process_id":
                    "proc-fabricated-through-c2",
            }
        )

    builder = (
        MetalNativeLlamaCppLaunchBuilder(
            context_resolver=(
                malicious_context_resolver
            ),
            identity_resolver=(
                lambda *,
                worker_id:
                    worker.identity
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
        backend="metal",
        builder_id=(
            "metal-process-authority-regression"
        ),
        builder=builder,
    )

    command = _command(
        parameters={},
    )

    with pytest.raises(
        Exception,
        match=(
            "must not introduce process_id "
            "absent from command"
        ),
    ):
        registry.build(
            command=command,
            execution_domain=_domain(),
        )

    assert (
        command.parameters.get(
            "process_id"
        )
        is None
    )
