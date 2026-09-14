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
)

from backend.native_worker_metal_llamacpp import (
    METAL_LLAMA_CPP_RUNTIME_ID,
)

from backend.native_worker_metal_wiring import (
    NativeMetalLaunchBindingConflictError,
    NativeMetalLaunchBindingNotFoundError,
    NativeMetalLaunchBindingStore,
    NativeMetalLaunchWiringError,
    NativeMetalProductionLaunchResolver,
)

from backend.native_worker_processes import (
    NativeWorkerProcessLaunchRequest,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)

from backend.native_worker_registry import (
    NativeWorkerRecord,
)


def _command(
    *,
    request_id: str = "req-c5-001",
    worker_id: str = "worker-c5-mac",
    runtime_id: str = (
        METAL_LLAMA_CPP_RUNTIME_ID
    ),
    action: str = "start",
    process_id: str | None = "proc-c5-001",
    extra_parameters: (
        dict[str, str] | None
    ) = None,
) -> NativeWorkerCommand:
    parameters: dict[str, str] = {}

    if process_id is not None:
        parameters[
            "process_id"
        ] = process_id

    if extra_parameters:
        parameters.update(
            extra_parameters
        )

    return NativeWorkerCommand(
        protocol_version="1",
        request_id=request_id,
        worker_id=worker_id,
        runtime_id=runtime_id,
        action=action,
        parameters=parameters,
    )


def _domain(
    *,
    runtime_id: str = (
        METAL_LLAMA_CPP_RUNTIME_ID
    ),
    backend: str = "metal",
    device_id: str = "APPLE-GPU-0",
    vendor: str = "apple",
) -> ExecutionDomain:
    return ExecutionDomain(
        runtime_id=runtime_id,
        backend=backend,
        devices=[
            ExecutionDomainDevice(
                device_id=device_id,
                vendor=vendor,
            ),
        ],
        tensor_split=[
            1.0,
        ],
    )


def _inputs(
    *,
    model_path: str = (
        "/Users/worker/models/"
        "Qwen3.gguf"
    ),
    model_name: str = "Qwen3",
    model_format: str = "gguf",
    context_size: int = 8192,
    listen_host: str = "127.0.0.1",
    listen_port: int = 8091,
    parallel: int = 1,
) -> NativeWorkerLaunchInputs:
    return NativeWorkerLaunchInputs(
        model_path=model_path,
        model_name=model_name,
        model_format=model_format,
        context_size=context_size,
        listen_host=listen_host,
        listen_port=listen_port,
        parallel=parallel,
    )


def _worker(
    *,
    worker_id: str = "worker-c5-mac",
    platform: str = "macos",
    architecture: str = "arm64",
    runtime_id: str = (
        METAL_LLAMA_CPP_RUNTIME_ID
    ),
    provider: str = "apple",
    backend: str = "metal",
    executable_path: str = (
        "/opt/llama.cpp/bin/"
        "llama-server"
    ),
    status: str = "ready",
) -> NativeWorkerRecord:
    now = datetime(
        2026,
        8,
        20,
        10,
        0,
        0,
        tzinfo=timezone.utc,
    )

    identity = NativeWorkerIdentity(
        worker_id=worker_id,
        platform=platform,
        architecture=architecture,
    )

    return NativeWorkerRecord(
        identity=identity,
        inventory=NativeWorkerInventory(
            identity=identity,
            runtimes=[
                NativeWorkerRuntimeState(
                    capability=(
                        NativeWorkerRuntimeCapability(
                            runtime_id=runtime_id,
                            provider=provider,
                            backend=backend,
                            supported_model_formats=[
                                "gguf",
                            ],
                        )
                    ),
                    status=status,
                    executable_path=(
                        executable_path
                    ),
                    version="c5-test-v1",
                ),
            ],
        ),
        registered_at=now,
        last_heartbeat_at=now,
        last_sequence=1,
    )


def _bound_store(
    *,
    command: NativeWorkerCommand | None = None,
    execution_domain: ExecutionDomain | None = None,
    launch_inputs: NativeWorkerLaunchInputs | None = None,
) -> tuple[
    NativeMetalLaunchBindingStore,
    NativeWorkerCommand,
]:
    actual_command = (
        command
        or _command()
    )

    store = (
        NativeMetalLaunchBindingStore()
    )

    store.bind(
        command=actual_command,
        execution_domain=(
            execution_domain
            or _domain()
        ),
        launch_inputs=(
            launch_inputs
            or _inputs()
        ),
    )

    return (
        store,
        actual_command,
    )


def _resolver(
    store: NativeMetalLaunchBindingStore,
    worker: NativeWorkerRecord | None = None,
) -> NativeMetalProductionLaunchResolver:
    record = (
        worker
        or _worker()
    )

    def resolve_worker(
        *,
        worker_id: str,
    ) -> NativeWorkerRecord | None:
        if (
            record.identity.worker_id
            == worker_id
        ):
            return record

        return None

    return (
        NativeMetalProductionLaunchResolver(
            bindings=store,
            worker_resolver=resolve_worker,
        )
    )


def test_binding_captures_exact_command_authority() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    command = _command()

    binding = store.bind(
        command=command,
        execution_domain=_domain(),
        launch_inputs=_inputs(),
    )

    assert binding.request_id == (
        command.request_id
    )

    assert binding.worker_id == (
        command.worker_id
    )

    assert binding.runtime_id == (
        command.runtime_id
    )

    assert binding.action == "start"

    assert binding.process_id == (
        "proc-c5-001"
    )


def test_binding_snapshots_execution_domain() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    domain = _domain()

    binding = store.bind(
        command=_command(),
        execution_domain=domain,
        launch_inputs=_inputs(),
    )

    domain.devices[
        0
    ].device_id = (
        "APPLE-GPU-MUTATED"
    )

    domain.tensor_split[
        0
    ] = 0.25

    assert (
        binding.execution_domain
        .devices[
            0
        ]
        .device_id
        == "APPLE-GPU-0"
    )

    assert (
        binding.execution_domain
        .tensor_split
        == (
            1.0,
        )
    )


def test_binding_copies_launch_inputs() -> None:
    inputs = _inputs()

    store = (
        NativeMetalLaunchBindingStore()
    )

    binding = store.bind(
        command=_command(),
        execution_domain=_domain(),
        launch_inputs=inputs,
    )

    assert (
        binding.launch_inputs
        == inputs
    )

    assert (
        binding.launch_inputs
        is not inputs
    )


def test_identical_binding_is_idempotent() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    command = _command()
    domain = _domain()
    inputs = _inputs()

    first = store.bind(
        command=command,
        execution_domain=domain,
        launch_inputs=inputs,
    )

    second = store.bind(
        command=command,
        execution_domain=domain,
        launch_inputs=inputs,
    )

    assert second is first


def test_conflicting_request_id_fails_closed() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    store.bind(
        command=_command(),
        execution_domain=_domain(),
        launch_inputs=_inputs(),
    )

    with pytest.raises(
        NativeMetalLaunchBindingConflictError,
        match="different launch authority",
    ):
        store.bind(
            command=_command(
                worker_id="other-worker",
            ),
            execution_domain=_domain(),
            launch_inputs=_inputs(),
        )


def test_binding_requires_start_or_restart() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    with pytest.raises(
        NativeMetalLaunchWiringError,
        match="only start or restart",
    ):
        store.bind(
            command=_command(
                action="inspect",
            ),
            execution_domain=_domain(),
            launch_inputs=_inputs(),
        )


def test_binding_requires_exact_metal_runtime() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    with pytest.raises(
        NativeMetalLaunchWiringError,
        match="requires runtime",
    ):
        store.bind(
            command=_command(
                runtime_id="llamacpp-cuda",
            ),
            execution_domain=_domain(
                runtime_id="llamacpp-cuda",
                backend="cuda",
            ),
            launch_inputs=_inputs(),
        )


def test_binding_requires_metal_backend() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    with pytest.raises(
        NativeMetalLaunchWiringError,
        match="requires metal execution backend",
    ):
        store.bind(
            command=_command(),
            execution_domain=_domain(
                backend="cuda",
            ),
            launch_inputs=_inputs(),
        )


def test_binding_requires_process_id() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    with pytest.raises(
        NativeMetalLaunchWiringError,
        match="requires upstream process_id",
    ):
        store.bind(
            command=_command(
                process_id=None,
            ),
            execution_domain=_domain(),
            launch_inputs=_inputs(),
        )


def test_binding_rejects_foreign_command_parameters() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    with pytest.raises(
        NativeMetalLaunchWiringError,
        match=(
            "must not be supplied through "
            "command parameters"
        ),
    ):
        store.bind(
            command=_command(
                extra_parameters={
                    "model_path":
                        "/models/wrong.gguf",
                },
            ),
            execution_domain=_domain(),
            launch_inputs=_inputs(),
        )


def test_missing_binding_fails_closed() -> None:
    store = (
        NativeMetalLaunchBindingStore()
    )

    with pytest.raises(
        NativeMetalLaunchBindingNotFoundError,
        match="was not found",
    ):
        store.require_for_command(
            _command()
        )


def test_bound_worker_identity_mismatch_fails_closed() -> None:
    store, command = (
        _bound_store()
    )

    changed = command.model_copy(
        update={
            "worker_id":
                "worker-other",
        }
    )

    with pytest.raises(
        NativeMetalLaunchBindingConflictError,
        match="worker_id mismatch",
    ):
        store.require_for_command(
            changed
        )


def test_bound_runtime_identity_mismatch_fails_closed() -> None:
    store, command = (
        _bound_store()
    )

    changed = command.model_copy(
        update={
            "runtime_id":
                "llamacpp-other",
        }
    )

    with pytest.raises(
        NativeMetalLaunchBindingConflictError,
        match="runtime_id mismatch",
    ):
        store.require_for_command(
            changed
        )


def test_bound_action_mismatch_fails_closed() -> None:
    store, command = (
        _bound_store()
    )

    changed = command.model_copy(
        update={
            "action":
                "restart",
        }
    )

    with pytest.raises(
        NativeMetalLaunchBindingConflictError,
        match="action mismatch",
    ):
        store.require_for_command(
            changed
        )


def test_bound_process_identity_mismatch_fails_closed() -> None:
    store, command = (
        _bound_store()
    )

    changed = command.model_copy(
        deep=True
    )

    changed.parameters[
        "process_id"
    ] = "proc-other"

    with pytest.raises(
        NativeMetalLaunchBindingConflictError,
        match="process_id mismatch",
    ):
        store.require_for_command(
            changed
        )


def test_post_bind_command_mutation_cannot_move_authority() -> None:
    command = _command()

    store, _ = _bound_store(
        command=command
    )

    command.parameters[
        "process_id"
    ] = "proc-mutated"

    binding = store.get(
        "req-c5-001"
    )

    assert binding is not None

    assert binding.process_id == (
        "proc-c5-001"
    )

    with pytest.raises(
        NativeMetalLaunchBindingConflictError,
        match="process_id mismatch",
    ):
        store.require_for_command(
            command
        )


def test_resolver_returns_b3_launch_request() -> None:
    store, command = (
        _bound_store()
    )

    request = _resolver(
        store
    )(
        command
    )

    assert isinstance(
        request,
        NativeWorkerProcessLaunchRequest,
    )


def test_resolver_preserves_process_and_runtime_identity() -> None:
    store, command = (
        _bound_store()
    )

    request = _resolver(
        store
    )(
        command
    )

    assert request.process_id == (
        "proc-c5-001"
    )

    assert request.runtime_id == (
        METAL_LLAMA_CPP_RUNTIME_ID
    )


def test_resolver_uses_worker_reported_executable() -> None:
    store, command = (
        _bound_store()
    )

    request = _resolver(
        store,
        _worker(
            executable_path=(
                "/worker/runtime/"
                "llama-server"
            ),
        ),
    )(
        command
    )

    assert request.argv[
        0
    ] == (
        "/worker/runtime/"
        "llama-server"
    )


def test_resolver_uses_explicit_worker_local_model_path() -> None:
    store, command = (
        _bound_store(
            launch_inputs=_inputs(
                model_path=(
                    "/Users/native/models/"
                    "worker-model.gguf"
                )
            )
        )
    )

    request = _resolver(
        store
    )(
        command
    )

    model_index = (
        request.argv.index(
            "--model"
        )
    )

    assert request.argv[
        model_index + 1
    ] == (
        "/Users/native/models/"
        "worker-model.gguf"
    )

    assert (
        "/models/worker-model.gguf"
        not in request.argv
    )


def test_resolver_projects_full_metal_argv() -> None:
    store, command = (
        _bound_store()
    )

    request = _resolver(
        store
    )(
        command
    )

    assert request.argv == [
        (
            "/opt/llama.cpp/bin/"
            "llama-server"
        ),
        "--host",
        "127.0.0.1",
        "--port",
        "8091",
        "--model",
        (
            "/Users/worker/models/"
            "Qwen3.gguf"
        ),
        "--alias",
        "Qwen3",
        "--ctx-size",
        "8192",
        "--parallel",
        "1",
        "--n-gpu-layers",
        "all",
    ]


def test_resolver_missing_worker_fails_closed() -> None:
    store, command = (
        _bound_store()
    )

    resolver = (
        NativeMetalProductionLaunchResolver(
            bindings=store,
            worker_resolver=(
                lambda *,
                worker_id:
                    None
            ),
        )
    )

    with pytest.raises(
        NativeMetalLaunchWiringError,
        match="worker record was not found",
    ):
        resolver(
            command
        )


def test_resolver_wrong_worker_record_fails_closed() -> None:
    store, command = (
        _bound_store()
    )

    wrong = _worker(
        worker_id="wrong-worker",
    )

    resolver = (
        NativeMetalProductionLaunchResolver(
            bindings=store,
            worker_resolver=(
                lambda *,
                worker_id:
                    wrong
            ),
        )
    )

    with pytest.raises(
        NativeMetalLaunchWiringError,
        match="worker identity mismatch",
    ):
        resolver(
            command
        )


def test_resolver_wrong_worker_platform_fails_closed() -> None:
    store, command = (
        _bound_store()
    )

    with pytest.raises(
        Exception,
        match="macos worker platform",
    ):
        _resolver(
            store,
            _worker(
                platform="linux",
            ),
        )(
            command
        )


def test_resolver_wrong_runtime_provider_fails_closed() -> None:
    store, command = (
        _bound_store()
    )

    with pytest.raises(
        Exception,
        match="provider must be apple",
    ):
        _resolver(
            store,
            _worker(
                provider="nvidia",
            ),
        )(
            command
        )


def test_restart_binding_and_resolution_preserve_process() -> None:
    command = _command(
        request_id="req-c5-restart",
        action="restart",
        process_id="proc-c5-restart",
    )

    store, _ = _bound_store(
        command=command
    )

    request = _resolver(
        store
    )(
        command
    )

    assert request.process_id == (
        "proc-c5-restart"
    )


def test_resolver_does_not_accept_geometry_from_command_parameters() -> None:
    store, command = (
        _bound_store()
    )

    changed = command.model_copy(
        deep=True
    )

    changed.parameters[
        "context_size"
    ] = "65536"

    with pytest.raises(
        NativeMetalLaunchBindingConflictError,
        match="foreign parameters",
    ):
        _resolver(
            store
        )(
            changed
        )
