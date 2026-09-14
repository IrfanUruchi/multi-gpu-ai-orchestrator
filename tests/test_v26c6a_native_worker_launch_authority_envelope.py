from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)

import pytest

from pydantic import (
    ValidationError,
)

from backend.execution.models import (
    ExecutionDomain,
    ExecutionDomainDevice,
)

from backend.native_worker_commands import (
    NativeWorkerQueuedCommand,
)

from backend.native_worker_launch_authority_transport import (
    NativeWorkerCommandDeliveryEnvelope,
    NativeWorkerCommandSnapshot,
    NativeWorkerLaunchAuthorityEnvelope,
    NativeWorkerQueuedCommandSnapshot,
    NativeWorkerLaunchAuthorityError,
    build_native_worker_command_delivery_envelope,
    build_native_worker_launch_authority_envelope,
    validate_native_worker_launch_authority,
)

from backend.native_worker_launch_context import (
    NativeWorkerLaunchInputs,
)

from backend.native_worker_metal_llamacpp import (
    METAL_LLAMA_CPP_RUNTIME_ID,
)

from backend.native_worker_metal_wiring import (
    NativeMetalLaunchBindingStore,
)

from backend.native_worker_protocol import (
    NativeWorkerCommand,
)


NOW = datetime(
    2026,
    8,
    20,
    11,
    0,
    0,
    tzinfo=timezone.utc,
)


def _command(
    *,
    request_id: str = "req-c6a-001",
    worker_id: str = "mac-worker-c6a",
    runtime_id: str = (
        METAL_LLAMA_CPP_RUNTIME_ID
    ),
    action: str = "start",
    process_id: str | None = (
        "proc-c6a-001"
    ),
    extra_parameters: (
        dict[str, str] | None
    ) = None,
) -> NativeWorkerCommand:
    parameters: dict[
        str,
        str,
    ] = {}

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
    device_id: str = "APPLE-GPU-0",
) -> ExecutionDomain:
    return ExecutionDomain(
        runtime_id=(
            METAL_LLAMA_CPP_RUNTIME_ID
        ),
        backend="metal",
        devices=[
            ExecutionDomainDevice(
                device_id=device_id,
                vendor="apple",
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
) -> NativeWorkerLaunchInputs:
    return NativeWorkerLaunchInputs(
        model_path=model_path,
        model_name="Qwen3",
        model_format="gguf",
        context_size=8192,
        listen_host="127.0.0.1",
        listen_port=8091,
        parallel=1,
    )


def _binding(
    *,
    command: (
        NativeWorkerCommand
        | None
    ) = None,
):
    actual_command = (
        command
        or _command()
    )

    store = (
        NativeMetalLaunchBindingStore()
    )

    binding = store.bind(
        command=actual_command,
        execution_domain=_domain(),
        launch_inputs=_inputs(),
    )

    return (
        actual_command,
        binding,
    )


def _delivered(
    command: NativeWorkerCommand,
) -> NativeWorkerQueuedCommand:
    return NativeWorkerQueuedCommand(
        command=command,
        status="delivered",
        created_at=NOW,
        updated_at=NOW,
        delivery_count=1,
        delivered_at=NOW,
        acknowledged_at=None,
        result=None,
    )


def test_builds_exact_authority_from_c5_binding() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    assert authority.protocol_version == "1"
    assert authority.request_id == (
        command.request_id
    )
    assert authority.worker_id == (
        command.worker_id
    )
    assert authority.runtime_id == (
        command.runtime_id
    )
    assert authority.action == (
        command.action
    )
    assert authority.process_id == (
        "proc-c6a-001"
    )


def test_authority_preserves_execution_domain() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    assert (
        authority.execution_domain
        == binding.execution_domain
    )


def test_authority_preserves_worker_local_model_path() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    assert (
        authority.launch_inputs.model_path
        == (
            "/Users/worker/models/"
            "Qwen3.gguf"
        )
    )


def test_authority_json_round_trip_is_exact() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    raw = authority.model_dump_json()

    restored = (
        NativeWorkerLaunchAuthorityEnvelope
        .model_validate_json(
            raw
        )
    )

    assert restored == authority


def test_authority_dict_round_trip_is_exact() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    restored = (
        NativeWorkerLaunchAuthorityEnvelope
        .model_validate(
            authority.model_dump(
                mode="json"
            )
        )
    )

    assert restored == authority


def test_wire_model_rejects_unknown_fields() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    raw = authority.model_dump(
        mode="json"
    )

    raw[
        "model_bytes"
    ] = "forbidden"

    with pytest.raises(
        ValidationError,
    ):
        (
            NativeWorkerLaunchAuthorityEnvelope
            .model_validate(
                raw
            )
        )


def test_runtime_must_match_execution_domain() -> None:
    command, binding = _binding()

    raw = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
        .model_dump(
            mode="json"
        )
    )

    raw[
        "runtime_id"
    ] = "different-runtime"

    with pytest.raises(
        ValidationError,
        match="execution domain",
    ):
        (
            NativeWorkerLaunchAuthorityEnvelope
            .model_validate(
                raw
            )
        )


def test_command_request_id_mismatch_fails_closed() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    wrong = command.model_copy(
        update={
            "request_id":
                "req-other",
        }
    )

    with pytest.raises(
        NativeWorkerLaunchAuthorityError,
        match="request_id mismatch",
    ):
        validate_native_worker_launch_authority(
            command=wrong,
            authority=authority,
        )


def test_command_worker_id_mismatch_fails_closed() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    wrong = command.model_copy(
        update={
            "worker_id":
                "worker-other",
        }
    )

    with pytest.raises(
        NativeWorkerLaunchAuthorityError,
        match="worker_id mismatch",
    ):
        validate_native_worker_launch_authority(
            command=wrong,
            authority=authority,
        )


def test_command_runtime_id_mismatch_fails_closed() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    wrong = command.model_copy(
        update={
            "runtime_id":
                "runtime-other",
        }
    )

    with pytest.raises(
        NativeWorkerLaunchAuthorityError,
        match="runtime_id mismatch",
    ):
        validate_native_worker_launch_authority(
            command=wrong,
            authority=authority,
        )


def test_command_action_mismatch_fails_closed() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    wrong = command.model_copy(
        update={
            "action":
                "restart",
        }
    )

    with pytest.raises(
        NativeWorkerLaunchAuthorityError,
        match="action mismatch",
    ):
        validate_native_worker_launch_authority(
            command=wrong,
            authority=authority,
        )


def test_command_process_id_mismatch_fails_closed() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    wrong = command.model_copy(
        deep=True
    )

    wrong.parameters[
        "process_id"
    ] = "proc-other"

    with pytest.raises(
        NativeWorkerLaunchAuthorityError,
        match="process_id mismatch",
    ):
        validate_native_worker_launch_authority(
            command=wrong,
            authority=authority,
        )


def test_missing_process_id_fails_closed() -> None:
    command = _command(
        process_id=None,
    )

    _, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=_command(),
            binding=binding,
        )
    )

    with pytest.raises(
        NativeWorkerLaunchAuthorityError,
        match="requires upstream process_id",
    ):
        validate_native_worker_launch_authority(
            command=command,
            authority=authority,
        )


def test_foreign_command_geometry_fails_closed() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    wrong = command.model_copy(
        deep=True
    )

    wrong.parameters[
        "model_path"
    ] = "/evil.gguf"

    with pytest.raises(
        NativeWorkerLaunchAuthorityError,
        match="foreign launch parameters",
    ):
        validate_native_worker_launch_authority(
            command=wrong,
            authority=authority,
        )


def test_execution_domain_projection_is_copy_isolated() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    domain = (
        authority.to_execution_domain()
    )

    domain.devices[
        0
    ].device_id = "MUTATED"

    domain.tensor_split[
        0
    ] = 0.25

    assert (
        authority.execution_domain
        .devices[
            0
        ]
        .device_id
        == "APPLE-GPU-0"
    )

    assert (
        authority.execution_domain
        .tensor_split
        == (
            1.0,
        )
    )


def test_launch_inputs_projection_is_copy_isolated() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    projected = (
        authority.launch_inputs_copy()
    )

    assert projected == (
        authority.launch_inputs
    )

    assert projected is not (
        authority.launch_inputs
    )


def test_envelope_can_recreate_exact_c5_binding() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    remote_store = (
        NativeMetalLaunchBindingStore()
    )

    remote_binding = (
        remote_store.bind(
            command=command,
            execution_domain=(
                authority
                .to_execution_domain()
            ),
            launch_inputs=(
                authority
                .launch_inputs_copy()
            ),
        )
    )

    assert remote_binding == binding


def test_start_delivery_requires_launch_authority() -> None:
    command = _command()

    with pytest.raises(
        ValidationError,
        match="requires launch authority",
    ):
        NativeWorkerCommandDeliveryEnvelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            launch_authority=None,
        )


def test_start_delivery_wraps_c5_authority() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    assert (
        delivery.queued_command
        .command
        .to_command()
        == command
    )

    assert (
        delivery.launch_authority
        is not None
    )

    assert (
        delivery.launch_authority
        .request_id
        == command.request_id
    )


def test_delivery_json_round_trip_is_exact() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    raw = delivery.model_dump_json()

    restored = (
        NativeWorkerCommandDeliveryEnvelope
        .model_validate_json(
            raw
        )
    )

    assert restored == delivery


def test_tampered_delivery_authority_fails_closed() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    raw = delivery.model_dump(
        mode="json"
    )

    raw[
        "launch_authority"
    ][
        "process_id"
    ] = "proc-tampered"

    with pytest.raises(
        (
            ValidationError,
            NativeWorkerLaunchAuthorityError,
        ),
        match="process_id mismatch",
    ):
        (
            NativeWorkerCommandDeliveryEnvelope
            .model_validate(
                raw
            )
        )


def test_delivery_requires_a5_delivered_state() -> None:
    command = _command()

    queued = NativeWorkerQueuedCommand(
        command=command,
        status="queued",
        created_at=NOW,
        updated_at=NOW,
        delivery_count=0,
        delivered_at=None,
        acknowledged_at=None,
        result=None,
    )

    _, binding = _binding(
        command=command,
    )

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    with pytest.raises(
        ValidationError,
        match="requires delivered",
    ):
        NativeWorkerCommandDeliveryEnvelope(
            queued_command=queued,
            launch_authority=authority,
        )


def test_non_launch_delivery_must_not_carry_authority() -> None:
    launch_command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=launch_command,
            binding=binding,
        )
    )

    inspect_command = _command(
        request_id="req-c6a-inspect",
        action="inspect",
        process_id=None,
    )

    with pytest.raises(
        ValidationError,
        match="must not carry",
    ):
        NativeWorkerCommandDeliveryEnvelope(
            queued_command=(
                _delivered(
                    inspect_command
                )
            ),
            launch_authority=authority,
        )


def test_non_launch_delivery_requires_no_binding() -> None:
    inspect_command = _command(
        request_id="req-c6a-inspect-ok",
        action="inspect",
        process_id=None,
    )

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    inspect_command
                )
            ),
            binding=None,
        )
    )

    assert delivery.launch_authority is None

    assert (
        delivery.queued_command
        .command
        .to_command()
        == inspect_command
    )


def test_non_launch_builder_rejects_supplied_binding() -> None:
    _, binding = _binding()

    inspect_command = _command(
        request_id="req-c6a-inspect-binding",
        action="inspect",
        process_id=None,
    )

    with pytest.raises(
        NativeWorkerLaunchAuthorityError,
        match="must not carry C5",
    ):
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    inspect_command
                )
            ),
            binding=binding,
        )


def test_wire_authority_contains_no_executable_field() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    raw = authority.model_dump(
        mode="json"
    )

    assert "executable" not in raw
    assert "executable_path" not in raw


def test_wire_authority_contains_no_model_contents_field() -> None:
    command, binding = _binding()

    authority = (
        build_native_worker_launch_authority_envelope(
            command=command,
            binding=binding,
        )
    )

    raw = authority.model_dump(
        mode="json"
    )

    forbidden = {
        "model_bytes",
        "model_content",
        "model_data",
        "artifact",
        "attachment",
    }

    assert (
        forbidden
        .isdisjoint(
            raw
        )
    )


def test_delivery_is_deeply_immutable() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    with pytest.raises(
        ValidationError,
    ):
        delivery.launch_authority = None



def test_delivery_uses_frozen_command_snapshots() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    assert isinstance(
        delivery.queued_command,
        NativeWorkerQueuedCommandSnapshot,
    )

    assert isinstance(
        delivery.queued_command.command,
        NativeWorkerCommandSnapshot,
    )

    assert (
        delivery.queued_command
        .command
        .to_command()
        == command
    )


def test_nested_command_parameters_are_immutable() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    before = (
        delivery.queued_command
        .command
        .parameters
    )

    with pytest.raises(
        TypeError,
    ):
        delivery.queued_command.command.parameters[
            0
        ] = (
            "process_id",
            "proc-mutated",
        )

    assert (
        delivery.queued_command
        .command
        .parameters
        == before
    )

    assert (
        dict(
            delivery.queued_command
            .command
            .parameters
        )[
            "process_id"
        ]
        == "proc-c6a-001"
    )


def test_nested_command_identity_is_immutable() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    with pytest.raises(
        ValidationError,
    ):
        setattr(
            delivery.queued_command.command,
            "worker_id",
            "worker-mutated",
        )

    assert (
        delivery.queued_command
        .command
        .worker_id
        == "mac-worker-c6a"
    )


def test_nested_delivery_state_is_immutable() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    with pytest.raises(
        ValidationError,
    ):
        setattr(
            delivery.queued_command,
            "status",
            "completed",
        )

    assert (
        delivery.queued_command.status
        == "delivered"
    )


def test_json_reparse_nested_authority_is_deeply_immutable() -> None:
    command, binding = _binding()

    original = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    restored = (
        NativeWorkerCommandDeliveryEnvelope
        .model_validate_json(
            original.model_dump_json()
        )
    )

    with pytest.raises(
        TypeError,
    ):
        restored.queued_command.command.parameters[
            0
        ] = (
            "process_id",
            "proc-after-wire",
        )

    with pytest.raises(
        ValidationError,
    ):
        setattr(
            restored.queued_command.command,
            "worker_id",
            "worker-after-wire",
        )

    with pytest.raises(
        ValidationError,
    ):
        setattr(
            restored.queued_command,
            "status",
            "completed",
        )

    assert restored == original


def test_private_command_projection_cannot_mutate_wire_snapshot() -> None:
    command, binding = _binding()

    delivery = (
        build_native_worker_command_delivery_envelope(
            queued_command=(
                _delivered(
                    command
                )
            ),
            binding=binding,
        )
    )

    projected = (
        delivery.queued_command
        .command
        .to_command()
    )

    projected.parameters[
        "process_id"
    ] = "proc-private-mutated"

    projected.worker_id = (
        "private-worker-mutated"
    )

    assert (
        dict(
            delivery.queued_command
            .command
            .parameters
        )[
            "process_id"
        ]
        == "proc-c6a-001"
    )

    assert (
        delivery.queued_command
        .command
        .worker_id
        == "mac-worker-c6a"
    )

    assert (
        delivery.launch_authority
        is not None
    )

    assert (
        delivery.launch_authority
        .process_id
        == "proc-c6a-001"
    )
