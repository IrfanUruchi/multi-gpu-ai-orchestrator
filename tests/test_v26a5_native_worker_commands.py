from __future__ import annotations

import json

from backend.native_worker_commands import (
    NativeWorkerCommandQueueError,
    NativeWorkerCommandStore,
)
from backend.native_worker_protocol import (
    NativeWorkerCommand,
    NativeWorkerCommandResult,
    NativeWorkerProtocolError,
)


def _command(
    *,
    request_id: str = "req-a5-001",
    worker_id: str = "worker-a5",
    runtime_id: str = "llamacpp-metal-native",
) -> NativeWorkerCommand:
    return NativeWorkerCommand(
        protocol_version="1",
        request_id=request_id,
        worker_id=worker_id,
        runtime_id=runtime_id,
        action="inspect",
        parameters={},
    )


def test_enqueue_creates_queued_record(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command()

    record = store.enqueue(
        command
    )

    assert record.command == command
    assert record.status == "queued"
    assert record.delivery_count == 0
    assert record.delivered_at is None
    assert record.acknowledged_at is None
    assert record.result is None


def test_identical_enqueue_is_idempotent(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command()

    first = store.enqueue(
        command
    )
    second = store.enqueue(
        command
    )

    assert second == first
    assert store.get(
        command.request_id
    ) == first


def test_conflicting_duplicate_request_id_fails_closed(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    original = _command(
        request_id="req-a5-conflict"
    )
    conflicting = NativeWorkerCommand(
        protocol_version="1",
        request_id="req-a5-conflict",
        worker_id="worker-a5",
        runtime_id="llamacpp-metal-native",
        action="start",
        parameters={},
    )

    store.enqueue(
        original
    )

    try:
        store.enqueue(
            conflicting
        )
    except NativeWorkerCommandQueueError:
        pass
    else:
        raise AssertionError(
            "conflicting request_id was accepted"
        )

    assert store.get(
        original.request_id
    ).command == original


def test_claim_next_is_worker_scoped_and_fifo(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    first = _command(
        request_id="req-a5-010",
        worker_id="worker-a5",
    )
    second = _command(
        request_id="req-a5-011",
        worker_id="worker-a5",
    )
    other = _command(
        request_id="req-a5-012",
        worker_id="worker-other",
    )

    store.enqueue(first)
    store.enqueue(second)
    store.enqueue(other)

    claimed = store.claim_next(
        "worker-a5"
    )

    assert claimed is not None
    assert claimed.command == first
    assert claimed.status == "delivered"
    assert claimed.delivery_count == 1
    assert claimed.delivered_at is not None

    assert store.get(
        second.request_id
    ).status == "queued"

    assert store.get(
        other.request_id
    ).status == "queued"

    assert store.claim_next(
        "worker-missing"
    ) is None


def test_claimed_command_is_not_delivered_twice(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    first = _command(
        request_id="req-a5-020",
    )
    second = _command(
        request_id="req-a5-021",
    )

    store.enqueue(first)
    store.enqueue(second)

    first_claim = store.claim_next(
        "worker-a5"
    )
    second_claim = store.claim_next(
        "worker-a5"
    )

    assert first_claim is not None
    assert second_claim is not None

    assert first_claim.command == first
    assert second_claim.command == second

    assert store.get(
        first.request_id
    ).delivery_count == 1

    assert store.claim_next(
        "worker-a5"
    ) is None


def test_accepted_result_acknowledges_delivery_idempotently(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        request_id="req-a5-030",
    )

    store.enqueue(command)
    delivered = store.claim_next(
        command.worker_id
    )

    assert delivered is not None

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )

    first = store.submit_result(
        accepted
    )
    second = store.submit_result(
        accepted
    )

    assert first.status == "acknowledged"
    assert first.acknowledged_at is not None
    assert first.result is None

    assert second == first


def test_wrong_worker_result_fails_closed_without_mutation(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        request_id="req-a5-040",
    )

    store.enqueue(command)
    delivered = store.claim_next(
        command.worker_id
    )

    assert delivered is not None

    wrong_worker = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id="worker-wrong",
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )

    try:
        store.submit_result(
            wrong_worker
        )
    except NativeWorkerProtocolError:
        pass
    else:
        raise AssertionError(
            "wrong-worker result was accepted"
        )

    record = store.get(
        command.request_id
    )

    assert record.status == "delivered"
    assert record.acknowledged_at is None
    assert record.result is None


def test_wrong_runtime_result_fails_closed_without_mutation(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        request_id="req-a5-041",
    )

    store.enqueue(command)
    delivered = store.claim_next(
        command.worker_id
    )

    assert delivered is not None

    wrong_runtime = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id="different-runtime",
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )

    try:
        store.submit_result(
            wrong_runtime
        )
    except NativeWorkerProtocolError:
        pass
    else:
        raise AssertionError(
            "wrong-runtime result was accepted"
        )

    record = store.get(
        command.request_id
    )

    assert record.status == "delivered"
    assert record.acknowledged_at is None
    assert record.result is None


def test_acknowledged_command_accepts_completed_result(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        request_id="req-a5-050",
    )

    store.enqueue(command)
    store.claim_next(
        command.worker_id
    )

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )

    store.submit_result(
        accepted
    )

    completed = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="completed",
        details={
            "message": "inspection complete",
        },
        error=None,
    )

    record = store.submit_result(
        completed
    )

    assert record.status == "completed"
    assert record.result == completed
    assert record.acknowledged_at is not None


def test_completed_result_replay_is_idempotent(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        request_id="req-a5-051",
    )

    store.enqueue(command)
    store.claim_next(
        command.worker_id
    )

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )
    store.submit_result(
        accepted
    )

    completed = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="completed",
        details={
            "message": "done",
        },
        error=None,
    )

    first = store.submit_result(
        completed
    )
    second = store.submit_result(
        completed
    )

    assert first == second
    assert second.status == "completed"
    assert second.result == completed


def test_conflicting_terminal_result_fails_closed(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        request_id="req-a5-052",
    )

    store.enqueue(command)
    store.claim_next(
        command.worker_id
    )

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )
    store.submit_result(
        accepted
    )

    completed = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="completed",
        details={
            "message": "done",
        },
        error=None,
    )
    store.submit_result(
        completed
    )

    conflicting = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="error",
        details={},
        error="conflicting late result",
    )

    try:
        store.submit_result(
            conflicting
        )
    except NativeWorkerCommandQueueError:
        pass
    else:
        raise AssertionError(
            "conflicting terminal result was accepted"
        )

    record = store.get(
        command.request_id
    )

    assert record.status == "completed"
    assert record.result == completed


def test_acknowledged_command_accepts_error_result(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        request_id="req-a5-053",
    )

    store.enqueue(command)
    store.claim_next(
        command.worker_id
    )

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )
    store.submit_result(
        accepted
    )

    failed = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="error",
        details={},
        error="native inspection failed",
    )

    record = store.submit_result(
        failed
    )

    assert record.status == "error"
    assert record.result == failed
    assert record.acknowledged_at is not None


def test_terminal_result_before_ack_fails_closed(
    tmp_path,
) -> None:
    store = NativeWorkerCommandStore(
        tmp_path / "commands.json"
    )

    command = _command(
        request_id="req-a5-054",
    )

    store.enqueue(command)
    store.claim_next(
        command.worker_id
    )

    completed = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="completed",
        details={},
        error=None,
    )

    try:
        store.submit_result(
            completed
        )
    except NativeWorkerCommandQueueError:
        pass
    else:
        raise AssertionError(
            "terminal result before acknowledgement "
            "was accepted"
        )

    record = store.get(
        command.request_id
    )

    assert record.status == "delivered"
    assert record.acknowledged_at is None
    assert record.result is None


def test_queued_command_survives_restart(
    tmp_path,
) -> None:
    state_path = (
        tmp_path / "commands.json"
    )

    first_store = NativeWorkerCommandStore(
        state_path
    )

    command = _command(
        request_id="req-a5-060",
    )

    first_store.enqueue(
        command
    )

    restarted_store = NativeWorkerCommandStore(
        state_path
    )

    record = restarted_store.get(
        command.request_id
    )

    assert record.command == command
    assert record.status == "queued"
    assert record.delivery_count == 0
    assert record.delivered_at is None
    assert record.acknowledged_at is None
    assert record.result is None


def test_delivered_command_becomes_interrupted_after_restart(
    tmp_path,
) -> None:
    state_path = (
        tmp_path / "commands.json"
    )

    first_store = NativeWorkerCommandStore(
        state_path
    )

    command = _command(
        request_id="req-a5-061",
    )

    first_store.enqueue(
        command
    )
    delivered = first_store.claim_next(
        command.worker_id
    )

    assert delivered is not None
    assert delivered.status == "delivered"

    restarted_store = NativeWorkerCommandStore(
        state_path
    )

    record = restarted_store.get(
        command.request_id
    )

    assert record.status == "interrupted"
    assert record.delivery_count == 1
    assert record.delivered_at is not None
    assert record.acknowledged_at is None
    assert record.result is None


def test_acknowledged_command_becomes_interrupted_after_restart(
    tmp_path,
) -> None:
    state_path = (
        tmp_path / "commands.json"
    )

    first_store = NativeWorkerCommandStore(
        state_path
    )

    command = _command(
        request_id="req-a5-062",
    )

    first_store.enqueue(
        command
    )
    first_store.claim_next(
        command.worker_id
    )

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )

    acknowledged = first_store.submit_result(
        accepted
    )

    assert acknowledged.status == "acknowledged"

    restarted_store = NativeWorkerCommandStore(
        state_path
    )

    record = restarted_store.get(
        command.request_id
    )

    assert record.status == "interrupted"
    assert record.delivery_count == 1
    assert record.delivered_at is not None
    assert record.acknowledged_at is not None
    assert record.result is None


def test_completed_command_survives_restart_unchanged(
    tmp_path,
) -> None:
    state_path = (
        tmp_path / "commands.json"
    )

    first_store = NativeWorkerCommandStore(
        state_path
    )

    command = _command(
        request_id="req-a5-063",
    )

    first_store.enqueue(command)
    first_store.claim_next(
        command.worker_id
    )

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )
    first_store.submit_result(
        accepted
    )

    completed = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="completed",
        details={
            "message": "done",
        },
        error=None,
    )
    first_store.submit_result(
        completed
    )

    restarted_store = NativeWorkerCommandStore(
        state_path
    )

    record = restarted_store.get(
        command.request_id
    )

    assert record.status == "completed"
    assert record.result == completed
    assert record.delivery_count == 1
    assert record.delivered_at is not None
    assert record.acknowledged_at is not None


def test_error_command_survives_restart_unchanged(
    tmp_path,
) -> None:
    state_path = (
        tmp_path / "commands.json"
    )

    first_store = NativeWorkerCommandStore(
        state_path
    )

    command = _command(
        request_id="req-a5-064",
    )

    first_store.enqueue(command)
    first_store.claim_next(
        command.worker_id
    )

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )
    first_store.submit_result(
        accepted
    )

    failed = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="error",
        details={},
        error="native command failed",
    )
    first_store.submit_result(
        failed
    )

    restarted_store = NativeWorkerCommandStore(
        state_path
    )

    record = restarted_store.get(
        command.request_id
    )

    assert record.status == "error"
    assert record.result == failed
    assert record.delivery_count == 1
    assert record.delivered_at is not None
    assert record.acknowledged_at is not None


def test_restart_recovery_is_persisted_to_disk(
    tmp_path,
) -> None:
    state_path = (
        tmp_path / "commands.json"
    )

    first_store = NativeWorkerCommandStore(
        state_path
    )

    command = _command(
        request_id="req-a5-065",
    )

    first_store.enqueue(
        command
    )
    first_store.claim_next(
        command.worker_id
    )

    restarted_store = NativeWorkerCommandStore(
        state_path
    )

    assert restarted_store.get(
        command.request_id
    ).status == "interrupted"

    payload = json.loads(
        state_path.read_text(
            encoding="utf-8"
        )
    )

    persisted = payload[
        "commands"
    ][0]

    assert persisted["status"] == "interrupted"


from datetime import (
    datetime,
    timezone,
)

from backend.native_worker import (
    NativeWorkerIdentity,
    NativeWorkerInventory,
    NativeWorkerRuntimeCapability,
    NativeWorkerRuntimeState,
)
from backend.native_worker_protocol import (
    NativeWorkerRegistration,
)
from backend.native_worker_registry import (
    NativeWorkerRegistryService,
    NativeWorkerStore,
)
from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.native_worker_router import (
    get_native_worker_transport_service,
    router as native_worker_router,
)

from backend.native_worker_transport import (
    NATIVE_WORKER_TOKEN_ENV,
    NativeWorkerAuthenticationError,
    NativeWorkerTransportError,
    NativeWorkerTransportService,
)


A5_SERVICE_TIME = datetime(
    2026,
    8,
    17,
    12,
    0,
    0,
    tzinfo=timezone.utc,
)


def _a5_clock():
    return A5_SERVICE_TIME


def _a5_inventory() -> NativeWorkerInventory:
    capability = NativeWorkerRuntimeCapability(
        runtime_id="llamacpp-metal-native",
        provider="apple",
        backend="metal",
        supported_model_formats=[
            "gguf",
        ],
    )

    runtime = NativeWorkerRuntimeState(
        capability=capability,
        status="ready",
        executable_path="/usr/local/bin/llama-server",
        version="v1",
    )

    return NativeWorkerInventory(
        identity=NativeWorkerIdentity(
            worker_id="mac-worker-01",
            platform="macos",
            architecture="arm64",
        ),
        runtimes=[
            runtime,
        ],
    )


def _a5_transport_service(
    tmp_path,
) -> NativeWorkerTransportService:
    registry = NativeWorkerRegistryService(
        store=NativeWorkerStore(
            tmp_path / "native_workers.json"
        ),
        clock=_a5_clock,
    )

    return NativeWorkerTransportService(
        registry=registry,
        command_store=NativeWorkerCommandStore(
            tmp_path / "native_worker_commands.json"
        ),
    )


def test_transport_authenticated_enqueue_for_registered_worker(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _a5_transport_service(
        tmp_path
    )

    inventory = _a5_inventory()

    registration = NativeWorkerRegistration(
        request_id="registration-a5-001",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    service.register(
        authorization="Bearer secret-token",
        registration=registration,
    )

    command = _command(
        request_id="req-a5-070",
        worker_id="mac-worker-01",
    )

    record = service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )

    assert record.command == command
    assert record.status == "queued"


def test_transport_enqueue_rejects_unregistered_worker(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _a5_transport_service(
        tmp_path
    )

    command = _command(
        request_id="req-a5-071",
        worker_id="worker-missing",
    )

    try:
        service.enqueue_command(
            authorization="Bearer secret-token",
            command=command,
        )
    except NativeWorkerTransportError:
        pass
    else:
        raise AssertionError(
            "unregistered worker accepted command"
        )

    try:
        service.command_store.get(
            command.request_id
        )
    except NativeWorkerCommandQueueError:
        pass
    else:
        raise AssertionError(
            "rejected command mutated queue state"
        )


def test_transport_online_worker_can_claim_command(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _a5_transport_service(
        tmp_path
    )

    inventory = _a5_inventory()

    registration = NativeWorkerRegistration(
        request_id="registration-a5-002",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    service.register(
        authorization="Bearer secret-token",
        registration=registration,
    )

    command = _command(
        request_id="req-a5-072",
        worker_id="mac-worker-01",
    )

    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )

    claimed = service.claim_command(
        authorization="Bearer secret-token",
        worker_id="mac-worker-01",
    )

    assert claimed is not None
    assert claimed.command == command
    assert claimed.status == "delivered"
    assert claimed.delivery_count == 1


def test_transport_stale_worker_cannot_claim_command(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    now = [
        A5_SERVICE_TIME
    ]

    registry = NativeWorkerRegistryService(
        store=NativeWorkerStore(
            tmp_path / "native_workers.json"
        ),
        clock=lambda: now[0],
    )

    service = NativeWorkerTransportService(
        registry=registry,
        command_store=NativeWorkerCommandStore(
            tmp_path / "native_worker_commands.json"
        ),
    )

    inventory = _a5_inventory()

    registration = NativeWorkerRegistration(
        request_id="registration-a5-003",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    service.register(
        authorization="Bearer secret-token",
        registration=registration,
    )

    command = _command(
        request_id="req-a5-073",
        worker_id="mac-worker-01",
    )

    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )

    now[0] = A5_SERVICE_TIME.replace(
        second=16
    )

    try:
        service.claim_command(
            authorization="Bearer secret-token",
            worker_id="mac-worker-01",
        )
    except NativeWorkerTransportError:
        pass
    else:
        raise AssertionError(
            "stale worker claimed command"
        )

    assert service.command_store.get(
        command.request_id
    ).status == "queued"


def test_transport_offline_worker_cannot_claim_command(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    now = [
        A5_SERVICE_TIME
    ]

    registry = NativeWorkerRegistryService(
        store=NativeWorkerStore(
            tmp_path / "native_workers.json"
        ),
        clock=lambda: now[0],
    )

    service = NativeWorkerTransportService(
        registry=registry,
        command_store=NativeWorkerCommandStore(
            tmp_path / "native_worker_commands.json"
        ),
    )

    inventory = _a5_inventory()

    registration = NativeWorkerRegistration(
        request_id="registration-a5-004",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    service.register(
        authorization="Bearer secret-token",
        registration=registration,
    )

    command = _command(
        request_id="req-a5-074",
        worker_id="mac-worker-01",
    )

    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )

    now[0] = A5_SERVICE_TIME.replace(
        minute=1,
        second=1,
    )

    try:
        service.claim_command(
            authorization="Bearer secret-token",
            worker_id="mac-worker-01",
        )
    except NativeWorkerTransportError:
        pass
    else:
        raise AssertionError(
            "offline worker claimed command"
        )

    assert service.command_store.get(
        command.request_id
    ).status == "queued"


def test_transport_offline_worker_can_submit_claimed_result(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    now = [
        A5_SERVICE_TIME
    ]

    registry = NativeWorkerRegistryService(
        store=NativeWorkerStore(
            tmp_path / "native_workers.json"
        ),
        clock=lambda: now[0],
    )

    service = NativeWorkerTransportService(
        registry=registry,
        command_store=NativeWorkerCommandStore(
            tmp_path / "native_worker_commands.json"
        ),
    )

    inventory = _a5_inventory()

    registration = NativeWorkerRegistration(
        request_id="registration-a5-005",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    service.register(
        authorization="Bearer secret-token",
        registration=registration,
    )

    command = _command(
        request_id="req-a5-075",
        worker_id="mac-worker-01",
    )

    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )

    claimed = service.claim_command(
        authorization="Bearer secret-token",
        worker_id="mac-worker-01",
    )

    assert claimed is not None
    assert claimed.status == "delivered"

    now[0] = A5_SERVICE_TIME.replace(
        minute=1,
        second=1,
    )

    accepted = NativeWorkerCommandResult(
        protocol_version="1",
        request_id=command.request_id,
        worker_id=command.worker_id,
        runtime_id=command.runtime_id,
        action=command.action,
        status="accepted",
        details={},
        error=None,
    )

    record = service.submit_command_result(
        authorization="Bearer secret-token",
        result=accepted,
    )

    assert record.status == "acknowledged"
    assert record.acknowledged_at is not None


def test_transport_wrong_token_cannot_enqueue(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _a5_transport_service(
        tmp_path
    )

    inventory = _a5_inventory()

    registration = NativeWorkerRegistration(
        request_id="registration-a5-006",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    service.register(
        authorization="Bearer secret-token",
        registration=registration,
    )

    command = _command(
        request_id="req-a5-076",
        worker_id="mac-worker-01",
    )

    try:
        service.enqueue_command(
            authorization="Bearer wrong-token",
            command=command,
        )
    except NativeWorkerAuthenticationError:
        pass
    else:
        raise AssertionError(
            "wrong-token enqueue was accepted"
        )

    try:
        service.command_store.get(
            command.request_id
        )
    except NativeWorkerCommandQueueError:
        pass
    else:
        raise AssertionError(
            "unauthorized enqueue mutated queue"
        )

def _a5_router_client(
    tmp_path,
):
    service = _a5_transport_service(
        tmp_path
    )

    app = FastAPI()

    app.dependency_overrides[
        get_native_worker_transport_service
    ] = lambda: service

    app.include_router(
        native_worker_router
    )

    return (
        TestClient(app),
        service,
    )

def test_http_worker_claim_returns_delivered_command(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, service = _a5_router_client(tmp_path)

    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-a5-http-001",
            worker_id="mac-worker-01",
            inventory=_a5_inventory(),
        ),
    )

    command = _command(
        request_id="req-a5-http-001",
        worker_id="mac-worker-01",
    )

    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )

    response = client.post(
        "/api/v1/native-workers/commands/mac-worker-01/claim",
        headers={"Authorization": "Bearer secret-token"},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "delivered"
    assert response.json()["command"]["request_id"] == command.request_id

def test_http_worker_result_acknowledges_command(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, service = _a5_router_client(tmp_path)

    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-a5-http-002",
            worker_id="mac-worker-01",
            inventory=_a5_inventory(),
        ),
    )

    command = _command(
        request_id="req-a5-http-002",
        worker_id="mac-worker-01",
    )

    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )

    service.claim_command(
        authorization="Bearer secret-token",
        worker_id="mac-worker-01",
    )

    response = client.post(
        "/api/v1/native-workers/commands/result",
        headers={"Authorization": "Bearer secret-token"},
        json={
            "protocol_version": "1",
            "request_id": command.request_id,
            "worker_id": command.worker_id,
            "runtime_id": command.runtime_id,
            "action": command.action,
            "status": "accepted",
            "details": {},
            "error": None,
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == "acknowledged"
    assert response.json()["command"]["request_id"] == command.request_id

def test_http_unknown_command_result_returns_404(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(NATIVE_WORKER_TOKEN_ENV, "secret-token")
    client, service = _a5_router_client(tmp_path)
    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-a5-http-003",
            worker_id="mac-worker-01",
            inventory=_a5_inventory(),
        ),
    )
    response = client.post(
        "/api/v1/native-workers/commands/result",
        headers={"Authorization": "Bearer secret-token"},
        json={
            "protocol_version": "1",
            "request_id": "req-a5-http-missing",
            "worker_id": "mac-worker-01",
            "runtime_id": "llamacpp-metal-native",
            "action": "inspect",
            "status": "accepted",
            "details": {},
            "error": None,
        },
    )
    assert response.status_code == 404

def test_http_result_correlation_mismatch_returns_409(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(NATIVE_WORKER_TOKEN_ENV, "secret-token")
    client, service = _a5_router_client(tmp_path)
    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-a5-http-004",
            worker_id="mac-worker-01",
            inventory=_a5_inventory(),
        ),
    )
    command = _command(
        request_id="req-a5-http-004",
        worker_id="mac-worker-01",
    )
    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )
    service.claim_command(
        authorization="Bearer secret-token",
        worker_id="mac-worker-01",
    )
    response = client.post(
        "/api/v1/native-workers/commands/result",
        headers={"Authorization": "Bearer secret-token"},
        json={
            "protocol_version": "1",
            "request_id": command.request_id,
            "worker_id": command.worker_id,
            "runtime_id": "wrong-runtime",
            "action": command.action,
            "status": "accepted",
            "details": {},
            "error": None,
        },
    )
    assert response.status_code == 409
    assert service.command_store.get(command.request_id).status == "delivered"

def test_http_stale_worker_claim_returns_409(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(NATIVE_WORKER_TOKEN_ENV, "secret-token")
    now = [A5_SERVICE_TIME]
    registry = NativeWorkerRegistryService(
        store=NativeWorkerStore(tmp_path / "native_workers.json"),
        clock=lambda: now[0],
    )
    service = NativeWorkerTransportService(
        registry=registry,
        command_store=NativeWorkerCommandStore(
            tmp_path / "native_worker_commands.json"
        ),
    )
    app = FastAPI()
    app.dependency_overrides[
        get_native_worker_transport_service
    ] = lambda: service
    app.include_router(native_worker_router)
    client = TestClient(app)
    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-a5-http-005",
            worker_id="mac-worker-01",
            inventory=_a5_inventory(),
        ),
    )
    command = _command(
        request_id="req-a5-http-005",
        worker_id="mac-worker-01",
    )
    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )
    now[0] = A5_SERVICE_TIME.replace(second=16)
    response = client.post(
        "/api/v1/native-workers/commands/mac-worker-01/claim",
        headers={"Authorization": "Bearer secret-token"},
    )
    assert response.status_code == 409
    assert service.command_store.get(command.request_id).status == "queued"

def test_http_worker_result_completes_acknowledged_command(
    tmp_path,
    monkeypatch,
) -> None:
    monkeypatch.setenv(NATIVE_WORKER_TOKEN_ENV, "secret-token")
    client, service = _a5_router_client(tmp_path)
    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-a5-http-006",
            worker_id="mac-worker-01",
            inventory=_a5_inventory(),
        ),
    )
    command = _command(
        request_id="req-a5-http-006",
        worker_id="mac-worker-01",
    )
    service.enqueue_command(
        authorization="Bearer secret-token",
        command=command,
    )
    service.claim_command(
        authorization="Bearer secret-token",
        worker_id="mac-worker-01",
    )
    accepted = {
        "protocol_version": "1",
        "request_id": command.request_id,
        "worker_id": command.worker_id,
        "runtime_id": command.runtime_id,
        "action": command.action,
        "status": "accepted",
        "details": {},
        "error": None,
    }
    response = client.post(
        "/api/v1/native-workers/commands/result",
        headers={"Authorization": "Bearer secret-token"},
        json=accepted,
    )
    assert response.status_code == 200
    assert response.json()["status"] == "acknowledged"
    completed = dict(accepted)
    completed["status"] = "completed"
    completed["details"] = {"message": "done"}
    response = client.post(
        "/api/v1/native-workers/commands/result",
        headers={"Authorization": "Bearer secret-token"},
        json=completed,
    )
    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["result"]["status"] == "completed"
