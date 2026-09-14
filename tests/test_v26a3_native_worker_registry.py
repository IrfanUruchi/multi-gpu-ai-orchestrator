from __future__ import annotations

from datetime import (
    datetime,
    timedelta,
    timezone,
)

import pytest

from backend.native_worker import (
    NativeWorkerIdentity,
    NativeWorkerInventory,
    NativeWorkerRuntimeCapability,
    NativeWorkerRuntimeState,
)

BASE_TIME = datetime(
    2026,
    8,
    17,
    10,
    0,
    0,
    tzinfo=timezone.utc,
)

from backend.native_worker_protocol import (
    NativeWorkerHeartbeat,
    NativeWorkerRegistration,
)

from backend.native_worker_registry import (
    NativeWorkerHeartbeatSequenceError,
    NativeWorkerIdentityConflictError,
    NativeWorkerRegistryError,
    NativeWorkerRegistryService,
    NativeWorkerStore,
    NativeWorkerUnknownError,
)


class FakeClock:
    def __init__(
        self,
        value: datetime,
    ) -> None:
        self.value = value

    def __call__(
        self,
    ) -> datetime:
        return self.value


def _inventory(
    *,
    worker_id: str = "mac-worker-01",
    platform: str = "macos",
    architecture: str = "arm64",
    status: str = "ready",
    version: str = "v1",
) -> NativeWorkerInventory:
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
        status=status,
        executable_path="/usr/local/bin/llama-server",
        version=version,
    )

    return NativeWorkerInventory(
        identity=NativeWorkerIdentity(
            worker_id=worker_id,
            platform=platform,
            architecture=architecture,
        ),
        runtimes=[
            runtime,
        ],
    )


def _registration(
    inventory: NativeWorkerInventory | None = None,
) -> NativeWorkerRegistration:
    inventory = inventory or _inventory()

    return NativeWorkerRegistration(
        request_id="registration-001",
        worker_id=inventory.identity.worker_id,
        inventory=inventory,
    )


def _heartbeat(
    sequence: int,
    inventory: NativeWorkerInventory | None = None,
) -> NativeWorkerHeartbeat:
    inventory = inventory or _inventory()

    return NativeWorkerHeartbeat(
        request_id=f"heartbeat-{sequence}",
        worker_id=inventory.identity.worker_id,
        sequence=sequence,
        inventory=inventory,
    )


def _service(
    tmp_path,
    clock: FakeClock,
) -> NativeWorkerRegistryService:
    return NativeWorkerRegistryService(
        store=NativeWorkerStore(
            tmp_path / "native_workers.json"
        ),
        clock=clock,
        stale_after_seconds=15,
        offline_after_seconds=60,
    )


def test_first_registration_is_persisted(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    record = service.register(
        _registration()
    )

    assert record.identity.worker_id == (
        "mac-worker-01"
    )
    assert record.registered_at == BASE_TIME
    assert record.last_heartbeat_at == BASE_TIME
    assert record.last_sequence is None


def test_identical_registration_is_idempotent(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    first = service.register(
        _registration()
    )

    clock.value = (
        BASE_TIME
        + timedelta(seconds=10)
    )

    second = service.register(
        _registration()
    )

    assert second == first


def test_duplicate_registration_rejects_inventory_change(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    changed = _inventory(
        status="running",
        version="v2",
    )

    with pytest.raises(
        NativeWorkerIdentityConflictError,
        match="changed inventory",
    ):
        service.register(
            _registration(changed)
        )


def test_duplicate_registration_rejects_identity_change(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    changed = _inventory(
        platform="linux",
    )

    with pytest.raises(
        NativeWorkerIdentityConflictError,
        match="identity conflict",
    ):
        service.register(
            _registration(changed)
        )


def test_unknown_worker_heartbeat_fails_closed(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    with pytest.raises(
        NativeWorkerUnknownError,
        match="unknown native worker",
    ):
        service.heartbeat(
            _heartbeat(0)
        )


def test_first_heartbeat_sequence_zero_is_valid(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    clock.value += timedelta(
        seconds=1
    )

    record = service.heartbeat(
        _heartbeat(0)
    )

    assert record.last_sequence == 0
    assert record.last_heartbeat_at == (
        BASE_TIME
        + timedelta(seconds=1)
    )


def test_newer_heartbeat_refreshes_inventory(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    original = service.register(
        _registration()
    )

    clock.value += timedelta(
        seconds=2
    )

    changed = _inventory(
        status="running",
        version="v2",
    )

    record = service.heartbeat(
        _heartbeat(
            1,
            changed,
        )
    )

    assert record.registered_at == (
        original.registered_at
    )
    assert record.last_sequence == 1
    assert (
        record.inventory.runtimes[0].status
        == "running"
    )
    assert (
        record.inventory.runtimes[0].version
        == "v2"
    )


@pytest.mark.parametrize(
    "sequence",
    [
        5,
        4,
    ],
)
def test_heartbeat_sequence_must_increase_strictly(
    tmp_path,
    sequence,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    clock.value += timedelta(
        seconds=1
    )

    service.heartbeat(
        _heartbeat(5)
    )

    clock.value += timedelta(
        seconds=1
    )

    with pytest.raises(
        NativeWorkerHeartbeatSequenceError,
        match="increase strictly",
    ):
        service.heartbeat(
            _heartbeat(sequence)
        )


def test_heartbeat_rejects_platform_mutation(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    mutated = _inventory(
        platform="linux",
    )

    with pytest.raises(
        NativeWorkerIdentityConflictError,
        match="identity changed",
    ):
        service.heartbeat(
            _heartbeat(
                0,
                mutated,
            )
        )


def test_heartbeat_rejects_architecture_mutation(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    mutated = _inventory(
        architecture="x86_64",
    )

    with pytest.raises(
        NativeWorkerIdentityConflictError,
        match="identity changed",
    ):
        service.heartbeat(
            _heartbeat(
                0,
                mutated,
            )
        )


def test_store_round_trip_preserves_worker_record(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)

    path = (
        tmp_path
        / "native_workers.json"
    )

    first = NativeWorkerRegistryService(
        store=NativeWorkerStore(path),
        clock=clock,
    )

    first.register(
        _registration()
    )

    clock.value += timedelta(
        seconds=3
    )

    expected = first.heartbeat(
        _heartbeat(7)
    )

    second = NativeWorkerRegistryService(
        store=NativeWorkerStore(path),
        clock=clock,
    )

    observed = second.get_worker(
        "mac-worker-01"
    )

    assert observed == expected


def test_worker_is_online_inside_stale_window(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    assert service.liveness(
        "mac-worker-01",
        now=(
            BASE_TIME
            + timedelta(seconds=15)
        ),
    ) == "online"


def test_worker_is_stale_after_stale_window(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    assert service.liveness(
        "mac-worker-01",
        now=(
            BASE_TIME
            + timedelta(seconds=16)
        ),
    ) == "stale"


def test_worker_is_offline_after_offline_window(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    assert service.liveness(
        "mac-worker-01",
        now=(
            BASE_TIME
            + timedelta(seconds=61)
        ),
    ) == "offline"


def test_liveness_rejects_observation_before_last_heartbeat(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    with pytest.raises(
        NativeWorkerRegistryError,
        match="precedes last heartbeat",
    ):
        service.liveness(
            "mac-worker-01",
            now=(
                BASE_TIME
                - timedelta(seconds=1)
            ),
        )


def test_heartbeat_rejects_clock_regression(
    tmp_path,
):
    clock = FakeClock(BASE_TIME)
    service = _service(tmp_path, clock)

    service.register(
        _registration()
    )

    clock.value = (
        BASE_TIME
        + timedelta(seconds=5)
    )

    service.heartbeat(
        _heartbeat(0)
    )

    clock.value = (
        BASE_TIME
        + timedelta(seconds=4)
    )

    with pytest.raises(
        NativeWorkerRegistryError,
        match="clock moved backwards",
    ):
        service.heartbeat(
            _heartbeat(1)
        )
