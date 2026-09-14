from __future__ import annotations

import json

from concurrent.futures import (
    ThreadPoolExecutor,
)

import pytest

from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
    RuntimeInstanceHealth,
    RuntimeInstanceStatus,
    RuntimeInstanceUpdate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceConflictError,
    RuntimeInstanceNotFoundError,
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


def build_service(
    tmp_path,
) -> RuntimeInstanceService:
    store = RuntimeInstanceStore(
        tmp_path / "runtime_instances.json"
    )

    return RuntimeInstanceService(
        store=store
    )


def create_request(
    *,
    port: int = 8080,
) -> RuntimeInstanceCreate:
    return RuntimeInstanceCreate(
        runtime_id="llamacpp-cuda",
        model_path=(
            "/models/"
            "claude2-alpaca-13b.Q4_K_S.gguf"
        ),
        host_port=port,
        gpu_devices=[
            "GPU-5060",
            "GPU-3050",
        ],
        tensor_split=[
            0.6,
            0.4,
        ],
        planner_id=(
            "heterogeneous-balanced-v1"
        ),
    )


def test_create_instance_persists_record(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    instance = service.create_instance(
        create_request()
    )

    assert instance.instance_id.startswith(
        "inst_"
    )
    assert instance.model_name == (
        "claude2-alpaca-13b.Q4_K_S"
    )
    assert instance.container_name.startswith(
        "mgai-claude2-alpaca-13b"
    )
    assert instance.status == (
        RuntimeInstanceStatus.CREATED
    )

    persisted = service.get_instance(
        instance.instance_id
    )

    assert persisted == instance


def test_store_writes_valid_json(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    service.create_instance(
        create_request()
    )

    path = (
        tmp_path
        / "runtime_instances.json"
    )

    payload = json.loads(
        path.read_text(encoding="utf-8")
    )

    assert isinstance(payload, list)
    assert len(payload) == 1


def test_store_objects_for_same_path_share_lock(
    tmp_path,
) -> None:
    path = (
        tmp_path
        / "runtime_instances.json"
    )

    first = RuntimeInstanceStore(
        path
    )

    second = RuntimeInstanceStore(
        path
    )

    assert first._lock is second._lock


def test_independent_stores_preserve_concurrent_writes(
    tmp_path,
) -> None:
    path = (
        tmp_path
        / "runtime_instances.json"
    )

    first_service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            path
        )
    )

    second_service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            path
        )
    )

    services = [
        first_service,
        second_service,
    ]

    def create(
        index: int,
    ) -> str:
        service = services[
            index % len(services)
        ]

        instance = service.create_instance(
            create_request(
                port=9000 + index
            )
        )

        return instance.instance_id

    count = 40

    with ThreadPoolExecutor(
        max_workers=8
    ) as executor:
        instance_ids = list(
            executor.map(
                create,
                range(count),
            )
        )

    reloaded = RuntimeInstanceStore(
        path
    ).list_instances()

    assert len(reloaded) == count

    persisted_ids = {
        instance.instance_id
        for instance in reloaded
    }

    assert persisted_ids == set(
        instance_ids
    )


def test_list_instances_returns_count(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    service.create_instance(
        create_request(port=8080)
    )

    service.create_instance(
        create_request(port=8081)
    )

    response = service.list_instances()

    assert response.count == 2
    assert len(response.instances) == 2


def test_duplicate_active_port_is_rejected(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    service.create_instance(
        create_request(port=8080)
    )

    with pytest.raises(
        RuntimeInstanceConflictError
    ):
        service.create_instance(
            create_request(port=8080)
        )


def test_stopped_instance_releases_port(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    first = service.create_instance(
        create_request(port=8080)
    )

    service.mark_stopped(
        first.instance_id
    )

    second = service.create_instance(
        create_request(port=8080)
    )

    assert second.host_port == 8080


def test_instance_status_transitions(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    instance = service.create_instance(
        create_request()
    )

    starting = service.mark_starting(
        instance.instance_id
    )

    assert starting.status == (
        RuntimeInstanceStatus.STARTING
    )
    assert starting.health == (
        RuntimeInstanceHealth.STARTING
    )

    running = service.mark_running(
        instance.instance_id,
        container_id="abc123",
        image=(
            "ghcr.io/ggml-org/"
            "llama.cpp:server-cuda"
        ),
        image_id="sha256:test",
    )

    assert running.status == (
        RuntimeInstanceStatus.RUNNING
    )
    assert running.health == (
        RuntimeInstanceHealth.HEALTHY
    )
    assert running.container_id == "abc123"
    assert running.started_at is not None

    stopped = service.mark_stopped(
        instance.instance_id
    )

    assert stopped.status == (
        RuntimeInstanceStatus.STOPPED
    )
    assert stopped.stopped_at is not None


def test_running_instance_cannot_be_deleted(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    instance = service.create_instance(
        create_request()
    )

    service.mark_running(
        instance.instance_id,
        container_id="abc123",
    )

    with pytest.raises(
        RuntimeInstanceConflictError
    ):
        service.delete_instance(
            instance.instance_id
        )


def test_stopped_instance_can_be_deleted(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    instance = service.create_instance(
        create_request()
    )

    service.mark_stopped(
        instance.instance_id
    )

    deleted = service.delete_instance(
        instance.instance_id
    )

    assert deleted.instance_id == (
        instance.instance_id
    )
    assert service.get_instance(
        instance.instance_id
    ) is None


def test_update_instance_port(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    instance = service.create_instance(
        create_request(port=8080)
    )

    updated = service.update_instance(
        instance.instance_id,
        RuntimeInstanceUpdate(
            host_port=9090
        ),
    )

    assert updated.host_port == 9090
    assert (
        updated.updated_at
        >= instance.updated_at
    )


def test_unknown_instance_raises(
    tmp_path,
) -> None:
    service = build_service(tmp_path)

    with pytest.raises(
        RuntimeInstanceNotFoundError
    ):
        service.require_instance(
            "inst_missing"
        )
