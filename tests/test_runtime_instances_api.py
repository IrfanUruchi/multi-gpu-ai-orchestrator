from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.runtime_instances.router as api
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
    RuntimeInstanceHealth,
    RuntimeInstanceStatus,
    RuntimeInstanceUpdate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


class FakeLifecycleService:
    def __init__(
        self,
        instance_service: RuntimeInstanceService,
    ) -> None:
        self.instance_service = instance_service
        self.provision_count = 0

    def provision_and_start(
        self,
        instance_id: str,
        *,
        spec,
    ):
        self.provision_count += 1

        return self.instance_service.mark_running(
            instance_id,
            container_id="container-api-test",
            image=spec.image,
            image_id="sha256:api-test",
        )

    def stop_instance(
        self,
        instance_id: str,
        *,
        timeout_seconds: int = 20,
    ):
        return self.instance_service.mark_stopped(
            instance_id
        )

    def restart_instance(
        self,
        instance_id: str,
        *,
        timeout_seconds: int = 20,
    ):
        return self.instance_service.mark_running(
            instance_id,
            container_id="container-api-test",
            image=(
                "ghcr.io/ggml-org/"
                "llama.cpp:server-cuda"
            ),
            image_id="sha256:api-test",
        )

    def reconcile_instance(
        self,
        instance_id: str,
    ):
        return self.instance_service.require_instance(
            instance_id
        )

    def get_logs(
        self,
        instance_id: str,
        *,
        tail: int = 200,
    ) -> str:
        self.instance_service.require_instance(
            instance_id
        )

        return f"api logs tail={tail}"

    def remove_container(
        self,
        instance_id: str,
    ):
        return self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                container_id=None,
                status=RuntimeInstanceStatus.STOPPED,
                health=RuntimeInstanceHealth.UNKNOWN,
            ),
        )


class FakeExecutionBarrier:
    def __init__(
        self,
        lifecycle: FakeLifecycleService,
    ) -> None:
        self.lifecycle = lifecycle
        self.execute_count = 0
        self.last_preparation = None

    def execute(
        self,
        preparation,
    ):
        self.execute_count += 1

        self.last_preparation = (
            preparation
        )

        return (
            self.lifecycle
            .provision_and_start(
                preparation.instance_id,
                spec=preparation.spec,
            )
        )


def build_client(
    tmp_path,
    monkeypatch,
):
    instance_service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "instances.json"
        )
    )

    lifecycle = FakeLifecycleService(
        instance_service
    )

    launch_gate = (
        api.RuntimeInstanceLaunchGate(
            instance_service=(
                instance_service
            ),
        )
    )

    execution_barrier = (
        FakeExecutionBarrier(
            lifecycle
        )
    )

    lifecycle.execution_barrier = (
        execution_barrier
    )

    monkeypatch.setattr(
        api,
        "_instance_service",
        instance_service,
    )

    monkeypatch.setattr(
        api,
        "_lifecycle_service",
        lifecycle,
    )

    monkeypatch.setattr(
        api,
        "_launch_gate",
        launch_gate,
    )

    monkeypatch.setattr(
        api,
        "_execution_barrier",
        execution_barrier,
    )

    app = FastAPI()
    app.include_router(api.router)

    return (
        TestClient(app),
        instance_service,
        lifecycle,
    )


def create_payload(
    *,
    port: int = 8090,
) -> dict:
    return {
        "runtime_id": "llamacpp-cuda",
        "model_path": "/models/test.gguf",
        "model_name": "test-model",
        "host_port": port,
        "gpu_devices": [
            "GPU-5060",
            "GPU-3050",
        ],
        "tensor_split": [
            0.6,
            0.4,
        ],
    }


def create_instance(
    client: TestClient,
) -> dict:
    response = client.post(
        "/api/v1/runtime-instances",
        json=create_payload(),
    )

    assert response.status_code == 201

    return response.json()


def test_create_and_list_instances(
    tmp_path,
    monkeypatch,
) -> None:
    client, _, _ = build_client(
        tmp_path,
        monkeypatch,
    )

    created = create_instance(client)

    response = client.get(
        "/api/v1/runtime-instances"
    )

    assert response.status_code == 200
    assert response.json()["count"] == 1
    assert (
        response.json()["instances"][0]
        ["instance_id"]
        == created["instance_id"]
    )


def test_get_instance(
    tmp_path,
    monkeypatch,
) -> None:
    client, _, _ = build_client(
        tmp_path,
        monkeypatch,
    )

    created = create_instance(client)

    response = client.get(
        "/api/v1/runtime-instances/"
        f"{created['instance_id']}"
    )

    assert response.status_code == 200
    assert response.json()["model_name"] == (
        "test-model"
    )


def test_unknown_instance_returns_404(
    tmp_path,
    monkeypatch,
) -> None:
    client, _, _ = build_client(
        tmp_path,
        monkeypatch,
    )

    response = client.get(
        "/api/v1/runtime-instances/"
        "inst_missing"
    )

    assert response.status_code == 404


def test_start_automatically_provisions(
    tmp_path,
    monkeypatch,
) -> None:
    client, _, lifecycle = build_client(
        tmp_path,
        monkeypatch,
    )

    created = create_instance(client)

    models = tmp_path / "models"
    models.mkdir()

    response = client.post(
        "/api/v1/runtime-instances/"
        f"{created['instance_id']}/start",
        json={
            "host_models_directory": str(
                models
            ),
            "container_model_path": (
                "/models/test.gguf"
            ),
            "context_size": 8192,
            "parallel": 1,
        },
    )

    assert response.status_code == 200
    assert response.json()["status"] == (
        "running"
    )
    assert lifecycle.provision_count == 1

    assert (
        lifecycle
        .execution_barrier
        .execute_count
        == 1
    )

    preparation = (
        lifecycle
        .execution_barrier
        .last_preparation
    )

    assert preparation is not None

    assert (
        preparation.mode
        == "legacy_provision"
    )

    assert (
        preparation.runtime_id
        == "llamacpp-cuda"
    )


def test_stop_instance(
    tmp_path,
    monkeypatch,
) -> None:
    client, service, _ = build_client(
        tmp_path,
        monkeypatch,
    )

    created = create_instance(client)

    service.mark_running(
        created["instance_id"],
        container_id="container-test",
    )

    response = client.post(
        "/api/v1/runtime-instances/"
        f"{created['instance_id']}/stop"
    )

    assert response.status_code == 200
    assert response.json()["status"] == (
        "stopped"
    )


def test_restart_instance(
    tmp_path,
    monkeypatch,
) -> None:
    client, service, _ = build_client(
        tmp_path,
        monkeypatch,
    )

    created = create_instance(client)

    service.mark_stopped(
        created["instance_id"]
    )

    response = client.post(
        "/api/v1/runtime-instances/"
        f"{created['instance_id']}/restart"
    )

    assert response.status_code == 200
    assert response.json()["status"] == (
        "running"
    )


def test_instance_logs(
    tmp_path,
    monkeypatch,
) -> None:
    client, _, _ = build_client(
        tmp_path,
        monkeypatch,
    )

    created = create_instance(client)

    response = client.get(
        "/api/v1/runtime-instances/"
        f"{created['instance_id']}/logs"
        "?tail=50"
    )

    assert response.status_code == 200
    assert response.json()["logs"] == (
        "api logs tail=50"
    )


def test_remove_container_then_delete_record(
    tmp_path,
    monkeypatch,
) -> None:
    client, service, _ = build_client(
        tmp_path,
        monkeypatch,
    )

    created = create_instance(client)

    service.mark_running(
        created["instance_id"],
        container_id="container-test",
    )

    remove_response = client.delete(
        "/api/v1/runtime-instances/"
        f"{created['instance_id']}/container"
    )

    assert remove_response.status_code == 200
    assert (
        remove_response.json()["container_id"]
        is None
    )

    delete_response = client.delete(
        "/api/v1/runtime-instances/"
        f"{created['instance_id']}"
    )

    assert delete_response.status_code == 200

    get_response = client.get(
        "/api/v1/runtime-instances/"
        f"{created['instance_id']}"
    )

    assert get_response.status_code == 404
