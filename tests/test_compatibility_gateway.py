from __future__ import annotations

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

import backend.compatibility.router as api
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


def build_client(
    tmp_path,
    monkeypatch,
):
    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "instances.json"
        )
    )

    monkeypatch.setattr(
        api,
        "_instance_service",
        service,
    )

    app = FastAPI()
    app.include_router(api.router)

    return TestClient(app), service


def create_running_instance(
    service: RuntimeInstanceService,
    *,
    model_name: str = "test-model",
    port: int = 8091,
):
    instance = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path=(
                f"/models/{model_name}.gguf"
            ),
            model_name=model_name,
            host_port=port,
            gpu_devices=[
                "GPU-primary",
                "GPU-secondary",
            ],
            tensor_split=[
                0.6,
                0.4,
            ],
        )
    )

    return service.mark_running(
        instance.instance_id,
        container_id=f"container-{port}",
        image="llamacpp-test",
        image_id=f"sha256:{port}",
    )


def test_models_lists_running_instances(
    tmp_path,
    monkeypatch,
) -> None:
    client, service = build_client(
        tmp_path,
        monkeypatch,
    )

    create_running_instance(
        service
    )

    response = client.get(
        "/v1/models"
    )

    assert response.status_code == 200

    payload = response.json()

    assert payload["object"] == "list"
    assert len(payload["data"]) == 1
    assert payload["data"][0]["id"] == (
        "test-model"
    )


def test_created_instance_is_not_advertised(
    tmp_path,
    monkeypatch,
) -> None:
    client, service = build_client(
        tmp_path,
        monkeypatch,
    )

    service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/offline.gguf",
            model_name="offline",
            host_port=8092,
        )
    )

    response = client.get(
        "/v1/models"
    )

    assert response.status_code == 200
    assert response.json()["data"] == []


def test_chat_routes_to_selected_instance(
    tmp_path,
    monkeypatch,
) -> None:
    client, service = build_client(
        tmp_path,
        monkeypatch,
    )

    instance = create_running_instance(
        service
    )

    captured = {}

    async def fake_forward_request(
        *,
        instance,
        endpoint,
        payload,
        public_model_id,
    ):
        captured["instance_id"] = (
            instance.instance_id
        )
        captured["endpoint"] = endpoint
        captured["payload"] = payload

        return JSONResponse(
            {
                "id": "chatcmpl-test",
                "object": "chat.completion",
                "model": public_model_id,
                "choices": [],
            }
        )

    monkeypatch.setattr(
        api,
        "_forward_request",
        fake_forward_request,
    )

    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [
                {
                    "role": "user",
                    "content": "Hello",
                }
            ],
        },
    )

    assert response.status_code == 200
    assert captured["instance_id"] == (
        instance.instance_id
    )
    assert captured["endpoint"] == (
        "/v1/chat/completions"
    )
    assert response.json()["model"] == (
        "test-model"
    )


def test_duplicate_names_receive_unique_ids(
    tmp_path,
    monkeypatch,
) -> None:
    client, service = build_client(
        tmp_path,
        monkeypatch,
    )

    create_running_instance(
        service,
        model_name="duplicate",
        port=8091,
    )

    create_running_instance(
        service,
        model_name="duplicate",
        port=8092,
    )

    response = client.get(
        "/v1/models"
    )

    ids = [
        model["id"]
        for model in response.json()["data"]
    ]

    assert len(ids) == 2
    assert len(set(ids)) == 2
    assert all(
        model_id.startswith(
            "duplicate--"
        )
        for model_id in ids
    )


def test_optional_api_key_authentication(
    tmp_path,
    monkeypatch,
) -> None:
    client, service = build_client(
        tmp_path,
        monkeypatch,
    )

    create_running_instance(
        service
    )

    monkeypatch.setenv(
        "MGAI_API_KEY",
        "secret-test-key",
    )

    unauthorized = client.get(
        "/v1/models"
    )

    assert unauthorized.status_code == 401

    authorized = client.get(
        "/v1/models",
        headers={
            "Authorization": (
                "Bearer secret-test-key"
            ),
        },
    )

    assert authorized.status_code == 200
