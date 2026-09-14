from __future__ import annotations

import pytest

from backend.native_worker_commands import NativeWorkerCommandStore

from backend.native_worker_transport import (
    NATIVE_WORKER_TOKEN_ENV,
    NativeWorkerAuthenticationError,
    NativeWorkerTransportConfigurationError,
    authenticate_native_worker,
    configured_native_worker_token,
)


def test_configured_token_fails_closed_when_unset(
    monkeypatch,
):
    monkeypatch.delenv(
        NATIVE_WORKER_TOKEN_ENV,
        raising=False,
    )

    with pytest.raises(
        NativeWorkerTransportConfigurationError,
        match="is not configured",
    ):
        configured_native_worker_token()


def test_auth_rejects_missing_header(
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
        match="header is required",
    ):
        authenticate_native_worker(
            None
        )


def test_auth_rejects_non_bearer_scheme(
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
        match="must use Bearer",
    ):
        authenticate_native_worker(
            "Basic secret-token"
        )


def test_auth_rejects_empty_bearer_token(
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
        match="must not be empty",
    ):
        authenticate_native_worker(
            "Bearer "
        )


def test_auth_rejects_wrong_token(
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
        match="authentication failed",
    ):
        authenticate_native_worker(
            "Bearer wrong-token"
        )


def test_auth_accepts_correct_token(
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    assert (
        authenticate_native_worker(
            "Bearer secret-token"
        )
        is None
    )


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
    NativeWorkerHeartbeat,
    NativeWorkerRegistration,
)

from backend.native_worker_registry import (
    NativeWorkerRegistryService,
    NativeWorkerStore,
)

from backend.native_worker_transport import (
    NativeWorkerTransportService,
)


SERVICE_TIME = datetime(
    2026,
    8,
    17,
    12,
    0,
    0,
    tzinfo=timezone.utc,
)


def _service_clock():
    return SERVICE_TIME


def _transport_inventory():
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


def _transport_service(
    tmp_path,
):
    registry = NativeWorkerRegistryService(
        store=NativeWorkerStore(
            tmp_path / "native_workers.json"
        ),
        clock=_service_clock,
    )

    return NativeWorkerTransportService(
        registry=registry,
        command_store=NativeWorkerCommandStore(
            tmp_path / "native_worker_commands.json"
        ),
    )


def test_authenticated_registration_succeeds(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    inventory = _transport_inventory()

    registration = NativeWorkerRegistration(
        request_id="registration-001",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    state = service.register(
        authorization="Bearer secret-token",
        registration=registration,
    )

    assert state.record.identity.worker_id == (
        "mac-worker-01"
    )

    assert state.liveness == "online"


def test_authenticated_worker_state_read_succeeds(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    inventory = _transport_inventory()

    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-002",
            worker_id="mac-worker-01",
            inventory=inventory,
        ),
    )

    state = service.worker_state(
        authorization="Bearer secret-token",
        worker_id="mac-worker-01",
    )

    assert state.record.inventory == inventory
    assert state.liveness == "online"


def test_authenticated_heartbeat_succeeds(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    inventory = _transport_inventory()

    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-003",
            worker_id="mac-worker-01",
            inventory=inventory,
        ),
    )

    heartbeat = NativeWorkerHeartbeat(
        request_id="heartbeat-001",
        worker_id="mac-worker-01",
        sequence=0,
        inventory=inventory,
    )

    state = service.heartbeat(
        authorization="Bearer secret-token",
        heartbeat=heartbeat,
    )

    assert state.record.last_sequence == 0
    assert state.liveness == "online"


def test_unauthenticated_registration_cannot_mutate_registry(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    inventory = _transport_inventory()

    with pytest.raises(
        NativeWorkerAuthenticationError,
    ):
        service.register(
            authorization="Bearer wrong-token",
            registration=NativeWorkerRegistration(
                request_id="registration-004",
                worker_id="mac-worker-01",
                inventory=inventory,
            ),
        )

    assert (
        service.registry.get_worker(
            "mac-worker-01"
        )
        is None
    )


def test_unauthenticated_heartbeat_cannot_mutate_state(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    inventory = _transport_inventory()

    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-005",
            worker_id="mac-worker-01",
            inventory=inventory,
        ),
    )

    heartbeat = NativeWorkerHeartbeat(
        request_id="heartbeat-002",
        worker_id="mac-worker-01",
        sequence=0,
        inventory=inventory,
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
    ):
        service.heartbeat(
            authorization="Bearer wrong-token",
            heartbeat=heartbeat,
        )

    record = service.registry.get_worker(
        "mac-worker-01"
    )

    assert record is not None
    assert record.last_sequence is None


def test_unauthenticated_worker_state_read_is_rejected(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
    ):
        service.worker_state(
            authorization=None,
            worker_id="mac-worker-01",
        )


def test_authenticated_unknown_worker_state_fails_cleanly(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    from backend.native_worker_transport import (
        NativeWorkerTransportError,
    )

    with pytest.raises(
        NativeWorkerTransportError,
        match="not registered",
    ):
        service.worker_state(
            authorization="Bearer secret-token",
            worker_id="missing-worker",
        )


def test_unauthenticated_heartbeat_cannot_mutate_state(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    inventory = _transport_inventory()

    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-005",
            worker_id="mac-worker-01",
            inventory=inventory,
        ),
    )

    heartbeat = NativeWorkerHeartbeat(
        request_id="heartbeat-002",
        worker_id="mac-worker-01",
        sequence=0,
        inventory=inventory,
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
    ):
        service.heartbeat(
            authorization="Bearer wrong-token",
            heartbeat=heartbeat,
        )

    record = service.registry.get_worker(
        "mac-worker-01"
    )

    assert record is not None
    assert record.last_sequence is None


def test_unauthenticated_worker_state_read_is_rejected(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
    ):
        service.worker_state(
            authorization=None,
            worker_id="mac-worker-01",
        )


def test_authenticated_unknown_worker_state_fails_cleanly(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    from backend.native_worker_transport import (
        NativeWorkerTransportError,
    )

    with pytest.raises(
        NativeWorkerTransportError,
        match="not registered",
    ):
        service.worker_state(
            authorization="Bearer secret-token",
            worker_id="missing-worker",
        )


def test_unauthenticated_heartbeat_cannot_mutate_state(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    inventory = _transport_inventory()

    service.register(
        authorization="Bearer secret-token",
        registration=NativeWorkerRegistration(
            request_id="registration-005",
            worker_id="mac-worker-01",
            inventory=inventory,
        ),
    )

    heartbeat = NativeWorkerHeartbeat(
        request_id="heartbeat-002",
        worker_id="mac-worker-01",
        sequence=0,
        inventory=inventory,
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
    ):
        service.heartbeat(
            authorization="Bearer wrong-token",
            heartbeat=heartbeat,
        )

    record = service.registry.get_worker(
        "mac-worker-01"
    )

    assert record is not None
    assert record.last_sequence is None


def test_unauthenticated_worker_state_read_is_rejected(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    with pytest.raises(
        NativeWorkerAuthenticationError,
    ):
        service.worker_state(
            authorization=None,
            worker_id="mac-worker-01",
        )


def test_authenticated_unknown_worker_state_fails_cleanly(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    service = _transport_service(
        tmp_path
    )

    from backend.native_worker_transport import (
        NativeWorkerTransportError,
    )

    with pytest.raises(
        NativeWorkerTransportError,
        match="not registered",
    ):
        service.worker_state(
            authorization="Bearer secret-token",
            worker_id="missing-worker",
        )


from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.native_worker_router import (
    get_native_worker_transport_service,
    router as native_worker_router,
)


def _router_client(
    tmp_path,
):
    service = _transport_service(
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


def test_http_register_authenticated_returns_200(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, _service = _router_client(
        tmp_path
    )

    inventory = _transport_inventory()

    registration = NativeWorkerRegistration(
        request_id="http-registration-001",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/register",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
        json=registration.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 200

    payload = response.json()

    assert (
        payload["record"]["identity"]["worker_id"]
        == "mac-worker-01"
    )

    assert payload["liveness"] == "online"


def test_http_register_missing_auth_returns_401(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, _service = _router_client(
        tmp_path
    )

    inventory = _transport_inventory()

    registration = NativeWorkerRegistration(
        request_id="http-registration-002",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/register",
        json=registration.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 401

    assert (
        response.headers["www-authenticate"]
        == "Bearer"
    )


def test_http_register_unconfigured_token_returns_503(
    tmp_path,
    monkeypatch,
):
    monkeypatch.delenv(
        NATIVE_WORKER_TOKEN_ENV,
        raising=False,
    )

    client, _service = _router_client(
        tmp_path
    )

    inventory = _transport_inventory()

    registration = NativeWorkerRegistration(
        request_id="http-registration-003",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/register",
        headers={
            "Authorization":
                "Bearer any-token",
        },
        json=registration.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 503

    assert (
        "not configured"
        in response.json()["detail"]
    )


def test_http_heartbeat_authenticated_returns_200(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, _service = _router_client(
        tmp_path
    )

    inventory = _transport_inventory()

    registration = NativeWorkerRegistration(
        request_id="http-registration-004",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    register_response = client.post(
        "/api/v1/native-workers/register",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
        json=registration.model_dump(
            mode="json"
        ),
    )

    assert register_response.status_code == 200

    heartbeat = NativeWorkerHeartbeat(
        request_id="http-heartbeat-001",
        worker_id="mac-worker-01",
        sequence=0,
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/heartbeat",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
        json=heartbeat.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 200

    payload = response.json()

    assert (
        payload["record"]["last_sequence"]
        == 0
    )

    assert payload["liveness"] == "online"


def test_http_heartbeat_unknown_worker_returns_404(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, _service = _router_client(
        tmp_path
    )

    inventory = _transport_inventory()

    heartbeat = NativeWorkerHeartbeat(
        request_id="http-heartbeat-002",
        worker_id="mac-worker-01",
        sequence=0,
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/heartbeat",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
        json=heartbeat.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 404

    assert (
        "unknown native worker"
        in response.json()["detail"]
    )


def test_http_heartbeat_replay_returns_409(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, _service = _router_client(
        tmp_path
    )

    inventory = _transport_inventory()

    registration = NativeWorkerRegistration(
        request_id="http-registration-005",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/register",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
        json=registration.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 200

    heartbeat = NativeWorkerHeartbeat(
        request_id="http-heartbeat-003",
        worker_id="mac-worker-01",
        sequence=5,
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/heartbeat",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
        json=heartbeat.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 200

    replay = NativeWorkerHeartbeat(
        request_id="http-heartbeat-004",
        worker_id="mac-worker-01",
        sequence=5,
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/heartbeat",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
        json=replay.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 409

    assert (
        "increase strictly"
        in response.json()["detail"]
    )


def test_http_worker_state_authenticated_returns_200(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, _service = _router_client(
        tmp_path
    )

    inventory = _transport_inventory()

    registration = NativeWorkerRegistration(
        request_id="http-registration-006",
        worker_id="mac-worker-01",
        inventory=inventory,
    )

    response = client.post(
        "/api/v1/native-workers/register",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
        json=registration.model_dump(
            mode="json"
        ),
    )

    assert response.status_code == 200

    response = client.get(
        "/api/v1/native-workers/mac-worker-01",
        headers={
            "Authorization":
                "Bearer secret-token",
        },
    )

    assert response.status_code == 200

    payload = response.json()

    assert (
        payload["record"]["identity"]["worker_id"]
        == "mac-worker-01"
    )

    assert payload["liveness"] == "online"


def test_http_worker_state_missing_auth_returns_401(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client, _service = _router_client(
        tmp_path
    )

    response = client.get(
        "/api/v1/native-workers/mac-worker-01"
    )

    assert response.status_code == 401

    assert (
        response.headers["www-authenticate"]
        == "Bearer"
    )


from backend.main import app as main_app


def test_main_app_mounts_native_worker_transport(
    monkeypatch,
):
    monkeypatch.setenv(
        NATIVE_WORKER_TOKEN_ENV,
        "secret-token",
    )

    client = TestClient(
        main_app
    )

    response = client.get(
        "/api/v1/native-workers/missing-worker"
    )

    assert response.status_code == 401

    assert (
        response.headers["www-authenticate"]
        == "Bearer"
    )
