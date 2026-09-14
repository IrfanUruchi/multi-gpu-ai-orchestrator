#!/usr/bin/env bash
set -Eeuo pipefail

echo "🔥 Installing Runtime Instances REST API..."

BACKUP_DIR=".backups/runtime-instances-api-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

cp backend/main.py "$BACKUP_DIR/main.py"

if [[ -f backend/runtime_instances/router.py ]]; then
    cp backend/runtime_instances/router.py \
       "$BACKUP_DIR/router.py"
fi

cat > backend/runtime_instances/router.py <<'PY'
from __future__ import annotations

from pydantic import BaseModel, Field
from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    status,
)

from backend.runtime_instances.lifecycle import (
    RuntimeInstanceContainerMissingError,
    RuntimeInstanceDockerError,
    RuntimeInstanceLifecycleService,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceCreate,
    RuntimeInstanceListResponse,
)
from backend.runtime_instances.service import (
    RuntimeInstanceConflictError,
    RuntimeInstanceNotFoundError,
    RuntimeInstanceService,
    RuntimeInstanceValidationError,
)


class RuntimeInstanceStartRequest(BaseModel):
    host_models_directory: str = Field(
        min_length=1,
    )

    container_model_path: str | None = None

    context_size: int = Field(
        default=8192,
        ge=512,
        le=1048576,
    )

    parallel: int = Field(
        default=1,
        ge=1,
        le=64,
    )


class RuntimeInstanceLogsResponse(BaseModel):
    instance_id: str
    logs: str


router = APIRouter(
    prefix="/api/v1/runtime-instances",
    tags=["Runtime Instances"],
)

_instance_service = RuntimeInstanceService()

_lifecycle_service = (
    RuntimeInstanceLifecycleService(
        instance_service=_instance_service,
    )
)


def _not_found(
    instance_id: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail=(
            f"Runtime instance "
            f"'{instance_id}' was not found."
        ),
    )


def _conflict(
    message: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_409_CONFLICT,
        detail=message,
    )


def _bad_request(
    message: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=message,
    )


def _docker_failure(
    message: str,
) -> HTTPException:
    return HTTPException(
        status_code=status.HTTP_502_BAD_GATEWAY,
        detail=message,
    )


@router.get(
    "",
    response_model=RuntimeInstanceListResponse,
)
def list_runtime_instances(
) -> RuntimeInstanceListResponse:
    return _instance_service.list_instances()


@router.post(
    "",
    response_model=RuntimeInstance,
    status_code=status.HTTP_201_CREATED,
)
def create_runtime_instance(
    request: RuntimeInstanceCreate,
) -> RuntimeInstance:
    try:
        return _instance_service.create_instance(
            request
        )

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except RuntimeInstanceValidationError as error:
        raise _bad_request(str(error)) from error


@router.get(
    "/{instance_id}",
    response_model=RuntimeInstance,
)
def get_runtime_instance(
    instance_id: str,
) -> RuntimeInstance:
    instance = _instance_service.get_instance(
        instance_id
    )

    if instance is None:
        raise _not_found(instance_id)

    return instance


@router.post(
    "/{instance_id}/start",
    response_model=RuntimeInstance,
)
def start_runtime_instance(
    instance_id: str,
    request: RuntimeInstanceStartRequest,
) -> RuntimeInstance:
    try:
        instance = (
            _instance_service.require_instance(
                instance_id
            )
        )

        if instance.runtime_id != "llamacpp-cuda":
            raise RuntimeInstanceValidationError(
                "Automatic provisioning currently "
                "supports only 'llamacpp-cuda'."
            )

        spec = build_llamacpp_container_spec(
            instance,
            host_models_directory=(
                request.host_models_directory
            ),
            container_model_path=(
                request.container_model_path
            ),
            context_size=request.context_size,
            parallel=request.parallel,
        )

        return (
            _lifecycle_service
            .provision_and_start(
                instance_id,
                spec=spec,
            )
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except (
        RuntimeInstanceValidationError,
        ValueError,
    ) as error:
        raise _bad_request(str(error)) from error

    except RuntimeInstanceDockerError as error:
        raise _docker_failure(str(error)) from error


@router.post(
    "/{instance_id}/stop",
    response_model=RuntimeInstance,
)
def stop_runtime_instance(
    instance_id: str,
    timeout_seconds: int = Query(
        default=20,
        ge=1,
        le=300,
    ),
) -> RuntimeInstance:
    try:
        return _lifecycle_service.stop_instance(
            instance_id,
            timeout_seconds=timeout_seconds,
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except (
        RuntimeInstanceDockerError,
        RuntimeInstanceContainerMissingError,
    ) as error:
        raise _docker_failure(str(error)) from error


@router.post(
    "/{instance_id}/restart",
    response_model=RuntimeInstance,
)
def restart_runtime_instance(
    instance_id: str,
    timeout_seconds: int = Query(
        default=20,
        ge=1,
        le=300,
    ),
) -> RuntimeInstance:
    try:
        return (
            _lifecycle_service.restart_instance(
                instance_id,
                timeout_seconds=timeout_seconds,
            )
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except (
        RuntimeInstanceDockerError,
        RuntimeInstanceContainerMissingError,
    ) as error:
        raise _docker_failure(str(error)) from error


@router.post(
    "/{instance_id}/reconcile",
    response_model=RuntimeInstance,
)
def reconcile_runtime_instance(
    instance_id: str,
) -> RuntimeInstance:
    try:
        return (
            _lifecycle_service.reconcile_instance(
                instance_id
            )
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceDockerError as error:
        raise _docker_failure(str(error)) from error


@router.get(
    "/{instance_id}/logs",
    response_model=RuntimeInstanceLogsResponse,
)
def get_runtime_instance_logs(
    instance_id: str,
    tail: int = Query(
        default=200,
        ge=1,
        le=5000,
    ),
) -> RuntimeInstanceLogsResponse:
    try:
        logs = _lifecycle_service.get_logs(
            instance_id,
            tail=tail,
        )

        return RuntimeInstanceLogsResponse(
            instance_id=instance_id,
            logs=logs,
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceDockerError as error:
        raise _docker_failure(str(error)) from error


@router.delete(
    "/{instance_id}/container",
    response_model=RuntimeInstance,
)
def remove_runtime_instance_container(
    instance_id: str,
) -> RuntimeInstance:
    try:
        return (
            _lifecycle_service.remove_container(
                instance_id
            )
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error

    except RuntimeInstanceDockerError as error:
        raise _docker_failure(str(error)) from error


@router.delete(
    "/{instance_id}",
    response_model=RuntimeInstance,
)
def delete_runtime_instance(
    instance_id: str,
) -> RuntimeInstance:
    try:
        return _instance_service.delete_instance(
            instance_id
        )

    except RuntimeInstanceNotFoundError as error:
        raise _not_found(instance_id) from error

    except RuntimeInstanceConflictError as error:
        raise _conflict(str(error)) from error
PY


python <<'PY'
from pathlib import Path

path = Path("backend/main.py")
text = path.read_text(encoding="utf-8")

import_line = (
    "from backend.runtime_instances.router "
    "import router as runtime_instances_router\n"
)

include_line = (
    "app.include_router(runtime_instances_router)\n"
)

if import_line not in text:
    marker = (
        "from backend.runtimes.router "
        "import router as runtime_registry_router\n"
    )

    if marker in text:
        text = text.replace(
            marker,
            marker + import_line,
            1,
        )
    else:
        text = import_line + text

if include_line not in text:
    registry_include = (
        "app.include_router(runtime_registry_router)\n"
    )

    if registry_include in text:
        text = text.replace(
            registry_include,
            registry_include + include_line,
            1,
        )
    else:
        app_marker = "app = FastAPI("

        if app_marker not in text:
            raise RuntimeError(
                "Could not locate FastAPI app."
            )

        start = text.index(app_marker)
        depth = 0
        insertion = None

        for index in range(start, len(text)):
            character = text[index]

            if character == "(":
                depth += 1

            elif character == ")":
                depth -= 1

                if depth == 0:
                    newline = text.find(
                        "\n",
                        index,
                    )

                    insertion = (
                        len(text)
                        if newline == -1
                        else newline + 1
                    )
                    break

        if insertion is None:
            raise RuntimeError(
                "Could not identify FastAPI "
                "constructor ending."
            )

        text = (
            text[:insertion]
            + "\n"
            + include_line
            + text[insertion:]
        )

path.write_text(
    text,
    encoding="utf-8",
)

print("✅ Registered Runtime Instances router")
PY


cat > tests/test_runtime_instances_api.py <<'PY'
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
PY


echo
echo "🔍 Compiling..."
python -m compileall \
    backend/runtime_instances/router.py \
    backend/main.py \
    tests/test_runtime_instances_api.py

echo
echo "🧪 Running Runtime Instances API tests..."
pytest -q tests/test_runtime_instances_api.py

echo
echo "🧪 Running complete test suite..."
pytest -q

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Runtime Instances REST API installed"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "Endpoints:"
echo "  POST   /api/v1/runtime-instances"
echo "  GET    /api/v1/runtime-instances"
echo "  GET    /api/v1/runtime-instances/{id}"
echo "  POST   /api/v1/runtime-instances/{id}/start"
echo "  POST   /api/v1/runtime-instances/{id}/stop"
echo "  POST   /api/v1/runtime-instances/{id}/restart"
echo "  POST   /api/v1/runtime-instances/{id}/reconcile"
echo "  GET    /api/v1/runtime-instances/{id}/logs"
echo "  DELETE /api/v1/runtime-instances/{id}/container"
echo "  DELETE /api/v1/runtime-instances/{id}"
echo
echo "Backup:"
echo "  $BACKUP_DIR"
