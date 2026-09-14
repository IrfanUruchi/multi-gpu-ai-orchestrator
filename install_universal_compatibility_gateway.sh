#!/usr/bin/env bash
set -Eeuo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔥 Installing universal AI compatibility gateway"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

BACKUP_DIR=".backups/compatibility-gateway-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"
mkdir -p backend/compatibility

cp backend/main.py "$BACKUP_DIR/main.py"
cp backend/runtime_instances/llamacpp.py \
   "$BACKUP_DIR/llamacpp.py"

cat > backend/compatibility/__init__.py <<'PY'
"""External API compatibility gateway."""
PY

cat > backend/compatibility/router.py <<'PY'
from __future__ import annotations

import json
import os
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, AsyncIterator

import httpx
from fastapi import (
    APIRouter,
    FastAPI,
    HTTPException,
    Request,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import (
    JSONResponse,
    Response,
    StreamingResponse,
)

from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceStatus,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)


router = APIRouter(
    tags=["Compatibility Gateway"],
)

_instance_service = RuntimeInstanceService()

_ACTIVE_STATUSES = {
    RuntimeInstanceStatus.STARTING,
    RuntimeInstanceStatus.RUNNING,
}


@dataclass(frozen=True)
class GatewayModel:
    public_id: str
    instance: RuntimeInstance
    aliases: frozenset[str]


def configure_compatibility_cors(
    app: FastAPI,
) -> None:
    if getattr(
        app.state,
        "mgai_compatibility_cors",
        False,
    ):
        return

    raw_origins = os.getenv(
        "MGAI_CORS_ORIGINS",
        (
            "http://localhost:3000,"
            "http://127.0.0.1:3000,"
            "http://localhost:8080,"
            "http://127.0.0.1:8080"
        ),
    )

    origins = [
        origin.strip()
        for origin in raw_origins.split(",")
        if origin.strip()
    ]

    allow_all = origins == ["*"]

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
        expose_headers=[
            "x-request-id",
            "x-mgai-instance-id",
        ],
    )

    app.state.mgai_compatibility_cors = True


def _check_api_key(
    request: Request,
) -> None:
    expected_key = os.getenv(
        "MGAI_API_KEY",
        "",
    ).strip()

    if not expected_key:
        return

    supplied = request.headers.get(
        "authorization",
        "",
    )

    if supplied != f"Bearer {expected_key}":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
            headers={
                "WWW-Authenticate": "Bearer",
            },
        )


def _active_instances(
) -> list[RuntimeInstance]:
    response = _instance_service.list_instances()

    return [
        instance
        for instance in response.instances
        if (
            instance.status in _ACTIVE_STATUSES
            and instance.container_id
            and instance.host_port
        )
    ]


def _build_catalog(
) -> list[GatewayModel]:
    instances = _active_instances()

    name_counts = Counter(
        instance.model_name
        for instance in instances
    )

    catalog: list[GatewayModel] = []

    for instance in instances:
        model_name = instance.model_name

        if name_counts[model_name] == 1:
            public_id = model_name
        else:
            public_id = (
                f"{model_name}--"
                f"{instance.instance_id[-6:]}"
            )

        model_path = Path(
            instance.model_path
        )

        aliases = frozenset(
            {
                public_id,
                instance.instance_id,
                instance.model_name,
                instance.model_path,
                model_path.name,
                model_path.stem,
            }
        )

        catalog.append(
            GatewayModel(
                public_id=public_id,
                instance=instance,
                aliases=aliases,
            )
        )

    return catalog


def _resolve_model(
    requested_model: str | None,
) -> GatewayModel:
    catalog = _build_catalog()

    if not catalog:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "No managed inference instance "
                "is currently available."
            ),
        )

    if not requested_model:
        if len(catalog) == 1:
            return catalog[0]

        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail={
                "message": (
                    "A model must be selected because "
                    "multiple instances are active."
                ),
                "available_models": [
                    item.public_id
                    for item in catalog
                ],
            },
        )

    exact_public = [
        item
        for item in catalog
        if item.public_id == requested_model
    ]

    if exact_public:
        return exact_public[0]

    alias_matches = [
        item
        for item in catalog
        if requested_model in item.aliases
    ]

    if len(alias_matches) == 1:
        return alias_matches[0]

    if len(alias_matches) > 1:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "message": (
                    "The requested alias matches "
                    "multiple active instances."
                ),
                "available_models": [
                    item.public_id
                    for item in alias_matches
                ],
            },
        )

    raise HTTPException(
        status_code=status.HTTP_404_NOT_FOUND,
        detail={
            "message": (
                f"Model '{requested_model}' "
                "is not currently available."
            ),
            "available_models": [
                item.public_id
                for item in catalog
            ],
        },
    )


def _created_timestamp(
    instance: RuntimeInstance,
) -> int:
    created_at = instance.created_at

    if hasattr(created_at, "timestamp"):
        return int(created_at.timestamp())

    return 0


def _model_object(
    item: GatewayModel,
) -> dict[str, Any]:
    instance = item.instance

    return {
        "id": item.public_id,
        "object": "model",
        "created": _created_timestamp(
            instance
        ),
        "owned_by": "multi-gpu-ai-orchestrator",
        "permission": [],
        "root": item.public_id,
        "parent": None,
        "mgai": {
            "instance_id": instance.instance_id,
            "runtime_id": instance.runtime_id,
            "status": instance.status.value,
            "health": instance.health.value,
            "host_port": instance.host_port,
            "gpu_devices": instance.gpu_devices,
            "tensor_split": instance.tensor_split,
            "planner_id": instance.planner_id,
        },
    }


def _upstream_url(
    instance: RuntimeInstance,
    endpoint: str,
) -> str:
    upstream_host = os.getenv(
        "MGAI_UPSTREAM_HOST",
        "127.0.0.1",
    )

    return (
        f"http://{upstream_host}:"
        f"{instance.host_port}{endpoint}"
    )


def _response_headers(
    response: httpx.Response,
    instance: RuntimeInstance,
) -> dict[str, str]:
    headers = {
        "x-mgai-instance-id": (
            instance.instance_id
        ),
    }

    for header_name in (
        "x-request-id",
        "cache-control",
    ):
        value = response.headers.get(
            header_name
        )

        if value:
            headers[header_name] = value

    content_type = response.headers.get(
        "content-type"
    )

    if content_type:
        headers["content-type"] = content_type

    return headers


def _rewrite_model_id(
    value: Any,
    public_model_id: str,
) -> Any:
    if not isinstance(value, dict):
        return value

    rewritten = dict(value)

    if "model" in rewritten:
        rewritten["model"] = public_model_id

    return rewritten


async def _forward_request(
    *,
    instance: RuntimeInstance,
    endpoint: str,
    payload: dict[str, Any],
    public_model_id: str,
) -> Response:
    upstream_payload = dict(payload)

    # llama.cpp internally knows the model by its
    # mounted path. External clients see a stable alias.
    upstream_payload["model"] = (
        instance.model_path
    )

    upstream_url = _upstream_url(
        instance,
        endpoint,
    )

    timeout = httpx.Timeout(
        connect=10.0,
        read=None,
        write=60.0,
        pool=10.0,
    )

    stream_requested = bool(
        upstream_payload.get(
            "stream",
            False,
        )
    )

    if stream_requested:
        client = httpx.AsyncClient(
            timeout=timeout
        )

        request = client.build_request(
            "POST",
            upstream_url,
            json=upstream_payload,
            headers={
                "accept": "text/event-stream",
                "content-type": "application/json",
            },
        )

        try:
            upstream_response = await client.send(
                request,
                stream=True,
            )

        except httpx.RequestError as error:
            await client.aclose()

            raise HTTPException(
                status_code=(
                    status.HTTP_502_BAD_GATEWAY
                ),
                detail=(
                    "Managed inference endpoint "
                    f"is unavailable: {error}"
                ),
            ) from error

        if upstream_response.status_code >= 400:
            content = (
                await upstream_response.aread()
            )

            headers = _response_headers(
                upstream_response,
                instance,
            )

            await upstream_response.aclose()
            await client.aclose()

            return Response(
                content=content,
                status_code=(
                    upstream_response.status_code
                ),
                headers=headers,
            )

        async def stream_body(
        ) -> AsyncIterator[bytes]:
            try:
                async for chunk in (
                    upstream_response.aiter_raw()
                ):
                    yield chunk

            finally:
                await upstream_response.aclose()
                await client.aclose()

        return StreamingResponse(
            stream_body(),
            status_code=(
                upstream_response.status_code
            ),
            headers=_response_headers(
                upstream_response,
                instance,
            ),
        )

    try:
        async with httpx.AsyncClient(
            timeout=timeout
        ) as client:
            upstream_response = await client.post(
                upstream_url,
                json=upstream_payload,
                headers={
                    "accept": "application/json",
                    "content-type": (
                        "application/json"
                    ),
                },
            )

    except httpx.RequestError as error:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=(
                "Managed inference endpoint "
                f"is unavailable: {error}"
            ),
        ) from error

    headers = _response_headers(
        upstream_response,
        instance,
    )

    content_type = upstream_response.headers.get(
        "content-type",
        "",
    )

    if "application/json" in content_type:
        try:
            response_payload = (
                upstream_response.json()
            )

        except json.JSONDecodeError:
            response_payload = None

        if response_payload is not None:
            response_payload = _rewrite_model_id(
                response_payload,
                public_model_id,
            )

            return JSONResponse(
                content=response_payload,
                status_code=(
                    upstream_response.status_code
                ),
                headers=headers,
            )

    return Response(
        content=upstream_response.content,
        status_code=upstream_response.status_code,
        headers=headers,
    )


async def _proxy_endpoint(
    request: Request,
    endpoint: str,
) -> Response:
    _check_api_key(request)

    try:
        payload = await request.json()

    except (json.JSONDecodeError, UnicodeDecodeError):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Request body must be valid JSON.",
        )

    if not isinstance(payload, dict):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                "Request body must be a JSON object."
            ),
        )

    item = _resolve_model(
        payload.get("model")
    )

    return await _forward_request(
        instance=item.instance,
        endpoint=endpoint,
        payload=payload,
        public_model_id=item.public_id,
    )


@router.get(
    "/api/v1/compatibility",
)
def compatibility_information(
    request: Request,
) -> dict[str, Any]:
    base_url = str(
        request.base_url
    ).rstrip("/")

    return {
        "name": "Multi-GPU AI Orchestrator",
        "openai_compatible": True,
        "anthropic_messages_compatible": True,
        "authentication_enabled": bool(
            os.getenv(
                "MGAI_API_KEY",
                "",
            ).strip()
        ),
        "connections": {
            "openai_base_url": (
                f"{base_url}/v1"
            ),
            "models": (
                f"{base_url}/v1/models"
            ),
            "chat_completions": (
                f"{base_url}"
                "/v1/chat/completions"
            ),
            "responses": (
                f"{base_url}/v1/responses"
            ),
            "embeddings": (
                f"{base_url}/v1/embeddings"
            ),
            "anthropic_messages": (
                f"{base_url}/v1/messages"
            ),
            "openapi_schema": (
                f"{base_url}/openapi.json"
            ),
            "swagger": (
                f"{base_url}/docs"
            ),
        },
        "active_models": [
            item.public_id
            for item in _build_catalog()
        ],
    }


@router.get(
    "/v1/models",
)
def list_compatible_models(
    request: Request,
) -> dict[str, Any]:
    _check_api_key(request)

    catalog = _build_catalog()

    return {
        "object": "list",
        "data": [
            _model_object(item)
            for item in catalog
        ],
    }


@router.get(
    "/v1/models/{model_id}",
)
def get_compatible_model(
    model_id: str,
    request: Request,
) -> dict[str, Any]:
    _check_api_key(request)

    item = _resolve_model(
        model_id
    )

    return _model_object(item)


@router.post(
    "/v1/chat/completions",
)
async def chat_completions(
    request: Request,
) -> Response:
    return await _proxy_endpoint(
        request,
        "/v1/chat/completions",
    )


@router.post(
    "/v1/completions",
)
async def completions(
    request: Request,
) -> Response:
    return await _proxy_endpoint(
        request,
        "/v1/completions",
    )


@router.post(
    "/v1/embeddings",
)
async def embeddings(
    request: Request,
) -> Response:
    return await _proxy_endpoint(
        request,
        "/v1/embeddings",
    )


@router.post(
    "/v1/responses",
)
async def responses(
    request: Request,
) -> Response:
    return await _proxy_endpoint(
        request,
        "/v1/responses",
    )


@router.post(
    "/v1/messages",
)
async def anthropic_messages(
    request: Request,
) -> Response:
    return await _proxy_endpoint(
        request,
        "/v1/messages",
    )
PY

python <<'PY'
from pathlib import Path


# Add a friendly alias directly to llama.cpp too.
path = Path(
    "backend/runtime_instances/llamacpp.py"
)

text = path.read_text(
    encoding="utf-8",
)

old = '''        "--model",
        model_path,
        "--ctx-size",
'''

new = '''        "--model",
        model_path,
        "--alias",
        instance.model_name,
        "--ctx-size",
'''

if new in text:
    print("✅ llama.cpp alias already present")

elif old in text:
    text = text.replace(
        old,
        new,
        1,
    )

    path.write_text(
        text,
        encoding="utf-8",
    )

    print("✅ Added friendly llama.cpp model alias")

else:
    raise RuntimeError(
        "Could not locate llama.cpp model "
        "argument block."
    )


# Register compatibility router and CORS.
path = Path(
    "backend/main.py"
)

text = path.read_text(
    encoding="utf-8",
)

import_block = '''from backend.compatibility.router import (
    configure_compatibility_cors,
    router as compatibility_router,
)
'''

if import_block not in text:
    preferred_marker = (
        "from backend.runtime_instances.router "
        "import router as runtime_instances_router\n"
    )

    if preferred_marker in text:
        text = text.replace(
            preferred_marker,
            preferred_marker + import_block,
            1,
        )
    else:
        text = import_block + text

cors_call = (
    "configure_compatibility_cors(app)\n"
)

if cors_call not in text:
    include_marker = "app.include_router("

    index = text.find(include_marker)

    if index == -1:
        text += (
            "\n"
            + cors_call
        )
    else:
        text = (
            text[:index]
            + cors_call
            + "\n"
            + text[index:]
        )

include_line = (
    "app.include_router(compatibility_router)\n"
)

if include_line not in text:
    runtime_include = (
        "app.include_router("
        "runtime_instances_router)\n"
    )

    if runtime_include in text:
        text = text.replace(
            runtime_include,
            runtime_include + include_line,
            1,
        )
    else:
        text += (
            "\n"
            + include_line
        )

path.write_text(
    text,
    encoding="utf-8",
)

print("✅ Registered compatibility gateway")
print("✅ Configured compatibility CORS")
PY

cat > tests/test_compatibility_gateway.py <<'PY'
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
PY

echo
echo "🔍 Compiling gateway..."

python -m compileall \
    backend/compatibility \
    backend/runtime_instances/llamacpp.py \
    backend/main.py \
    tests/test_compatibility_gateway.py

echo
echo "🧪 Running compatibility tests..."

pytest -q tests/test_compatibility_gateway.py

echo
echo "🧪 Running complete test suite..."

pytest -q

echo
echo "♻️ Restarting orchestrator API..."

mkdir -p .runtime

if [[ -f .runtime/uvicorn.pid ]]; then
    OLD_PID="$(
        cat .runtime/uvicorn.pid \
        2>/dev/null || true
    )"

    if [[ -n "$OLD_PID" ]]; then
        kill "$OLD_PID" \
            2>/dev/null || true
    fi
fi

pkill -f \
    "uvicorn backend.main:app" \
    2>/dev/null || true

sleep 2

nohup uvicorn backend.main:app \
    --host 0.0.0.0 \
    --port 8000 \
    > .runtime/uvicorn.log \
    2>&1 &

echo $! > .runtime/uvicorn.pid

API_READY=false

for _ in $(seq 1 30); do
    if curl -fsS \
        http://127.0.0.1:8000/health \
        >/dev/null 2>&1; then
        API_READY=true
        break
    fi

    sleep 1
done

if [[ "$API_READY" != "true" ]]; then
    echo "❌ API failed to restart"
    cat .runtime/uvicorn.log || true
    exit 1
fi

echo "✅ Orchestrator API restarted"

echo
echo "🔌 Compatibility information:"

curl -fsS \
    http://127.0.0.1:8000/api/v1/compatibility \
    | python -m json.tool

echo
echo "🤖 Models visible through stable gateway:"

curl -fsS \
    http://127.0.0.1:8000/v1/models \
    | python -m json.tool

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🏆 UNIVERSAL COMPATIBILITY GATEWAY READY"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "OpenAI-compatible base URL:"
echo "  http://127.0.0.1:8000/v1"
echo
echo "Optional API key:"
echo "  export MGAI_API_KEY='your-secret-key'"
echo
echo "Optional browser origins:"
echo "  export MGAI_CORS_ORIGINS='*'"
echo
echo "OpenAPI schema:"
echo "  http://127.0.0.1:8000/openapi.json"
echo
echo "Swagger:"
echo "  http://127.0.0.1:8000/docs"
echo
echo "Backup:"
echo "  $BACKUP_DIR"
