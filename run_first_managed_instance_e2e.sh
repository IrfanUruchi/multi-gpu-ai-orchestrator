#!/usr/bin/env bash
set -Eeuo pipefail

BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"
MODEL_PATH="${MODEL_PATH:-/mnt/g/LM Studio models/models/TheBloke/claude2-alpaca-13B-GGUF/claude2-alpaca-13b.Q4_K_S.gguf}"
CONTEXT_SIZE="${CONTEXT_SIZE:-4096}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔥 Multi-GPU Managed Instance E2E Test"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if [[ ! -f "$MODEL_PATH" ]]; then
    echo "❌ Model not found:"
    echo "   $MODEL_PATH"
    echo
    echo "Set another path with:"
    echo 'MODEL_PATH="/absolute/model.gguf" ./run_first_managed_instance_e2e.sh'
    exit 1
fi

echo "✅ Model found:"
echo "   $MODEL_PATH"

if ! curl -fsS "$BASE_URL/health" >/dev/null 2>&1; then
    echo
    echo "🚀 API is not running. Starting Uvicorn..."

    mkdir -p .runtime

    nohup uvicorn backend.main:app \
        --host 0.0.0.0 \
        --port 8000 \
        > .runtime/uvicorn.log \
        2>&1 &

    echo $! > .runtime/uvicorn.pid

    for _ in $(seq 1 30); do
        if curl -fsS "$BASE_URL/health" >/dev/null 2>&1; then
            break
        fi

        sleep 1
    done
fi

if ! curl -fsS "$BASE_URL/health" >/dev/null 2>&1; then
    echo "❌ FastAPI did not become healthy."
    echo
    echo "Logs:"
    cat .runtime/uvicorn.log 2>/dev/null || true
    exit 1
fi

echo "✅ Orchestrator API is healthy"

export BASE_URL
export MODEL_PATH
export CONTEXT_SIZE

python <<'PY'
from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


BASE_URL = os.environ["BASE_URL"].rstrip("/")
MODEL_PATH = Path(
    os.environ["MODEL_PATH"]
).expanduser().resolve()


def request_json(
    method: str,
    url: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: float = 30,
) -> tuple[int, Any]:
    body = None
    headers = {
        "Accept": "application/json",
    }

    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method=method,
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:
            raw = response.read().decode("utf-8")
            return (
                response.status,
                json.loads(raw) if raw else None,
            )

    except urllib.error.HTTPError as error:
        raw = error.read().decode("utf-8")

        try:
            detail = json.loads(raw)
        except json.JSONDecodeError:
            detail = raw

        return error.code, detail


def detect_gpu_uuids() -> list[str]:
    result = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=name,uuid",
            "--format=csv,noheader",
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.strip()
            or "nvidia-smi failed"
        )

    detected: list[tuple[str, str]] = []

    for line in result.stdout.splitlines():
        if not line.strip():
            continue

        name, uuid = [
            part.strip()
            for part in line.split(",", maxsplit=1)
        ]

        detected.append((name, uuid))

    primary = next(
        (
            uuid
            for name, uuid in detected
            if "5060" in name
        ),
        None,
    )

    secondary = next(
        (
            uuid
            for name, uuid in detected
            if "3050" in name
        ),
        None,
    )

    if not primary or not secondary:
        formatted = "\n".join(
            f"  {name}: {uuid}"
            for name, uuid in detected
        )

        raise RuntimeError(
            "Could not identify both RTX 5060 "
            "and RTX 3050.\nDetected:\n"
            + formatted
        )

    return [primary, secondary]


def port_is_available(port: int) -> bool:
    with socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    ) as sock:
        sock.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1,
        )

        try:
            sock.bind(("127.0.0.1", port))
        except OSError:
            return False

    return True


def select_port() -> int:
    status, response = request_json(
        "GET",
        f"{BASE_URL}/api/v1/runtime-instances",
    )

    if status != 200:
        raise RuntimeError(
            f"Could not list instances: {response}"
        )

    reserved = {
        int(instance["host_port"])
        for instance in response.get(
            "instances",
            [],
        )
        if instance.get("status")
        not in {"stopped", "error"}
    }

    for candidate in range(8091, 8200):
        if (
            candidate not in reserved
            and port_is_available(candidate)
        ):
            return candidate

    raise RuntimeError(
        "No available port found between 8091 and 8199."
    )


gpu_uuids = detect_gpu_uuids()
host_port = select_port()
container_model_path = f"/models/{MODEL_PATH.name}"

print()
print("🎮 GPU order")
print(f"   Primary:   {gpu_uuids[0]}")
print(f"   Secondary: {gpu_uuids[1]}")
print()
print(f"🌐 Selected host port: {host_port}")

create_payload = {
    "runtime_id": "llamacpp-cuda",
    "model_path": container_model_path,
    "model_name": MODEL_PATH.stem,
    "host_port": host_port,
    "gpu_devices": gpu_uuids,
    "tensor_split": [0.6, 0.4],
    "planner_id": "heterogeneous-balanced-v1",
    "metadata": {
        "profile_source": "restored_cache",
        "launch_mode": "automatic",
    },
}

status, created = request_json(
    "POST",
    f"{BASE_URL}/api/v1/runtime-instances",
    create_payload,
)

if status != 201:
    raise RuntimeError(
        f"Instance creation failed ({status}): "
        f"{json.dumps(created, indent=2)}"
    )

instance_id = created["instance_id"]

print()
print("✅ Instance record created")
print(f"   Instance ID:    {instance_id}")
print(f"   Container name: {created['container_name']}")
print(f"   Tensor split:   {created['tensor_split']}")

start_payload = {
    "host_models_directory": str(
        MODEL_PATH.parent
    ),
    "container_model_path": (
        container_model_path
    ),
    "context_size": int(
        os.environ["CONTEXT_SIZE"]
    ),
    "parallel": 1,
}

print()
print("🚀 Automatically provisioning and starting...")
print("   This performs image pull only when needed.")

status, started = request_json(
    "POST",
    (
        f"{BASE_URL}/api/v1/runtime-instances/"
        f"{instance_id}/start"
    ),
    start_payload,
    timeout=1900,
)

if status != 200:
    raise RuntimeError(
        f"Instance start failed ({status}): "
        f"{json.dumps(started, indent=2)}"
    )

print()
print("✅ Managed container started")
print(f"   Status:       {started['status']}")
print(f"   Health:       {started['health']}")
print(f"   Container ID: {started['container_id']}")
print(f"   Image:        {started['image']}")

model_base_url = (
    f"http://127.0.0.1:{host_port}"
)

print()
print("⏳ Waiting for llama.cpp API readiness...")

health_payload: Any = None

for attempt in range(180):
    try:
        health_status, health_payload = (
            request_json(
                "GET",
                f"{model_base_url}/health",
                timeout=3,
            )
        )

        if health_status == 200:
            break

    except (
        urllib.error.URLError,
        TimeoutError,
        ConnectionError,
    ):
        pass

    if attempt % 10 == 0:
        print(
            f"   Loading model... "
            f"attempt {attempt + 1}"
        )

    time.sleep(1)

else:
    print()
    print("❌ llama.cpp did not become ready.")

    log_status, logs = request_json(
        "GET",
        (
            f"{BASE_URL}/api/v1/runtime-instances/"
            f"{instance_id}/logs?tail=100"
        ),
    )

    print(
        json.dumps(
            logs,
            indent=2,
        )
    )

    sys.exit(1)

print("✅ llama.cpp health endpoint is ready")
print(
    json.dumps(
        health_payload,
        indent=2,
    )
)

models_status, models_payload = request_json(
    "GET",
    f"{model_base_url}/v1/models",
    timeout=15,
)

if models_status != 200:
    raise RuntimeError(
        f"/v1/models failed ({models_status}): "
        f"{models_payload}"
    )

print()
print("✅ OpenAI-compatible /v1/models")
print(
    json.dumps(
        models_payload,
        indent=2,
    )
)

model_id = MODEL_PATH.name

available_models = models_payload.get(
    "data",
    [],
)

if available_models:
    model_id = available_models[0].get(
        "id",
        model_id,
    )

chat_payload = {
    "model": model_id,
    "messages": [
        {
            "role": "user",
            "content": (
                "Reply with exactly: "
                "Multi-GPU orchestrator online"
            ),
        }
    ],
    "temperature": 0,
    "max_tokens": 20,
    "stream": False,
}

print()
print("🧠 Sending OpenAI-compatible chat request...")

chat_status, chat_response = request_json(
    "POST",
    f"{model_base_url}/v1/chat/completions",
    chat_payload,
    timeout=180,
)

if chat_status != 200:
    raise RuntimeError(
        f"Chat completion failed ({chat_status}): "
        f"{json.dumps(chat_response, indent=2)}"
    )

print()
print("✅ Real model response")
print(
    json.dumps(
        chat_response,
        indent=2,
    )
)

print()
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print("🏆 END-TO-END MANAGED INFERENCE SUCCESS")
print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
print(f"Instance ID: {instance_id}")
print(f"Endpoint:    {model_base_url}/v1")
print(f"Port:        {host_port}")
print("GPU split:   60% RTX 5060 / 40% RTX 3050")
print()
print(
    "The user did not manually pull, create, "
    "or start any Docker container."
)
PY

echo
echo "🐳 Managed Docker containers:"
docker ps \
  --filter label=mgai.managed=true \
  --format \
  'table {{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Ports}}'

echo
echo "🔥 E2E test complete"
