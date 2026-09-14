#!/usr/bin/env bash
set -Eeuo pipefail

FAILED_INSTANCE_ID="${FAILED_INSTANCE_ID:-inst_fea501e65481}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔧 Fixing Docker multi-GPU UUID parsing"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

BACKUP_DIR=".backups/docker-gpu-uuid-fix-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

cp backend/runtime_instances/docker.py \
   "$BACKUP_DIR/docker.py"

python <<'PY'
from pathlib import Path


path = Path(
    "backend/runtime_instances/docker.py"
)

text = path.read_text(
    encoding="utf-8"
)

old = '''        if spec.gpu_devices:
            command.extend(
                [
                    "--gpus",
                    (
                        "device="
                        + ",".join(
                            spec.gpu_devices
                        )
                    ),
                ]
            )
'''

new = '''        if spec.gpu_devices:
            # Docker parses --gpus as a CSV-style value.
            # The inner quotation marks keep multiple
            # comma-separated UUIDs in one device field.
            gpu_request = (
                '"device='
                + ",".join(spec.gpu_devices)
                + '"'
            )

            command.extend(
                [
                    "--gpus",
                    gpu_request,
                ]
            )
'''

if new in text:
    print(
        "✅ Docker GPU request already patched"
    )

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

    print(
        "✅ Patched multi-GPU UUID request"
    )

else:
    raise RuntimeError(
        "Could not locate the existing "
        "GPU argument construction block."
    )
PY


cat > tests/test_runtime_instance_docker_gpu_request.py <<'PY'
from __future__ import annotations

import subprocess

from backend.runtime_instances.docker import (
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)


def test_multiple_gpu_uuids_are_quoted(
    monkeypatch,
) -> None:
    manager = RuntimeInstanceDockerManager()

    captured: dict[str, list[str]] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        captured["command"] = command

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="container-123\n",
            stderr="",
        )

    monkeypatch.setattr(
        manager,
        "_run",
        fake_run,
    )

    spec = ManagedContainerSpec(
        image="test-image",
        container_name="mgai-test",
        host_port=8091,
        gpu_devices=(
            "GPU-primary",
            "GPU-secondary",
        ),
        command=(
            "--model",
            "/models/test.gguf",
        ),
        ipc_host=False,
        shm_size=None,
    )

    result = manager.create_container(
        spec
    )

    assert result.success is True

    command = captured["command"]
    gpu_flag_index = command.index(
        "--gpus"
    )

    assert command[gpu_flag_index + 1] == (
        '"device=GPU-primary,'
        'GPU-secondary"'
    )
PY


echo
echo "🔍 Compiling patch..."
python -m compileall \
    backend/runtime_instances/docker.py \
    tests/test_runtime_instance_docker_gpu_request.py

echo
echo "🧪 Running GPU argument regression test..."
pytest -q \
    tests/test_runtime_instance_docker_gpu_request.py

echo
echo "🧪 Running complete test suite..."
pytest -q

echo
echo "🔎 Patched Docker argument preview:"
python <<'PY'
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)

import subprocess


manager = RuntimeInstanceDockerManager()


def preview_run(
    command: list[str],
    *,
    timeout: float | None = None,
) -> subprocess.CompletedProcess[str]:
    gpu_index = command.index("--gpus")

    print(
        "   --gpus",
        command[gpu_index + 1],
    )

    return subprocess.CompletedProcess(
        args=command,
        returncode=0,
        stdout="preview-container-id\n",
        stderr="",
    )


manager._run = preview_run  # type: ignore[method-assign]

manager.create_container(
    ManagedContainerSpec(
        image="preview",
        container_name="preview",
        host_port=8091,
        gpu_devices=(
            "GPU-1c08f954-f4b9-1633-42e2-2fa869f82f1f",
            "GPU-dbd6ee2f-94da-1543-6f67-a7c6c24195da",
        ),
        ipc_host=False,
        shm_size=None,
    )
)
PY


echo
echo "♻️ Restarting orchestrator API with patched code..."

mkdir -p .runtime

if [[ -f .runtime/uvicorn.pid ]]; then
    OLD_PID="$(cat .runtime/uvicorn.pid || true)"

    if [[ -n "$OLD_PID" ]]; then
        kill "$OLD_PID" 2>/dev/null || true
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
        "$BASE_URL/health" \
        >/dev/null 2>&1; then
        API_READY=true
        break
    fi

    sleep 1
done

if [[ "$API_READY" != "true" ]]; then
    echo "❌ API failed to restart."
    echo
    cat .runtime/uvicorn.log || true
    exit 1
fi

echo "✅ Orchestrator API restarted"


echo
echo "🧹 Removing failed instance record:"
echo "   $FAILED_INSTANCE_ID"

HTTP_CODE="$(
    curl -sS \
        -o /tmp/mgai-delete-response.json \
        -w '%{http_code}' \
        -X DELETE \
        "$BASE_URL/api/v1/runtime-instances/$FAILED_INSTANCE_ID"
)"

case "$HTTP_CODE" in
    200)
        echo "✅ Failed instance record removed"
        ;;

    404)
        echo "ℹ️ Failed instance was already absent"
        ;;

    *)
        echo "⚠️ Instance cleanup returned HTTP $HTTP_CODE"
        cat /tmp/mgai-delete-response.json || true
        echo
        echo "Continuing because no Docker container was created."
        ;;
esac


echo
echo "🐳 Verifying no partial container exists..."

docker rm -f \
    mgai-claude2-alpaca-13b-q4-k-s-e65481 \
    >/dev/null 2>&1 || true

echo "✅ Partial container cleanup complete"


echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🚀 Retrying managed multi-GPU launch"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

./run_first_managed_instance_e2e.sh

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🏆 GPU UUID PATCH AND E2E RETRY COMPLETE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "Backup:"
echo "  $BACKUP_DIR"
