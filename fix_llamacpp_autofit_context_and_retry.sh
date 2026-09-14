#!/usr/bin/env bash
set -Eeuo pipefail

FAILED_INSTANCE_ID="${FAILED_INSTANCE_ID:-inst_c42095418a18}"
FAILED_CONTAINER_NAME="${FAILED_CONTAINER_NAME:-mgai-claude2-alpaca-13b-q4-k-s-418a18}"
BASE_URL="${BASE_URL:-http://127.0.0.1:8000}"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔧 Fixing llama.cpp VRAM auto-fit"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

BACKUP_DIR=".backups/llamacpp-autofit-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

cp backend/runtime_instances/llamacpp.py \
   "$BACKUP_DIR/llamacpp.py"

cp backend/runtime_instances/router.py \
   "$BACKUP_DIR/router.py"

cp run_first_managed_instance_e2e.sh \
   "$BACKUP_DIR/run_first_managed_instance_e2e.sh"

python <<'PY'
from pathlib import Path


# ---------------------------------------------------------
# Patch llama.cpp container-spec builder
# ---------------------------------------------------------

path = Path(
    "backend/runtime_instances/llamacpp.py"
)

text = path.read_text(
    encoding="utf-8",
)

text = text.replace(
    "    context_size: int = 8192,\n",
    "    context_size: int = 4096,\n",
    1,
)

old_layers = '''        "--parallel",
        str(parallel),
        "--n-gpu-layers",
        "all",
'''

new_layers = '''        "--parallel",
        str(parallel),
        "--fit",
        "on",
'''

if old_layers in text:
    text = text.replace(
        old_layers,
        new_layers,
        1,
    )

elif '"--n-gpu-layers"' in text:
    raise RuntimeError(
        "Found --n-gpu-layers in an unexpected "
        "format. Patch stopped safely."
    )

elif '"--fit"' not in text:
    raise RuntimeError(
        "Could not locate the llama.cpp "
        "parallel/GPU-layer command block."
    )

path.write_text(
    text,
    encoding="utf-8",
)

print(
    "✅ Removed forced --n-gpu-layers all"
)
print(
    "✅ Enabled llama.cpp automatic VRAM fit"
)
print(
    "✅ Changed default context to 4096"
)


# ---------------------------------------------------------
# Patch REST API default
# ---------------------------------------------------------

path = Path(
    "backend/runtime_instances/router.py"
)

text = path.read_text(
    encoding="utf-8",
)

old_default = '''    context_size: int = Field(
        default=8192,
'''

new_default = '''    context_size: int = Field(
        default=4096,
'''

if old_default in text:
    text = text.replace(
        old_default,
        new_default,
        1,
    )

elif "default=4096" not in text:
    raise RuntimeError(
        "Could not locate the REST API "
        "context-size default."
    )

path.write_text(
    text,
    encoding="utf-8",
)

print(
    "✅ Changed REST API context default to 4096"
)


# ---------------------------------------------------------
# Patch E2E launcher to support configurable context
# ---------------------------------------------------------

path = Path(
    "run_first_managed_instance_e2e.sh"
)

text = path.read_text(
    encoding="utf-8",
)

model_line = '''MODEL_PATH="${MODEL_PATH:-/mnt/g/LM Studio models/models/TheBloke/claude2-alpaca-13B-GGUF/claude2-alpaca-13b.Q4_K_S.gguf}"
'''

context_line = '''CONTEXT_SIZE="${CONTEXT_SIZE:-4096}"
'''

if context_line not in text:
    if model_line not in text:
        raise RuntimeError(
            "Could not locate MODEL_PATH in "
            "the E2E launcher."
        )

    text = text.replace(
        model_line,
        model_line + context_line,
        1,
    )

if "export CONTEXT_SIZE\n" not in text:
    export_marker = '''export MODEL_PATH
'''

    if export_marker not in text:
        raise RuntimeError(
            "Could not locate environment exports "
            "in the E2E launcher."
        )

    text = text.replace(
        export_marker,
        export_marker
        + "export CONTEXT_SIZE\n",
        1,
    )

text = text.replace(
    '''    "context_size": 8192,
''',
    '''    "context_size": int(
        os.environ["CONTEXT_SIZE"]
    ),
''',
    1,
)

path.write_text(
    text,
    encoding="utf-8",
)

print(
    "✅ E2E launcher now defaults to 4096 context"
)
print(
    "✅ CONTEXT_SIZE remains configurable"
)
PY


cat > tests/test_llamacpp_autofit.py <<'PY'
from __future__ import annotations

from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


def build_instance(
    tmp_path,
):
    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "instances.json"
        )
    )

    return service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="test",
            host_port=8091,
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


def command_value(
    command: tuple[str, ...],
    flag: str,
) -> str:
    index = command.index(flag)
    return command[index + 1]


def test_default_spec_uses_autofit_and_4096(
    tmp_path,
) -> None:
    instance = build_instance(
        tmp_path
    )

    models = tmp_path / "models"
    models.mkdir()

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(models),
    )

    assert "--n-gpu-layers" not in spec.command
    assert "--fit" in spec.command

    assert command_value(
        spec.command,
        "--fit",
    ) == "on"

    assert command_value(
        spec.command,
        "--ctx-size",
    ) == "4096"

    assert command_value(
        spec.command,
        "--split-mode",
    ) == "layer"

    assert command_value(
        spec.command,
        "--tensor-split",
    ) == "0.6,0.4"


def test_custom_context_remains_supported(
    tmp_path,
) -> None:
    instance = build_instance(
        tmp_path
    )

    models = tmp_path / "models"
    models.mkdir()

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(models),
        context_size=2048,
    )

    assert command_value(
        spec.command,
        "--ctx-size",
    ) == "2048"

    assert "--n-gpu-layers" not in spec.command
PY


echo
echo "🔍 Compiling patch..."

python -m compileall \
    backend/runtime_instances/llamacpp.py \
    backend/runtime_instances/router.py \
    tests/test_llamacpp_autofit.py


echo
echo "🧪 Running auto-fit regression tests..."

pytest -q tests/test_llamacpp_autofit.py


echo
echo "🧪 Running complete test suite..."

pytest -q


echo
echo "🔎 Generated llama.cpp command preview..."

python <<'PY'
from pathlib import Path
from tempfile import TemporaryDirectory

from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


with TemporaryDirectory() as directory:
    root = Path(directory)
    models = root / "models"
    models.mkdir()

    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            root / "instances.json"
        )
    )

    instance = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="preview",
            host_port=8091,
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

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(models),
    )

    print()
    print("   llama-server", end=" ")

    for argument in spec.command:
        print(argument, end=" ")

    print()
    print()

    assert "--n-gpu-layers" not in spec.command
    assert "--fit" in spec.command
PY


echo
echo "🧹 Removing failed container..."

docker rm -f \
    "$FAILED_CONTAINER_NAME" \
    >/dev/null 2>&1 || true

echo "✅ Failed container removed"


echo
echo "🧹 Reconciling failed instance record..."

curl -sS \
    -X POST \
    "$BASE_URL/api/v1/runtime-instances/$FAILED_INSTANCE_ID/reconcile" \
    >/tmp/mgai-reconcile.json \
    2>/dev/null || true


echo
echo "🧹 Removing failed instance record..."

DELETE_CODE="$(
    curl -sS \
        -o /tmp/mgai-delete.json \
        -w '%{http_code}' \
        -X DELETE \
        "$BASE_URL/api/v1/runtime-instances/$FAILED_INSTANCE_ID" \
        2>/dev/null || true
)"

case "$DELETE_CODE" in
    200)
        echo "✅ Failed instance record removed"
        ;;

    404)
        echo "ℹ️ Failed instance record already absent"
        ;;

    *)
        echo "⚠️ Initial record deletion returned:"
        echo "   HTTP ${DELETE_CODE:-unavailable}"

        cat /tmp/mgai-delete.json \
            2>/dev/null || true

        echo
        echo "Trying container-state cleanup through API..."

        curl -sS \
            -X DELETE \
            "$BASE_URL/api/v1/runtime-instances/$FAILED_INSTANCE_ID/container" \
            >/tmp/mgai-container-delete.json \
            2>/dev/null || true

        curl -sS \
            -X DELETE \
            "$BASE_URL/api/v1/runtime-instances/$FAILED_INSTANCE_ID" \
            >/tmp/mgai-delete-retry.json \
            2>/dev/null || true

        echo "✅ Cleanup retry completed"
        ;;
esac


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
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🚀 Retrying with automatic fit + 4096 context"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo

CONTEXT_SIZE=4096 \
    ./run_first_managed_instance_e2e.sh


echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🏆 AUTO-FIT PATCH AND E2E RETRY COMPLETE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "Backup:"
echo "  $BACKUP_DIR"
