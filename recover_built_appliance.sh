#!/usr/bin/env bash
set -Eeuo pipefail

IMAGE="multi-gpu-ai-orchestrator:local"
BASE_URL="http://127.0.0.1:8000"

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔧 Recovering already-built appliance"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

if ! docker image inspect "$IMAGE" >/dev/null 2>&1; then
    echo "❌ Built image not found: $IMAGE"
    echo "The previous build may not have completed."
    exit 1
fi

echo "✅ Existing appliance image found"
echo "✅ No rebuild will be performed"

echo
echo "🔍 Validating routes through FastAPI OpenAPI..."

docker run \
    --rm \
    --entrypoint python \
    "$IMAGE" \
    -c '
from backend.main import app

schema = app.openapi()
paths = set(schema.get("paths", {}))

required = {
    "/health",
    "/api/v1/runtime-instances",
    "/api/v1/compatibility",
    "/v1/models",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
    "/v1/messages",
}

missing = required - paths

if missing:
    print("Available paths:")
    for path in sorted(paths):
        print(" ", path)

    raise RuntimeError(
        "Actually missing routes: "
        + ", ".join(sorted(missing))
    )

print("✅ FastAPI application imported")
print("✅ Runtime Instances API registered")
print("✅ Universal compatibility gateway registered")
print(f"✅ OpenAPI contains {len(paths)} paths")
'

echo
echo "🛠️ Adding './mgai validate' command..."

python3 <<'PY'
from pathlib import Path


path = Path("mgai")

if not path.exists():
    raise RuntimeError(
        "The ./mgai launcher does not exist."
    )

text = path.read_text(
    encoding="utf-8",
)

validate_block = '''    validate)
        compose exec -T control-plane python -c '
from backend.main import app

paths = set(
    app.openapi().get("paths", {})
)

required = {
    "/health",
    "/api/v1/runtime-instances",
    "/api/v1/compatibility",
    "/v1/models",
    "/v1/chat/completions",
}

missing = required - paths

if missing:
    raise RuntimeError(
        "Missing routes: "
        + ", ".join(sorted(missing))
    )

print("Application routes are valid")
print("Registered OpenAPI paths:", len(paths))
'
        ;;

'''

if "    validate)" not in text:
    marker = "    openapi)\n"

    if marker in text:
        text = text.replace(
            marker,
            validate_block + marker,
            1,
        )
    else:
        marker = "    help|*)\n"

        if marker not in text:
            raise RuntimeError(
                "Could not locate mgai command cases."
            )

        text = text.replace(
            marker,
            validate_block + marker,
            1,
        )

if "  validate  Validate application routes" not in text:
    help_marker = "  test      Test health and compatibility routes\n"

    if help_marker in text:
        text = text.replace(
            help_marker,
            help_marker
            + "  validate  Validate application routes\n",
            1,
        )

path.write_text(
    text,
    encoding="utf-8",
)

print("✅ Added ./mgai validate")
PY

chmod +x mgai

echo
echo "🧹 Ensuring development Uvicorn is stopped..."

if [[ -f .runtime/uvicorn.pid ]]; then
    DEV_PID="$(
        cat .runtime/uvicorn.pid \
        2>/dev/null || true
    )"

    if [[ -n "$DEV_PID" ]]; then
        kill "$DEV_PID" \
            2>/dev/null || true
    fi
fi

pkill -f \
    "uvicorn backend.main:app" \
    2>/dev/null || true

sleep 2

echo
echo "🚀 Starting the existing image without rebuilding..."

docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    up -d \
    --no-build \
    --force-recreate \
    control-plane

echo
echo "⏳ Waiting for appliance health..."

READY=false

for _ in $(seq 1 90); do
    if curl -fsS \
        "$BASE_URL/health" \
        >/dev/null 2>&1
    then
        READY=true
        break
    fi

    sleep 1
done

if [[ "$READY" != "true" ]]; then
    echo "❌ Appliance failed to become healthy"
    echo

    docker compose \
        --project-directory "$(pwd)" \
        -f compose.yaml \
        logs --tail=250 control-plane

    exit 1
fi

echo "✅ Self-contained appliance is healthy"

echo
echo "🔍 Verifying routes through the running HTTP API..."

curl -fsS \
    "$BASE_URL/openapi.json" \
    > /tmp/mgai-openapi.json

python3 <<'PY'
import json
from pathlib import Path


schema = json.loads(
    Path(
        "/tmp/mgai-openapi.json"
    ).read_text(
        encoding="utf-8"
    )
)

paths = set(
    schema.get("paths", {})
)

required = {
    "/health",
    "/api/v1/runtime-instances",
    "/api/v1/compatibility",
    "/v1/models",
    "/v1/chat/completions",
    "/v1/completions",
    "/v1/embeddings",
    "/v1/responses",
    "/v1/messages",
}

missing = required - paths

if missing:
    print("Available HTTP paths:")

    for path in sorted(paths):
        print(" ", path)

    raise RuntimeError(
        "HTTP API is missing: "
        + ", ".join(sorted(missing))
    )

print(
    f"✅ Running API exposes "
    f"{len(paths)} OpenAPI paths"
)

for path in sorted(required):
    print(f"   ✅ {path}")
PY

echo
echo "🔌 Compatibility gateway information:"

curl -fsS \
    "$BASE_URL/api/v1/compatibility" \
    | python3 -m json.tool

API_KEY="$(
    grep '^MGAI_API_KEY=' .env \
        2>/dev/null \
        | tail -n 1 \
        | cut -d= -f2- \
        || true
)"

echo
echo "🤖 Models exposed through the stable gateway:"

if [[ -n "$API_KEY" ]]; then
    curl -fsS \
        -H "Authorization: Bearer $API_KEY" \
        "$BASE_URL/v1/models" \
        | python3 -m json.tool
else
    curl -fsS \
        "$BASE_URL/v1/models" \
        | python3 -m json.tool
fi

echo
echo "🐳 Appliance status:"

docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    ps

echo
echo "🧪 Running packaged validation command..."

./mgai validate

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🏆 SELF-CONTAINED APPLIANCE IS RUNNING"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "No virtual environment required."
echo "No host Python server required."
echo "No manual Uvicorn command required."
echo
echo "End-user commands:"
echo "  ./mgai start"
echo "  ./mgai stop"
echo "  ./mgai status"
echo "  ./mgai logs"
echo "  ./mgai validate"
echo
echo "OpenAI-compatible base URL:"
echo "  http://127.0.0.1:8000/v1"
echo
echo "OpenAPI schema:"
echo "  http://127.0.0.1:8000/openapi.json"
echo
echo "Swagger:"
echo "  http://127.0.0.1:8000/docs"
