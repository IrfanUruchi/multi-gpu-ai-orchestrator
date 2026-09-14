#!/usr/bin/env bash
set -Eeuo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔧 Fixing appliance Dockerfile CMD"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

BACKUP_DIR=".backups/dockerfile-cmd-fix-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

if [[ -f Dockerfile ]]; then
    cp Dockerfile "$BACKUP_DIR/Dockerfile"
fi

cat > Dockerfile <<'DOCKERFILE'
FROM python:3.12-slim-bookworm

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y \
        --no-install-recommends \
        ca-certificates \
        curl \
        docker.io \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt /app/requirements.txt

RUN python -m pip install \
    --upgrade pip \
    && python -m pip install \
        -r /app/requirements.txt

COPY backend /app/backend

RUN mkdir -p \
    /app/data \
    /app/.runtime

EXPOSE 8000

HEALTHCHECK \
    --interval=10s \
    --timeout=5s \
    --start-period=20s \
    --retries=6 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
DOCKERFILE

echo "✅ Dockerfile CMD corrected"

echo
echo "🔍 Validating Compose configuration..."

docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    config \
    >/dev/null

echo "✅ Compose configuration valid"

echo
echo "🏗️ Rebuilding self-contained appliance..."

docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    build --pull

echo
echo "🧪 Validating application routes inside image..."

docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    run \
    --rm \
    --no-deps \
    --entrypoint python \
    control-plane \
    -c '
from backend.main import app

paths = {
    getattr(route, "path", None)
    for route in app.routes
}

required = {
    "/health",
    "/v1/models",
    "/v1/chat/completions",
    "/api/v1/compatibility",
    "/api/v1/runtime-instances",
}

missing = required - paths

if missing:
    raise RuntimeError(
        "Missing routes: "
        + ", ".join(sorted(missing))
    )

print("✅ Application imported successfully")
print("✅ Required API routes registered")
'

echo
echo "🚀 Starting appliance..."

docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    up -d

echo
echo "⏳ Waiting for appliance health..."

READY=false

for _ in $(seq 1 60); do
    if curl -fsS \
        http://127.0.0.1:8000/health \
        >/dev/null 2>&1
    then
        READY=true
        break
    fi

    sleep 1
done

if [[ "$READY" != "true" ]]; then
    echo "❌ Appliance did not become healthy"
    echo
    docker compose \
        --project-directory "$(pwd)" \
        -f compose.yaml \
        logs --tail=200 control-plane
    exit 1
fi

echo "✅ Appliance is healthy"

echo
echo "🔌 Compatibility information:"

curl -fsS \
    http://127.0.0.1:8000/api/v1/compatibility \
    | python3 -m json.tool

echo
echo "🤖 Stable model catalog:"

curl -fsS \
    http://127.0.0.1:8000/v1/models \
    | python3 -m json.tool

echo
echo "🐳 Appliance status:"

docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    ps

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🏆 SELF-CONTAINED APPLIANCE READY"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "No venv required for users."
echo "No pip commands required."
echo "No manual Uvicorn process."
echo
echo "Commands:"
echo "  ./mgai start"
echo "  ./mgai stop"
echo "  ./mgai status"
echo "  ./mgai logs"
echo "  ./mgai update"
echo
echo "OpenAI-compatible base URL:"
echo "  http://127.0.0.1:8000/v1"
echo
echo "Swagger:"
echo "  http://127.0.0.1:8000/docs"
echo
echo "Backup:"
echo "  $BACKUP_DIR"
