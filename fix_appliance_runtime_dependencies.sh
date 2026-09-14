#!/usr/bin/env bash
set -Eeuo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔧 Separating runtime and development dependencies"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

BACKUP_DIR=".backups/runtime-dependencies-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

for file in \
    Dockerfile \
    compose.yaml \
    requirements-control-plane.txt \
    mgai
do
    if [[ -f "$file" ]]; then
        cp "$file" "$BACKUP_DIR/$(basename "$file")"
    fi
done

echo
echo "📝 Creating minimal control-plane requirements..."

cat > requirements-control-plane.txt <<'EOF'
fastapi>=0.115,<1
uvicorn[standard]>=0.30,<1
pydantic>=2.8,<3
pydantic-settings>=2.5,<3
httpx>=0.28,<1
psutil>=6,<8
nvidia-ml-py>=12,<14
numpy>=2,<3
PyYAML>=6,<7
python-dotenv>=1,<2
Jinja2>=3,<4
EOF

echo "✅ Created requirements-control-plane.txt"
echo "✅ Development requirements.txt preserved unchanged"

if grep -RqsE \
    '(^|[[:space:]])(import[[:space:]]+torch|from[[:space:]]+torch)' \
    backend
then
    INSTALL_TORCH=0
    echo "ℹ️ Backend imports PyTorch"
    echo "   CUDA-enabled PyTorch will be installed correctly"
else
    INSTALL_TORCH=0
    echo "✅ Backend does not import PyTorch"
    echo "   Heavy CUDA Python packages will remain excluded"
fi

cat > Dockerfile <<'DOCKERFILE'
FROM python:3.12-slim-bookworm

ARG MGAI_INSTALL_TORCH=0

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

COPY requirements-control-plane.txt \
     /app/requirements-control-plane.txt

RUN python -m pip install --upgrade pip \
    && python -m pip install \
        -r /app/requirements-control-plane.txt

RUN if [ "$MGAI_INSTALL_TORCH" = "1" ]; then \
        echo "Installing optional CUDA 12.8 PyTorch support"; \
        python -m pip install \
            torch==2.11.0 \
            --index-url \
            https://download.pytorch.org/whl/cu128; \
    else \
        echo "Skipping optional PyTorch installation"; \
    fi

COPY backend /app/backend

RUN mkdir -p \
    /app/data \
    /app/.runtime

EXPOSE 8000

HEALTHCHECK \
    --interval=10s \
    --timeout=5s \
    --start-period=30s \
    --retries=6 \
    CMD curl -fsS \
        http://127.0.0.1:8000/health \
        || exit 1

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--proxy-headers"]
DOCKERFILE

echo "✅ Rebuilt production Dockerfile"

python3 <<'PY'
from pathlib import Path


path = Path("compose.yaml")
text = path.read_text(encoding="utf-8")

dockerfile_marker = """      dockerfile: Dockerfile
"""

build_args = """      args:
        MGAI_INSTALL_TORCH: "${MGAI_INSTALL_TORCH:-0}"
"""

if build_args not in text:
    if dockerfile_marker not in text:
        raise RuntimeError(
            "Could not find Dockerfile configuration "
            "in compose.yaml."
        )

    text = text.replace(
        dockerfile_marker,
        dockerfile_marker + build_args,
        1,
    )

path.write_text(
    text,
    encoding="utf-8",
)

print("✅ Added optional PyTorch build argument")
PY

python3 <<'PY'
from pathlib import Path


path = Path("mgai")
text = path.read_text(encoding="utf-8")

function_marker = """compose() {
    docker compose \\
        --project-directory "$ROOT" \\
        -f "$ROOT/compose.yaml" \\
        "$@"
}
"""

torch_function = """
detect_torch_requirement() {
    if grep -RqsE \\
        '(^|[[:space:]])(import[[:space:]]+torch|from[[:space:]]+torch)' \\
        "$ROOT/backend"
    then
        echo 1
    else
        echo 0
    fi
}
"""

if "detect_torch_requirement()" not in text:
    if function_marker not in text:
        raise RuntimeError(
            "Could not locate compose function in mgai."
        )

    text = text.replace(
        function_marker,
        function_marker + torch_function,
        1,
    )

text = text.replace(
    """        compose build --pull
""",
    """        MGAI_INSTALL_TORCH="$(
            detect_torch_requirement
        )" compose build --pull
""",
)

path.write_text(
    text,
    encoding="utf-8",
)

print("✅ Updated ./mgai install and update")
PY

chmod +x mgai

echo
echo "🔍 Validating Compose configuration..."

MGAI_INSTALL_TORCH="$INSTALL_TORCH" \
docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    config \
    >/dev/null

echo "✅ Compose configuration valid"

echo
echo "📦 Runtime dependencies:"
cat requirements-control-plane.txt

echo
echo "🏗️ Rebuilding control-plane appliance..."
echo "   Optional PyTorch: $INSTALL_TORCH"

MGAI_INSTALL_TORCH="$INSTALL_TORCH" \
docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    build --pull control-plane

echo
echo "🧪 Validating application inside the image..."

MGAI_INSTALL_TORCH="$INSTALL_TORCH" \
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
print("✅ Management API registered")
print("✅ OpenAI compatibility gateway registered")
'

echo
echo "🚀 Starting self-contained appliance..."

MGAI_INSTALL_TORCH="$INSTALL_TORCH" \
docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    up -d \
    --force-recreate \
    control-plane

echo
echo "⏳ Waiting for health endpoint..."

READY=false

for _ in $(seq 1 90); do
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
        logs --tail=250 control-plane
    exit 1
fi

echo "✅ Appliance is healthy"

echo
echo "🔌 Compatibility gateway:"

curl -fsS \
    http://127.0.0.1:8000/api/v1/compatibility \
    | python3 -m json.tool

echo
echo "🤖 Managed models:"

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
echo "🏆 PRODUCTION APPLIANCE READY"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "End-user installation:"
echo "  ./mgai install"
echo
echo "Later boots:"
echo "  ./mgai start"
echo
echo "OpenAI-compatible base URL:"
echo "  http://127.0.0.1:8000/v1"
echo
echo "LM Studio / Open WebUI / other clients:"
echo "  Provider: OpenAI Compatible"
echo "  Base URL: http://127.0.0.1:8000/v1"
echo
echo "No venv."
echo "No pip installation."
echo "No host Python workflow."
echo
echo "Backup:"
echo "  $BACKUP_DIR"
