#!/usr/bin/env bash
set -Eeuo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔥 Packaging Multi-GPU AI Orchestrator"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

BACKUP_DIR=".backups/container-appliance-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

for file in \
    Dockerfile \
    compose.yaml \
    .dockerignore \
    .env \
    .env.example \
    mgai \
    requirements.txt
do
    if [[ -f "$file" ]]; then
        cp "$file" "$BACKUP_DIR/$(basename "$file")"
    fi
done

if ! command -v docker >/dev/null 2>&1; then
    echo "❌ Docker is not installed."
    exit 1
fi

if ! docker info >/dev/null 2>&1; then
    echo "❌ Docker daemon is not running."
    exit 1
fi

if ! docker compose version >/dev/null 2>&1; then
    echo "❌ Docker Compose v2 is unavailable."
    exit 1
fi

mkdir -p data

echo
echo "📝 Ensuring container runtime dependencies..."

python3 <<'PY'
from pathlib import Path
import re


path = Path("requirements.txt")

if path.exists():
    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()
else:
    lines = []

required = {
    "fastapi": "fastapi>=0.115,<1",
    "uvicorn": "uvicorn[standard]>=0.30,<1",
    "pydantic": "pydantic>=2.8,<3",
    "httpx": "httpx>=0.28,<1",
}

present = set()

for line in lines:
    stripped = line.strip()

    if not stripped or stripped.startswith("#"):
        continue

    match = re.match(
        r"^([A-Za-z0-9_.-]+)",
        stripped,
    )

    if match:
        present.add(
            match.group(1)
            .lower()
            .replace("_", "-")
        )

for package, requirement in required.items():
    if package not in present:
        lines.append(requirement)
        print(f"  added {requirement}")

path.write_text(
    "\n".join(lines).rstrip() + "\n",
    encoding="utf-8",
)

print("✅ Runtime requirements ready")
PY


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
    CMD curl -fsS \
        http://127.0.0.1:8000/health \
        || exit 1

CMD [
    "uvicorn",
    "backend.main:app",
    "--host",
    "0.0.0.0",
    "--port",
    "8000",
    "--workers",
    "1",
    "--proxy-headers"
]
DOCKERFILE


cat > compose.yaml <<'YAML'
name: multi-gpu-ai-orchestrator

services:
  control-plane:
    build:
      context: .
      dockerfile: Dockerfile

    image: multi-gpu-ai-orchestrator:local
    container_name: mgai-control-plane

    restart: unless-stopped

    ports:
      - "127.0.0.1:${MGAI_PORT:-8000}:8000"

    environment:
      PYTHONUNBUFFERED: "1"
      PYTHONDONTWRITEBYTECODE: "1"

      MGAI_UPSTREAM_HOST: "host.docker.internal"
      MGAI_API_KEY: "${MGAI_API_KEY:-}"

      MGAI_CORS_ORIGINS: >-
        ${MGAI_CORS_ORIGINS:-
        http://localhost:3000,
        http://127.0.0.1:3000,
        http://localhost:8080,
        http://127.0.0.1:8080}

      NVIDIA_VISIBLE_DEVICES: "all"
      NVIDIA_DRIVER_CAPABILITIES: "compute,utility"

    volumes:
      - /var/run/docker.sock:/var/run/docker.sock

      # Persistent orchestrator records.
      - ./data:/app/data

      # Same absolute paths inside the control plane
      # and Docker host. This allows model validation
      # and child-container bind mounts to agree.
      - /mnt:/mnt:ro
      - /home:/home:ro

    extra_hosts:
      - "host.docker.internal:host-gateway"

    gpus: all

    healthcheck:
      test:
        [
          "CMD",
          "curl",
          "-fsS",
          "http://127.0.0.1:8000/health"
        ]
      interval: 10s
      timeout: 5s
      start_period: 20s
      retries: 6
YAML


cat > .dockerignore <<'EOF'
.git
.github
.venv
venv
__pycache__
*.pyc
.pytest_cache
.mypy_cache
.ruff_cache

.backups
.runtime
data

tests
docs

*.log
*.gguf
*.safetensors
*.bin

install_*.sh
fix_*.sh
run_*_e2e.sh
EOF


cat > .env.example <<'EOF'
# Local API port
MGAI_PORT=8000

# Optional compatibility API key.
# Management routes remain local-only in v1.
MGAI_API_KEY=

# Browser clients permitted to call the gateway.
MGAI_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000,http://localhost:8080,http://127.0.0.1:8080
EOF

if [[ ! -f .env ]]; then
    cp .env.example .env
    echo "✅ Created .env"
else
    echo "ℹ️ Preserved existing .env"
fi


cat > mgai <<'BASHCLI'
#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(
    cd "$(dirname "${BASH_SOURCE[0]}")"
    pwd
)"

cd "$ROOT"

compose() {
    docker compose \
        --project-directory "$ROOT" \
        -f "$ROOT/compose.yaml" \
        "$@"
}

wait_until_ready() {
    local port
    port="$(
        awk -F= '
            $1 == "MGAI_PORT" {
                print $2
            }
        ' .env 2>/dev/null \
        | tail -n 1
    )"

    port="${port:-8000}"

    for _ in $(seq 1 60); do
        if curl -fsS \
            "http://127.0.0.1:${port}/health" \
            >/dev/null 2>&1
        then
            echo "✅ Control plane is healthy"
            return 0
        fi

        sleep 1
    done

    echo "❌ Control plane did not become healthy"
    compose logs --tail=200 control-plane
    return 1
}

show_connections() {
    local port
    port="$(
        awk -F= '
            $1 == "MGAI_PORT" {
                print $2
            }
        ' .env 2>/dev/null \
        | tail -n 1
    )"

    port="${port:-8000}"

    echo
    echo "Multi-GPU AI Orchestrator"
    echo
    echo "Dashboard/API:"
    echo "  http://127.0.0.1:${port}"
    echo
    echo "OpenAI-compatible base URL:"
    echo "  http://127.0.0.1:${port}/v1"
    echo
    echo "Models:"
    echo "  http://127.0.0.1:${port}/v1/models"
    echo
    echo "OpenAPI:"
    echo "  http://127.0.0.1:${port}/openapi.json"
    echo
    echo "Swagger:"
    echo "  http://127.0.0.1:${port}/docs"
}

case "${1:-help}" in
    install)
        echo "🔥 Building appliance..."
        compose build --pull

        echo "🚀 Starting appliance..."
        compose up -d

        wait_until_ready
        show_connections
        ;;

    start)
        compose up -d
        wait_until_ready
        show_connections
        ;;

    stop)
        compose stop
        ;;

    down)
        compose down
        ;;

    restart)
        compose restart control-plane
        wait_until_ready
        ;;

    update)
        compose build --pull
        compose up -d
        wait_until_ready
        ;;

    status)
        compose ps
        show_connections
        ;;

    logs)
        compose logs -f \
            --tail="${2:-200}" \
            control-plane
        ;;

    test)
        port="$(
            awk -F= '
                $1 == "MGAI_PORT" {
                    print $2
                }
            ' .env 2>/dev/null \
            | tail -n 1
        )"

        port="${port:-8000}"

        echo "Testing health..."
        curl -fsS \
            "http://127.0.0.1:${port}/health" \
            | python3 -m json.tool

        echo
        echo "Testing compatibility information..."
        curl -fsS \
            "http://127.0.0.1:${port}/api/v1/compatibility" \
            | python3 -m json.tool

        echo
        echo "Testing model catalog..."
        curl -fsS \
            "http://127.0.0.1:${port}/v1/models" \
            | python3 -m json.tool
        ;;

    doctor)
        echo "Docker:"
        docker version \
            --format \
            '  Client {{.Client.Version}} / Server {{.Server.Version}}'

        echo
        echo "Compose:"
        docker compose version

        echo
        echo "NVIDIA:"
        if command -v nvidia-smi >/dev/null 2>&1; then
            nvidia-smi \
                --query-gpu=name,uuid,memory.total \
                --format=csv,noheader
        else
            echo "  nvidia-smi not found on host"
        fi

        echo
        echo "Docker socket:"
        if [[ -S /var/run/docker.sock ]]; then
            echo "  available"
        else
            echo "  unavailable"
        fi

        echo
        compose ps
        ;;

    shell)
        compose exec control-plane bash
        ;;

    openapi)
        show_connections
        ;;

    help|*)
        cat <<'EOF'
Usage: ./mgai COMMAND

Commands:
  install   Build and start the appliance
  start     Start existing appliance
  stop      Stop without deleting
  down      Stop and remove control-plane container
  restart   Restart the control plane
  update    Rebuild and apply updates
  status    Show status and connection URLs
  logs      Follow control-plane logs
  test      Test health and compatibility routes
  doctor    Check Docker, Compose and NVIDIA
  shell     Open a shell inside the appliance
  openapi   Show API connection information
EOF
        ;;
esac
BASHCLI

chmod +x mgai


echo
echo "🔍 Validating Compose configuration..."

docker compose \
    --project-directory "$(pwd)" \
    -f compose.yaml \
    config \
    >/dev/null

echo "✅ Compose configuration valid"


echo
echo "🧹 Stopping development Uvicorn process..."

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


echo
echo "🏗️ Building self-contained appliance..."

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

print("✅ Application import successful")
print("✅ Required routes registered")
'


echo
echo "🚀 Starting self-contained appliance..."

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
    echo "❌ Appliance failed to become healthy"
    echo
    docker compose \
        --project-directory "$(pwd)" \
        -f compose.yaml \
        logs --tail=200 control-plane
    exit 1
fi


echo "✅ Appliance is healthy"


echo
echo "🔌 Testing stable compatibility gateway..."

curl -fsS \
    http://127.0.0.1:8000/api/v1/compatibility \
    | python3 -m json.tool

echo
curl -fsS \
    http://127.0.0.1:8000/v1/models \
    | python3 -m json.tool


echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🏆 SELF-CONTAINED APPLIANCE READY"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "No Python installation workflow."
echo "No virtual environment."
echo "No manual pip installation."
echo "No manual Uvicorn process."
echo
echo "From now on:"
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
