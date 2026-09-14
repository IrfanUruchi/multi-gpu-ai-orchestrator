#!/usr/bin/env bash
set -Eeuo pipefail

echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "🔧 Recovering after Docker Desktop / WSL reset"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"

BACKUP_DIR=".backups/wsl-socket-recovery-$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

cp compose.yaml "$BACKUP_DIR/compose.yaml"

echo
echo "🔎 Checking Docker engine..."

if ! docker info >/dev/null 2>&1; then
    echo "❌ Docker Desktop is not ready."
    echo
    echo "From Windows PowerShell run:"
    echo "  wsl --shutdown"
    echo
    echo "Then reopen Docker Desktop and WSL."
    exit 1
fi

echo "✅ Docker engine is responding"

echo
echo "🔎 Checking Docker socket..."

if [[ ! -S /var/run/docker.sock ]]; then
    echo "❌ /var/run/docker.sock is not a Unix socket."
    ls -ld /var/run/docker.sock 2>/dev/null || true
    echo
    echo "Restart Docker Desktop, then rerun this script."
    exit 1
fi

echo "✅ Docker socket is valid"

echo
echo "🛡️ Hardening the socket bind mount..."

python3 <<'PY'
from pathlib import Path


path = Path("compose.yaml")
text = path.read_text(encoding="utf-8")

short_mount = (
    "      - /var/run/docker.sock:"
    "/var/run/docker.sock\n"
)

long_mount = """      - type: bind
        source: /var/run/docker.sock
        target: /var/run/docker.sock
        bind:
          create_host_path: false
"""

if long_mount in text:
    print("✅ Explicit socket bind already configured")

elif short_mount in text:
    text = text.replace(
        short_mount,
        long_mount,
        1,
    )

    path.write_text(
        text,
        encoding="utf-8",
    )

    print("✅ Replaced short socket mount with explicit bind")

else:
    raise RuntimeError(
        "Could not locate the Docker socket mount "
        "inside compose.yaml."
    )
PY

docker compose config >/dev/null

echo "✅ Compose configuration valid"

echo
echo "🧹 Removing stale control-plane container..."

docker rm -f mgai-control-plane \
    >/dev/null 2>&1 || true

echo "✅ Stale container removed"

echo
echo "🚀 Recreating the control plane without rebuilding..."

docker compose up -d \
    --no-build \
    --force-recreate \
    control-plane

echo
echo "⏳ Waiting for control-plane health..."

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
    echo "❌ Control plane failed to start"
    echo
    docker compose logs \
        --tail=200 \
        control-plane

    exit 1
fi

echo "✅ Control plane is healthy"

echo
echo "♻️ Recovering inference containers interrupted by WSL..."

RECOVERED=0

while IFS= read -r CONTAINER_ID; do
    [[ -n "$CONTAINER_ID" ]] || continue

    EXIT_CODE="$(
        docker inspect \
            --format '{{.State.ExitCode}}' \
            "$CONTAINER_ID"
    )"

    NAME="$(
        docker inspect \
            --format '{{.Name}}' \
            "$CONTAINER_ID" \
        | sed 's#^/##'
    )"

    if [[ "$EXIT_CODE" == "255" ]]; then
        echo "   Recovering $NAME"

        docker update \
            --restart unless-stopped \
            "$CONTAINER_ID" \
            >/dev/null

        docker start \
            "$CONTAINER_ID" \
            >/dev/null

        RECOVERED=$((RECOVERED + 1))
    else
        echo "   Leaving $NAME stopped (exit $EXIT_CODE)"
    fi
done < <(
    docker ps -aq \
        --filter label=mgai.managed=true
)

echo "✅ Recovered $RECOVERED interrupted model container(s)"

echo
echo "⏳ Allowing model services to reconnect..."

sleep 8

echo
echo "🔄 Reconciling persisted state..."

./mgai reconcile || true

echo
echo "🤖 Gateway catalog:"

curl -fsS \
    http://127.0.0.1:8000/v1/models \
    | python3 -m json.tool

echo
echo "🐳 Container state:"

docker ps -a \
    --filter name=mgai \
    --format \
    'table {{.ID}}\t{{.Names}}\t{{.Status}}\t{{.Ports}}'

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ WSL / DOCKER RECOVERY COMPLETE"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "No image rebuild was performed."
echo "No model or instance record was deleted."
echo
echo "Backup:"
echo "  $BACKUP_DIR"
