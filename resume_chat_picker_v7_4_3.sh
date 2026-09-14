#!/usr/bin/env bash
set -Eeuo pipefail

JS="backend/web_ui/static/app.js"
CSS="backend/web_ui/static/app.css"

fail() {
    echo "❌ $*" >&2
    exit 1
}

cd "$(git rev-parse --show-toplevel)"

echo
echo "======================================================"
echo " Resuming Chat Picker V7.4.3"
echo "======================================================"
echo

grep -Fq \
  "CHAT_PICKER_INSTANCE_SYNC_V7_4_3_CONTROLLER" \
  "$JS" \
  || fail "V7.4.3 JavaScript patch is missing."

grep -Fq \
  "CHAT_PICKER_INSTANCE_SYNC_V7_4_3" \
  "$CSS" \
  || fail "V7.4.3 CSS patch is missing."

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver exists."
fi

echo "✅ V7.4.3 source patch exists."
echo "✅ No MutationObserver."

if command -v node >/dev/null 2>&1; then
    echo
    echo "🔍 Checking JavaScript with Node..."
    node --check "$JS"
    echo "✅ JavaScript syntax valid."
else
    echo
    echo "ℹ️ Node.js is not installed."
    echo "✅ Skipping optional node --check; not installing extra host packages."
fi

echo
echo "🧪 Running focused tests..."

.venv/bin/python -m pytest -q \
  tests/test_web_ui.py \
  tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."

.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."

docker compose config >/dev/null

echo "✅ Compose valid."

echo
echo "🏗️ Baking V7.4.3..."
echo "   Existing inference containers remain untouched."

docker compose build control-plane

docker image tag \
  multi-gpu-ai-orchestrator:local \
  multi-gpu-ai-orchestrator:chat-picker-v7-4-3-preview

echo
echo "♻️ Recreating ONLY mgai-control-plane..."

docker compose up -d \
  --no-deps \
  --force-recreate \
  control-plane

echo
echo "❤️ Waiting for health..."

HEALTHY=0

for i in $(seq 1 60); do
    if curl -fsS \
      http://127.0.0.1:8000/health \
      >/tmp/mgai-v743-health.json \
      2>/dev/null; then

        HEALTHY=1
        break
    fi

    sleep 1
done

if [[ "$HEALTHY" -ne 1 ]]; then
    echo "❌ Control plane did not become healthy."

    docker compose ps

    docker compose logs \
      --tail=180 \
      control-plane

    exit 1
fi

cat /tmp/mgai-v743-health.json
echo

echo
echo "🔎 Checking baked assets..."

curl -fsS \
  http://127.0.0.1:8000/ui/assets/app.js \
  -o /tmp/mgai-v743-app.js

curl -fsS \
  http://127.0.0.1:8000/ui/assets/app.css \
  -o /tmp/mgai-v743-app.css

grep -Fq \
  "CHAT_PICKER_INSTANCE_SYNC_V7_4_3_CONTROLLER" \
  /tmp/mgai-v743-app.js \
  || fail "Served V7.4.3 JavaScript missing."

grep -Fq \
  "CHAT_PICKER_INSTANCE_SYNC_V7_4_3" \
  /tmp/mgai-v743-app.css \
  || fail "Served V7.4.3 CSS missing."

echo "✅ V7.4.3 assets are live."

echo
echo "🪶 Confirming Torch-free control plane..."

docker exec mgai-control-plane \
  python -c \
  'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch absent")'

echo
echo "🐳 Containers:"
docker compose ps

echo
echo "======================================================"
echo " ✅ CHAT PICKER V7.4.3 IS LIVE"
echo "======================================================"
echo
echo "Expected picker states:"
echo "  ○ Ready to launch"
echo "  ◌ Starting runtime"
echo "  ◌ Loading model"
echo "  ● Running"
echo
echo "And clicking Starting/Loading will NOT launch another instance."
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
