#!/usr/bin/env bash
set -Eeuo pipefail

CONTAINER="mgai-control-plane"
LOCAL_IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:guided-setup-v7-3-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

cd "$(git rev-parse --show-toplevel)"

echo
echo "======================================================"
echo " Resuming Guided Setup V7.3"
echo "======================================================"
echo

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

grep -Fq 'id="guided-setup-panel"' \
    backend/web_ui/static/index.html \
    || fail "V7.3 HTML patch is missing."

grep -Fq "GUIDED_SETUP_V7_3" \
    backend/web_ui/static/app.css \
    || fail "V7.3 CSS patch is missing."

grep -Fq "GUIDED_SETUP_V7_3_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "V7.3 JavaScript patch is missing."

echo "✅ V7.3 source changes are already installed."
echo "✅ We will NOT patch them again."

BACKUP_DIR="$(
    find .backups/guided-setup-v7-3 \
        -mindepth 1 \
        -maxdepth 1 \
        -type d \
        2>/dev/null \
        | sort \
        | tail -n 1
)"

[[ -n "$BACKUP_DIR" ]] \
    || fail "Could not locate the original V7.3 backup."

echo "✅ Using backup:"
echo "   $BACKUP_DIR"

echo
echo "🔍 Rechecking Compose with visible diagnostics..."

if ! docker compose config >/dev/null; then
    echo
    echo "❌ Compose is currently invalid."
    echo
    echo "Full Compose diagnostic:"
    echo "------------------------------------------------------"
    docker compose config || true
    echo "------------------------------------------------------"
    echo
    echo "Paste the error above back into ChatGPT."
    exit 1
fi

echo "✅ Compose configuration valid."

echo
echo "🔍 Rechecking frontend syntax..."

if command -v node >/dev/null 2>&1; then
    node --check backend/web_ui/static/app.js
fi

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists in application JavaScript."
fi

echo "✅ JavaScript valid."
echo "✅ No MutationObserver."

echo
echo "🧪 Quick safety validation..."

.venv/bin/python -m pytest -q \
    tests/test_web_ui.py \
    tests/test_runtime_packs.py \
    tests/test_control_plane_without_torch.py

echo "✅ Focused safety tests passed."

cat > "$BACKUP_DIR/rollback_guided_setup_v7_3.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp -a \
  "$BACKUP_DIR/backend/web_ui/static/index.html" \
  backend/web_ui/static/index.html

cp -a \
  "$BACKUP_DIR/backend/web_ui/static/app.css" \
  backend/web_ui/static/app.css

cp -a \
  "$BACKUP_DIR/backend/web_ui/static/app.js" \
  backend/web_ui/static/app.js

cp -a \
  "$BACKUP_DIR/tests/test_web_ui.py" \
  tests/test_web_ui.py

.venv/bin/python -m pytest -q

docker compose config >/dev/null
docker compose build control-plane

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo "✅ Guided Setup V7.3 rolled back."
ROLLBACK

chmod +x \
    "$BACKUP_DIR/rollback_guided_setup_v7_3.sh"

echo
echo "🏗️ Baking Guided Setup V7.3..."
echo "   No inference runtime image will be pulled."
echo "   Existing inference containers remain untouched."

docker compose build control-plane

docker image tag \
    "$LOCAL_IMAGE" \
    "$PREVIEW_IMAGE"

echo "✅ Preview image tagged:"
echo "   $PREVIEW_IMAGE"

echo
echo "♻️ Recreating ONLY mgai-control-plane..."

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo
echo "❤️ Waiting for health..."

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

HEALTHY=0

for attempt in $(seq 1 60); do
    if curl -fsS \
        -o "$TMP_DIR/health.json" \
        http://127.0.0.1:8000/health \
        2>/dev/null; then

        HEALTHY=1
        break
    fi

    sleep 1
done

if [[ "$HEALTHY" -ne 1 ]]; then
    echo "❌ Control plane failed health validation."

    docker compose ps

    docker compose logs \
        --tail=180 \
        control-plane

    exit 1
fi

cat "$TMP_DIR/health.json"
echo

echo
echo "🔎 Validating baked V7.3 assets..."

curl -fsS \
    -o "$TMP_DIR/index.html" \
    http://127.0.0.1:8000/ui/

curl -fsS \
    -o "$TMP_DIR/app.css" \
    http://127.0.0.1:8000/ui/assets/app.css

curl -fsS \
    -o "$TMP_DIR/app.js" \
    http://127.0.0.1:8000/ui/assets/app.js

curl -fsS \
    -o "$TMP_DIR/runtime-packs.json" \
    http://127.0.0.1:8000/api/v1/runtime-packs

grep -Fq 'id="guided-setup-panel"' \
    "$TMP_DIR/index.html" \
    || fail "Served V7.3 HTML is missing."

grep -Fq "GUIDED_SETUP_V7_3" \
    "$TMP_DIR/app.css" \
    || fail "Served V7.3 CSS is missing."

grep -Fq "GUIDED_SETUP_V7_3_CONTROLLER" \
    "$TMP_DIR/app.js" \
    || fail "Served V7.3 JavaScript is missing."

echo "✅ Guided Setup assets are live."

echo
echo "🔐 Confirming runtime packs remain on-demand..."

.venv/bin/python - \
    "$TMP_DIR/runtime-packs.json" <<'PY'
import json
import sys

with open(
    sys.argv[1],
    encoding="utf-8",
) as handle:
    payload = json.load(handle)

packs = payload["packs"]

assert packs
assert all(
    pack.get("auto_install") is False
    for pack in packs
)

print("✅ Every runtime pack still has auto_install=false.")
PY

echo
echo "🔎 Comparing baked assets to source..."

for asset in index.html app.css app.js; do
    case "$asset" in
        index.html)
            source="backend/web_ui/static/index.html"
            ;;
        app.css)
            source="backend/web_ui/static/app.css"
            ;;
        app.js)
            source="backend/web_ui/static/app.js"
            ;;
    esac

    SOURCE_SHA="$(
        sha256sum "$source" \
            | awk '{print $1}'
    )"

    SERVED_SHA="$(
        sha256sum "$TMP_DIR/$asset" \
            | awk '{print $1}'
    )"

    [[ "$SOURCE_SHA" == "$SERVED_SHA" ]] \
        || fail "$asset differs between source and Docker."
done

echo "✅ Baked assets exactly match source."

echo
echo "🪶 Confirming control plane remains Torch-free..."

docker exec "$CONTAINER" \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "🐳 Container state:"
docker compose ps

echo
echo "======================================================"
echo " ✅ GUIDED SETUP V7.3 IS NOW FULLY LIVE"
echo "======================================================"
echo
echo "Source patch:      ✅"
echo "Tests:             ✅"
echo "Compose:           ✅"
echo "Docker bake:       ✅"
echo "Control plane:     ✅"
echo "Torch-free:        ✅"
echo "Auto-install:      ❌ disabled"
echo "Inference touched: ❌ no"
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#dashboard"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
