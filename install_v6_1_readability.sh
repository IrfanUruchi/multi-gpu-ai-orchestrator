#!/usr/bin/env bash
set -Eeuo pipefail

IMAGE_LOCAL="multi-gpu-ai-orchestrator:local"
IMAGE_PREVIEW="multi-gpu-ai-orchestrator:chat-first-v6-1-preview"
CONTAINER="mgai-control-plane"
CSS_FILE="backend/web_ui/static/app.css"
JS_FILE="backend/web_ui/static/app.js"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "================================================"
echo " Multi-GPU AI Orchestrator — V6.1 Readability"
echo "================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -f "$CSS_FILE" ]] || fail "Missing $CSS_FILE"
[[ -f "$JS_FILE" ]] || fail "Missing $JS_FILE"

grep -Fq "CHAT_FIRST_V6" "$CSS_FILE" \
    || fail "Chat-First V6 CSS marker was not found."

echo "🔎 Checking repository changes..."

ALLOWED_FILES=(
    "backend/web_ui/static/index.html"
    "backend/web_ui/static/app.css"
    "backend/web_ui/static/app.js"
    "tests/test_web_ui.py"
)

mapfile -t CHANGED_FILES < <(
    {
        git diff --name-only
        git diff --cached --name-only
    } | sort -u
)

for changed in "${CHANGED_FILES[@]}"; do
    allowed=0

    for expected in "${ALLOWED_FILES[@]}"; do
        if [[ "$changed" == "$expected" ]]; then
            allowed=1
            break
        fi
    done

    if [[ "$allowed" -ne 1 ]]; then
        fail "Unexpected tracked change: $changed"
    fi
done

echo "✅ Only expected frontend preview files are modified."

BACKUP_DIR=".backups/chat-first-v6-1-readability/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$BACKUP_DIR"

cp "$CSS_FILE" "$BACKUP_DIR/app.css.before-v6-1"

echo
echo "🔠 Installing the V6.1 typography and scale pass..."

.venv/bin/python - "$CSS_FILE" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
css = path.read_text(encoding="utf-8")

pattern = re.compile(
    r"\n?/\* CHAT_FIRST_V6_1_READABILITY START \*/"
    r".*?"
    r"/\* CHAT_FIRST_V6_1_READABILITY END \*/\s*\Z",
    re.DOTALL,
)

css = pattern.sub("", css).rstrip() + "\n\n"

patch = r'''
/* CHAT_FIRST_V6_1_READABILITY START */

/*
 * Readability pass for normal 100% browser zoom.
 * Keeps the compact Chat-first structure while removing
 * the 7-10px admin-console typography.
 */

:root {
    --sidebar-width: 184px;
}

body {
    font-size: 16px;
}

/* Application rail */

.sidebar {
    padding-right: 14px;
    padding-left: 14px;
}

.brand {
    gap: 11px;
}

.brand-symbol {
    width: 41px;
    height: 41px;
    font-size: 12px;
}

.brand-text strong {
    font-size: 15px;
}

.brand-text span {
    font-size: 11px;
    line-height: 1.35;
}

.navigation {
    gap: 5px;
}

.nav-button {
    min-height: 48px;
    gap: 11px;
    padding: 10px 11px;
    font-size: 15px;
}

.nav-symbol {
    width: 21px;
    font-size: 19px;
}

.sidebar-status {
    min-height: 54px;
    padding: 11px;
}

.sidebar-status strong {
    font-size: 11px;
}

.sidebar-status span:last-child {
    font-size: 10px;
}

.sidebar-footer a {
    font-size: 10px;
}

/* Main shell */

.header {
    min-height: 82px;
}

.header-copy p {
    margin-bottom: 4px;
    font-size: 10px;
}

.header-copy h1 {
    font-size: 30px;
}

.connection-chip {
    min-height: 37px;
    padding-right: 13px;
    padding-left: 13px;
    font-size: 10px;
}

.icon-button {
    width: 39px;
    height: 39px;
}

.page {
    padding-top: 24px;
}

.page-intro {
    margin-bottom: 20px;
}

.page-intro h2 {
    font-size: 25px;
}

.page-intro p {
    margin-top: 6px;
    font-size: 14px;
    line-height: 1.5;
}

.surface {
    padding: 24px;
}

.section-header h2 {
    font-size: 19px;
}

.section-header p {
    font-size: 13px;
    line-height: 1.5;
}

/* Shared controls */

.button {
    min-height: 43px;
    padding: 10px 16px;
    font-size: 13px;
}

.text-button {
    font-size: 12px;
}

.badge {
    min-height: 26px;
    padding: 4px 9px;
    font-size: 10px;
}

.search-control input {
    padding-top: 13px;
    padding-bottom: 13px;
    font-size: 15px;
}

.select-control,
.field input,
.field select,
.field textarea {
    min-height: 44px;
    padding: 11px 12px;
    font-size: 14px;
}

/* Chat */

.chat-header {
    min-height: 74px;
    padding: 11px 16px;
}

.model-trigger {
    padding: 8px 10px;
}

.model-trigger-copy strong {
    font-size: 15px;
}

.model-trigger-copy small {
    margin-top: 2px;
    font-size: 11px;
}

.chat-metrics > span {
    min-height: 37px;
    padding-right: 10px;
    padding-left: 10px;
}

.chat-metrics small {
    font-size: 10px;
}

.chat-metrics strong {
    font-size: 11px;
}

.chat-model-summary {
    padding-top: 10px;
    padding-bottom: 10px;
}

.chat-model-loading,
.chat-model-unavailable {
    font-size: 13px;
}

.chat-empty-mark {
    width: 50px;
    height: 50px;
    font-size: 23px;
}

.chat-empty-state strong {
    font-size: 21px;
}

.chat-empty-state p {
    max-width: 520px;
    font-size: 14px;
    line-height: 1.65;
}

.chat-message {
    width: min(960px, 100%);
}

.message-avatar {
    width: 37px;
    height: 37px;
    font-size: 9px;
}

.message-header strong {
    font-size: 12px;
}

.message-header button {
    font-size: 11px;
}

.message-content {
    font-size: 16.5px;
    line-height: 1.72;
}

.message-content pre {
    font-size: 14px;
    line-height: 1.6;
}

.chat-composer {
    width: min(960px, 100%);
}

.chat-composer textarea {
    min-height: 60px;
    padding: 15px 16px 7px;
    font-size: 16px;
}

.composer-footer > span {
    font-size: 10px;
}

.send-button {
    min-width: 92px;
    min-height: 37px;
    padding-right: 13px;
    padding-left: 13px;
    font-size: 12px;
}

/* Conversation history */

.chat-history-panel {
    width: min(370px, calc(100% - 32px));
}

.chat-history-header strong {
    font-size: 16px;
}

.chat-history-header span {
    font-size: 11px;
}

.chat-history-empty {
    font-size: 12px;
}

.chat-history-item {
    min-height: 68px;
    padding: 11px;
}

.chat-history-item-title {
    font-size: 13px;
}

.chat-history-item-model {
    font-size: 11px;
}

.chat-history-item-time {
    font-size: 10px;
}

/* Model command palette */

.model-command-header span {
    font-size: 10px;
}

.model-command-header h2 {
    font-size: 22px;
}

.model-command-search input {
    font-size: 15px;
}

.model-command-section-title {
    font-size: 10px;
}

.model-command-item {
    min-height: 64px;
    padding: 10px 11px;
}

.model-command-item-icon {
    width: 38px;
    height: 38px;
    font-size: 11px;
}

.model-command-item-copy strong {
    font-size: 14px;
}

.model-command-item-copy small {
    font-size: 11px;
}

.model-command-item-status {
    font-size: 11px;
}

.model-command-empty {
    font-size: 13px;
}

.model-command-confirm span {
    font-size: 9px;
}

.model-command-confirm strong {
    font-size: 14px;
}

.model-command-confirm small {
    font-size: 11px;
}

/* Model library */

.model-item {
    min-height: 250px;
    padding: 20px;
}

.model-main h3 {
    font-size: 18px;
}

.model-main p {
    margin-top: 6px;
    font-size: 11px;
}

.model-badges {
    margin-top: 11px;
}

.model-spec {
    padding-top: 10px;
}

.model-spec span {
    font-size: 9px;
}

.model-spec strong {
    margin-top: 5px;
    font-size: 12px;
}

/* Advanced launch */

.planner-chip {
    min-height: 30px;
    font-size: 10px;
}

.field > span,
.field-title {
    font-size: 12px;
}

.segment {
    min-height: 72px;
    padding: 11px;
}

.segment strong {
    font-size: 13px;
}

.segment small {
    margin-top: 4px;
    font-size: 10px;
}

.advanced-options summary {
    font-size: 13px;
}

.gpu-option {
    min-height: 60px;
    padding: 11px;
}

.gpu-option-copy strong {
    font-size: 12px;
}

.gpu-option-copy span {
    margin-top: 3px;
    font-size: 10px;
}

.empty-state strong {
    font-size: 15px;
}

.empty-state p {
    max-width: 390px;
    font-size: 11px;
}

.plan-summary h3 {
    font-size: 18px;
}

.plan-summary p {
    font-size: 12px;
}

.plan-metric span {
    font-size: 9px;
}

.plan-metric strong {
    font-size: 11px;
}

.plan-gpu strong {
    font-size: 12px;
}

.plan-gpu span {
    font-size: 14px;
}

/* Runtime instances */

.runtime-filter {
    min-height: 34px;
    font-size: 11px;
}

.instance-item {
    padding: 19px;
}

.instance-header h3 {
    font-size: 16px;
}

.instance-header p {
    margin-top: 5px;
    font-size: 10px;
}

.instance-spec span {
    font-size: 9px;
}

.instance-spec strong {
    margin-top: 5px;
    font-size: 11px;
}

.instance-error {
    font-size: 11px;
}

/* Overview */

.summary-item {
    min-height: 116px;
    padding: 19px;
}

.summary-item span {
    font-size: 12px;
}

.summary-item strong {
    margin-top: 11px;
    font-size: 31px;
}

.summary-item small {
    margin-top: 5px;
    font-size: 10px;
}

.gpu-item,
.serving-item {
    padding: 15px;
}

.gpu-item h3,
.serving-item h3 {
    font-size: 13px;
}

.gpu-item p,
.serving-item p {
    margin-top: 4px;
    font-size: 10px;
}

.meta-row {
    margin-top: 8px;
    font-size: 10px;
}

.data-row {
    min-height: 64px;
}

.data-row strong {
    font-size: 12px;
}

.data-row small {
    margin-top: 3px;
    font-size: 10px;
}

/* Drawers, modals and feedback */

.loading-state {
    font-size: 12px;
}

.drawer-header p {
    font-size: 10px;
}

.drawer-header h2 {
    font-size: 22px;
}

.modal h2 {
    font-size: 18px;
}

.modal pre {
    font-size: 12px;
}

.toast strong {
    font-size: 12px;
}

.toast span {
    font-size: 11px;
}

/* Preserve the compact rail at narrower widths. */

@media (max-width: 1200px) {
    :root {
        --sidebar-width: 172px;
    }
}

@media (max-width: 900px) {
    :root {
        --sidebar-width: 76px;
    }
}

@media (max-width: 680px) {
    :root {
        --sidebar-width: 0px;
    }

    .header-copy h1 {
        font-size: 24px;
    }

    .message-content {
        font-size: 15px;
    }

    .chat-empty-state p {
        font-size: 13px;
    }
}

/* CHAT_FIRST_V6_1_READABILITY END */
'''

path.write_text(css + patch.strip() + "\n", encoding="utf-8")
PY

grep -Fq "CHAT_FIRST_V6_1_READABILITY" "$CSS_FILE" \
    || fail "The readability marker was not installed."

if grep -Fq "MutationObserver" "$JS_FILE"; then
    fail "MutationObserver exists in application JavaScript."
fi

echo "✅ Readability CSS installed."
echo "✅ Application JavaScript remains observer-free."

echo
echo "🧪 Running frontend tests..."
.venv/bin/python -m pytest -q tests/test_web_ui.py

echo
echo "🪶 Confirming Torch-free application..."
.venv/bin/python -m pytest -q tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete test suite..."
.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."
docker compose config >/dev/null
echo "✅ Compose configuration valid."

echo
echo "🏗️ Baking V6.1 into the Docker image..."
echo "   Inference runtime containers remain untouched."

docker compose build control-plane
docker image tag "$IMAGE_LOCAL" "$IMAGE_PREVIEW"

echo "✅ Tagged $IMAGE_PREVIEW"

echo
echo "♻️ Recreating only mgai-control-plane..."

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo
echo "❤️ Waiting for control-plane health..."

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
    docker compose ps
    docker compose logs --tail=150 control-plane
    fail "Control plane did not become healthy."
fi

cat "$TMP_DIR/health.json"
echo

echo
echo "🔎 Validating the CSS served from the baked image..."

curl -fsS \
    -o "$TMP_DIR/app.css" \
    http://127.0.0.1:8000/ui/assets/app.css

grep -Fq "CHAT_FIRST_V6_1_READABILITY" "$TMP_DIR/app.css" \
    || fail "The rebuilt container is not serving V6.1 CSS."

SOURCE_SHA="$(sha256sum "$CSS_FILE" | awk '{print $1}')"
SERVED_SHA="$(sha256sum "$TMP_DIR/app.css" | awk '{print $1}')"

[[ "$SOURCE_SHA" == "$SERVED_SHA" ]] \
    || fail "Served CSS differs from repository CSS."

echo "✅ Served CSS exactly matches the V6.1 source."

echo
echo "🪶 Verifying the production container remains Torch-free..."

docker exec "$CONTAINER" \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

cat > "$BACKUP_DIR/rollback_v6_1_readability.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp "$BACKUP_DIR/app.css.before-v6-1" \
   "backend/web_ui/static/app.css"

.venv/bin/python -m pytest -q tests/test_web_ui.py
.venv/bin/python -m pytest -q tests/test_control_plane_without_torch.py
.venv/bin/python -m pytest -q

docker compose build control-plane
docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo "✅ V6.1 readability pass rolled back."
ROLLBACK

chmod +x "$BACKUP_DIR/rollback_v6_1_readability.sh"

echo
echo "🐳 Current container state:"
docker compose ps

echo
echo "📋 Repository state:"
git status --short

echo
echo "================================================"
echo " ✅ V6.1 READABILITY PASS IS BAKED INTO DOCKER"
echo "================================================"
echo
echo "No Git commit or release tag was created."
echo "No inference runtime container was stopped."
echo
echo "Rollback:"
echo "  $BACKUP_DIR/rollback_v6_1_readability.sh"
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#chat"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
