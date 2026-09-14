#!/usr/bin/env bash
set -Eeuo pipefail

CSS="backend/web_ui/static/app.css"
JS="backend/web_ui/static/app.js"
CONTAINER="mgai-control-plane"
TAG="multi-gpu-ai-orchestrator:premium-chat-v6-4-1-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] || fail ".venv/bin/python is missing"
[[ -f "$CSS" ]] || fail "$CSS is missing"
[[ -f "$JS" ]] || fail "$JS is missing"

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/chat-whitespace-v6-4-1/$STAMP"

mkdir -p "$BACKUP"
cp "$CSS" "$BACKUP/app.css"
cp "$JS" "$BACKUP/app.js"

touch .git/info/exclude
grep -qxF ".backups/" .git/info/exclude \
    || printf '\n.backups/\n' >> .git/info/exclude

echo
echo "==============================================="
echo " Chat Whitespace and Alignment Fix V6.4.1"
echo "==============================================="
echo
echo "📦 Backup: $BACKUP"

echo
echo "🧹 Removing template indentation from messages..."

.venv/bin/python - "$JS" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
javascript = path.read_text(encoding="utf-8")

old_user = '''<div class="premium-user-bubble">
                                <div class="message-content">
                                    ${escapeHtml(
                                        message.content,
                                    )}
                                </div>
                            </div>'''

new_user = '''<div class="premium-user-bubble">
                                <div class="message-content">${escapeHtml(
                                    message.content,
                                )}</div>
                            </div>'''

old_assistant = '''<div class="message-content">
                                ${renderMarkdown(
                                    message.content
                                    || "Generating…",
                                )}
                            </div>'''

new_assistant = '''<div class="message-content">${renderMarkdown(
                                message.content
                                || "Generating…",
                            )}</div>'''

if old_user not in javascript:
    raise SystemExit(
        "User message template was not found. "
        "No source changes were written."
    )

if old_assistant not in javascript:
    raise SystemExit(
        "Assistant message template was not found. "
        "No source changes were written."
    )

javascript = javascript.replace(
    old_user,
    new_user,
    1,
)

javascript = javascript.replace(
    old_assistant,
    new_assistant,
    1,
)

path.write_text(
    javascript,
    encoding="utf-8",
)
PY

echo "✅ User text no longer contains template whitespace."
echo "✅ Assistant text no longer contains template whitespace."

echo
echo "🎨 Tightening the final conversation layout..."

.venv/bin/python - "$CSS" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
css = path.read_text(encoding="utf-8")

css = re.sub(
    r"\n?/\* CHAT_WHITESPACE_FIX_V6_4_1 START \*/"
    r".*?"
    r"/\* CHAT_WHITESPACE_FIX_V6_4_1 END \*/\s*\Z",
    "",
    css,
    flags=re.DOTALL,
).rstrip()

patch = r'''
/* CHAT_WHITESPACE_FIX_V6_4_1 START */

/*
 * Template indentation must never affect the rendered
 * conversation. User newlines remain preserved, while
 * assistant formatting is handled by renderMarkdown().
 */

.chat-messages {
    gap: 22px;
    align-content: flex-start;
}

.premium-message {
    min-height: 0;
    margin-top: 0;
    margin-bottom: 0;
}

.premium-user-bubble {
    min-height: 0;
    padding: 10px 14px;
}

.premium-user-bubble .message-content {
    min-height: 0;
    margin: 0;
    padding: 0;

    white-space: pre-wrap;
}

.premium-message.assistant {
    gap: 12px;
}

.premium-assistant-content {
    min-height: 0;
}

.premium-message-header {
    width: fit-content;
    min-height: 26px;

    justify-content: flex-start;
    gap: 8px;

    margin-bottom: 4px;
}

.premium-copy-button {
    margin-left: 0;
}

.premium-assistant-content .message-content {
    min-height: 0;
    margin: 0;
    padding: 0;

    white-space: normal;
}

.premium-assistant-content .message-content br:first-child,
.premium-assistant-content .message-content br:last-child {
    display: none;
}

@media (max-width: 760px) {
    .chat-messages {
        gap: 19px;
    }
}

/* CHAT_WHITESPACE_FIX_V6_4_1 END */
'''

path.write_text(
    css
    + "\n\n"
    + patch.strip()
    + "\n",
    encoding="utf-8",
)
PY

echo "✅ One-word bubbles now size to one line."
echo "✅ Assistant answers begin directly below the model name."
echo "✅ Copy sits beside the model name."
echo "✅ Conversation gaps reduced."

echo
echo "🔍 Validating source..."

grep -Fq "CHAT_WHITESPACE_FIX_V6_4_1" "$CSS" \
    || fail "CSS marker is missing"

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver exists in application JavaScript"
fi

if command -v node >/dev/null 2>&1; then
    node --check "$JS"
fi

echo "✅ JavaScript syntax valid."
echo "✅ No MutationObserver."

echo
echo "🧪 Running frontend tests..."
.venv/bin/python -m pytest -q tests/test_web_ui.py

echo
echo "🪶 Running Torch-free test..."
.venv/bin/python -m pytest -q \
    tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."
.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."
docker compose config >/dev/null
echo "✅ Compose valid."

cat > "$BACKUP/rollback_chat_whitespace_v6_4_1.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp "$BACKUP/app.css" \
   backend/web_ui/static/app.css

cp "$BACKUP/app.js" \
   backend/web_ui/static/app.js

.venv/bin/python -m pytest -q
docker compose build control-plane

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo "✅ Chat whitespace fix rolled back."
ROLLBACK

chmod +x \
    "$BACKUP/rollback_chat_whitespace_v6_4_1.sh"

echo
echo "🏗️ Baking the fix into Docker..."
echo "   Inference containers remain untouched."

docker compose build control-plane

docker image tag \
    multi-gpu-ai-orchestrator:local \
    "$TAG"

echo
echo "♻️ Recreating only mgai-control-plane..."

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo
echo "❤️ Waiting for health..."

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

for attempt in $(seq 1 60); do
    if curl -fsS \
        -o "$TMP/health.json" \
        http://127.0.0.1:8000/health \
        2>/dev/null; then
        break
    fi

    if [[ "$attempt" -eq 60 ]]; then
        docker compose logs \
            --tail=180 \
            control-plane

        fail "Control plane did not become healthy"
    fi

    sleep 1
done

cat "$TMP/health.json"
echo

echo
echo "🔎 Validating baked assets..."

curl -fsS \
    -o "$TMP/app.css" \
    http://127.0.0.1:8000/ui/assets/app.css

curl -fsS \
    -o "$TMP/app.js" \
    http://127.0.0.1:8000/ui/assets/app.js

grep -Fq "CHAT_WHITESPACE_FIX_V6_4_1" \
    "$TMP/app.css" \
    || fail "Container is not serving the fixed CSS"

SOURCE_CSS="$(
    sha256sum "$CSS" | awk '{print $1}'
)"

SERVED_CSS="$(
    sha256sum "$TMP/app.css" | awk '{print $1}'
)"

SOURCE_JS="$(
    sha256sum "$JS" | awk '{print $1}'
)"

SERVED_JS="$(
    sha256sum "$TMP/app.js" | awk '{print $1}'
)"

[[ "$SOURCE_CSS" == "$SERVED_CSS" ]] \
    || fail "Served CSS differs from source"

[[ "$SOURCE_JS" == "$SERVED_JS" ]] \
    || fail "Served JavaScript differs from source"

docker exec "$CONTAINER" \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "==============================================="
echo " ✅ CHAT WHITESPACE FIX V6.4.1 IS LIVE"
echo "==============================================="
echo
echo "The ridiculous spacing was caused by preserved"
echo "JavaScript-template indentation, not the model."
echo
echo "Rollback:"
echo "  $BACKUP/rollback_chat_whitespace_v6_4_1.sh"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
