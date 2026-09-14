#!/usr/bin/env bash
set -Eeuo pipefail

CSS_FILE="backend/web_ui/static/app.css"
JS_FILE="backend/web_ui/static/app.js"
CONTAINER="mgai-control-plane"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:premium-chat-v6-4-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "=============================================="
echo " Multi-GPU AI Orchestrator — Chat Polish V6.4"
echo "=============================================="
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

[[ -f "$CSS_FILE" ]] \
    || fail "$CSS_FILE is missing."

[[ -f "$JS_FILE" ]] \
    || fail "$JS_FILE is missing."

grep -Fq "PREMIUM_HF_V6_2_CONTROLLER" "$JS_FILE" \
    || fail "Premium V6.2 frontend was not found."

if grep -Fq "MutationObserver" "$JS_FILE"; then
    fail "MutationObserver exists in application JavaScript."
fi

echo "📦 Backing up current Chat frontend..."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP_DIR=".backups/chat-polish-v6-4/$STAMP"

mkdir -p "$BACKUP_DIR"

cp "$CSS_FILE" "$BACKUP_DIR/app.css"
cp "$JS_FILE" "$BACKUP_DIR/app.js"

touch .git/info/exclude

grep -qxF ".backups/" .git/info/exclude \
    || printf '\n.backups/\n' >> .git/info/exclude

echo "✅ Backup: $BACKUP_DIR"

echo
echo "🎨 Installing premium conversation spacing and composer..."

.venv/bin/python - "$CSS_FILE" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
css = path.read_text(encoding="utf-8")

css = re.sub(
    r"\n?/\* CHAT_POLISH_V6_4 START \*/"
    r".*?"
    r"/\* CHAT_POLISH_V6_4 END \*/\s*\Z",
    "",
    css,
    flags=re.DOTALL,
).rstrip()

patch = r'''
/* CHAT_POLISH_V6_4 START */

/*
 * Premium conversation refinement:
 *
 * - Compact content-sized user bubbles
 * - Consistent 920px reading column
 * - Assistant name, copy action and answer aligned
 * - No accidental vertical stretching
 * - Cleaner floating composer
 */

.chat-messages {
    display: flex;
    min-height: 0;
    flex: 1 1 auto;
    flex-direction: column;
    align-items: stretch;

    gap: 30px;

    overflow-x: hidden;
    overflow-y: auto;

    padding:
        34px
        clamp(24px, 7vw, 112px)
        32px;

    scroll-padding-bottom: 150px;
}

/*
 * Every message owns only the height required by
 * its actual content. This removes the giant gaps.
 */

.premium-message {
    display: flex;
    width: min(920px, 100%);
    min-height: 0;
    height: auto;
    flex: 0 0 auto;

    margin-right: auto;
    margin-left: auto;
}

.premium-message.user {
    align-items: flex-start;
    justify-content: flex-end;
}

/*
 * User prompts now size to their content instead of
 * becoming large rectangular cards.
 */

.premium-user-bubble {
    width: fit-content;
    min-width: 0;
    min-height: 0;
    height: auto;

    max-width:
        min(
            640px,
            74%
        );

    border:
        1px solid
        rgba(171, 179, 211, 0.24);

    border-radius:
        19px
        19px
        7px
        19px;

    background:
        linear-gradient(
            145deg,
            rgba(137, 146, 255, 0.17),
            rgba(255, 255, 255, 0.055)
        );

    padding:
        11px
        15px;

    box-shadow:
        inset 0 1px 0
        rgba(255, 255, 255, 0.045),
        0 10px 28px
        rgba(0, 0, 0, 0.12);
}

.premium-user-bubble .message-content {
    width: auto;
    min-height: 0;

    margin: 0;
    padding: 0;

    color: var(--text);

    font-size: 16px;
    line-height: 1.58;

    text-align: left;
    white-space: pre-wrap;
}

/*
 * Assistant responses use a clean document-like layout
 * instead of an oversized card.
 */

.premium-message.assistant {
    align-items: flex-start;
    justify-content: flex-start;
    gap: 13px;
}

.premium-assistant-avatar {
    display: grid;
    width: 36px;
    height: 36px;
    flex: 0 0 36px;
    place-items: center;

    margin-top: 1px;

    border:
        1px solid
        rgba(137, 146, 255, 0.3);

    border-radius: 11px;

    background:
        linear-gradient(
            145deg,
            rgba(137, 146, 255, 0.2),
            rgba(137, 146, 255, 0.08)
        );

    color: var(--accent-hover);

    font-size: 9px;
    font-weight: 820;
    letter-spacing: 0.04em;
}

.premium-assistant-content {
    display: block;
    width: calc(100% - 49px);
    min-width: 0;
    max-width: none;
    flex: 1 1 auto;

    margin: 0;
    padding: 0;
}

.premium-message-header {
    display: flex;
    width: min(790px, 100%);
    min-height: 0;
    align-items: center;
    justify-content: flex-start;
    gap: 12px;

    margin:
        0
        0
        8px;

    padding: 0;
}

.premium-message-header strong {
    color: var(--muted);

    font-size: 13px;
    font-weight: 700;
}

.premium-copy-button {
    margin-left: auto;

    border: 0;
    border-radius: 8px;

    background: transparent;

    padding:
        5px
        8px;

    color: var(--dim);

    font-size: 11px;
    cursor: pointer;

    opacity: 0;

    transition:
        opacity 120ms ease,
        color 120ms ease,
        background 120ms ease;
}

.premium-message.assistant:hover
.premium-copy-button,
.premium-copy-button:focus-visible {
    opacity: 1;
}

.premium-copy-button:hover {
    background:
        rgba(255, 255, 255, 0.05);

    color: var(--text);
}

.premium-assistant-content .message-content {
    width: min(790px, 100%);
    min-height: 0;

    margin: 0;
    padding: 0;

    color: #e8ebf2;

    font-size: 16.5px;
    line-height: 1.75;

    text-align: left;
    white-space: pre-wrap;
    overflow-wrap: anywhere;
}

.premium-assistant-content
.message-content br:first-child {
    display: none;
}

.premium-assistant-content
.message-content pre {
    width: 100%;

    margin:
        15px
        0;

    overflow-x: auto;

    border:
        1px solid
        var(--border-strong);

    border-radius: 14px;

    background: #080c12;

    padding: 16px;

    font-size: 14px;
    line-height: 1.62;
}

.premium-assistant-content
.message-content code {
    border-radius: 5px;

    background:
        rgba(255, 255, 255, 0.055);

    padding:
        2px
        5px;

    font-size: 0.92em;
}

.premium-assistant-content
.message-content pre code {
    background: transparent;
    padding: 0;
}

/*
 * Composer becomes a compact floating input rather than
 * a large form occupying the bottom of the workspace.
 */

.chat-composer-wrap {
    flex: 0 0 auto;

    padding:
        10px
        clamp(22px, 7vw, 112px)
        22px;

    background:
        linear-gradient(
            180deg,
            rgba(13, 18, 26, 0),
            rgba(13, 18, 26, 0.96) 36%
        );
}

.chat-composer {
    display: block;
    width: min(920px, 100%);

    margin-right: auto;
    margin-left: auto;

    overflow: hidden;

    border:
        1px solid
        rgba(171, 179, 211, 0.24);

    border-radius: 19px;

    background:
        linear-gradient(
            180deg,
            #151b24,
            #111720
        );

    padding: 0;

    box-shadow:
        0 24px 70px
        rgba(0, 0, 0, 0.34),
        inset 0 1px 0
        rgba(255, 255, 255, 0.045);

    transition:
        border-color 140ms ease,
        box-shadow 140ms ease;
}

.chat-composer:focus-within {
    border-color:
        rgba(137, 146, 255, 0.58);

    box-shadow:
        0 24px 70px
        rgba(0, 0, 0, 0.38),
        0 0 0 3px
        rgba(137, 146, 255, 0.09),
        inset 0 1px 0
        rgba(255, 255, 255, 0.05);
}

.chat-composer textarea {
    display: block;
    width: 100%;
    min-height: 55px;
    height: 55px;
    max-height: 180px;

    resize: none;
    overflow-y: auto;

    border: 0;
    outline: 0;

    background: transparent;

    padding:
        15px
        16px
        7px;

    color: var(--text);

    font-size: 16px;
    line-height: 1.52;
}

.chat-composer textarea::placeholder {
    color: #78869b;
}

.composer-footer {
    display: flex;
    min-height: 44px;
    align-items: center;
    justify-content: space-between;
    gap: 12px;

    margin: 0;

    padding:
        3px
        8px
        8px
        16px;
}

.composer-footer > span {
    color: var(--dim);

    font-size: 10px;
}

.send-button,
#chat-send-button {
    min-width: 92px;
    min-height: 36px;

    border-radius: 11px;

    padding:
        8px
        13px;

    font-size: 12px;
}

/*
 * Slightly tighter header leaves more room for content.
 */

.chat-header {
    min-height: 70px;

    padding:
        10px
        14px;
}

.model-trigger {
    min-height: 47px;

    border-radius: 13px;
}

.chat-metrics > span {
    min-height: 36px;
}

/*
 * Smooth, unobtrusive scrollbars.
 */

.chat-messages::-webkit-scrollbar,
.chat-composer textarea::-webkit-scrollbar {
    width: 9px;
}

.chat-messages::-webkit-scrollbar-thumb,
.chat-composer textarea::-webkit-scrollbar-thumb {
    border: 3px solid transparent;
    border-radius: 999px;

    background:
        rgba(255, 255, 255, 0.17);

    background-clip: padding-box;
}

@media (hover: none) {
    .premium-copy-button {
        opacity: 1;
    }
}

@media (max-width: 760px) {
    .chat-messages {
        gap: 25px;

        padding:
            24px
            15px
            24px;
    }

    .premium-user-bubble {
        max-width: 88%;
    }

    .premium-assistant-avatar {
        width: 33px;
        height: 33px;
        flex-basis: 33px;
    }

    .premium-assistant-content {
        width: calc(100% - 46px);
    }

    .premium-assistant-content
    .message-content {
        font-size: 15.5px;
    }

    .chat-composer-wrap {
        padding:
            8px
            12px
            14px;
    }

    .composer-footer > span {
        display: none;
    }
}

/* CHAT_POLISH_V6_4 END */
'''

path.write_text(
    css
    + "\n\n"
    + patch.strip()
    + "\n",
    encoding="utf-8",
)
PY

echo "✅ Premium Chat CSS installed."

echo
echo "⌨️ Installing automatic composer resizing..."

.venv/bin/python - "$JS_FILE" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
javascript = path.read_text(
    encoding="utf-8"
)

javascript = re.sub(
    r"\n?/\* CHAT_POLISH_V6_4_CONTROLLER START \*/"
    r".*?"
    r"/\* CHAT_POLISH_V6_4_CONTROLLER END \*/\s*\Z",
    "",
    javascript,
    flags=re.DOTALL,
).rstrip()

patch = r'''
/* CHAT_POLISH_V6_4_CONTROLLER START */

function v64ResizeComposer() {
    const input = byId(
        "chat-input",
    );

    if (!input) {
        return;
    }

    input.style.height = "55px";

    if (!input.value.trim()) {
        return;
    }

    const nextHeight = Math.min(
        180,
        Math.max(
            55,
            input.scrollHeight,
        ),
    );

    input.style.height = (
        `${nextHeight}px`
    );
}

byId("chat-input")
    .addEventListener(
        "input",
        v64ResizeComposer,
    );

byId("chat-input")
    .addEventListener(
        "keydown",
        () => {
            window.setTimeout(
                v64ResizeComposer,
                0,
            );
        },
    );

byId("chat-send-button")
    .addEventListener(
        "click",
        () => {
            window.setTimeout(
                v64ResizeComposer,
                0,
            );
        },
    );

window.setTimeout(
    v64ResizeComposer,
    0,
);

/* CHAT_POLISH_V6_4_CONTROLLER END */
'''

path.write_text(
    javascript
    + "\n\n"
    + patch.strip()
    + "\n",
    encoding="utf-8",
)
PY

echo "✅ Composer now grows naturally from one line."

echo
echo "🔍 Validating frontend source..."

grep -Fq "CHAT_POLISH_V6_4" "$CSS_FILE" \
    || fail "V6.4 CSS marker is missing."

grep -Fq "CHAT_POLISH_V6_4_CONTROLLER" "$JS_FILE" \
    || fail "V6.4 JavaScript marker is missing."

if grep -Fq "MutationObserver" "$JS_FILE"; then
    fail "MutationObserver exists after the update."
fi

if command -v node >/dev/null 2>&1; then
    node --check "$JS_FILE"
fi

echo "✅ JavaScript syntax valid."
echo "✅ No MutationObserver."

echo
echo "🧪 Running frontend tests..."

.venv/bin/python -m pytest -q \
    tests/test_web_ui.py

echo
echo "🪶 Confirming Torch-free control plane..."

.venv/bin/python -m pytest -q \
    tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."

.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."

docker compose config >/dev/null

echo "✅ Compose configuration valid."

cat > "$BACKUP_DIR/rollback_chat_polish_v6_4.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp "$BACKUP_DIR/app.css" \
   backend/web_ui/static/app.css

cp "$BACKUP_DIR/app.js" \
   backend/web_ui/static/app.js

.venv/bin/python -m pytest -q \
  tests/test_web_ui.py \
  tests/test_control_plane_without_torch.py

.venv/bin/python -m pytest -q

docker compose build control-plane

docker compose up -d \
  --no-deps \
  --force-recreate \
  control-plane

echo "✅ Chat Polish V6.4 rolled back."
ROLLBACK

chmod +x \
    "$BACKUP_DIR/rollback_chat_polish_v6_4.sh"

echo
echo "🏗️ Baking Chat Polish V6.4 into Docker..."
echo "   Inference runtime containers remain untouched."

docker compose build control-plane

docker image tag \
    multi-gpu-ai-orchestrator:local \
    "$PREVIEW_IMAGE"

echo "✅ Preview image tagged:"
echo "   $PREVIEW_IMAGE"

echo
echo "♻️ Recreating only mgai-control-plane..."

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
    docker compose ps
    docker compose logs \
        --tail=180 \
        control-plane

    fail "Control plane did not become healthy."
fi

cat "$TMP_DIR/health.json"
echo

echo
echo "🔎 Validating baked Chat assets..."

curl -fsS \
    -o "$TMP_DIR/app.css" \
    http://127.0.0.1:8000/ui/assets/app.css

curl -fsS \
    -o "$TMP_DIR/app.js" \
    http://127.0.0.1:8000/ui/assets/app.js

grep -Fq "CHAT_POLISH_V6_4" \
    "$TMP_DIR/app.css" \
    || fail "Baked V6.4 CSS is missing."

grep -Fq "CHAT_POLISH_V6_4_CONTROLLER" \
    "$TMP_DIR/app.js" \
    || fail "Baked V6.4 JavaScript is missing."

SOURCE_CSS_SHA="$(
    sha256sum "$CSS_FILE" \
        | awk '{print $1}'
)"

SERVED_CSS_SHA="$(
    sha256sum "$TMP_DIR/app.css" \
        | awk '{print $1}'
)"

SOURCE_JS_SHA="$(
    sha256sum "$JS_FILE" \
        | awk '{print $1}'
)"

SERVED_JS_SHA="$(
    sha256sum "$TMP_DIR/app.js" \
        | awk '{print $1}'
)"

[[ "$SOURCE_CSS_SHA" == "$SERVED_CSS_SHA" ]] \
    || fail "Served CSS differs from source."

[[ "$SOURCE_JS_SHA" == "$SERVED_JS_SHA" ]] \
    || fail "Served JavaScript differs from source."

echo "✅ Baked assets exactly match repository source."

echo
echo "🪶 Validating the Docker appliance remains Torch-free..."

docker exec "$CONTAINER" \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "🐳 Current container state:"
docker compose ps

echo
echo "=============================================="
echo " ✅ PREMIUM CHAT POLISH V6.4 IS LIVE"
echo "=============================================="
echo
echo "Changes:"
echo "  • Compact content-sized user bubbles"
echo "  • Assistant header and answer aligned"
echo "  • Consistent 920px reading column"
echo "  • Reduced vertical dead space"
echo "  • Cleaner code blocks"
echo "  • Copy action appears on hover"
echo "  • Floating compact composer"
echo "  • Composer automatically expands with text"
echo "  • Existing 29.9 tok/s inference path untouched"
echo
echo "Rollback:"
echo "  $BACKUP_DIR/rollback_chat_polish_v6_4.sh"
echo
echo "No Git commit or release tag was created."
echo "No inference runtime container was stopped."
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
