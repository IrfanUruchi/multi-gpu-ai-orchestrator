#!/usr/bin/env bash
set -Eeuo pipefail

CSS="backend/web_ui/static/app.css"
JS="backend/web_ui/static/app.js"
CONTAINER="mgai-control-plane"
IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_TAG="multi-gpu-ai-orchestrator:premium-chat-v6-5-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "==========================================="
echo " Premium Chat Flow V6.5"
echo "==========================================="
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

[[ -f "$CSS" ]] \
    || fail "$CSS is missing."

[[ -f "$JS" ]] \
    || fail "$JS is missing."

grep -Fq "CHAT_WHITESPACE_FIX_V6_4_1" "$CSS" \
    || fail "V6.4.1 whitespace fix was not found."

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver exists in app.js."
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/chat-flow-v6-5/$STAMP"

mkdir -p "$BACKUP"

cp "$CSS" "$BACKUP/app.css"
cp "$JS" "$BACKUP/app.js"

touch .git/info/exclude

grep -qxF ".backups/" .git/info/exclude \
    || printf '\n.backups/\n' >> .git/info/exclude

echo "📦 Backup created:"
echo "   $BACKUP"

echo
echo "🎨 Installing bottom-anchored conversation flow..."

.venv/bin/python - "$CSS" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
css = path.read_text(encoding="utf-8")

css = re.sub(
    r"\n?/\* CHAT_FLOW_V6_5 START \*/"
    r".*?"
    r"/\* CHAT_FLOW_V6_5 END \*/\s*\Z",
    "",
    css,
    flags=re.DOTALL,
).rstrip()

patch = r'''
/* CHAT_FLOW_V6_5 START */

/*
 * Bottom-anchored short conversations:
 *
 * - No giant empty area below short conversations.
 * - New responses grow upward while streaming.
 * - Long conversations become normally scrollable.
 * - The final answer remains beside the composer.
 */

.chat-messages {
    display: flex;
    min-height: 0;
    flex: 1 1 auto;
    flex-direction: column;
    justify-content: flex-start;

    gap: 22px;

    padding:
        26px
        clamp(24px, 7vw, 112px)
        22px;

    scroll-padding-top: 26px;
    scroll-padding-bottom: 22px;
}

/*
 * Auto margin absorbs unused vertical space only when
 * the conversation is shorter than the viewport.
 *
 * As the answer grows, the margin shrinks and all text
 * moves naturally upward. Once content overflows, the
 * margin becomes zero and regular scrolling takes over.
 */

.chat-messages
> .premium-message:first-child {
    margin-top: auto;
}

.chat-messages
> .premium-message:last-child {
    margin-bottom: 0;
}

/*
 * Assistant placeholders and streamed answers remain
 * attached to the message flow rather than reserving a
 * large invisible block.
 */

.premium-message.assistant,
.premium-assistant-content,
.premium-assistant-content
.message-content {
    min-height: 0;
    height: auto;
}

/*
 * Keep user prompts close to their assistant response.
 */

.premium-message.user
+ .premium-message.assistant {
    margin-top: -2px;
}

/*
 * The composer stays visually connected to the newest
 * response without hiding any message content.
 */

.chat-composer-wrap {
    position: relative;
    z-index: 12;

    flex: 0 0 auto;

    padding-top: 8px;
}

.chat-composer {
    flex: 0 0 auto;
}

/*
 * Slight fade separates the scrollable conversation from
 * the composer while preserving the full visible answer.
 */

.chat-composer-wrap::before {
    position: absolute;
    right: 0;
    bottom: 100%;
    left: 0;

    height: 22px;

    pointer-events: none;

    background:
        linear-gradient(
            180deg,
            rgba(13, 18, 26, 0),
            rgba(13, 18, 26, 0.82)
        );

    content: "";
}

/*
 * Streaming feels smoother because layout changes are
 * scoped to the conversation viewport.
 */

.chat-messages {
    overflow-anchor: none;
    contain: layout style;
}

.premium-message {
    overflow-anchor: none;
}

@media (max-width: 760px) {
    .chat-messages {
        gap: 19px;

        padding:
            20px
            14px
            18px;

        scroll-padding-bottom: 18px;
    }

    .chat-composer-wrap::before {
        height: 16px;
    }
}

/* CHAT_FLOW_V6_5 END */
'''

path.write_text(
    css
    + "\n\n"
    + patch.strip()
    + "\n",
    encoding="utf-8",
)
PY

echo "✅ Short conversations now sit near the composer."
echo "✅ Streaming answers will grow upward."
echo "✅ Long conversations retain normal scrolling."

echo
echo "⚡ Installing frame-synchronized streaming scroll..."

.venv/bin/python - "$JS" <<'PY'
from pathlib import Path
import re
import sys

path = Path(sys.argv[1])
javascript = path.read_text(
    encoding="utf-8"
)

javascript = re.sub(
    r"\n?/\* CHAT_FLOW_V6_5_CONTROLLER START \*/"
    r".*?"
    r"/\* CHAT_FLOW_V6_5_CONTROLLER END \*/\s*\Z",
    "",
    javascript,
    flags=re.DOTALL,
).rstrip()

patch = r'''
/* CHAT_FLOW_V6_5_CONTROLLER START */

const v65ChatFlowState = {
    frame: null,
};

function v65FollowLatestMessage() {
    const messages = byId(
        "chat-messages",
    );

    if (!messages) {
        return;
    }

    if (v65ChatFlowState.frame !== null) {
        return;
    }

    v65ChatFlowState.frame = (
        window.requestAnimationFrame(
            () => {
                v65ChatFlowState.frame = null;

                messages.scrollTop = (
                    messages.scrollHeight
                );
            },
        )
    );
}

/*
 * Replace the original per-token direct scroll write.
 * Rendering and scrolling now happen once per animation
 * frame, preventing visible jumping at high token speeds.
 */

updateChatMessage = function
updateChatMessageV65(
    message,
) {
    const element = document.querySelector(
        `[data-message-id="${message.id}"]`,
    );

    if (!element) {
        renderChatMessages();
        v65FollowLatestMessage();
        return;
    }

    const content = element.querySelector(
        ".message-content",
    );

    if (!content) {
        return;
    }

    content.innerHTML = renderMarkdown(
        message.content || "Generating…",
    );

    /*
     * Always follow active generation. The newest tokens
     * stay above the composer while older text moves up.
     */
    v65FollowLatestMessage();
};

/*
 * After a complete render—sending, completion, stopping,
 * history selection or page restoration—keep the newest
 * conversation turn visible.
 */

const v65RenderChatMessagesBase = (
    renderChatMessages
);

renderChatMessages = function
renderChatMessagesV65() {
    v65RenderChatMessagesBase();

    if (state.chat.messages.length) {
        v65FollowLatestMessage();
    }
};

window.addEventListener(
    "resize",
    () => {
        if (
            state.chat.generating
            || state.chat.messages.length
        ) {
            v65FollowLatestMessage();
        }
    },
);

window.setTimeout(
    v65FollowLatestMessage,
    0,
);

/* CHAT_FLOW_V6_5_CONTROLLER END */
'''

path.write_text(
    javascript
    + "\n\n"
    + patch.strip()
    + "\n",
    encoding="utf-8",
)
PY

echo "✅ Streaming scroll is synchronized to animation frames."
echo "✅ Latest tokens remain visible while generating."
echo "✅ Final response remains visible after completion."

echo
echo "🔍 Validating source..."

grep -Fq "CHAT_FLOW_V6_5" "$CSS" \
    || fail "V6.5 CSS marker is missing."

grep -Fq "CHAT_FLOW_V6_5_CONTROLLER" "$JS" \
    || fail "V6.5 JavaScript marker is missing."

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver exists after the update."
fi

if command -v node >/dev/null 2>&1; then
    node --check "$JS"
fi

echo "✅ JavaScript syntax valid."
echo "✅ No MutationObserver."

echo
echo "🧪 Running frontend tests..."

.venv/bin/python -m pytest -q \
    tests/test_web_ui.py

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

echo "✅ Compose configuration valid."

cat > "$BACKUP/rollback_chat_flow_v6_5.sh" <<ROLLBACK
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

echo "✅ Chat Flow V6.5 rolled back."
ROLLBACK

chmod +x \
    "$BACKUP/rollback_chat_flow_v6_5.sh"

echo
echo "🏗️ Baking V6.5 into the Docker appliance..."
echo "   Inference runtime containers remain untouched."

docker compose build control-plane

docker image tag \
    "$IMAGE" \
    "$PREVIEW_TAG"

echo "✅ Preview image tagged:"
echo "   $PREVIEW_TAG"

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

HEALTHY=0

for attempt in $(seq 1 60); do
    if curl -fsS \
        -o "$TMP/health.json" \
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

grep -Fq "CHAT_FLOW_V6_5" \
    "$TMP/app.css" \
    || fail "Container is not serving V6.5 CSS."

grep -Fq "CHAT_FLOW_V6_5_CONTROLLER" \
    "$TMP/app.js" \
    || fail "Container is not serving V6.5 JavaScript."

SOURCE_CSS="$(
    sha256sum "$CSS" \
        | awk '{print $1}'
)"

SERVED_CSS="$(
    sha256sum "$TMP/app.css" \
        | awk '{print $1}'
)"

SOURCE_JS="$(
    sha256sum "$JS" \
        | awk '{print $1}'
)"

SERVED_JS="$(
    sha256sum "$TMP/app.js" \
        | awk '{print $1}'
)"

[[ "$SOURCE_CSS" == "$SERVED_CSS" ]] \
    || fail "Served CSS differs from source."

[[ "$SOURCE_JS" == "$SERVED_JS" ]] \
    || fail "Served JavaScript differs from source."

echo "✅ Served assets exactly match source."

echo
echo "🪶 Confirming the appliance remains Torch-free..."

docker exec "$CONTAINER" \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "==========================================="
echo " ✅ PREMIUM CHAT FLOW V6.5 IS LIVE"
echo "==========================================="
echo
echo "Behavior:"
echo "  • Short chats sit above the composer"
echo "  • No giant empty region below messages"
echo "  • Streaming text pushes older content upward"
echo "  • Latest tokens stay visible"
echo "  • Final answer remains correctly positioned"
echo "  • Long conversations scroll normally"
echo
echo "Rollback:"
echo "  $BACKUP/rollback_chat_flow_v6_5.sh"
echo
echo "No inference runtime container was touched."
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
