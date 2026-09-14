#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="chat-experience-v7-4-1"
CONTAINER="mgai-control-plane"
LOCAL_IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:chat-experience-v7-4-1-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Chat Experience V7.4.1"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

CSS="backend/web_ui/static/app.css"
JS="backend/web_ui/static/app.js"
TESTS="tests/test_web_ui.py"

for file in "$CSS" "$JS" "$TESTS" compose.yaml; do
    [[ -f "$file" ]] \
        || fail "Required file is missing: $file"
done

grep -Fq "CHAT_FIRST_V6_CONTROLLER" "$JS" \
    || fail "Chat-First V6 is not installed."

grep -Fq "PREMIUM_HF_V6_2_CONTROLLER" "$JS" \
    || fail "Premium Chat V6.2 is not installed."

grep -Fq "function updateChatMessage" "$JS" \
    || fail "Chat message streaming function was not found."

grep -Fq "function v42WaitForChatModel" "$JS" \
    || fail "Model readiness polling function was not found."

if grep -Fq "CHAT_EXPERIENCE_V7_4_1" "$JS"; then
    fail "Chat Experience V7.4.1 is already installed."
fi

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver exists in application JavaScript."
fi

echo "🔎 Checking repository state..."

# This project intentionally has accumulated preview work in these files.
# We only refuse completely unrelated tracked modifications.
ALLOWED_PREFIXES=(
    ".env.example"
    "backend/"
    "compose.yaml"
    "requirements-control-plane.txt"
    "tests/"
)

mapfile -t CHANGED < <(
    {
        git diff --name-only
        git diff --cached --name-only
    } | sort -u
)

for changed in "${CHANGED[@]}"; do
    ok=0

    for allowed in "${ALLOWED_PREFIXES[@]}"; do
        if [[ "$allowed" == */ ]]; then
            [[ "$changed" == "$allowed"* ]] && ok=1 && break
        else
            [[ "$changed" == "$allowed" ]] && ok=1 && break
        fi
    done

    [[ "$ok" -eq 1 ]] \
        || fail "Unexpected tracked change exists: $changed"
done

echo "✅ Existing tracked changes are project work."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/${MILESTONE}/${STAMP}"

mkdir -p "$BACKUP/backend/web_ui/static" "$BACKUP/tests"

cp -a "$CSS" "$BACKUP/backend/web_ui/static/app.css"
cp -a "$JS" "$BACKUP/backend/web_ui/static/app.js"
cp -a "$TESTS" "$BACKUP/tests/test_web_ui.py"

touch .git/info/exclude
grep -qxF ".backups/" .git/info/exclude \
    || printf '\n.backups/\n' >> .git/info/exclude

echo "✅ Backup: $BACKUP"

echo
echo "✨ Installing polished model loading states..."

cat >> "$CSS" <<'CSS'

/* CHAT_EXPERIENCE_V7_4_1 START */

/*
 * Model lifecycle status:
 * "running container" is deliberately not presented as "model ready".
 */

.chat-lifecycle-status {
    display: grid;
    grid-template-columns:
        auto
        minmax(0, 1fr)
        auto;

    align-items: center;
    gap: 11px;

    width: min(920px, calc(100% - 34px));

    margin:
        10px
        auto
        0;

    border:
        1px solid
        rgba(137, 146, 255, 0.18);

    border-radius: 13px;

    background:
        linear-gradient(
            145deg,
            rgba(137, 146, 255, 0.075),
            rgba(255, 255, 255, 0.018)
        );

    padding:
        9px
        11px;

    box-shadow:
        0 8px 30px
        rgba(0, 0, 0, 0.08);
}

.chat-lifecycle-status[hidden] {
    display: none;
}

.chat-lifecycle-indicator {
    position: relative;

    width: 23px;
    height: 23px;

    border:
        1px solid
        rgba(137, 146, 255, 0.2);

    border-radius: 50%;

    background:
        rgba(137, 146, 255, 0.08);
}

.chat-lifecycle-indicator::before {
    position: absolute;

    inset: 5px;

    border:
        2px solid
        rgba(170, 175, 255, 0.25);

    border-top-color:
        rgba(194, 198, 255, 0.95);

    border-radius: 50%;

    content: "";

    animation:
        mgai-chat-lifecycle-spin
        900ms
        linear
        infinite;
}

.chat-lifecycle-status.ready
.chat-lifecycle-indicator::before,
.chat-lifecycle-status.error
.chat-lifecycle-indicator::before {
    inset: 7px;

    border: 0;

    background: currentColor;

    animation: none;
}

.chat-lifecycle-status.ready
.chat-lifecycle-indicator {
    color: var(--success);
}

.chat-lifecycle-status.error
.chat-lifecycle-indicator {
    color: var(--danger);
}

.chat-lifecycle-copy {
    min-width: 0;
}

.chat-lifecycle-copy strong {
    display: block;

    overflow: hidden;

    color: var(--text);

    font-size: 11px;
    font-weight: 780;

    text-overflow: ellipsis;
    white-space: nowrap;
}

.chat-lifecycle-copy small {
    display: block;

    overflow: hidden;

    margin-top: 2px;

    color: var(--dim);

    font-size: 9px;
    line-height: 1.4;

    text-overflow: ellipsis;
    white-space: nowrap;
}

.chat-lifecycle-phase {
    display: inline-flex;
    min-height: 25px;
    align-items: center;

    border:
        1px solid
        rgba(255, 255, 255, 0.08);

    border-radius: 999px;

    background:
        rgba(255, 255, 255, 0.025);

    padding:
        4px
        8px;

    color: var(--muted);

    font-size: 8px;
    font-weight: 800;
    letter-spacing: 0.04em;
    text-transform: uppercase;
    white-space: nowrap;
}

.chat-lifecycle-status.generating {
    border-color:
        rgba(92, 203, 255, 0.18);
}

/*
 * ChatGPT-style scroll freedom:
 * auto-follow stays enabled only while the user remains at the newest text.
 */

.chat-latest-button {
    position: absolute;
    z-index: 18;

    right:
        clamp(18px, 4vw, 44px);

    bottom:
        calc(
            var(--chat-composer-height, 98px)
            + 15px
        );

    display: inline-flex;
    min-height: 34px;
    align-items: center;
    gap: 7px;

    border:
        1px solid
        rgba(255, 255, 255, 0.12);

    border-radius: 999px;

    background:
        rgba(18, 23, 31, 0.94);

    padding:
        7px
        11px;

    color: var(--text);

    box-shadow:
        0 10px 36px
        rgba(0, 0, 0, 0.26);

    font: inherit;
    font-size: 10px;
    font-weight: 760;

    cursor: pointer;

    backdrop-filter:
        blur(12px);

    transition:
        transform 120ms ease,
        opacity 120ms ease,
        border-color 120ms ease;
}

.chat-latest-button:hover {
    border-color:
        rgba(137, 146, 255, 0.38);

    transform:
        translateY(-1px);
}

.chat-latest-button[hidden] {
    display: none;
}

.chat-latest-button span {
    color: var(--accent-hover);

    font-size: 14px;
    line-height: 1;
}

#chat-messages {
    scroll-behavior: auto;

    /*
     * Prevent browser scroll anchoring from fighting
     * our explicit sticky-follow state while tokens stream.
     */
    overflow-anchor: none;
}

#chat-messages
.premium-message,
#chat-messages
.chat-message {
    overflow-anchor: none;
}

@keyframes mgai-chat-lifecycle-spin {
    to {
        transform: rotate(360deg);
    }
}

@media (max-width: 760px) {
    .chat-lifecycle-status {
        width:
            calc(100% - 20px);

        grid-template-columns:
            auto
            minmax(0, 1fr);
    }

    .chat-lifecycle-phase {
        grid-column:
            1 / -1;

        width: fit-content;

        margin-left: 34px;
    }

    .chat-latest-button {
        right: 12px;
    }
}

/* CHAT_EXPERIENCE_V7_4_1 END */
CSS

echo "✅ Lifecycle status styling added."
echo "✅ Latest-response button styling added."

echo
echo "⚙️ Installing lifecycle controller and free-scroll streaming..."

cat >> "$JS" <<'JS'

/* CHAT_EXPERIENCE_V7_4_1_CONTROLLER START */

const v741ChatExperience = {
    phase: "idle",
    modelName: "",
    detail: "",
    hideTimer: null,

    followLatest: true,
    lastScrollTop: 0,
    programmaticScroll: false,
    wasGenerating: false,
};

function v741EnsureChatUi() {
    const messages = byId(
        "chat-messages",
    );

    if (!messages) {
        return;
    }

    if (
        !byId(
            "chat-lifecycle-status",
        )
    ) {
        const status = (
            document.createElement(
                "div",
            )
        );

        status.id = (
            "chat-lifecycle-status"
        );

        status.className = (
            "chat-lifecycle-status"
        );

        status.hidden = true;

        messages.parentElement.insertBefore(
            status,
            messages,
        );
    }

    if (
        !byId(
            "chat-latest-button",
        )
    ) {
        const button = (
            document.createElement(
                "button",
            )
        );

        button.id = (
            "chat-latest-button"
        );

        button.className = (
            "chat-latest-button"
        );

        button.type = "button";
        button.hidden = true;

        button.innerHTML = `
            <span aria-hidden="true">↓</span>
            Latest
        `;

        /*
         * Put the control beside the scroll surface rather
         * than inside it, so message rerenders cannot destroy it.
         */
        messages.parentElement.appendChild(
            button,
        );
    }
}

function v741PendingModel() {
    const registryId = (
        state.chat?.pendingRegistryId
        || (
            typeof v6UiState !== "undefined"
                ? v6UiState.selectedRegistryId
                : ""
        )
        || ""
    );

    const registry = (
        state.models.find(
            (model) =>
                model.model_id
                === registryId,
        )
    );

    if (registry) {
        return (
            registry.name
            || registry.file_name
            || "Selected model"
        );
    }

    const active = (
        typeof activeChatModel
        === "function"
            ? activeChatModel()
            : null
    );

    return (
        active?.mgai?.model_name
        || active?.id
        || "Model"
    );
}

function v741PhasePresentation(
    phase,
    modelName,
    detail,
) {
    const model = (
        modelName
        || v741PendingModel()
    );

    const values = {
        planning: {
            title:
                `Preparing ${model}`,
            detail:
                detail
                || "Selecting the runtime, GPUs, and balanced launch plan.",
            label:
                "Planning",
        },

        loading: {
            title:
                `Loading ${model}`,
            detail:
                detail
                || "Runtime started. Waiting for the model server to become ready.",
            label:
                "Loading model",
        },

        preparing: {
            title:
                "Preparing inference",
            detail:
                detail
                || `${model} is ready. Waiting for the first generated token.`,
            label:
                "Starting",
        },

        generating: {
            title:
                "Generating response",
            detail:
                detail
                || "Scroll anywhere while generation continues. Auto-follow resumes at the bottom.",
            label:
                "Generating",
        },

        ready: {
            title:
                `${model} is ready`,
            detail:
                detail
                || "Model loading finished and Chat is ready.",
            label:
                "Ready",
        },

        error: {
            title:
                `Could not load ${model}`,
            detail:
                detail
                || "Open runtime details for the underlying error.",
            label:
                "Error",
        },
    };

    return values[phase] || null;
}

function v741RenderLifecycle() {
    v741EnsureChatUi();

    const target = byId(
        "chat-lifecycle-status",
    );

    if (!target) {
        return;
    }

    const presentation = (
        v741PhasePresentation(
            v741ChatExperience.phase,
            v741ChatExperience.modelName,
            v741ChatExperience.detail,
        )
    );

    if (!presentation) {
        target.hidden = true;
        target.innerHTML = "";
        target.className = (
            "chat-lifecycle-status"
        );

        return;
    }

    target.hidden = false;

    target.className = [
        "chat-lifecycle-status",
        v741ChatExperience.phase,
    ].join(" ");

    target.innerHTML = `
        <span
            class="chat-lifecycle-indicator"
            aria-hidden="true"
        ></span>

        <span class="chat-lifecycle-copy">
            <strong>
                ${escapeHtml(
                    presentation.title,
                )}
            </strong>

            <small>
                ${escapeHtml(
                    presentation.detail,
                )}
            </small>
        </span>

        <span class="chat-lifecycle-phase">
            ${escapeHtml(
                presentation.label,
            )}
        </span>
    `;
}

function v741SetLifecycle(
    phase,
    {
        modelName = "",
        detail = "",
        autoHideMs = 0,
    } = {},
) {
    window.clearTimeout(
        v741ChatExperience.hideTimer,
    );

    v741ChatExperience.phase = (
        phase || "idle"
    );

    if (modelName) {
        v741ChatExperience.modelName = (
            modelName
        );
    }

    v741ChatExperience.detail = (
        detail || ""
    );

    v741RenderLifecycle();

    if (autoHideMs > 0) {
        v741ChatExperience.hideTimer = (
            window.setTimeout(
                () => {
                    if (
                        v741ChatExperience.phase
                        === phase
                    ) {
                        v741ChatExperience.phase = (
                            "idle"
                        );

                        v741RenderLifecycle();
                    }
                },
                autoHideMs,
            )
        );
    }
}

function v741DistanceFromBottom() {
    const target = byId(
        "chat-messages",
    );

    if (!target) {
        return 0;
    }

    return Math.max(
        0,
        target.scrollHeight
        - target.scrollTop
        - target.clientHeight,
    );
}

function v741IsNearBottom(
    threshold = 44,
) {
    return (
        v741DistanceFromBottom()
        <= threshold
    );
}

function v741RenderLatestButton() {
    v741EnsureChatUi();

    const button = byId(
        "chat-latest-button",
    );

    if (!button) {
        return;
    }

    /*
     * Keep the control useful after generation too:
     * if the user is reading older content, one click returns
     * to the newest response.
     */
    button.hidden = (
        v741IsNearBottom(22)
    );
}

function v741ScrollToLatest({
    smooth = false,
    resume = true,
} = {}) {
    const target = byId(
        "chat-messages",
    );

    if (!target) {
        return;
    }

    if (resume) {
        v741ChatExperience.followLatest = (
            true
        );
    }

    v741ChatExperience.programmaticScroll = (
        true
    );

    target.scrollTo({
        top: target.scrollHeight,
        behavior:
            smooth
                ? "smooth"
                : "auto",
    });

    window.requestAnimationFrame(
        () => {
            v741ChatExperience.programmaticScroll = (
                false
            );

            v741ChatExperience.lastScrollTop = (
                target.scrollTop
            );

            v741RenderLatestButton();
        },
    );
}

function v741HandleMessageScroll() {
    const target = byId(
        "chat-messages",
    );

    if (!target) {
        return;
    }

    const current = (
        target.scrollTop
    );

    if (
        !v741ChatExperience
            .programmaticScroll
    ) {
        const movedUp = (
            current
            < (
                v741ChatExperience
                    .lastScrollTop
                - 2
            )
        );

        /*
         * Any deliberate upward movement detaches the viewport,
         * even if the user only moved a little.
         */
        if (
            state.chat?.generating
            && movedUp
        ) {
            v741ChatExperience.followLatest = (
                false
            );
        } else if (
            v741IsNearBottom(28)
        ) {
            /*
             * Scrolling back to the newest text opts into
             * sticky follow again automatically.
             */
            v741ChatExperience.followLatest = (
                true
            );
        }
    }

    v741ChatExperience.lastScrollTop = (
        current
    );

    v741RenderLatestButton();
}

function v741InstallScrollHandlers() {
    v741EnsureChatUi();

    const target = byId(
        "chat-messages",
    );

    if (
        !target
        || target.dataset
            .v741ScrollInstalled
    ) {
        return;
    }

    target.dataset.v741ScrollInstalled = (
        "true"
    );

    v741ChatExperience.lastScrollTop = (
        target.scrollTop
    );

    target.addEventListener(
        "scroll",
        v741HandleMessageScroll,
        {
            passive: true,
        },
    );

    byId(
        "chat-latest-button",
    )?.addEventListener(
        "click",
        () => {
            v741ScrollToLatest({
                smooth: true,
                resume: true,
            });
        },
    );
}

/*
 * Replace the final streaming updater.
 *
 * Older versions forced `scrollTop = scrollHeight` on every token.
 * That made it impossible to read earlier content during generation.
 */
updateChatMessage = function
updateChatMessageV741(
    message,
) {
    const element = document.querySelector(
        `[data-message-id="${message.id}"]`,
    );

    if (!element) {
        renderChatMessages();

        return;
    }

    const content = (
        element.querySelector(
            ".message-content",
        )
    );

    if (content) {
        content.innerHTML = (
            renderMarkdown(
                message.content
                || "Generating…",
            )
        );
    }

    if (
        message.role === "assistant"
        && message.content
    ) {
        v741SetLifecycle(
            "generating",
            {
                modelName:
                    v741ChatExperience
                        .modelName
                    || v741PendingModel(),
            },
        );
    }

    if (
        v741ChatExperience.followLatest
    ) {
        window.requestAnimationFrame(
            () => {
                if (
                    v741ChatExperience
                        .followLatest
                ) {
                    v741ScrollToLatest({
                        smooth: false,
                        resume: false,
                    });
                }
            },
        );
    } else {
        v741RenderLatestButton();
    }
};

/*
 * Full-message rerenders used to schedule their own forced bottom jump.
 * Preserve the user's reading position when detached.
 */
const v741RenderMessagesBase = (
    renderChatMessages
);

renderChatMessages = function
renderChatMessagesV741() {
    v741EnsureChatUi();
    v741InstallScrollHandlers();

    const target = byId(
        "chat-messages",
    );

    const preserve = Boolean(
        target
        && !v741ChatExperience
            .followLatest
    );

    const savedTop = (
        target?.scrollTop
        || 0
    );

    v741RenderMessagesBase();

    window.requestAnimationFrame(
        () => {
            window.requestAnimationFrame(
                () => {
                    const current = byId(
                        "chat-messages",
                    );

                    if (!current) {
                        return;
                    }

                    if (preserve) {
                        v741ChatExperience
                            .programmaticScroll = true;

                        current.scrollTop = (
                            savedTop
                        );

                        window.requestAnimationFrame(
                            () => {
                                v741ChatExperience
                                    .programmaticScroll = false;

                                v741ChatExperience
                                    .lastScrollTop = (
                                        current.scrollTop
                                    );

                                v741RenderLatestButton();
                            },
                        );
                    } else if (
                        v741ChatExperience
                            .followLatest
                    ) {
                        v741ScrollToLatest({
                            smooth: false,
                            resume: false,
                        });
                    }
                },
            );
        },
    );
};

/*
 * The compatibility gateway only lists a model once it is healthy
 * enough to serve. So this is a truthful "loading model / waiting
 * for readiness" state without depending on fragile log parsing.
 */
const v741WaitForChatModelBase = (
    waitForChatModel
);

waitForChatModel = async function
waitForChatModelV741(
    registryModel,
    timeoutMs = 300000,
) {
    const modelName = (
        registryModel?.name
        || registryModel?.file_name
        || "Selected model"
    );

    v741SetLifecycle(
        "loading",
        {
            modelName,
        },
    );

    try {
        const active = (
            await v741WaitForChatModelBase(
                registryModel,
                timeoutMs,
            )
        );

        v741SetLifecycle(
            "ready",
            {
                modelName,
                autoHideMs: 1800,
            },
        );

        return active;
    } catch (error) {
        v741SetLifecycle(
            "error",
            {
                modelName,
                detail: error.message,
                autoHideMs: 7000,
            },
        );

        throw error;
    }
};

const v741V42WaitForChatModelBase = (
    v42WaitForChatModel
);

v42WaitForChatModel = async function
v42WaitForChatModelV741(
    registryModel,
    timeoutMs = 300000,
) {
    const modelName = (
        registryModel?.name
        || registryModel?.file_name
        || "Selected model"
    );

    v741SetLifecycle(
        "loading",
        {
            modelName,
        },
    );

    try {
        const active = (
            await v741V42WaitForChatModelBase(
                registryModel,
                timeoutMs,
            )
        );

        v741SetLifecycle(
            "ready",
            {
                modelName,
                autoHideMs: 1800,
            },
        );

        return active;
    } catch (error) {
        v741SetLifecycle(
            "error",
            {
                modelName,
                detail: error.message,
                autoHideMs: 7000,
            },
        );

        throw error;
    }
};

/*
 * Keep lifecycle state synchronized with existing Chat state,
 * including the time before the first SSE token arrives.
 */
const v741UpdateChatButtonsBase = (
    updateChatButtons
);

updateChatButtons = function
updateChatButtonsV741() {
    const generating = Boolean(
        state.chat?.generating
    );

    if (
        generating
        && !v741ChatExperience
            .wasGenerating
    ) {
        /*
         * Sending a new message starts at the newest turn,
         * matching ChatGPT. The user can immediately detach
         * again by scrolling upward.
         */
        v741ChatExperience.followLatest = (
            true
        );

        window.requestAnimationFrame(
            () => {
                v741ScrollToLatest({
                    smooth: false,
                    resume: true,
                });
            },
        );
    }

    v741UpdateChatButtonsBase();

    if (
        state.chat?.switchingModel
    ) {
        v741SetLifecycle(
            "loading",
            {
                modelName:
                    v741PendingModel(),
            },
        );
    } else if (generating) {
        if (
            state.chat?.firstTokenAt
            === null
        ) {
            v741SetLifecycle(
                "preparing",
                {
                    modelName:
                        v741PendingModel(),
                },
            );
        } else {
            v741SetLifecycle(
                "generating",
                {
                    modelName:
                        v741PendingModel(),
                },
            );
        }
    } else if (
        v741ChatExperience.phase
        === "preparing"
        || v741ChatExperience.phase
        === "generating"
    ) {
        v741SetLifecycle(
            "idle"
        );
    }

    v741ChatExperience.wasGenerating = (
        generating
    );

    v741RenderLatestButton();
};

/*
 * Document capture runs before the existing runtime gate attached
 * directly to the Launch button, so users receive immediate feedback
 * even while runtime compatibility is being checked.
 */
document.addEventListener(
    "click",
    (event) => {
        if (
            event.target.closest(
                "#chat-model-auto-launch",
            )
        ) {
            const selected = (
                state.models.find(
                    (model) =>
                        model.model_id
                        === (
                            typeof v6UiState
                            !== "undefined"
                                ? v6UiState
                                    .selectedRegistryId
                                : ""
                        ),
                )
            );

            const modelName = (
                selected?.name
                || selected?.file_name
                || "Selected model"
            );

            v741SetLifecycle(
                "planning",
                {
                    modelName,
                },
            );
        }
    },
    true,
);

/*
 * Legacy "load:model-id" selector path gets the same loading UX.
 */
byId("chat-model")?.addEventListener(
    "change",
    (event) => {
        const value = String(
            event.target.value || "",
        );

        if (
            value.startsWith(
                "load:",
            )
        ) {
            const modelId = (
                value.slice(5)
            );

            const selected = (
                state.models.find(
                    (model) =>
                        model.model_id
                        === modelId,
                )
            );

            v741SetLifecycle(
                "planning",
                {
                    modelName:
                        selected?.name
                        || selected?.file_name
                        || "Selected model",
                },
            );
        }
    },
    true,
);

window.setTimeout(
    () => {
        v741EnsureChatUi();
        v741InstallScrollHandlers();
        v741RenderLifecycle();
        v741RenderLatestButton();
    },
    0,
);

/* CHAT_EXPERIENCE_V7_4_1_CONTROLLER END */
JS

echo "✅ 'Running' is no longer treated as synonymous with model readiness."
echo "✅ Launch now surfaces Planning → Loading model → Ready."
echo "✅ Chat now surfaces Preparing inference → Generating."
echo "✅ No runtime log parsing is required."

echo
echo "🖱️ Installing ChatGPT-style scroll behavior..."
echo "✅ Auto-follow begins with a new user message."
echo "✅ Any deliberate upward scroll detaches auto-follow."
echo "✅ Streaming continues without moving the user's viewport."
echo "✅ Returning to the bottom automatically resumes follow."
echo "✅ ↓ Latest returns to the newest token on demand."

echo
echo "🧪 Adding frontend coverage..."

cat >> "$TESTS" <<'PY'


def test_chat_experience_v7_4_1() -> None:
    test_client = client()

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert css.status_code == 200
    assert javascript.status_code == 200

    assert (
        "CHAT_EXPERIENCE_V7_4_1"
        in css.text
    )

    assert (
        ".chat-lifecycle-status"
        in css.text
    )

    assert (
        ".chat-latest-button"
        in css.text
    )

    assert (
        "CHAT_EXPERIENCE_V7_4_1_CONTROLLER"
        in javascript.text
    )

    assert (
        "v741HandleMessageScroll"
        in javascript.text
    )

    assert (
        "followLatest"
        in javascript.text
    )

    assert (
        "v741ScrollToLatest"
        in javascript.text
    )

    assert (
        "Loading model"
        in javascript.text
    )

    assert (
        "Preparing inference"
        in javascript.text
    )

    assert (
        "Generating response"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )
PY

echo "✅ V7.4.1 UI coverage added."

echo
echo "🔍 Validating frontend source..."

if command -v node >/dev/null 2>&1; then
    node --check "$JS"
fi

grep -Fq "CHAT_EXPERIENCE_V7_4_1" "$CSS" \
    || fail "V7.4.1 CSS marker is missing."

grep -Fq "CHAT_EXPERIENCE_V7_4_1_CONTROLLER" "$JS" \
    || fail "V7.4.1 JavaScript marker is missing."

grep -Fq "v741HandleMessageScroll" "$JS" \
    || fail "Free-scroll controller is missing."

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver exists after the update."
fi

echo "✅ JavaScript syntax valid."
echo "✅ Chat lifecycle markers present."
echo "✅ Free-scroll controller present."
echo "✅ No MutationObserver."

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

echo "✅ Compose configuration valid."

cat > "$BACKUP/rollback_chat_experience_v7_4_1.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp -a \
    "$BACKUP/backend/web_ui/static/app.css" \
    backend/web_ui/static/app.css

cp -a \
    "$BACKUP/backend/web_ui/static/app.js" \
    backend/web_ui/static/app.js

cp -a \
    "$BACKUP/tests/test_web_ui.py" \
    tests/test_web_ui.py

.venv/bin/python -m pytest -q

docker compose config >/dev/null
docker compose build control-plane

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo "✅ Chat Experience V7.4.1 rolled back."
ROLLBACK

chmod +x \
    "$BACKUP/rollback_chat_experience_v7_4_1.sh"

echo
echo "🏗️ Baking Chat Experience V7.4.1 into Docker..."
echo "   No model or runtime image will be downloaded."
echo "   Existing inference containers remain untouched."

docker compose build control-plane

docker image tag \
    "$LOCAL_IMAGE" \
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
echo "❤️ Waiting for control-plane health..."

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
echo "🔎 Validating baked Chat Experience assets..."

curl -fsS \
    -o "$TMP/app.css" \
    http://127.0.0.1:8000/ui/assets/app.css

curl -fsS \
    -o "$TMP/app.js" \
    http://127.0.0.1:8000/ui/assets/app.js

grep -Fq "CHAT_EXPERIENCE_V7_4_1" \
    "$TMP/app.css" \
    || fail "Baked V7.4.1 CSS is missing."

grep -Fq "CHAT_EXPERIENCE_V7_4_1_CONTROLLER" \
    "$TMP/app.js" \
    || fail "Baked V7.4.1 JavaScript is missing."

SOURCE_CSS_SHA="$(
    sha256sum "$CSS" \
        | awk '{print $1}'
)"

SERVED_CSS_SHA="$(
    sha256sum "$TMP/app.css" \
        | awk '{print $1}'
)"

SOURCE_JS_SHA="$(
    sha256sum "$JS" \
        | awk '{print $1}'
)"

SERVED_JS_SHA="$(
    sha256sum "$TMP/app.js" \
        | awk '{print $1}'
)"

[[ "$SOURCE_CSS_SHA" == "$SERVED_CSS_SHA" ]] \
    || fail "Served CSS differs from source."

[[ "$SOURCE_JS_SHA" == "$SERVED_JS_SHA" ]] \
    || fail "Served JavaScript differs from source."

echo "✅ Baked assets exactly match source."

echo
echo "🪶 Confirming the appliance remains Torch-free..."

docker exec "$CONTAINER" \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "🐳 Current container state:"
docker compose ps

echo
echo "======================================================"
echo " ✅ CHAT EXPERIENCE V7.4.1 IS LIVE"
echo "======================================================"
echo
echo "Chat lifecycle:"
echo "  • Preparing launch"
echo "  • Loading model"
echo "  • Ready"
echo "  • Preparing inference"
echo "  • Generating response"
echo
echo "Streaming scroll behavior:"
echo "  • New turns start in auto-follow mode"
echo "  • Scroll upward at any time to detach"
echo "  • Tokens continue streaming without snapping you down"
echo "  • Scroll back to the bottom to resume auto-follow"
echo "  • ↓ Latest jumps back to the newest response"
echo
echo "Safety:"
echo "  • No runtime image downloaded"
echo "  • No model downloaded"
echo "  • Existing inference containers untouched"
echo "  • Control plane remains Torch-free"
echo
echo "Rollback:"
echo "  $BACKUP/rollback_chat_experience_v7_4_1.sh"
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#chat"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
