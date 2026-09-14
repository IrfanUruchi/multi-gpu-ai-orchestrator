#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="v747-renderer-authority"
JS="backend/web_ui/static/app.js"
TESTS="tests/test_web_ui.py"
CONTAINER="mgai-control-plane"
LOCAL_IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:v747-renderer-authority-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator"
echo " V7.4.7 — Renderer Authority Fix"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

for file in \
    "$JS" \
    "$TESTS" \
    compose.yaml
do
    [[ -f "$file" ]] \
        || fail "Required file missing: $file"
done

echo "🔎 Verifying V7.4.7 source..."

grep -Fq \
    "UNIFIED_UI_STATE_V7_4_7_CONTROLLER START" \
    "$JS" \
    || fail "Unified UI State V7.4.7 is missing."

grep -Fq \
    "function v747ChatReadyModel" \
    "$JS" \
    || fail "V7.4.7 Chat readiness helper is missing."

grep -Fq \
    "function v747ApplyChat" \
    "$JS" \
    || fail "V7.4.7 Chat renderer is missing."

grep -Fq \
    "function renderChatModelSummary" \
    "$JS" \
    || fail "Legacy Chat summary renderer was not found."

if grep -Fq \
    "V747_RENDERER_AUTHORITY" \
    "$JS"; then

    fail "Renderer Authority fix is already installed."
fi

if grep -Fq "MutationObserver" "$JS"; then
    fail "Forbidden observer literal already exists in app.js."
fi

echo "✅ Expected V7.4.7 architecture found."

echo
echo "💾 Creating rollback backup..."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/${MILESTONE}/${STAMP}"

mkdir -p \
    "$BACKUP/backend/web_ui/static" \
    "$BACKUP/tests"

cp -a \
    "$JS" \
    "$BACKUP/backend/web_ui/static/app.js"

cp -a \
    "$TESTS" \
    "$BACKUP/tests/test_web_ui.py"

touch .git/info/exclude

grep -qxF ".backups/" .git/info/exclude \
    || printf '\n.backups/\n' >> .git/info/exclude

echo "✅ Backup:"
echo "   $BACKUP"

echo
echo "🧠 Giving V7.4.7 final renderer ownership..."

.venv/bin/python - "$JS" <<'PY'
from pathlib import Path
import sys

path = Path(sys.argv[1])
text = path.read_text(encoding="utf-8")

marker = (
    "/* UNIFIED_UI_STATE_V7_4_7_CONTROLLER END */"
)

if marker not in text:
    raise SystemExit(
        "V7.4.7 end marker was not found."
    )

if "V747_RENDERER_AUTHORITY START" in text:
    raise SystemExit(
        "Renderer Authority is already installed."
    )

patch = r'''
/* V747_RENDERER_AUTHORITY START */

/*
 * V7.4.7 is the single rendering authority for model lifecycle state.
 *
 * Critical invariant:
 *
 * A model may only be presented as Ready when the Chat compatibility
 * gateway currently advertises that exact model.
 *
 * Container state alone can never imply Chat readiness.
 */

function v747AuthorityNormalize(
    value,
) {
    return String(value || "")
        .replaceAll("\\", "/")
        .split("/")
        .filter(Boolean)
        .at(-1)
        ?.toLowerCase()
        ?.replace(/\.gguf$/i, "")
        || "";
}


function v747AuthorityModelKeys(
    model,
) {
    return new Set(
        [
            model?.model_id,
            model?.id,
            model?.name,
            model?.file_name,
            model?.path,
            model?.runtime_model_path,
        ]
            .map(
                v747AuthorityNormalize
            )
            .filter(Boolean)
    );
}


function v747AuthorityInstanceMatchesModel(
    instance,
    model,
) {
    if (!instance || !model) {
        return false;
    }

    const registryId = String(
        model.model_id || ""
    );

    const instanceRegistryId = String(
        instance.metadata
            ?.registry_model_id
        || instance.registry_model_id
        || ""
    );

    if (
        registryId
        && instanceRegistryId
        && registryId
            === instanceRegistryId
    ) {
        return true;
    }

    const modelKeys = (
        v747AuthorityModelKeys(
            model
        )
    );

    const instanceKeys = [
        instance.model_name,
        instance.model_path,
        instance.runtime_model_path,
    ]
        .map(
            v747AuthorityNormalize
        )
        .filter(Boolean);

    return instanceKeys.some(
        (key) =>
            modelKeys.has(key)
    );
}


function v747AuthorityModelForInstance(
    instance,
) {
    if (!instance) {
        return null;
    }

    const registryId = String(
        instance.metadata
            ?.registry_model_id
        || instance.registry_model_id
        || ""
    );

    if (registryId) {
        const direct = (
            state.models.find(
                (model) =>
                    String(
                        model.model_id || ""
                    )
                    === registryId
            )
        );

        if (direct) {
            return direct;
        }
    }

    return (
        state.models.find(
            (model) =>
                v747AuthorityInstanceMatchesModel(
                    instance,
                    model
                )
        )
        || null
    );
}


function v747AuthorityTimestamp(
    instance,
) {
    const raw = (
        instance?.updated_at
        || instance?.stopped_at
        || instance?.started_at
        || instance?.created_at
        || ""
    );

    const parsed = Date.parse(raw);

    return Number.isFinite(parsed)
        ? parsed
        : 0;
}


function v747AuthorityInstancesForModel(
    model,
) {
    return (
        Array.isArray(
            v747State.instances
        )
            ? v747State.instances
            : []
    )
        .filter(
            (instance) =>
                v747AuthorityInstanceMatchesModel(
                    instance,
                    model
                )
        )
        .sort(
            (left, right) =>
                v747AuthorityTimestamp(right)
                - v747AuthorityTimestamp(left)
        );
}


function v747AuthorityLatestInstance(
    model,
) {
    return (
        v747AuthorityInstancesForModel(
            model
        )[0]
        || null
    );
}


function v747AuthorityReadyEntry(
    model,
) {
    if (
        !model
        || !v747State.chatLoaded
    ) {
        return null;
    }

    const entries = (
        Array.isArray(
            v747State.chatModels
        )
            ? v747State.chatModels
            : []
    );

    return (
        entries.find(
            (entry) => {
                if (
                    typeof
                    v747EntryMatchesModel
                    === "function"
                ) {
                    return (
                        v747EntryMatchesModel(
                            entry,
                            model
                        )
                    );
                }

                const entryKeys = new Set(
                    [
                        entry?.id,
                        entry?.root,
                        entry?.mgai
                            ?.model_name,
                        entry?.mgai
                            ?.model_path,
                    ]
                        .map(
                            v747AuthorityNormalize
                        )
                        .filter(Boolean)
                );

                return [
                    model?.name,
                    model?.file_name,
                    model?.path,
                    model?.runtime_model_path,
                ]
                    .map(
                        v747AuthorityNormalize
                    )
                    .filter(Boolean)
                    .some(
                        (key) =>
                            entryKeys.has(key)
                    );
            }
        )
        || null
    );
}


function v747AuthorityConversationModel() {
    if (
        typeof
        v6CurrentConversationIdentity
        !== "function"
        || typeof
        v6RegistryModelForIdentity
        !== "function"
    ) {
        return null;
    }

    try {
        const identity = (
            v6CurrentConversationIdentity()
        );

        return (
            v6RegistryModelForIdentity(
                identity
            )
            || null
        );
    } catch {
        return null;
    }
}


function v747AuthorityPendingModel() {
    const registryId = String(
        state.chat
            ?.pendingRegistryId
        || ""
    );

    if (!registryId) {
        return null;
    }

    return (
        state.models.find(
            (model) =>
                String(
                    model.model_id || ""
                )
                === registryId
        )
        || null
    );
}


function v747AuthoritySignificantInstanceModel() {
    const instances = (
        Array.isArray(
            v747State.instances
        )
            ? [...v747State.instances]
            : []
    )
        .sort(
            (left, right) =>
                v747AuthorityTimestamp(right)
                - v747AuthorityTimestamp(left)
        );

    const significant = (
        instances.find(
            (instance) => {
                const status = String(
                    instance?.status || ""
                ).toLowerCase();

                const health = String(
                    instance?.health || ""
                ).toLowerCase();

                return (
                    [
                        "error",
                        "failed",
                        "crashed",
                        "starting",
                        "creating",
                        "provisioning",
                        "restarting",
                        "running",
                    ].includes(status)
                    || [
                        "unhealthy",
                        "starting",
                    ].includes(health)
                );
            }
        )
    );

    return (
        v747AuthorityModelForInstance(
            significant
        )
        || null
    );
}


function v747AuthoritySelectedModel() {
    /*
     * Prefer the model V7.4.7 already resolved.
     */
    if (
        typeof v747SelectedModel
        === "function"
    ) {
        try {
            const selected = (
                v747SelectedModel()
            );

            if (selected) {
                return selected;
            }
        } catch {
            /*
             * Continue through explicit
             * fallbacks below.
             */
        }
    }

    const pending = (
        v747AuthorityPendingModel()
    );

    if (pending) {
        return pending;
    }

    const activeEntry = (
        Array.isArray(
            v747State.chatModels
        )
            ? v747State.chatModels.find(
                (entry) =>
                    entry?.id
                    === state.chat?.modelId
            )
            : null
    );

    if (
        activeEntry
        && typeof
        v6RegistryModelForActive
        === "function"
    ) {
        const activeRegistry = (
            v6RegistryModelForActive(
                activeEntry
            )
        );

        if (activeRegistry) {
            return activeRegistry;
        }
    }

    const conversation = (
        v747AuthorityConversationModel()
    );

    if (conversation) {
        return conversation;
    }

    return (
        v747AuthoritySignificantInstanceModel()
    );
}


function v747AuthorityPhase(
    model,
) {
    if (!model) {
        return "idle";
    }

    /*
     * This is the only path to Ready.
     */
    const readyEntry = (
        v747AuthorityReadyEntry(
            model
        )
    );

    if (readyEntry) {
        if (
            state.chat?.generating
            && (
                !state.chat.modelId
                || readyEntry.id
                    === state.chat.modelId
            )
        ) {
            return "generating";
        }

        return "ready";
    }

    /*
     * From here downward the model is NOT
     * Chat-ready, regardless of container state.
     */

    const instance = (
        v747AuthorityLatestInstance(
            model
        )
    );

    const status = String(
        instance?.status || ""
    ).toLowerCase();

    const health = String(
        instance?.health || ""
    ).toLowerCase();

    if (
        [
            "error",
            "failed",
            "crashed",
        ].includes(status)
        || [
            "unhealthy",
            "error",
        ].includes(health)
    ) {
        return "error";
    }

    if (
        [
            "running",
            "healthy",
            "up",
        ].includes(status)
        || health === "healthy"
    ) {
        /*
         * Runtime exists, but the gateway
         * still does not advertise the model.
         */
        return "loading";
    }

    if (
        [
            "starting",
            "creating",
            "created",
            "pending",
            "provisioning",
            "restarting",
        ].includes(status)
        || [
            "starting",
            "pending",
        ].includes(health)
    ) {
        return "starting";
    }

    if (
        [
            "stopped",
            "exited",
            "missing",
            "removed",
        ].includes(status)
    ) {
        return "stopped";
    }

    /*
     * Existing V7.4.7 phase information may
     * refine non-ready states, but it is never
     * allowed to manufacture readiness.
     */
    if (
        typeof v747ModelPhase
        === "function"
    ) {
        try {
            const legacy = String(
                v747ModelPhase(model)
                || ""
            ).toLowerCase();

            if (
                [
                    "error",
                    "failed",
                    "crashed",
                    "unhealthy",
                ].includes(legacy)
            ) {
                return "error";
            }

            if (
                [
                    "loading",
                    "running",
                ].includes(legacy)
            ) {
                return "loading";
            }

            if (
                [
                    "starting",
                    "creating",
                    "created",
                    "pending",
                    "planning",
                    "preparing",
                ].includes(legacy)
            ) {
                return "starting";
            }
        } catch {
            /*
             * The local truth table below
             * remains authoritative.
             */
        }
    }

    return "stopped";
}


function v747AuthorityLabel(
    phase,
) {
    const labels = {
        idle:
            "No active model",

        starting:
            "Starting runtime",

        loading:
            "Loading model",

        ready:
            "Ready",

        generating:
            "Generating",

        error:
            "Error",

        stopped:
            "Ready to launch",
    };

    return (
        labels[phase]
        || "Unavailable"
    );
}


function v747AuthorityVariant(
    phase,
) {
    if (
        phase === "ready"
        || phase === "generating"
    ) {
        return "success";
    }

    if (phase === "error") {
        return "danger";
    }

    if (
        phase === "starting"
        || phase === "loading"
        || phase === "stopped"
    ) {
        return "warning";
    }

    return "";
}


function v747AuthorityDisplayName(
    model,
) {
    if (!model) {
        return "Select a model";
    }

    if (
        typeof v6ModelDisplayName
        === "function"
    ) {
        try {
            const value = (
                v6ModelDisplayName(
                    model
                )
            );

            if (value) {
                return value;
            }
        } catch {
            /*
             * Fall through.
             */
        }
    }

    return (
        model.name
        || model.file_name
        || model.id
        || "Selected model"
    );
}


function v747AuthorityGpuCount(
    model,
) {
    const ready = (
        v747AuthorityReadyEntry(
            model
        )
    );

    const instance = (
        v747AuthorityLatestInstance(
            model
        )
    );

    const devices = (
        ready?.mgai?.gpu_devices
        || ready?.gpu_devices
        || instance?.gpu_devices
        || instance?.metadata
            ?.gpu_devices
        || []
    );

    return Array.isArray(devices)
        ? devices.length
        : 0;
}


function v747AuthorityTriggerMeta(
    model,
    phase,
) {
    if (!model) {
        return (
            v747State.chatLoaded
                ? "Choose a local model"
                : "Checking model state…"
        );
    }

    const pieces = [
        v747AuthorityLabel(
            phase
        ),
    ];

    const gpuCount = (
        v747AuthorityGpuCount(
            model
        )
    );

    if (gpuCount > 0) {
        pieces.push(
            `${gpuCount} GPU${
                gpuCount === 1
                    ? ""
                    : "s"
            }`
        );
    }

    const ready = (
        v747AuthorityReadyEntry(
            model
        )
    );

    const quantization = (
        ready?.quantization
        || model.quantization
        || ""
    );

    if (quantization) {
        pieces.push(
            quantization
        );
    }

    return pieces.join(" · ");
}


function v747AuthorityApplyTrigger() {
    const trigger = byId(
        "chat-model-trigger"
    );

    if (!trigger) {
        return;
    }

    const model = (
        v747AuthoritySelectedModel()
    );

    const phase = (
        v747AuthorityPhase(
            model
        )
    );

    const name = (
        v747AuthorityDisplayName(
            model
        )
    );

    const title = (
        trigger.querySelector(
            ".model-trigger-copy strong"
        )
    );

    const subtitle = (
        trigger.querySelector(
            ".model-trigger-copy small"
        )
    );

    if (title) {
        title.textContent = name;
    }

    if (subtitle) {
        subtitle.textContent = (
            v747AuthorityTriggerMeta(
                model,
                phase
            )
        );
    }

    trigger.dataset.v747Phase = (
        phase
    );
}


function v747AuthoritySummaryMarkup(
    model,
    phase,
) {
    if (!model) {
        return `
            <div class="chat-model-summary-content">
                <span class="badge warning">
                    No active model
                </span>
            </div>
        `;
    }

    const pieces = [
        `
            <span
                class="badge ${
                    escapeHtml(
                        v747AuthorityVariant(
                            phase
                        )
                    )
                }"
            >
                ${escapeHtml(
                    v747AuthorityLabel(
                        phase
                    )
                )}
            </span>
        `,
    ];

    if (model.quantization) {
        pieces.push(`
            <span class="badge">
                ${escapeHtml(
                    model.quantization
                )}
            </span>
        `);
    }

    if (model.context_length) {
        pieces.push(`
            <span class="badge">
                ${escapeHtml(
                    formatContext(
                        model.context_length
                    )
                )}
                context
            </span>
        `);
    }

    return `
        <div class="chat-model-summary-content">
            ${pieces.join("")}
        </div>
    `;
}


function v747RenderChatModelSummaryAuthority() {
    const target = byId(
        "chat-model-summary"
    );

    if (!target) {
        return;
    }

    const model = (
        v747AuthoritySelectedModel()
    );

    const phase = (
        v747AuthorityPhase(
            model
        )
    );

    target.innerHTML = (
        v747AuthoritySummaryMarkup(
            model,
            phase
        )
    );

    v747AuthorityApplyTrigger();
}


function v747AuthorityEmptyCopy(
    model,
    phase,
) {
    const name = (
        v747AuthorityDisplayName(
            model
        )
    );

    if (!model) {
        return {
            title:
                "Choose a model to start chatting",

            detail:
                "Select a local model. The orchestrator will handle the runtime and GPU plan.",
        };
    }

    if (phase === "error") {
        return {
            title:
                `${name} could not start`,

            detail:
                "The runtime reported an error. Choose the model again to retry or open Instances for details.",
        };
    }

    if (phase === "starting") {
        return {
            title:
                `Starting ${name}`,

            detail:
                "Preparing the runtime and model. Chat will unlock when the model server becomes ready.",
        };
    }

    if (phase === "loading") {
        return {
            title:
                `Loading ${name}`,

            detail:
                "The runtime is active. Waiting for the model server to become ready for Chat.",
        };
    }

    if (phase === "ready") {
        return {
            title:
                `Chat with ${name}`,

            detail:
                "The model is ready. Send a message below.",
        };
    }

    if (phase === "generating") {
        return {
            title:
                `Generating with ${name}`,

            detail:
                "The response is being generated.",
        };
    }

    return {
        title:
            `${name} is not running`,

        detail:
            "This conversation keeps its model identity. Start the model to continue.",
    };
}


function v747AuthorityApplyEmptyState() {
    const empty = (
        document.querySelector(
            "#page-chat .chat-empty-state"
        )
    );

    if (!empty) {
        return;
    }

    const model = (
        v747AuthoritySelectedModel()
    );

    const phase = (
        v747AuthorityPhase(
            model
        )
    );

    const copy = (
        v747AuthorityEmptyCopy(
            model,
            phase
        )
    );

    const title = (
        empty.querySelector(
            "strong"
        )
        || empty.querySelector(
            "h1, h2, h3"
        )
    );

    const detail = (
        empty.querySelector(
            "p"
        )
    );

    if (title) {
        title.textContent = (
            copy.title
        );
    }

    if (detail) {
        detail.textContent = (
            copy.detail
        );
    }

    empty.dataset.v747Phase = (
        phase
    );
}


function v747AuthoritySyncLifecycle() {
    if (
        typeof v741SetLifecycle
        !== "function"
        || typeof v741ChatExperience
        === "undefined"
        || state.chat?.generating
    ) {
        return;
    }

    const model = (
        v747AuthoritySelectedModel()
    );

    const phase = (
        v747AuthorityPhase(
            model
        )
    );

    const modelName = (
        v747AuthorityDisplayName(
            model
        )
    );

    const current = String(
        v741ChatExperience.phase
        || "idle"
    ).toLowerCase();

    if (phase === "error") {
        if (current !== "error") {
            v741SetLifecycle(
                "error",
                {
                    modelName,
                    detail:
                        "The runtime reported an error. Open Instances for details.",
                }
            );
        }

        return;
    }

    if (
        phase === "loading"
        || phase === "starting"
    ) {
        if (current !== "loading") {
            v741SetLifecycle(
                "loading",
                {
                    modelName,
                    detail:
                        phase === "starting"
                            ? "Starting the runtime. Waiting for the model server."
                            : "Runtime started. Waiting for the model server to become ready.",
                }
            );
        }

        return;
    }

    if (
        phase === "ready"
        && [
            "planning",
            "loading",
        ].includes(current)
    ) {
        v741SetLifecycle(
            "ready",
            {
                modelName,
                autoHideMs: 1400,
            }
        );

        return;
    }

    if (
        (
            phase === "stopped"
            || phase === "idle"
        )
        && [
            "planning",
            "loading",
            "ready",
        ].includes(current)
    ) {
        v741SetLifecycle(
            "idle"
        );
    }
}


function v747AuthoritySyncCoreChatState() {
    if (!v747State.chatLoaded) {
        return;
    }

    const authoritative = (
        Array.isArray(
            v747State.chatModels
        )
            ? [...v747State.chatModels]
            : []
    );

    state.chatModels = authoritative;
    state.loaded.chatModels = true;

    if (
        state.chat?.modelId
        && !authoritative.some(
            (model) =>
                model.id
                === state.chat.modelId
        )
    ) {
        /*
         * Clear only live selection.
         * Conversation/session identity is retained separately.
         */
        state.chat.modelId = "";
    }
}


function v747AuthorityApplySurfaces() {
    v747RenderChatModelSummaryAuthority();
    v747AuthorityApplyTrigger();
    v747AuthorityApplyEmptyState();
    v747AuthoritySyncLifecycle();
}


/*
 * Replace the old Chat summary renderer itself.
 *
 * This is the missing ownership boundary that allowed
 * older renderers to paint stale readiness after V7.4.7.
 */
renderChatModelSummary = function
renderChatModelSummaryV747Authority() {
    v747RenderChatModelSummaryAuthority();
    v747AuthorityApplyEmptyState();
    v747AuthoritySyncLifecycle();
};


/*
 * Keep V7.4.7's existing Chat work, then make the
 * canonical renderer the final writer.
 */
const v747ApplyChatBeforeAuthority = (
    v747ApplyChat
);

v747ApplyChat = function
v747ApplyChatAuthoritative() {
    v747AuthoritySyncCoreChatState();

    v747ApplyChatBeforeAuthority();

    v747AuthorityApplySurfaces();
};


/*
 * A normal message rerender can recreate the empty state.
 * Re-apply canonical text immediately afterward.
 */
const v747RenderMessagesBeforeAuthority = (
    renderChatMessages
);

renderChatMessages = function
renderChatMessagesV747Authority() {
    v747RenderMessagesBeforeAuthority();

    v747AuthorityApplyEmptyState();
    v747AuthorityApplyTrigger();
};


/*
 * Apply once after the current script finishes loading.
 * Existing V7.4.7 refreshes remain the only network polling source.
 */
window.setTimeout(
    () => {
        v747AuthoritySyncCoreChatState();
        v747AuthorityApplySurfaces();
    },
    0
);

/* V747_RENDERER_AUTHORITY END */
'''

text = text.replace(
    marker,
    patch.strip()
    + "\n\n"
    + marker,
    1,
)

path.write_text(
    text,
    encoding="utf-8",
)
PY

echo "✅ Canonical Chat summary renderer installed."
echo "✅ Header trigger now derives from canonical lifecycle state."
echo "✅ Empty Chat state now derives from canonical lifecycle state."
echo "✅ Core state.chatModels now follows the verified Chat gateway."
echo "✅ Ready requires actual Chat gateway presence."

echo
echo "🧪 Adding regression coverage..."

cat >> "$TESTS" <<'PY'


def test_v747_renderer_authority() -> None:
    test_client = client()

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert javascript.status_code == 200

    source = javascript.text

    assert (
        "V747_RENDERER_AUTHORITY START"
        in source
    )

    assert (
        "renderChatModelSummaryV747Authority"
        in source
    )

    assert (
        "v747ApplyChatAuthoritative"
        in source
    )

    assert (
        "v747AuthorityReadyEntry"
        in source
    )

    assert (
        "v747AuthoritySyncCoreChatState"
        in source
    )

    assert (
        "Starting runtime"
        in source
    )

    assert (
        "Ready to launch"
        in source
    )

    assert (
        "MutationObserver"
        not in source
    )
PY

echo "✅ Renderer-ownership regression test added."

echo
echo "🔍 Validating frontend source..."

if command -v node >/dev/null 2>&1; then
    node --check "$JS"
    echo "✅ JavaScript syntax valid."
else
    echo "ℹ️ Node.js not installed; optional node --check skipped."
fi

grep -Fq \
    "V747_RENDERER_AUTHORITY START" \
    "$JS" \
    || fail "Renderer Authority marker missing."

grep -Fq \
    "renderChatModelSummaryV747Authority" \
    "$JS" \
    || fail "Authoritative summary renderer missing."

grep -Fq \
    "v747ApplyChatAuthoritative" \
    "$JS" \
    || fail "Authoritative Chat application wrapper missing."

if grep -Fq "MutationObserver" "$JS"; then
    fail "Forbidden observer literal exists after patch."
fi

echo "✅ Source validation passed."

echo
echo "🧪 Running focused frontend + Torch-free tests..."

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

echo
echo "↩️ Creating rollback script..."

cat > "$BACKUP/rollback_v747_renderer_authority.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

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

echo "✅ V7.4.7 Renderer Authority fix rolled back."
ROLLBACK

chmod +x \
    "$BACKUP/rollback_v747_renderer_authority.sh"

echo "✅ Rollback:"
echo "   $BACKUP/rollback_v747_renderer_authority.sh"

echo
echo "🏗️ Baking fixed frontend into control-plane..."
echo "   Runtime containers are NOT being recreated."
echo "   Runtime images are NOT being pulled."
echo "   Models are NOT being touched."

docker compose build control-plane

docker image tag \
    "$LOCAL_IMAGE" \
    "$PREVIEW_IMAGE"

echo "✅ Preview image tagged:"
echo "   $PREVIEW_IMAGE"

echo
echo "♻️ Recreating ONLY the control plane..."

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
    echo
    docker compose ps

    echo
    docker compose logs \
        --tail=180 \
        control-plane

    fail "Control plane did not become healthy."
fi

cat "$TMP/health.json"
echo

echo
echo "🔎 Validating baked JavaScript..."

curl -fsS \
    -o "$TMP/app.js" \
    http://127.0.0.1:8000/ui/assets/app.js

grep -Fq \
    "V747_RENDERER_AUTHORITY START" \
    "$TMP/app.js" \
    || fail "Baked Renderer Authority marker missing."

grep -Fq \
    "renderChatModelSummaryV747Authority" \
    "$TMP/app.js" \
    || fail "Baked canonical summary renderer missing."

if grep -Fq \
    "MutationObserver" \
    "$TMP/app.js"; then

    fail "Served JavaScript contains forbidden observer literal."
fi

SOURCE_SHA="$(
    sha256sum "$JS" \
        | awk '{print $1}'
)"

SERVED_SHA="$(
    sha256sum "$TMP/app.js" \
        | awk '{print $1}'
)"

[[ "$SOURCE_SHA" == "$SERVED_SHA" ]] \
    || fail "Served app.js differs from repository source."

echo "✅ Baked app.js exactly matches source."
echo "✅ Canonical renderer is live."

echo
echo "🪶 Confirming control plane remains Torch-free..."

docker exec "$CONTAINER" \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "📡 Current Chat gateway truth:"

curl -fsS \
    http://127.0.0.1:8000/api/v1/chat/models \
    | jq '{
        chat_ready_models:
            (.data // .models // .items // [])
            | map(.id)
    }'

echo
echo "🐳 Runtime truth:"

curl -fsS \
    http://127.0.0.1:8000/api/v1/runtime-instances \
    | jq '{
        instances: [
            (.instances // .items // .data // [])[] |
            {
                model:
                    (
                        .model_name
                        // .model_path
                        // "unknown"
                    ),
                status,
                health
            }
        ]
    }'

echo
echo "🐳 Container state:"
docker compose ps

echo
echo "======================================================"
echo " ✅ V7.4.7 RENDERER AUTHORITY FIX IS LIVE"
echo "======================================================"
echo
echo "Truth rules now enforced:"
echo "  • Chat gateway contains model -> Ready"
echo "  • Runtime starting -> Starting runtime"
echo "  • Runtime running but gateway absent -> Loading model"
echo "  • Runtime unhealthy/error -> Error"
echo "  • Runtime stopped -> Ready to launch"
echo "  • No model -> No active model"
echo
echo "No Git commit or release tag was created."
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#chat"
echo
echo "Then hard refresh:"
echo "  Ctrl + Shift + R"
echo
