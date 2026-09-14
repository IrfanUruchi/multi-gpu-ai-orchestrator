#!/usr/bin/env bash
set -Eeuo pipefail

JS="backend/web_ui/static/app.js"
CSS="backend/web_ui/static/app.css"
TESTS="tests/test_web_ui.py"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Live Chat Truth V7.4.6"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

grep -Fq \
  "CHAT_EXPERIENCE_V7_4_1_CONTROLLER" \
  "$JS" \
  || fail "V7.4.1 missing."

grep -Fq \
  "CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER" \
  "$JS" \
  || fail "V7.4.2 missing."

grep -Fq \
  "PICKER_TRUTH_V7_4_5_CONTROLLER" \
  "$JS" \
  || fail "V7.4.5 missing."

if grep -Fq \
  "LIVE_CHAT_TRUTH_V7_4_6" \
  "$JS"; then
    fail "V7.4.6 already installed."
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/live-chat-truth-v7-4-6/$STAMP"

mkdir -p \
  "$BACKUP/backend/web_ui/static" \
  "$BACKUP/tests"

cp -a "$JS" \
  "$BACKUP/backend/web_ui/static/app.js"

cp -a "$CSS" \
  "$BACKUP/backend/web_ui/static/app.css"

cp -a "$TESTS" \
  "$BACKUP/tests/test_web_ui.py"

echo "✅ Backup: $BACKUP"

cat >> "$CSS" <<'CSS'

/* LIVE_CHAT_TRUTH_V7_4_6 START */

.v746-empty-loading {
    opacity: 0.92;
}

.v746-empty-loading h1,
.v746-empty-loading h2,
.v746-empty-loading h3,
.v746-empty-loading strong {
    color: var(--text);
}

.v746-empty-loading::before {
    display: block;

    width: 26px;
    height: 26px;

    margin:
        0
        auto
        16px;

    border:
        2px solid
        rgba(137, 146, 255, 0.18);

    border-top-color:
        var(--accent-hover);

    border-radius: 50%;

    content: "";

    animation:
        v746-empty-spin
        850ms
        linear
        infinite;
}

@keyframes v746-empty-spin {
    to {
        transform:
            rotate(360deg);
    }
}

/* LIVE_CHAT_TRUTH_V7_4_6 END */
CSS

cat >> "$JS" <<'JS'

/* LIVE_CHAT_TRUTH_V7_4_6_CONTROLLER START */

const v746LiveTruth = {
    instances: [],
    chatModels: [],

    instancesLoaded: false,
    chatModelsLoaded: false,

    refreshing: false,
    timer: null,

    selectedPhase: "idle",
    lastAppliedPhase: "",
};

function v746Normalize(
    value,
) {
    return String(
        value || ""
    )
        .trim()
        .toLowerCase();
}

function v746Basename(
    value,
) {
    return String(
        value || ""
    )
        .split("/")
        .pop()
        .split("\\")
        .pop()
        .toLowerCase();
}

function v746PayloadArray(
    payload,
) {
    if (Array.isArray(payload)) {
        return payload;
    }

    for (
        const key
        of [
            "models",
            "data",
            "items",
            "instances",
        ]
    ) {
        if (
            Array.isArray(
                payload?.[key]
            )
        ) {
            return payload[key];
        }
    }

    return [];
}

function v746SelectedRegistryModel() {
    const selectedId = (
        typeof v6UiState
        !== "undefined"
            ? v6UiState.selectedRegistryId
            : ""
    );

    if (selectedId) {
        const selected = (
            (state.models || [])
                .find(
                    (model) =>
                        model.model_id
                        === selectedId
                )
        );

        if (selected) {
            return selected;
        }
    }

    /*
     * Fallback to the compatibility-gateway active model.
     */
    try {
        if (
            typeof activeChatModel
            === "function"
        ) {
            const active = (
                activeChatModel()
            );

            if (active) {
                const blob = (
                    JSON.stringify(
                        active
                    ).toLowerCase()
                );

                return (
                    (state.models || [])
                        .find(
                            (model) => {
                                const id = (
                                    v746Normalize(
                                        model.model_id
                                    )
                                );

                                const file = (
                                    v746Basename(
                                        model.file_name
                                        || model.path
                                    )
                                );

                                return (
                                    (
                                        id
                                        && blob.includes(
                                            id
                                        )
                                    )
                                    || (
                                        file
                                        && blob.includes(
                                            file
                                        )
                                    )
                                );
                            },
                        )
                    || null
                );
            }
        }
    } catch (_) {
        // Keep UI synchronization non-fatal.
    }

    return null;
}

function v746EntryMatchesModel(
    entry,
    model,
) {
    if (
        !entry
        || !model
    ) {
        return false;
    }

    const blob = (
        JSON.stringify(
            entry
        ).toLowerCase()
    );

    const modelId = (
        v746Normalize(
            model.model_id
        )
    );

    const path = (
        v746Normalize(
            model.path
            || model.runtime_model_path
        )
    );

    const file = (
        v746Basename(
            model.file_name
            || model.path
            || model.name
        )
    );

    if (
        modelId
        && blob.includes(
            modelId
        )
    ) {
        return true;
    }

    if (
        path
        && blob.includes(
            path
        )
    ) {
        return true;
    }

    /*
     * Filename matching intentionally treats D:/G:
     * copies of the same logical model as one model.
     */
    if (
        file
        && blob.includes(
            file
        )
    ) {
        return true;
    }

    return false;
}

function v746ChatReady(
    model,
) {
    if (
        !v746LiveTruth
            .chatModelsLoaded
    ) {
        return false;
    }

    return (
        v746LiveTruth
            .chatModels
            .some(
                (entry) =>
                    v746EntryMatchesModel(
                        entry,
                        model
                    )
            )
    );
}

function v746MatchingInstances(
    model,
) {
    if (
        !v746LiveTruth
            .instancesLoaded
    ) {
        return [];
    }

    return (
        v746LiveTruth
            .instances
            .filter(
                (instance) =>
                    v746EntryMatchesModel(
                        instance,
                        model
                    )
            )
            .filter(
                (instance) => {
                    if (
                        typeof
                        v745InstanceIsRelevant
                        === "function"
                    ) {
                        return (
                            v745InstanceIsRelevant(
                                instance
                            )
                        );
                    }

                    return true;
                },
            )
    );
}

function v746SelectedTruth() {
    const model = (
        v746SelectedRegistryModel()
    );

    if (!model) {
        return {
            model: null,
            phase: "idle",
            ready: false,
        };
    }

    if (
        state.chat?.generating
    ) {
        return {
            model,
            phase: "generating",
            ready: true,
        };
    }

    /*
     * This is the most important rule:
     *
     * appearing in /chat/models means the model is
     * actually usable by Chat.
     */
    if (
        v746ChatReady(
            model
        )
    ) {
        return {
            model,
            phase: "ready",
            ready: true,
        };
    }

    const instances = (
        v746MatchingInstances(
            model
        )
    );

    const statuses = (
        instances.map(
            (instance) =>
                v746Normalize(
                    instance.status
                    || instance.state
                )
        )
    );

    /*
     * Docker process alive but Chat gateway absent =
     * model/server is still becoming ready.
     */
    if (
        statuses.some(
            (status) =>
                [
                    "running",
                    "healthy",
                    "up",
                ].includes(status)
        )
    ) {
        return {
            model,
            phase: "loading",
            ready: false,
        };
    }

    if (
        statuses.some(
            (status) =>
                [
                    "created",
                    "creating",
                    "provisioning",
                    "queued",
                    "pending",
                    "starting",
                    "launching",
                ].includes(status)
        )
    ) {
        return {
            model,
            phase: "starting",
            ready: false,
        };
    }

    /*
     * Preserve the immediate post-click transition before
     * Runtime Instances has returned the new record.
     */
    if (
        typeof v743PickerSync
        !== "undefined"
        && v743PickerSync.pending
            ?.has(
                model.model_id
            )
    ) {
        return {
            model,
            phase: "starting",
            ready: false,
        };
    }

    return {
        model,
        phase: "idle",
        ready: false,
    };
}

function v746LogicalCopies(
    model,
) {
    if (
        !model
        || typeof
            v742LogicalModelKey
            !== "function"
    ) {
        return (
            model
                ? [model]
                : []
        );
    }

    const key = (
        v742LogicalModelKey(
            model
        )
    );

    return (
        (state.models || [])
            .filter(
                (candidate) =>
                    v742LogicalModelKey(
                        candidate
                    )
                    === key
            )
    );
}

function v746ClearLaunchFlags(
    model,
) {
    for (
        const copy
        of v746LogicalCopies(
            model
        )
    ) {
        if (
            typeof v743PickerSync
            !== "undefined"
        ) {
            v743PickerSync.pending
                ?.delete(
                    copy.model_id
                );
        }

        if (
            typeof v742PickerState
            !== "undefined"
        ) {
            v742PickerState.launching
                ?.delete(
                    copy.model_id
                );
        }
    }
}

function v746EmptyStateHeading() {
    const root = byId(
        "chat-messages"
    );

    if (!root) {
        return null;
    }

    /*
     * Only manipulate the central empty state.
     * Never rewrite a real conversation.
     */
    const messages = (
        state.chat?.messages
    );

    if (
        Array.isArray(messages)
        && messages.length
    ) {
        return null;
    }

    const candidates = [
        ...root.querySelectorAll(
            "h1, h2, h3, strong"
        ),
    ];

    return (
        candidates.find(
            (element) => {
                const text = (
                    String(
                        element.textContent
                        || ""
                    ).trim()
                );

                return (
                    / is ready$/i.test(
                        text
                    )
                    || / is loading$/i.test(
                        text
                    )
                    || /^starting /i.test(
                        text
                    )
                );
            },
        )
        || null
    );
}

function v746SyncEmptyState(
    truth,
) {
    const heading = (
        v746EmptyStateHeading()
    );

    if (
        !heading
        || !truth.model
    ) {
        return;
    }

    const modelName = (
        truth.model.name
        || truth.model.file_name
        || "Model"
    );

    const container = (
        heading.parentElement
    );

    container?.classList.remove(
        "v746-empty-loading"
    );

    if (
        truth.phase === "starting"
    ) {
        heading.textContent = (
            `Starting ${modelName}`
        );

        container?.classList.add(
            "v746-empty-loading"
        );
    } else if (
        truth.phase === "loading"
    ) {
        heading.textContent = (
            `${modelName} is loading`
        );

        container?.classList.add(
            "v746-empty-loading"
        );
    } else if (
        truth.phase === "ready"
        || truth.phase
            === "generating"
    ) {
        heading.textContent = (
            `${modelName} is ready`
        );
    }

    const description = (
        container?.querySelector(
            "p, small"
        )
    );

    if (!description) {
        return;
    }

    if (
        truth.phase === "starting"
    ) {
        description.textContent = (
            "Creating the recommended runtime instance."
        );
    } else if (
        truth.phase === "loading"
    ) {
        description.textContent = (
            "Waiting for the model server to become ready."
        );
    } else if (
        truth.phase === "ready"
    ) {
        description.textContent = (
            "Start a conversation. Messages stream locally through the compatibility layer."
        );
    }
}

/*
 * Preserve the current V7.4.4 lifecycle/header implementation.
 */
const v746LifecycleBase = (
    v741SetLifecycle
);

v741SetLifecycle = function
v741SetLifecycleV746(
    phase,
    options = {},
) {
    const truth = (
        v746SelectedTruth()
    );

    /*
     * Once /chat/models proves readiness, older async
     * callbacks are forbidden from putting Chat back into
     * Loading/Preparing.
     */
    if (
        truth.ready
        && [
            "planning",
            "starting",
            "loading",
            "preparing",
        ].includes(
            String(phase)
        )
    ) {
        if (
            truth.phase
            === "generating"
        ) {
            return (
                v746LifecycleBase(
                    "generating",
                    options
                )
            );
        }

        return (
            v746LifecycleBase(
                "idle",
                {}
            )
        );
    }

    return (
        v746LifecycleBase(
            phase,
            options
        )
    );
};

function v746ApplyTruth() {
    const truth = (
        v746SelectedTruth()
    );

    v746LiveTruth.selectedPhase = (
        truth.phase
    );

    /*
     * Ready means clear ALL launch bookkeeping for
     * every duplicate physical copy.
     */
    if (truth.ready) {
        v746ClearLaunchFlags(
            truth.model
        );
    }

    if (
        truth.phase
        !== v746LiveTruth
            .lastAppliedPhase
    ) {
        v746LiveTruth
            .lastAppliedPhase = (
                truth.phase
            );

        if (
            truth.phase
            === "starting"
        ) {
            v746LifecycleBase(
                "planning",
                {
                    modelName:
                        truth.model?.name
                        || truth.model
                            ?.file_name
                        || "Model",
                    detail:
                        "Creating and starting the recommended runtime.",
                },
            );
        } else if (
            truth.phase
            === "loading"
        ) {
            v746LifecycleBase(
                "loading",
                {
                    modelName:
                        truth.model?.name
                        || truth.model
                            ?.file_name
                        || "Model",
                },
            );
        } else if (
            truth.phase
            === "ready"
        ) {
            v746LifecycleBase(
                "ready",
                {
                    modelName:
                        truth.model?.name
                        || truth.model
                            ?.file_name
                        || "Model",
                    autoHideMs:
                        1200,
                },
            );
        } else if (
            truth.phase
            === "generating"
        ) {
            v746LifecycleBase(
                "generating",
                {
                    modelName:
                        truth.model?.name
                        || truth.model
                            ?.file_name
                        || "Model",
                },
            );
        }
    }

    v746SyncEmptyState(
        truth
    );

    if (
        typeof v742CleanModelPicker
        === "function"
    ) {
        v742CleanModelPicker();
    }

    if (
        typeof v744SyncChatHeader
        === "function"
    ) {
        v744SyncChatHeader();
    }
}

/*
 * Make V7.4.2/V7.4.3 consume live API truth rather
 * than stale application snapshots.
 */

const v746ModelIsRunningBase = (
    v742ModelIsRunning
);

v742ModelIsRunning = function
v742ModelIsRunningV746(
    model,
) {
    if (
        v746LiveTruth
            .chatModelsLoaded
    ) {
        return (
            v746ChatReady(
                model
            )
        );
    }

    return (
        v746ModelIsRunningBase(
            model
        )
    );
};

const v746InstanceCollectionsBase = (
    v743InstanceCollections
);

v743InstanceCollections = function
v743InstanceCollectionsV746() {
    if (
        v746LiveTruth
            .instancesLoaded
    ) {
        return (
            v746LiveTruth
                .instances
        );
    }

    return (
        v746InstanceCollectionsBase()
    );
};

async function v746RefreshLiveTruth() {
    if (
        v746LiveTruth.refreshing
    ) {
        return;
    }

    v746LiveTruth.refreshing = true;

    try {
        const [
            instancesPayload,
            chatPayload,
        ] = await Promise.all([
            fetchJson(
                "/api/v1/runtime-instances",
                {},
                20000,
            ),
            fetchJson(
                "/api/v1/chat/models",
                {},
                20000,
            ),
        ]);

        v746LiveTruth.instances = (
            v746PayloadArray(
                instancesPayload
            )
        );

        v746LiveTruth.chatModels = (
            v746PayloadArray(
                chatPayload
            )
        );

        v746LiveTruth.instancesLoaded = (
            true
        );

        v746LiveTruth.chatModelsLoaded = (
            true
        );

        v746ApplyTruth();
    } catch (error) {
        console.debug(
            "Live Chat readiness refresh skipped:",
            error
        );
    } finally {
        v746LiveTruth.refreshing = false;

        window.clearTimeout(
            v746LiveTruth.timer
        );

        const phase = (
            v746LiveTruth
                .selectedPhase
        );

        const fast = (
            [
                "starting",
                "loading",
            ].includes(phase)
            || (
                typeof
                v743PickerSync
                !== "undefined"
                && v743PickerSync
                    .pending
                    ?.size > 0
            )
        );

        v746LiveTruth.timer = (
            window.setTimeout(
                v746RefreshLiveTruth,
                fast
                    ? 850
                    : 3000,
            )
        );
    }
}

/*
 * A model-picker rerender should immediately consume
 * whatever live truth we currently have.
 */
const v746CleanPickerBase = (
    v742CleanModelPicker
);

v742CleanModelPicker = function
v742CleanModelPickerV746() {
    v746CleanPickerBase();

    window.requestAnimationFrame(
        () => {
            const truth = (
                v746SelectedTruth()
            );

            if (truth.ready) {
                v746ClearLaunchFlags(
                    truth.model
                );
            }
        },
    );
};

/*
 * Empty-state rerenders also get reconciled immediately.
 */
const v746RenderMessagesBase = (
    renderChatMessages
);

renderChatMessages = function
renderChatMessagesV746() {
    v746RenderMessagesBase();

    window.requestAnimationFrame(
        () => {
            v746SyncEmptyState(
                v746SelectedTruth()
            );
        },
    );
};

window.setTimeout(
    v746RefreshLiveTruth,
    0,
);

/* LIVE_CHAT_TRUTH_V7_4_6_CONTROLLER END */
JS

cat >> "$TESTS" <<'PY'


def test_live_chat_truth_v7_4_6() -> None:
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
        "LIVE_CHAT_TRUTH_V7_4_6"
        in css.text
    )

    assert (
        "LIVE_CHAT_TRUTH_V7_4_6_CONTROLLER"
        in javascript.text
    )

    assert (
        "/api/v1/runtime-instances"
        in javascript.text
    )

    assert (
        "/api/v1/chat/models"
        in javascript.text
    )

    assert (
        "v746ChatReady"
        in javascript.text
    )

    assert (
        "v746SelectedTruth"
        in javascript.text
    )

    assert (
        "v746ClearLaunchFlags"
        in javascript.text
    )

    assert (
        "v746SyncEmptyState"
        in javascript.text
    )
PY

echo
echo "🔍 Validating V7.4.6 source..."

if command -v node >/dev/null 2>&1; then
    node --check "$JS"
    echo "✅ JavaScript syntax valid."
else
    echo "ℹ️ Node.js absent; optional JS syntax check skipped."
fi

grep -Fq \
  "LIVE_CHAT_TRUTH_V7_4_6_CONTROLLER" \
  "$JS" \
  || fail "V7.4.6 JS missing."

grep -Fq \
  "LIVE_CHAT_TRUTH_V7_4_6" \
  "$CSS" \
  || fail "V7.4.6 CSS missing."

echo "✅ Live readiness synchronization installed."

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

cat > "$BACKUP/rollback_live_chat_truth_v7_4_6.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp -a \
  "$BACKUP/backend/web_ui/static/app.js" \
  backend/web_ui/static/app.js

cp -a \
  "$BACKUP/backend/web_ui/static/app.css" \
  backend/web_ui/static/app.css

cp -a \
  "$BACKUP/tests/test_web_ui.py" \
  tests/test_web_ui.py

.venv/bin/python -m pytest -q

docker compose build control-plane

docker compose up -d \
  --no-deps \
  --force-recreate \
  control-plane

echo "✅ V7.4.6 rolled back."
ROLLBACK

chmod +x \
  "$BACKUP/rollback_live_chat_truth_v7_4_6.sh"

echo
echo "🏗️ Baking Live Chat Truth V7.4.6..."
echo "   Existing inference containers remain untouched."

docker compose build control-plane

docker image tag \
  multi-gpu-ai-orchestrator:local \
  multi-gpu-ai-orchestrator:live-chat-truth-v7-4-6-preview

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
      >/tmp/mgai-v746-health.json \
      2>/dev/null; then

        HEALTHY=1
        break
    fi

    sleep 1
done

if [[ "$HEALTHY" -ne 1 ]]; then
    echo "❌ Control plane failed health check."

    docker compose ps

    docker compose logs \
      --tail=180 \
      control-plane

    exit 1
fi

cat /tmp/mgai-v746-health.json
echo

echo
echo "🔎 Live runtime truth:"

curl -fsS \
  http://127.0.0.1:8000/api/v1/runtime-instances \
  | jq -r '
      .instances[]
      | select(.status != "stopped")
      | [
          .model_name,
          .status,
          .health
        ]
      | @tsv
    '

echo
echo "🔎 Chat-ready models:"

curl -fsS \
  http://127.0.0.1:8000/api/v1/chat/models \
  | jq

echo
echo "🪶 Torch check..."

docker exec mgai-control-plane \
  python -c \
  'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch absent")'

echo
echo "======================================================"
echo " ✅ LIVE CHAT TRUTH V7.4.6 IS LIVE"
echo "======================================================"
echo
echo "All Chat surfaces now use:"
echo
echo "  Runtime instance exists"
echo "        ↓"
echo "  Starting / Loading"
echo "        ↓"
echo "  Model appears in /chat/models"
echo "        ↓"
echo "  Ready"
echo
echo "Fixed:"
echo "  • center cannot say Ready while model is Loading"
echo "  • loading banner clears when gateway becomes ready"
echo "  • header becomes Ready at the same time"
echo "  • picker clears Launching for every duplicate copy"
echo "  • Running local duplicate remains hidden"
echo "  • stale instance records do not control readiness"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
