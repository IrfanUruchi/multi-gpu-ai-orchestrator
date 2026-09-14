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
echo " Multi-GPU AI Orchestrator — Chat Picker V7.4.3"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

grep -Fq "CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER" "$JS" \
    || fail "V7.4.2 must be installed first."

grep -Fq "CHAT_EXPERIENCE_V7_4_1_CONTROLLER" "$JS" \
    || fail "V7.4.1 must be installed first."

if grep -Fq "CHAT_PICKER_INSTANCE_SYNC_V7_4_3" "$JS"; then
    fail "V7.4.3 is already installed."
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/chat-picker-instance-sync-v7-4-3/$STAMP"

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

/* CHAT_PICKER_INSTANCE_SYNC_V7_4_3 START */

.v742-model-status.starting {
    color: #f4c567;
}

.v742-model-status.loading {
    color: var(--accent-hover);
}

.v742-model-status.stopping {
    color: #d4a85c;
}

.v742-model-status.failed {
    color: var(--danger);
}

.v742-model-status.starting::before,
.v742-model-status.loading::before {
    background: transparent;

    border:
        1.5px solid
        currentColor;

    border-top-color:
        transparent;

    animation:
        v743-picker-spin
        850ms
        linear
        infinite;
}

.v743-model-busy {
    cursor: wait;
}

@keyframes v743-picker-spin {
    to {
        transform: rotate(360deg);
    }
}

/* CHAT_PICKER_INSTANCE_SYNC_V7_4_3 END */
CSS

cat >> "$JS" <<'JS'

/* CHAT_PICKER_INSTANCE_SYNC_V7_4_3_CONTROLLER START */

const v743PickerSync = {
    pending: new Map(),
    refreshBusy: false,
};

function v743InstanceCollections() {
    const values = [
        state?.instances,
        state?.runtimeInstances,
        state?.runtime?.instances,
        state?.data?.instances,
    ];

    return values
        .filter(Array.isArray)
        .flat();
}

function v743Normalized(
    value,
) {
    return String(
        value || ""
    )
        .trim()
        .toLowerCase();
}

function v743ModelIdentityValues(
    model,
) {
    const fileName = (
        v742FileName(model)
    );

    return [
        model?.model_id,
        model?.id,
        model?.path,
        model?.runtime_model_path,
        fileName,
    ]
        .map(v743Normalized)
        .filter(Boolean);
}

function v743InstanceMatchesModel(
    instance,
    model,
) {
    const identities = (
        v743ModelIdentityValues(
            model
        )
    );

    if (!identities.length) {
        return false;
    }

    const serialized = (
        JSON.stringify(
            instance || {}
        ).toLowerCase()
    );

    /*
     * Registry ID and full path are strongest.
     */
    for (
        const identity
        of identities
    ) {
        if (
            identity.length > 5
            && serialized.includes(
                identity
            )
        ) {
            return true;
        }
    }

    return false;
}

function v743MatchingInstances(
    model,
) {
    return (
        v743InstanceCollections()
            .filter(
                (instance) =>
                    v743InstanceMatchesModel(
                        instance,
                        model
                    )
            )
    );
}

function v743InstanceStatus(
    instance,
) {
    return v743Normalized(
        instance?.status
        || instance?.state
        || instance?.runtime_status
        || instance?.container_status
    );
}

function v743ModelPhase(
    model,
) {
    /*
     * Chat gateway readiness wins.
     *
     * Only THIS state deserves the word "Running"
     * in the model switcher.
     */
    if (
        v742ModelIsRunning(
            model
        )
    ) {
        v743PickerSync.pending.delete(
            model.model_id
        );

        return {
            phase: "running",
            label: "Running",
            busy: false,
        };
    }

    const instances = (
        v743MatchingInstances(
            model
        )
    );

    const statuses = (
        instances.map(
            v743InstanceStatus
        )
    );

    if (
        statuses.some(
            (status) =>
                [
                    "error",
                    "failed",
                    "crashed",
                ].includes(status)
        )
    ) {
        v743PickerSync.pending.delete(
            model.model_id
        );

        return {
            phase: "failed",
            label: "Launch failed",
            busy: false,
        };
    }

    if (
        statuses.some(
            (status) =>
                [
                    "creating",
                    "created",
                    "provisioning",
                    "queued",
                    "pending",
                    "starting",
                    "launching",
                ].includes(status)
        )
    ) {
        return {
            phase: "starting",
            label: "Starting runtime",
            busy: true,
        };
    }

    /*
     * Docker process is alive, but Chat gateway has
     * not reported the model as serve-ready yet.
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
            phase: "loading",
            label: "Loading model",
            busy: true,
        };
    }

    if (
        statuses.some(
            (status) =>
                [
                    "stopping",
                    "removing",
                ].includes(status)
        )
    ) {
        return {
            phase: "stopping",
            label: "Stopping",
            busy: true,
        };
    }

    /*
     * Immediately after clicking Launch there can be a short
     * period before the new instance appears in state.
     */
    const pendingAt = (
        v743PickerSync.pending.get(
            model.model_id
        )
    );

    if (pendingAt) {
        const age = (
            Date.now()
            - pendingAt
        );

        if (age < 300000) {
            return {
                phase: "starting",
                label: "Starting runtime",
                busy: true,
            };
        }

        v743PickerSync.pending.delete(
            model.model_id
        );
    }

    return {
        phase: "ready",
        label: "Ready to launch",
        busy: false,
    };
}

/*
 * Replace V7.4.2's binary Running / Ready status with
 * the actual instance + Chat-readiness lifecycle.
 */
v742SetCardStatus = function
v742SetCardStatusV743(
    card,
    model,
    copies,
) {
    const statusInfo = (
        v743ModelPhase(
            model
        )
    );

    let status = (
        v742FindStatusElement(
            card
        )
    );

    if (!status) {
        status = (
            document.createElement(
                "span"
            )
        );

        card.appendChild(
            status
        );
    }

    status.className = (
        "v742-model-status "
        + statusInfo.phase
    );

    status.textContent = (
        statusInfo.label
    );

    card.classList.toggle(
        "v743-model-busy",
        statusInfo.busy
    );

    card.classList.toggle(
        "v742-launching-model",
        statusInfo.busy
    );

    const existingBadge = (
        card.querySelector(
            ".v742-copy-badge"
        )
    );

    if (existingBadge) {
        existingBadge.remove();
    }

    if (copies > 1) {
        const badge = (
            document.createElement(
                "span"
            )
        );

        badge.className = (
            "v742-copy-badge"
        );

        badge.textContent = (
            `${copies} locations`
        );

        status.insertAdjacentElement(
            "afterend",
            badge
        );
    }

    card.dataset.v743Phase = (
        statusInfo.phase
    );

    card.dataset.v742Running = (
        statusInfo.phase
        === "running"
            ? "true"
            : "false"
    );

    if (
        statusInfo.phase
        === "running"
    ) {
        card.title = (
            "Switch to this running model"
        );
    } else if (
        statusInfo.busy
    ) {
        card.title = (
            "This model is already starting"
        );
    } else {
        card.title = (
            "Launch this model using "
            + "recommended planner settings"
        );
    }
};

/*
 * Keep the existing one-click launcher, but prevent
 * duplicate launches while an instance is already starting
 * or while llama.cpp is loading the model.
 */
const v743LaunchFromPickerBase = (
    v742LaunchFromPicker
);

v742LaunchFromPicker = function
v742LaunchFromPickerV743(
    model,
    card,
) {
    const status = (
        v743ModelPhase(
            model
        )
    );

    if (
        status.phase === "running"
    ) {
        return;
    }

    if (status.busy) {
        showToast(
            status.phase === "loading"
                ? "Model is loading"
                : "Model is starting",
            `${
                model.name
                || model.file_name
                || "Selected model"
            } already has an active launch in progress.`,
        );

        v742CleanModelPicker();

        return;
    }

    v743PickerSync.pending.set(
        model.model_id,
        Date.now(),
    );

    v742CleanModelPicker();

    return (
        v743LaunchFromPickerBase(
            model,
            card,
        )
    );
};

/*
 * Refresh lifecycle state while a launch is transitional.
 *
 * We use the application's existing loadData() rather than
 * introducing another instance API implementation here.
 */
async function v743RefreshPickerState() {
    if (
        v743PickerSync.refreshBusy
    ) {
        return;
    }

    const models = (
        state.models || []
    );

    const transitional = (
        models.some(
            (model) => {
                if (
                    !v742IsPrimaryRunnableModel(
                        model
                    )
                ) {
                    return false;
                }

                const phase = (
                    v743ModelPhase(
                        model
                    )
                );

                return phase.busy;
            },
        )
    );

    if (!transitional) {
        v742CleanModelPicker();

        return;
    }

    v743PickerSync.refreshBusy = true;

    try {
        if (
            typeof loadData
            === "function"
        ) {
            await loadData({
                silent: true,
            });
        }
    } catch (error) {
        console.debug(
            "Picker lifecycle refresh skipped:",
            error,
        );
    } finally {
        v743PickerSync.refreshBusy = false;

        v742CleanModelPicker();
    }
}

/*
 * Transitional refresh only.
 *
 * When no model is starting/loading this does essentially
 * no network work.
 */
window.setInterval(
    v743RefreshPickerState,
    1250,
);

window.setTimeout(
    () => {
        v742CleanModelPicker();
        v743RefreshPickerState();
    },
    0,
);

/* CHAT_PICKER_INSTANCE_SYNC_V7_4_3_CONTROLLER END */
JS

cat >> "$TESTS" <<'PY'


def test_chat_picker_instance_sync_v7_4_3() -> None:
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
        "CHAT_PICKER_INSTANCE_SYNC_V7_4_3"
        in css.text
    )

    assert (
        "CHAT_PICKER_INSTANCE_SYNC_V7_4_3_CONTROLLER"
        in javascript.text
    )

    assert (
        "Starting runtime"
        in javascript.text
    )

    assert (
        "Loading model"
        in javascript.text
    )

    assert (
        "Ready to launch"
        in javascript.text
    )

    assert (
        "v743InstanceMatchesModel"
        in javascript.text
    )

    assert (
        "v743ModelPhase"
        in javascript.text
    )

    assert (
        "v743RefreshPickerState"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )
PY

echo
echo "🔍 Validating frontend..."

node --check "$JS"

grep -Fq \
    "CHAT_PICKER_INSTANCE_SYNC_V7_4_3_CONTROLLER" \
    "$JS" \
    || fail "V7.4.3 marker missing."

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver introduced."
fi

echo "✅ JavaScript valid."
echo "✅ Instance-state synchronization installed."
echo "✅ Duplicate-launch protection installed."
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

echo "✅ Compose valid."

cat > "$BACKUP/rollback_chat_picker_instance_sync_v7_4_3.sh" <<ROLLBACK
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

echo "✅ V7.4.3 rolled back."
ROLLBACK

chmod +x \
    "$BACKUP/rollback_chat_picker_instance_sync_v7_4_3.sh"

echo
echo "🏗️ Baking V7.4.3..."
echo "   Existing inference containers remain untouched."

docker compose build control-plane

docker image tag \
    multi-gpu-ai-orchestrator:local \
    multi-gpu-ai-orchestrator:chat-picker-v7-4-3-preview

echo
echo "♻️ Recreating ONLY the control plane..."

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo
echo "❤️ Waiting for health..."

for i in $(seq 1 60); do
    if curl -fsS \
        http://127.0.0.1:8000/health \
        2>/dev/null; then
        echo
        break
    fi

    sleep 1
done

echo
echo "🪶 Torch check..."

docker exec mgai-control-plane \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch absent")'

echo
echo "======================================================"
echo " ✅ CHAT PICKER V7.4.3 IS LIVE"
echo "======================================================"
echo
echo "Picker lifecycle:"
echo "  ○ Ready to launch"
echo "  ◌ Starting runtime"
echo "  ◌ Loading model"
echo "  ● Running"
echo
echo "Click behavior:"
echo "  Ready    → launch automatically"
echo "  Starting → do NOT launch duplicate"
echo "  Loading  → do NOT launch duplicate"
echo "  Running  → switch instantly"
echo
echo "Inference containers were NOT stopped."
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#chat"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
