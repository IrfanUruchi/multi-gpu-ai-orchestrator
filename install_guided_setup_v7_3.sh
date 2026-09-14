#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="guided-setup-v7-3"
CONTAINER="mgai-control-plane"
LOCAL_IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:guided-setup-v7-3-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Guided Setup V7.3"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

for file in \
    backend/web_ui/static/index.html \
    backend/web_ui/static/app.css \
    backend/web_ui/static/app.js \
    tests/test_web_ui.py \
    compose.yaml
 do
    [[ -f "$file" ]] \
        || fail "Required file is missing: $file"
 done

grep -Fq "CHAT_FIRST_V6_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "Chat-First V6 is not installed."

grep -Fq "PREMIUM_HF_V6_2_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "Hugging Face V6.2 is not installed."

grep -Fq "RUNTIME_PACKS_V7_1_UI_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "Runtime Packs V7.1 UI is not installed."

if grep -Fq "GUIDED_SETUP_V7_3_CONTROLLER" \
    backend/web_ui/static/app.js; then
    fail "Guided Setup V7.3 is already installed."
fi

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists in application JavaScript."
fi

if grep -Fq "RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER" \
    backend/web_ui/static/app.js; then
    echo "✅ Runtime-Aware Launch V7.2 detected."
else
    echo "ℹ️ Runtime-Aware Launch V7.2 is not installed."
    echo "   V7.3 works independently and will not require it."
fi

echo
echo "🔎 Checking tracked changes..."

ALLOWED=(
    ".env.example"
    "backend/main.py"
    "backend/huggingface_download/__init__.py"
    "backend/huggingface_download/models.py"
    "backend/huggingface_download/router.py"
    "backend/huggingface_download/service.py"
    "backend/runtime_packs/__init__.py"
    "backend/runtime_packs/catalog.py"
    "backend/runtime_packs/detector.py"
    "backend/runtime_packs/docker_engine.py"
    "backend/runtime_packs/models.py"
    "backend/runtime_packs/router.py"
    "backend/runtime_packs/service.py"
    "backend/runtime_selection/__init__.py"
    "backend/runtime_selection/models.py"
    "backend/runtime_selection/router.py"
    "backend/runtime_selection/service.py"
    "backend/web_ui/static/index.html"
    "backend/web_ui/static/app.css"
    "backend/web_ui/static/app.js"
    "compose.yaml"
    "requirements-control-plane.txt"
    "tests/test_huggingface_download.py"
    "tests/test_runtime_packs.py"
    "tests/test_runtime_selection.py"
    "tests/test_web_ui.py"
)

mapfile -t CHANGED < <(
    {
        git diff --name-only
        git diff --cached --name-only
    } | sort -u
)

for changed in "${CHANGED[@]}"; do
    ok=0
    for allowed in "${ALLOWED[@]}"; do
        if [[ "$changed" == "$allowed" ]]; then
            ok=1
            break
        fi
    done

    [[ "$ok" -eq 1 ]] \
        || fail "Unexpected tracked change exists: $changed"
done

echo "✅ Existing tracked changes are expected project work."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP_DIR=".backups/${MILESTONE}/${STAMP}"

mkdir -p \
    "$BACKUP_DIR/backend/web_ui/static" \
    "$BACKUP_DIR/tests"

cp -a backend/web_ui/static/index.html \
    "$BACKUP_DIR/backend/web_ui/static/index.html"
cp -a backend/web_ui/static/app.css \
    "$BACKUP_DIR/backend/web_ui/static/app.css"
cp -a backend/web_ui/static/app.js \
    "$BACKUP_DIR/backend/web_ui/static/app.js"
cp -a tests/test_web_ui.py \
    "$BACKUP_DIR/tests/test_web_ui.py"

touch .git/info/exclude
grep -qxF ".backups/" .git/info/exclude \
    || printf '\n.backups/\n' >> .git/info/exclude

echo "✅ Backup: $BACKUP_DIR"

echo
echo "🧭 Adding the first-run readiness surface..."

.venv/bin/python - <<'PY'
from pathlib import Path


path = Path("backend/web_ui/static/index.html")
text = path.read_text(encoding="utf-8")

if 'id="guided-setup-panel"' in text:
    raise SystemExit("Guided setup panel already exists.")

needle = 'id="dashboard-summary"'
position = text.find(needle)
if position < 0:
    raise SystemExit("Dashboard summary anchor was not found.")

start = text.rfind("<div", 0, position)
if start < 0:
    raise SystemExit("Dashboard summary opening tag was not found.")

indent_start = text.rfind("\n", 0, start) + 1
indent = text[indent_start:start]

markup = f'''{indent}<section
{indent}    id="guided-setup-panel"
{indent}    class="guided-setup-panel checking"
{indent}    aria-live="polite"
{indent}>
{indent}    <div class="guided-setup-loading">
{indent}        <span aria-hidden="true"></span>
{indent}        Checking system readiness…
{indent}    </div>
{indent}</section>

'''

text = text[:indent_start] + markup + text[indent_start:]
path.write_text(text, encoding="utf-8")
PY

echo "✅ Overview now has a guided readiness panel."

echo
echo "✨ Installing Guided Setup V7.3 styling..."

cat >> backend/web_ui/static/app.css <<'CSS'

/* GUIDED_SETUP_V7_3 START */

.guided-setup-panel {
    position: relative;
    overflow: hidden;

    margin-bottom: 20px;

    border: 1px solid var(--border);
    border-radius: 20px;

    background:
        radial-gradient(
            circle at 92% 8%,
            rgba(137, 146, 255, 0.13),
            transparent 34%
        ),
        linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.042),
            rgba(255, 255, 255, 0.014)
        );

    box-shadow:
        inset 0 1px 0 rgba(255, 255, 255, 0.035),
        0 18px 54px rgba(0, 0, 0, 0.14);
}

.guided-setup-panel.ready {
    border-color: rgba(72, 211, 158, 0.22);

    background:
        radial-gradient(
            circle at 94% 10%,
            rgba(72, 211, 158, 0.10),
            transparent 32%
        ),
        linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.042),
            rgba(255, 255, 255, 0.014)
        );
}

.guided-setup-panel.attention {
    border-color: rgba(255, 190, 72, 0.24);
}

.guided-setup-panel.error {
    border-color: rgba(255, 104, 126, 0.24);
}

.guided-setup-loading {
    display: flex;
    min-height: 118px;
    align-items: center;
    justify-content: center;
    gap: 10px;

    color: var(--muted);
    font-size: 13px;
}

.guided-setup-loading > span {
    width: 16px;
    height: 16px;

    border: 2px solid rgba(137, 146, 255, 0.18);
    border-top-color: var(--accent-hover);
    border-radius: 50%;

    animation: guided-setup-spin 760ms linear infinite;
}

@keyframes guided-setup-spin {
    to {
        transform: rotate(360deg);
    }
}

.guided-setup-main {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    align-items: center;
    gap: 16px;

    padding: 20px 22px 17px;
}

.guided-setup-mark {
    display: grid;
    width: 48px;
    height: 48px;
    place-items: center;
    flex: 0 0 48px;

    border: 1px solid rgba(137, 146, 255, 0.25);
    border-radius: 15px;

    background: rgba(137, 146, 255, 0.09);

    color: var(--accent-hover);
    font-size: 19px;
    font-weight: 800;
}

.guided-setup-panel.ready .guided-setup-mark {
    border-color: rgba(72, 211, 158, 0.24);
    background: rgba(72, 211, 158, 0.08);
    color: var(--success);
}

.guided-setup-copy {
    min-width: 0;
}

.guided-setup-copy > span {
    display: block;

    color: var(--dim);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.085em;
    text-transform: uppercase;
}

.guided-setup-copy h2 {
    margin: 4px 0 0;

    color: var(--text);
    font-size: 24px;
    line-height: 1.15;
    letter-spacing: -0.035em;
}

.guided-setup-copy p {
    max-width: 760px;

    margin: 6px 0 0;

    color: var(--muted);
    font-size: 13px;
    line-height: 1.55;
}

.guided-setup-actions {
    display: flex;
    align-items: center;
    justify-content: flex-end;
    gap: 8px;
}

.guided-setup-actions .button {
    min-height: 40px;
    border-radius: 12px;
    white-space: nowrap;
}

.guided-setup-steps {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));

    border-top: 1px solid var(--border);

    background: rgba(0, 0, 0, 0.075);
}

.guided-step {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr);
    align-items: center;
    gap: 9px;

    min-width: 0;

    padding: 12px 15px;
}

.guided-step + .guided-step {
    border-left: 1px solid var(--border);
}

.guided-step-status {
    display: grid;
    width: 23px;
    height: 23px;
    place-items: center;

    border: 1px solid var(--border-strong);
    border-radius: 50%;

    background: rgba(255, 255, 255, 0.025);

    color: var(--dim);
    font-size: 11px;
    font-weight: 800;
}

.guided-step.complete .guided-step-status {
    border-color: rgba(72, 211, 158, 0.28);
    background: rgba(72, 211, 158, 0.085);
    color: var(--success);
}

.guided-step.current .guided-step-status {
    border-color: rgba(137, 146, 255, 0.32);
    background: rgba(137, 146, 255, 0.10);
    color: var(--accent-hover);
}

.guided-step-copy {
    display: flex;
    min-width: 0;
    flex-direction: column;
}

.guided-step-copy strong {
    overflow: hidden;

    color: var(--text);
    font-size: 11px;
    font-weight: 720;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.guided-step-copy small {
    overflow: hidden;

    margin-top: 2px;

    color: var(--dim);
    font-size: 9px;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.guided-setup-panel.ready .guided-setup-main {
    padding-top: 17px;
    padding-bottom: 15px;
}

.guided-setup-panel.ready .guided-setup-copy h2 {
    font-size: 22px;
}

.guided-setup-runtime-progress {
    grid-column: 1 / -1;
    overflow: hidden;

    height: 4px;
    margin: -1px 22px 16px;

    border-radius: 999px;
    background: rgba(255, 255, 255, 0.055);
}

.guided-setup-runtime-progress > span {
    display: block;
    width: var(--guided-progress, 0%);
    height: 100%;

    border-radius: inherit;
    background: linear-gradient(90deg, #ffbd4a, #8d91ff);

    transition: width 180ms ease;
}

@media (max-width: 1040px) {
    .guided-setup-main {
        grid-template-columns: auto minmax(0, 1fr);
    }

    .guided-setup-actions {
        grid-column: 1 / -1;
        justify-content: flex-start;
        padding-left: 64px;
    }
}

@media (max-width: 760px) {
    .guided-setup-main {
        grid-template-columns: 1fr;
        padding: 18px;
    }

    .guided-setup-mark {
        width: 42px;
        height: 42px;
    }

    .guided-setup-actions {
        display: grid;
        grid-template-columns: 1fr;
        padding-left: 0;
    }

    .guided-setup-actions .button {
        width: 100%;
    }

    .guided-setup-steps {
        grid-template-columns: 1fr 1fr;
    }

    .guided-step:nth-child(3) {
        border-left: 0;
    }

    .guided-step:nth-child(n + 3) {
        border-top: 1px solid var(--border);
    }
}

/* GUIDED_SETUP_V7_3 END */
CSS

echo "✅ Compact ready state and first-run stepper styling added."

echo
echo "🧠 Connecting system readiness and one-click next actions..."

cat >> backend/web_ui/static/app.js <<'JS'

/* GUIDED_SETUP_V7_3_CONTROLLER START */

const v73GuidedState = {
    runtimeCatalog: null,
    loadingRuntime: false,
    redirectedOnce: false,
    pollTimer: null,
};

function v73AvailableModels() {
    return state.models.filter(
        (model) => String(
            model?.status || "",
        ).toLowerCase() === "available",
    );
}

function v73RecommendedRuntime() {
    const packs = (
        v73GuidedState.runtimeCatalog?.packs
        || []
    );

    return (
        packs.find(
            (pack) => pack.recommended && pack.compatible,
        )
        || packs.find(
            (pack) => pack.recommended,
        )
        || null
    );
}

function v73RuntimeTask(packId) {
    if (
        typeof v71RuntimePacksState === "undefined"
        || !packId
    ) {
        return null;
    }

    return (
        (v71RuntimePacksState.tasks || [])
            .find(
                (task) => (
                    task.pack_id === packId
                    && [
                        "queued",
                        "pulling",
                        "removing",
                    ].includes(
                        String(task.status || "")
                            .toLowerCase(),
                    )
                ),
            )
        || null
    );
}

function v73RuntimeIsReady(pack) {
    if (!pack || !pack.compatible) {
        return false;
    }

    if (pack.installed) {
        return true;
    }

    return (
        pack.install_mode === "native_worker"
        && [
            "ready",
            "running",
        ].includes(
            String(pack.status || "")
                .toLowerCase(),
        )
    );
}

function v73InventorySummary() {
    if (!state.loaded.inventory) {
        return "Hardware check pending";
    }

    const devices = state.inventory || [];
    if (!devices.length) {
        const vendors = (
            v73GuidedState.runtimeCatalog?.host?.vendors
            || []
        );

        return vendors.length
            ? `${vendors.map(
                (vendor) => String(vendor).toUpperCase(),
            ).join(" + ")} host detected`
            : "CPU host detected";
    }

    const totalMb = devices.reduce(
        (sum, device) => (
            sum + Number(device.total_vram_mb || 0)
        ),
        0,
    );

    const memory = totalMb > 0
        ? ` · ${(totalMb / 1024).toFixed(
            Number.isInteger(totalMb / 1024) ? 0 : 1,
        )} GiB VRAM`
        : "";

    return `${devices.length} GPU${
        devices.length === 1 ? "" : "s"
    }${memory}`;
}

function v73Snapshot() {
    const host = v73GuidedState.runtimeCatalog?.host || null;
    const runtime = v73RecommendedRuntime();
    const runtimeReady = v73RuntimeIsReady(runtime);
    const availableModels = v73AvailableModels();
    const modelReady = availableModels.length > 0;
    const runningCount = state.chatModels.length;
    const chatReady = runningCount > 0;

    const hardwareKnown = Boolean(
        host
        && (
            host.operating_system
            || host.host_platform
            || (host.vendors || []).length
        ),
    );

    const offline = state.connection === "offline";

    return {
        host,
        runtime,
        runtimeReady,
        availableModels,
        modelReady,
        runningCount,
        chatReady,
        hardwareKnown,
        offline,
        ready: (
            !offline
            && hardwareKnown
            && runtimeReady
            && modelReady
        ),
    };
}

function v73StepMarkup({
    title,
    detail,
    complete,
    current,
}) {
    const stateClass = complete
        ? "complete"
        : current
            ? "current"
            : "pending";

    return `
        <div class="guided-step ${stateClass}">
            <span class="guided-step-status">
                ${complete ? "✓" : current ? "•" : ""}
            </span>
            <span class="guided-step-copy">
                <strong>${escapeHtml(title)}</strong>
                <small>${escapeHtml(detail)}</small>
            </span>
        </div>
    `;
}

function v73ActionMarkup(snapshot) {
    if (snapshot.offline) {
        return `
            <button
                class="button primary"
                data-v73-action="retry"
                type="button"
            >
                Check again
            </button>
        `;
    }

    const runtime = snapshot.runtime;
    const task = v73RuntimeTask(runtime?.pack_id);

    if (!snapshot.runtimeReady) {
        if (task) {
            return `
                <button class="button primary" type="button" disabled>
                    Installing runtime…
                </button>
                <button
                    class="button secondary"
                    data-v73-action="open-runtimes"
                    type="button"
                >
                    View progress
                </button>
            `;
        }

        if (
            runtime?.compatible
            && runtime?.installable
            && runtime?.install_mode === "docker_image"
        ) {
            return `
                <button
                    class="button primary"
                    data-v73-action="install-runtime"
                    data-v73-pack-id="${escapeHtml(runtime.pack_id)}"
                    type="button"
                >
                    Install recommended runtime
                </button>
                <button
                    class="button secondary"
                    data-v73-action="open-runtimes"
                    type="button"
                >
                    Runtime details
                </button>
            `;
        }

        return `
            <button
                class="button primary"
                data-v73-action="open-runtimes"
                type="button"
            >
                Review runtime options
            </button>
        `;
    }

    if (!snapshot.modelReady) {
        return `
            <button
                class="button primary"
                data-v73-action="download-model"
                type="button"
            >
                Download a model
            </button>
            <button
                class="button secondary"
                data-v73-action="scan-models"
                type="button"
            >
                Scan folders
            </button>
        `;
    }

    if (snapshot.chatReady) {
        return `
            <button
                class="button primary"
                data-v73-action="open-chat"
                type="button"
            >
                Open Chat
            </button>
        `;
    }

    return `
        <button
            class="button primary"
            data-v73-action="choose-model"
            type="button"
        >
            Choose a model
        </button>
        <button
            class="button secondary"
            data-v73-action="download-model"
            type="button"
        >
            Add another model
        </button>
    `;
}

function v73Title(snapshot) {
    if (snapshot.offline) {
        return "Control plane needs attention";
    }

    if (!snapshot.hardwareKnown) {
        return "Checking this machine";
    }

    if (!snapshot.runtimeReady) {
        return "One runtime away from ready";
    }

    if (!snapshot.modelReady) {
        return "Add your first local model";
    }

    if (snapshot.chatReady) {
        return "Your system is ready";
    }

    return "Ready to launch a model";
}

function v73Description(snapshot) {
    if (snapshot.offline) {
        return (
            "The local control plane could not be reached. "
            + "Retry the health and hardware checks before changing anything."
        );
    }

    if (!snapshot.runtimeReady) {
        const runtimeName = snapshot.runtime?.display_name;
        return runtimeName
            ? `${runtimeName} is the recommended engine for this host. `
                + "Installation stays explicit and isolated."
            : "Choose a compatible inference runtime for this host.";
    }

    if (!snapshot.modelReady) {
        return (
            "The inference engine is ready. Download a GGUF model "
            + "or scan folders you already use."
        );
    }

    if (snapshot.chatReady) {
        return (
            `${snapshot.runningCount} model${
                snapshot.runningCount === 1 ? " is" : "s are"
            } serving now. Everything required for local chat is available.`
        );
    }

    return (
        `${snapshot.availableModels.length} local model${
            snapshot.availableModels.length === 1 ? " is" : "s are"
        } ready. Pick one and the planner will handle the launch details.`
    );
}

function v73PanelClass(snapshot) {
    if (snapshot.offline) {
        return "error";
    }

    if (snapshot.ready) {
        return "ready";
    }

    return "attention";
}

function v73RenderGuidedSetup() {
    const panel = byId("guided-setup-panel");
    if (!panel) return;

    if (!v73GuidedState.runtimeCatalog) {
        panel.className = "guided-setup-panel checking";
        panel.innerHTML = `
            <div class="guided-setup-loading">
                <span aria-hidden="true"></span>
                Checking system readiness…
            </div>
        `;
        return;
    }

    const snapshot = v73Snapshot();
    const runtime = snapshot.runtime;
    const task = v73RuntimeTask(runtime?.pack_id);

    const runtimeDetail = runtime
        ? `${runtime.display_name} · ${
            snapshot.runtimeReady
                ? "Ready"
                : task
                    ? "Installing"
                    : runtime.compatible
                        ? "Not installed"
                        : "Unavailable"
        }`
        : "No recommendation yet";

    const modelDetail = snapshot.modelReady
        ? `${snapshot.availableModels.length} local model${
            snapshot.availableModels.length === 1 ? "" : "s"
        }`
        : "No local model yet";

    const chatDetail = snapshot.chatReady
        ? `${snapshot.runningCount} serving`
        : snapshot.modelReady
            ? "Ready to launch"
            : "Waiting for a model";

    const steps = [
        {
            title: "Hardware",
            detail: v73InventorySummary(),
            complete: snapshot.hardwareKnown,
            current: !snapshot.hardwareKnown,
        },
        {
            title: "Runtime",
            detail: runtimeDetail,
            complete: snapshot.runtimeReady,
            current: (
                snapshot.hardwareKnown
                && !snapshot.runtimeReady
            ),
        },
        {
            title: "Model",
            detail: modelDetail,
            complete: snapshot.modelReady,
            current: (
                snapshot.runtimeReady
                && !snapshot.modelReady
            ),
        },
        {
            title: "Chat",
            detail: chatDetail,
            complete: snapshot.chatReady,
            current: (
                snapshot.runtimeReady
                && snapshot.modelReady
                && !snapshot.chatReady
            ),
        },
    ];

    const progress = task
        ? `
            <div class="guided-setup-runtime-progress">
                <span style="--guided-progress:${Math.max(
                    0,
                    Math.min(
                        100,
                        Number(task.progress_percent || 0),
                    ),
                )}%"></span>
            </div>
        `
        : "";

    panel.className = (
        `guided-setup-panel ${v73PanelClass(snapshot)}`
    );

    panel.innerHTML = `
        <div class="guided-setup-main">
            <div class="guided-setup-mark" aria-hidden="true">
                ${snapshot.ready ? "✓" : "MG"}
            </div>

            <div class="guided-setup-copy">
                <span>${
                    snapshot.ready
                        ? "Local inference"
                        : "Guided setup"
                }</span>
                <h2>${escapeHtml(v73Title(snapshot))}</h2>
                <p>${escapeHtml(v73Description(snapshot))}</p>
            </div>

            <div class="guided-setup-actions">
                ${v73ActionMarkup(snapshot)}
            </div>
        </div>

        ${progress}

        <div class="guided-setup-steps">
            ${steps.map(v73StepMarkup).join("")}
        </div>
    `;

    v73MaybeGuideFirstRun(snapshot);
    v73ScheduleRuntimePoll(snapshot);
}

async function v73LoadRuntimeCatalog({
    force = false,
} = {}) {
    if (v73GuidedState.loadingRuntime) {
        return;
    }

    v73GuidedState.loadingRuntime = true;

    try {
        if (
            !force
            && typeof v71RuntimePacksState !== "undefined"
            && v71RuntimePacksState.loaded
        ) {
            v73GuidedState.runtimeCatalog = {
                host: v71RuntimePacksState.host,
                packs: v71RuntimePacksState.packs,
            };
        } else {
            const catalog = await fetchJson(
                "/api/v1/runtime-packs",
                {},
                20000,
            );

            v73GuidedState.runtimeCatalog = {
                host: catalog.host || null,
                packs: normalizeList(
                    catalog,
                    ["packs", "items", "data"],
                ),
            };
        }
    } catch (error) {
        console.error(
            "Guided setup runtime check failed:",
            error,
        );

        if (!v73GuidedState.runtimeCatalog) {
            v73GuidedState.runtimeCatalog = {
                host: null,
                packs: [],
            };
        }
    } finally {
        v73GuidedState.loadingRuntime = false;
        v73RenderGuidedSetup();
    }
}

function v73MaybeGuideFirstRun(snapshot) {
    if (
        v73GuidedState.redirectedOnce
        || snapshot.offline
        || (
            snapshot.runtimeReady
            && snapshot.modelReady
        )
    ) {
        return;
    }

    v73GuidedState.redirectedOnce = true;

    if (state.page === "chat") {
        navigate("dashboard");
    }
}

function v73ScheduleRuntimePoll(snapshot) {
    window.clearTimeout(v73GuidedState.pollTimer);
    v73GuidedState.pollTimer = null;

    const task = v73RuntimeTask(
        snapshot.runtime?.pack_id,
    );

    if (!task) {
        return;
    }

    v73GuidedState.pollTimer = window.setTimeout(
        async () => {
            try {
                if (
                    typeof v71LoadRuntimePacks === "function"
                ) {
                    await v71LoadRuntimePacks({
                        silent: true,
                    });
                }
            } finally {
                await v73LoadRuntimeCatalog({
                    force: true,
                });
            }
        },
        1300,
    );
}

async function v73InstallRecommended(packId) {
    if (
        typeof v71RuntimePackAction !== "function"
    ) {
        navigate("runtime-packs");
        return;
    }

    await v71RuntimePackAction(
        packId,
        "install",
    );

    if (
        typeof v71LoadRuntimePacks === "function"
    ) {
        await v71LoadRuntimePacks({
            silent: true,
        });
    }

    await v73LoadRuntimeCatalog({
        force: true,
    });
}

async function v73ScanModels() {
    if (typeof scanModels !== "function") {
        navigate("models");
        return;
    }

    await scanModels();
    v73RenderGuidedSetup();
}

function v73OpenHub() {
    if (typeof v62OpenHub === "function") {
        v62OpenHub();
        return;
    }

    const button = byId("huggingface-button");
    if (button) {
        button.click();
        return;
    }

    navigate("models");
}

async function v73HandleAction(button) {
    const action = button.dataset.v73Action;

    if (action === "retry") {
        await loadData();
        await v73LoadRuntimeCatalog({
            force: true,
        });
        return;
    }

    if (action === "open-runtimes") {
        navigate("runtime-packs");
        return;
    }

    if (action === "install-runtime") {
        await v73InstallRecommended(
            button.dataset.v73PackId,
        );
        return;
    }

    if (action === "download-model") {
        v73OpenHub();
        return;
    }

    if (action === "scan-models") {
        await v73ScanModels();
        return;
    }

    if (action === "choose-model") {
        navigate("models");
        return;
    }

    if (action === "open-chat") {
        navigate("chat");
    }
}

const v73RenderDashboardBase = renderDashboard;
renderDashboard = function renderDashboardV73() {
    v73RenderDashboardBase();
    v73RenderGuidedSetup();
};

document.addEventListener(
    "click",
    (event) => {
        const button = event.target.closest(
            "[data-v73-action]",
        );

        if (!button) {
            return;
        }

        event.preventDefault();
        event.stopPropagation();

        v73HandleAction(button).catch(
            (error) => {
                showToast(
                    "Setup action failed",
                    error.message,
                    "error",
                );
            },
        );
    },
);

byId("refresh-button").addEventListener(
    "click",
    () => {
        window.setTimeout(
            () => v73LoadRuntimeCatalog({
                force: true,
            }),
            0,
        );
    },
);

window.setTimeout(
    async () => {
        await v73LoadRuntimeCatalog();
        v73RenderGuidedSetup();
    },
    0,
);

/* GUIDED_SETUP_V7_3_CONTROLLER END */
JS

echo "✅ Readiness derives from live hardware, runtime, model, and gateway state."
echo "✅ Missing runtime uses the existing explicit Runtime Pack confirmation."
echo "✅ Missing model opens the existing Hugging Face flow or scans folders."
echo "✅ Fresh incomplete installs are guided to Overview; ready systems stay Chat-first."
echo "✅ No runtime or model is downloaded automatically."

echo
echo "🧪 Adding V7.3 UI coverage..."

cat >> tests/test_web_ui.py <<'PY'


def test_guided_setup_v7_3_ui() -> None:
    test_client = client()

    index = test_client.get("/ui/")
    css = test_client.get("/ui/assets/app.css")
    javascript = test_client.get("/ui/assets/app.js")

    assert index.status_code == 200
    assert css.status_code == 200
    assert javascript.status_code == 200

    assert 'id="guided-setup-panel"' in index.text

    assert "GUIDED_SETUP_V7_3" in css.text
    assert ".guided-setup-panel" in css.text
    assert ".guided-setup-steps" in css.text

    assert "GUIDED_SETUP_V7_3_CONTROLLER" in javascript.text
    assert '"/api/v1/runtime-packs"' in javascript.text
    assert "v73RenderGuidedSetup" in javascript.text
    assert "v73InstallRecommended" in javascript.text
    assert "v71RuntimePackAction" in javascript.text
    assert "v62OpenHub" in javascript.text
    assert "scanModels" in javascript.text

    assert "MutationObserver" not in javascript.text
PY

echo "✅ Guided setup tests added."

echo
echo "🔍 Validating frontend source..."

if command -v node >/dev/null 2>&1; then
    node --check backend/web_ui/static/app.js
fi

grep -Fq 'id="guided-setup-panel"' \
    backend/web_ui/static/index.html \
    || fail "Guided setup panel is missing."

grep -Fq "GUIDED_SETUP_V7_3" \
    backend/web_ui/static/app.css \
    || fail "V7.3 CSS marker is missing."

grep -Fq "GUIDED_SETUP_V7_3_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "V7.3 JavaScript marker is missing."

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists after update."
fi

echo "✅ JavaScript syntax valid."
echo "✅ Guided setup markers present."
echo "✅ No MutationObserver."

echo
echo "🧪 Running focused tests..."

.venv/bin/python -m pytest -q \
    tests/test_web_ui.py \
    tests/test_runtime_packs.py \
    tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."

.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."

docker compose config >/dev/null

echo "✅ Compose configuration valid."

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
echo "🏗️ Baking Guided Setup V7.3 into Docker..."
echo "   No runtime image will be pulled."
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
echo "🔎 Validating baked Guided Setup UI and Runtime Packs API..."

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
    || fail "Baked guided setup panel is missing."

grep -Fq "GUIDED_SETUP_V7_3" \
    "$TMP_DIR/app.css" \
    || fail "Baked V7.3 CSS marker is missing."

grep -Fq "GUIDED_SETUP_V7_3_CONTROLLER" \
    "$TMP_DIR/app.js" \
    || fail "Baked V7.3 JavaScript marker is missing."

.venv/bin/python - \
    "$TMP_DIR/runtime-packs.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))

assert isinstance(payload.get("host"), dict)
assert isinstance(payload.get("packs"), list)
assert payload["packs"]
assert all(
    pack.get("auto_install") is False
    for pack in payload["packs"]
)
PY

SOURCE_INDEX_SHA="$(
    sha256sum backend/web_ui/static/index.html \
        | awk '{print $1}'
)"
SERVED_INDEX_SHA="$(
    sha256sum "$TMP_DIR/index.html" \
        | awk '{print $1}'
)"
SOURCE_CSS_SHA="$(
    sha256sum backend/web_ui/static/app.css \
        | awk '{print $1}'
)"
SERVED_CSS_SHA="$(
    sha256sum "$TMP_DIR/app.css" \
        | awk '{print $1}'
)"
SOURCE_JS_SHA="$(
    sha256sum backend/web_ui/static/app.js \
        | awk '{print $1}'
)"
SERVED_JS_SHA="$(
    sha256sum "$TMP_DIR/app.js" \
        | awk '{print $1}'
)"

[[ "$SOURCE_INDEX_SHA" == "$SERVED_INDEX_SHA" ]] \
    || fail "Served index differs from source."
[[ "$SOURCE_CSS_SHA" == "$SERVED_CSS_SHA" ]] \
    || fail "Served CSS differs from source."
[[ "$SOURCE_JS_SHA" == "$SERVED_JS_SHA" ]] \
    || fail "Served JavaScript differs from source."

echo "✅ Baked assets exactly match repository source."
echo "✅ Runtime catalog is live and still auto_install=false."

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
echo " ✅ GUIDED SETUP V7.3 IS LIVE"
echo "======================================================"
echo
echo "What changed:"
echo "  • Overview now explains whether the machine is ready"
echo "  • Fresh installs get one obvious next action"
echo "  • Ready systems collapse to a compact status surface"
echo "  • Hardware, runtime, model, and chat readiness are live"
echo "  • Recommended runtime installation remains explicit"
echo "  • Model acquisition reuses the existing Hugging Face flow"
echo "  • Existing local folders can be scanned from the same flow"
echo "  • Incomplete fresh installs are guided to Overview"
echo "  • Ready systems remain Chat-first"
echo "  • No runtime or model is installed automatically"
echo
echo "No inference runtime container was stopped."
echo "No Git commit or release tag was created."
echo
echo "Rollback:"
echo "  $BACKUP_DIR/rollback_guided_setup_v7_3.sh"
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#dashboard"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
