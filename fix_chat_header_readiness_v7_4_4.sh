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
echo " Multi-GPU AI Orchestrator — Header Readiness V7.4.4"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

grep -Fq \
  "CHAT_EXPERIENCE_V7_4_1_CONTROLLER" \
  "$JS" \
  || fail "Chat Experience V7.4.1 is required."

if grep -Fq \
  "CHAT_HEADER_READINESS_V7_4_4" \
  "$JS"; then
    fail "V7.4.4 is already installed."
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/chat-header-readiness-v7-4-4/$STAMP"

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

/* CHAT_HEADER_READINESS_V7_4_4 START */

.v744-chat-header-status {
    transition:
        color 140ms ease;
}

.v744-chat-header-shell
.v744-header-dot {
    transition:
        background 140ms ease,
        border-color 140ms ease,
        box-shadow 140ms ease;
}

/* Starting / planning */

.v744-chat-header-shell.v744-phase-planning
.v744-chat-header-status,
.v744-chat-header-shell.v744-phase-starting
.v744-chat-header-status {
    color: #f4c567 !important;
}

.v744-chat-header-shell.v744-phase-planning
.v744-header-dot,
.v744-chat-header-shell.v744-phase-starting
.v744-header-dot {
    background:
        #f4c567 !important;

    border-color:
        #f4c567 !important;

    box-shadow:
        0 0 0 4px
        rgba(244, 197, 103, 0.08);
}

/* Model loading */

.v744-chat-header-shell.v744-phase-loading
.v744-chat-header-status,
.v744-chat-header-shell.v744-phase-preparing
.v744-chat-header-status {
    color: var(--accent-hover) !important;
}

.v744-chat-header-shell.v744-phase-loading
.v744-header-dot,
.v744-chat-header-shell.v744-phase-preparing
.v744-header-dot {
    background:
        var(--accent-hover) !important;

    border-color:
        var(--accent-hover) !important;

    box-shadow:
        0 0 0 4px
        rgba(137, 146, 255, 0.09);

    animation:
        v744-header-pulse
        1100ms
        ease-in-out
        infinite;
}

/* Truly serve-ready */

.v744-chat-header-shell.v744-phase-ready
.v744-chat-header-status {
    color: var(--muted) !important;
}

.v744-chat-header-shell.v744-phase-ready
.v744-header-dot {
    background:
        var(--success) !important;

    border-color:
        var(--success) !important;

    box-shadow:
        0 0 0 4px
        rgba(72, 211, 158, 0.07);
}

/* Actively generating */

.v744-chat-header-shell.v744-phase-generating
.v744-chat-header-status {
    color: #79d4ff !important;
}

.v744-chat-header-shell.v744-phase-generating
.v744-header-dot {
    background:
        #79d4ff !important;

    border-color:
        #79d4ff !important;

    box-shadow:
        0 0 0 4px
        rgba(121, 212, 255, 0.08);
}

/* Failure */

.v744-chat-header-shell.v744-phase-error
.v744-chat-header-status {
    color: var(--danger) !important;
}

.v744-chat-header-shell.v744-phase-error
.v744-header-dot {
    background:
        var(--danger) !important;

    border-color:
        var(--danger) !important;
}

@keyframes v744-header-pulse {
    0%,
    100% {
        opacity: 0.55;
        transform: scale(0.82);
    }

    50% {
        opacity: 1;
        transform: scale(1);
    }
}

/* CHAT_HEADER_READINESS_V7_4_4 END */
CSS

cat >> "$JS" <<'JS'

/* CHAT_HEADER_READINESS_V7_4_4_CONTROLLER START */

const v744HeaderReadiness = {
    lastStablePhase: "idle",
};

function v744EffectiveHeaderPhase() {
    /*
     * Chat lifecycle is authoritative while it is active.
     */
    const lifecycle = (
        typeof v741ChatExperience
        !== "undefined"
            ? String(
                v741ChatExperience.phase
                || "idle"
            )
            : "idle"
    );

    if (
        lifecycle
        && lifecycle !== "idle"
    ) {
        return lifecycle;
    }

    /*
     * Protect the transition even if another component
     * rerenders the header between lifecycle updates.
     */
    if (
        state.chat?.switchingModel
    ) {
        return "loading";
    }

    if (
        state.chat?.generating
    ) {
        return (
            state.chat?.firstTokenAt
            == null
                ? "preparing"
                : "generating"
        );
    }

    /*
     * The compatibility gateway is what makes a model
     * genuinely Chat-ready.
     */
    try {
        if (
            typeof activeChatModel
            === "function"
            && activeChatModel()
        ) {
            return "ready";
        }
    } catch (_) {
        // Header synchronization must never break Chat.
    }

    if (
        v744HeaderReadiness
            .lastStablePhase
        === "ready"
    ) {
        return "ready";
    }

    return "idle";
}

function v744HeaderLabel(
    phase,
) {
    const labels = {
        planning: "Preparing",
        starting: "Starting",
        loading: "Loading",
        preparing: "Preparing",
        ready: "Ready",
        generating: "Generating",
        error: "Error",
    };

    return (
        labels[phase]
        || ""
    );
}

function v744CandidateStatusElements() {
    const matcher = (
        /^(running|ready|starting|loading|generating|preparing|error)\s*[·•]/i
    );

    return [
        ...document.querySelectorAll(
            "span, small, div"
        ),
    ].filter(
        (element) => {
            if (
                element.children.length
                !== 0
            ) {
                return false;
            }

            if (
                element.closest(
                    "#chat-lifecycle-status"
                )
            ) {
                return false;
            }

            if (
                element.closest(
                    '[role="dialog"]'
                )
            ) {
                return false;
            }

            if (
                element.closest(
                    "#model-source-overlay"
                )
            ) {
                return false;
            }

            const text = (
                element.textContent
                    ?.trim()
                || ""
            );

            if (
                !matcher.test(text)
            ) {
                return false;
            }

            const rect = (
                element
                    .getBoundingClientRect()
            );

            /*
             * The active-model status lives in the top
             * Chat header. Picker rows are excluded above.
             */
            return (
                rect.width > 0
                && rect.height > 0
                && rect.top >= 0
                && rect.top < 190
            );
        },
    );
}

function v744HeaderShell(
    status,
) {
    const modelName = (
        typeof v741PendingModel
        === "function"
            ? String(
                v741PendingModel()
                || ""
            ).toLowerCase()
            : ""
    );

    let current = (
        status.parentElement
    );

    let fallback = current;

    for (
        let depth = 0;
        current && depth < 4;
        depth += 1
    ) {
        const text = String(
            current.textContent
            || ""
        ).toLowerCase();

        if (
            modelName
            && text.includes(
                modelName
            )
        ) {
            return current;
        }

        fallback = current;
        current = (
            current.parentElement
        );
    }

    return fallback;
}

function v744TagHeaderDot(
    shell,
    status,
) {
    if (!shell) {
        return;
    }

    const candidates = [
        ...shell.querySelectorAll(
            "span, i, div"
        ),
    ];

    for (
        const element
        of candidates
    ) {
        if (
            element === status
            || element.children.length
        ) {
            continue;
        }

        if (
            String(
                element.textContent
                || ""
            ).trim()
        ) {
            continue;
        }

        const rect = (
            element
                .getBoundingClientRect()
        );

        if (
            rect.width < 4
            || rect.height < 4
            || rect.width > 13
            || rect.height > 13
        ) {
            continue;
        }

        const ratio = (
            Math.abs(
                rect.width
                - rect.height
            )
        );

        if (ratio > 3) {
            continue;
        }

        element.classList.add(
            "v744-header-dot"
        );

        return;
    }
}

function v744PreservedSuffix(
    status,
) {
    if (
        status.dataset
            .v744StatusSuffix
    ) {
        return (
            status.dataset
                .v744StatusSuffix
        );
    }

    const text = String(
        status.textContent
        || ""
    ).trim();

    const parts = (
        text.split("·")
    );

    const suffix = (
        parts.length > 1
            ? parts
                .slice(1)
                .join(" · ")
                .trim()
            : ""
    );

    status.dataset
        .v744StatusSuffix = suffix;

    return suffix;
}

function v744SyncChatHeader() {
    const phase = (
        v744EffectiveHeaderPhase()
    );

    if (
        phase === "ready"
    ) {
        v744HeaderReadiness
            .lastStablePhase = "ready";
    }

    const label = (
        v744HeaderLabel(
            phase
        )
    );

    if (!label) {
        return;
    }

    const candidates = (
        v744CandidateStatusElements()
    );

    const status = (
        candidates[0]
    );

    if (!status) {
        return;
    }

    const suffix = (
        v744PreservedSuffix(
            status
        )
    );

    status.textContent = (
        suffix
            ? `${label} · ${suffix}`
            : label
    );

    status.classList.add(
        "v744-chat-header-status"
    );

    status.dataset.v744Phase = (
        phase
    );

    const shell = (
        v744HeaderShell(
            status
        )
    );

    if (!shell) {
        return;
    }

    shell.classList.add(
        "v744-chat-header-shell"
    );

    for (
        const name
        of [
            "planning",
            "starting",
            "loading",
            "preparing",
            "ready",
            "generating",
            "error",
        ]
    ) {
        shell.classList.remove(
            `v744-phase-${name}`
        );
    }

    shell.classList.add(
        `v744-phase-${phase}`
    );

    v744TagHeaderDot(
        shell,
        status
    );
}

/*
 * Whenever the lifecycle changes, synchronize the compact
 * model header immediately.
 */
const v744SetLifecycleBase = (
    v741SetLifecycle
);

v741SetLifecycle = function
v741SetLifecycleV744(
    phase,
    options = {},
) {
    const result = (
        v744SetLifecycleBase(
            phase,
            options
        )
    );

    if (
        phase === "ready"
    ) {
        v744HeaderReadiness
            .lastStablePhase = "ready";
    }

    window.requestAnimationFrame(
        v744SyncChatHeader
    );

    return result;
};

/*
 * Existing UI renderers may occasionally repaint the old
 * instance-level "Running" label.
 *
 * This tiny DOM-only reconciliation corrects it without
 * polling any API and without using MutationObserver.
 */
window.setInterval(
    v744SyncChatHeader,
    500,
);

window.setTimeout(
    v744SyncChatHeader,
    0,
);

/* CHAT_HEADER_READINESS_V7_4_4_CONTROLLER END */
JS

cat >> "$TESTS" <<'PY'


def test_chat_header_readiness_v7_4_4() -> None:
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
        "CHAT_HEADER_READINESS_V7_4_4"
        in css.text
    )

    assert (
        "CHAT_HEADER_READINESS_V7_4_4_CONTROLLER"
        in javascript.text
    )

    assert (
        "v744EffectiveHeaderPhase"
        in javascript.text
    )

    assert (
        "v744SyncChatHeader"
        in javascript.text
    )

    assert (
        '"Loading"'
        in javascript.text
    )

    assert (
        '"Ready"'
        in javascript.text
    )

    assert (
        '"Generating"'
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )
PY

echo
echo "🔍 Validating source..."

if command -v node >/dev/null 2>&1; then
    node --check "$JS"
    echo "✅ JavaScript syntax valid."
else
    echo "ℹ️ Node.js not installed; optional node --check skipped."
fi

grep -Fq \
  "CHAT_HEADER_READINESS_V7_4_4_CONTROLLER" \
  "$JS" \
  || fail "V7.4.4 JavaScript missing."

grep -Fq \
  "CHAT_HEADER_READINESS_V7_4_4" \
  "$CSS" \
  || fail "V7.4.4 CSS missing."

if grep -Fq \
  "MutationObserver" \
  "$JS"; then
    fail "MutationObserver introduced."
fi

echo "✅ V7.4.4 markers present."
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

cat > "$BACKUP/rollback_chat_header_readiness_v7_4_4.sh" <<ROLLBACK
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

echo "✅ V7.4.4 rolled back."
ROLLBACK

chmod +x \
  "$BACKUP/rollback_chat_header_readiness_v7_4_4.sh"

echo
echo "🏗️ Baking Header Readiness V7.4.4..."
echo "   Inference containers remain untouched."

docker compose build control-plane

docker image tag \
  multi-gpu-ai-orchestrator:local \
  multi-gpu-ai-orchestrator:chat-header-v7-4-4-preview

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
      >/tmp/mgai-v744-health.json \
      2>/dev/null; then

        HEALTHY=1
        break
    fi

    sleep 1
done

[[ "$HEALTHY" -eq 1 ]] \
  || fail "Control plane did not become healthy."

cat /tmp/mgai-v744-health.json
echo

echo
echo "🔎 Validating baked assets..."

curl -fsS \
  http://127.0.0.1:8000/ui/assets/app.js \
  -o /tmp/mgai-v744-app.js

curl -fsS \
  http://127.0.0.1:8000/ui/assets/app.css \
  -o /tmp/mgai-v744-app.css

grep -Fq \
  "CHAT_HEADER_READINESS_V7_4_4_CONTROLLER" \
  /tmp/mgai-v744-app.js \
  || fail "Served V7.4.4 JS missing."

grep -Fq \
  "CHAT_HEADER_READINESS_V7_4_4" \
  /tmp/mgai-v744-app.css \
  || fail "Served V7.4.4 CSS missing."

echo "✅ V7.4.4 assets live."

echo
echo "🪶 Torch check..."

docker exec mgai-control-plane \
  python -c \
  'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch absent")'

echo
echo "======================================================"
echo " ✅ CHAT HEADER READINESS V7.4.4 IS LIVE"
echo "======================================================"
echo
echo "The top Chat status now means:"
echo
echo "  ◌ Preparing   planner/runtime work"
echo "  ◌ Loading     server exists, model not ready"
echo "  ● Ready       Chat gateway can serve the model"
echo "  ◌ Generating  active token generation"
echo
echo "It will NO LONGER show green Running while"
echo "the loading banner says Loading model."
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
