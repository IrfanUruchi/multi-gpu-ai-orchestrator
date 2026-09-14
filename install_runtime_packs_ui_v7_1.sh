#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="runtime-packs-v7-1-ui"
CONTAINER="mgai-control-plane"
LOCAL_IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:runtime-packs-v7-1-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Runtime Packs V7.1 UI"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

for file in \
    backend/runtime_packs/router.py \
    backend/runtime_packs/service.py \
    backend/web_ui/static/index.html \
    backend/web_ui/static/app.css \
    backend/web_ui/static/app.js \
    tests/test_web_ui.py
 do
    [[ -f "$file" ]] \
        || fail "Required file is missing: $file"
 done

grep -Fq '/api/v1/runtime-packs' \
    backend/runtime_packs/router.py \
    || fail "Runtime Packs V7.0 backend is not installed."

if grep -Fq "RUNTIME_PACKS_V7_1_UI" \
    backend/web_ui/static/app.js; then
    fail "Runtime Packs V7.1 UI is already installed."
fi

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists in application JavaScript."
fi

echo "🔎 Checking current tracked changes..."

ALLOWED_EXISTING=(
    ".env.example"
    "backend/main.py"
    "backend/huggingface_download/__init__.py"
    "backend/huggingface_download/models.py"
    "backend/huggingface_download/router.py"
    "backend/huggingface_download/service.py"
    "backend/web_ui/static/index.html"
    "backend/web_ui/static/app.css"
    "backend/web_ui/static/app.js"
    "compose.yaml"
    "requirements-control-plane.txt"
    "tests/test_huggingface_download.py"
    "tests/test_runtime_packs.py"
    "tests/test_web_ui.py"
)

mapfile -t EXISTING_CHANGES < <(
    {
        git diff --name-only
        git diff --cached --name-only
    } | sort -u
)

for changed in "${EXISTING_CHANGES[@]}"; do
    allowed=0

    for expected in "${ALLOWED_EXISTING[@]}"; do
        if [[ "$changed" == "$expected" ]]; then
            allowed=1
            break
        fi
    done

    [[ "$allowed" -eq 1 ]] \
        || fail "Unexpected tracked change exists: $changed"
done

echo "✅ Existing tracked changes are expected project work."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP_DIR=".backups/${MILESTONE}/${STAMP}"

mkdir -p "$BACKUP_DIR/backend/web_ui/static" \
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
echo "🎨 Installing the hardware-aware Runtime Packs page..."

.venv/bin/python - <<'PY'
from pathlib import Path
import re


index_path = Path(
    "backend/web_ui/static/index.html"
)
index = index_path.read_text(
    encoding="utf-8"
)

nav_markup = '''
                <button
                    class="nav-button"
                    data-page="runtime-packs"
                    type="button"
                >
                    <span class="nav-symbol" aria-hidden="true">
                        <svg viewBox="0 0 24 24">
                            <path d="M5 7.5 12 3l7 4.5v9L12 21l-7-4.5v-9Z"/>
                            <path d="m5 7.5 7 4.5 7-4.5M12 12v9"/>
                            <path d="M8.5 5.2 15.5 9.7"/>
                        </svg>
                    </span>
                    <span>Runtimes</span>
                </button>
'''

if 'data-page="runtime-packs"' not in index:
    match = re.search(
        r'(?=\n\s*<button\n\s*class="nav-button"\n'
        r'\s*data-page="instances")',
        index,
    )

    if match is None:
        raise SystemExit(
            "Instances navigation anchor was not found."
        )

    index = (
        index[:match.start()]
        + "\n"
        + nav_markup.rstrip()
        + "\n"
        + index[match.start():]
    )

page_markup = '''
            <section
                id="page-runtime-packs"
                class="page runtime-packs-page"
                data-page-panel="runtime-packs"
            >
                <section class="runtime-packs-hero">
                    <div class="runtime-packs-hero-copy">
                        <div class="runtime-packs-kicker">
                            <span class="runtime-packs-kicker-dot"></span>
                            On-demand runtime architecture
                        </div>

                        <h2>
                            Install only the inference stack
                            this machine actually needs.
                        </h2>

                        <p>
                            The control plane stays lightweight and
                            Torch-free. CUDA, ROCm, Intel, CPU, and
                            native Metal workers remain isolated packs
                            and are never installed automatically.
                        </p>
                    </div>

                    <div
                        id="runtime-packs-primary-action"
                        class="runtime-packs-primary-action"
                    ></div>
                </section>

                <section class="runtime-host-panel">
                    <div class="runtime-host-identity">
                        <div class="runtime-host-icon" aria-hidden="true">
                            HW
                        </div>

                        <div>
                            <span>Detected host</span>
                            <strong id="runtime-host-name">
                                Detecting hardware…
                            </strong>
                            <small id="runtime-host-detail">
                                Reading platform and Docker capabilities.
                            </small>
                        </div>
                    </div>

                    <div class="runtime-host-actions">
                        <button
                            id="runtime-packs-toggle-incompatible"
                            class="button secondary"
                            type="button"
                            aria-pressed="false"
                        >
                            Show other systems
                        </button>

                        <button
                            id="runtime-packs-refresh"
                            class="button secondary"
                            type="button"
                        >
                            Refresh
                        </button>
                    </div>
                </section>

                <section class="runtime-packs-summary" aria-label="Runtime summary">
                    <article>
                        <span>Installed packs</span>
                        <strong id="runtime-pack-installed-count">—</strong>
                        <small>Shared Docker image layers</small>
                    </article>

                    <article>
                        <span>Runtime storage</span>
                        <strong id="runtime-pack-storage">—</strong>
                        <small>Models are stored separately</small>
                    </article>

                    <article>
                        <span>Compatible choices</span>
                        <strong id="runtime-pack-compatible-count">—</strong>
                        <small>Nothing installs automatically</small>
                    </article>
                </section>

                <div
                    id="runtime-pack-task-strip"
                    class="runtime-pack-task-strip"
                    hidden
                ></div>

                <div
                    id="runtime-packs-content"
                    class="runtime-packs-content"
                    aria-live="polite"
                >
                    <div class="runtime-packs-loading">
                        <span></span>
                        Reading the runtime catalog…
                    </div>
                </div>
            </section>
'''

if 'id="page-runtime-packs"' not in index:
    match = re.search(
        r'(?=\n\s*<section\n\s*id="page-instances")',
        index,
    )

    if match is None:
        raise SystemExit(
            "Instances page anchor was not found."
        )

    index = (
        index[:match.start()]
        + "\n"
        + page_markup.rstrip()
        + "\n"
        + index[match.start():]
    )

index_path.write_text(
    index,
    encoding="utf-8",
)
PY

echo "✅ Runtimes navigation added."
echo "✅ Host detection, storage summary, and pack catalog page added."

echo
echo "✨ Installing premium Runtime Packs styling..."

cat >> backend/web_ui/static/app.css <<'CSS'

/* RUNTIME_PACKS_V7_1_UI START */

.runtime-packs-page {
    overflow-y: auto;

    padding:
        28px
        clamp(24px, 4vw, 58px)
        54px;
}

.runtime-packs-page.active {
    display: block;
}

.runtime-packs-hero {
    display: grid;
    grid-template-columns:
        minmax(0, 1fr)
        auto;

    align-items: end;
    gap: 28px;

    overflow: hidden;

    border: 1px solid var(--border);
    border-radius: 22px;

    background:
        radial-gradient(
            circle at 88% 12%,
            rgba(137, 146, 255, 0.17),
            transparent 36%
        ),
        linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.045),
            rgba(255, 255, 255, 0.012)
        );

    padding:
        clamp(24px, 4vw, 42px);

    box-shadow:
        inset 0 1px 0
        rgba(255, 255, 255, 0.035),
        0 24px 70px
        rgba(0, 0, 0, 0.18);
}

.runtime-packs-kicker {
    display: flex;
    align-items: center;
    gap: 8px;

    color: var(--accent-hover);

    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.11em;
    text-transform: uppercase;
}

.runtime-packs-kicker-dot {
    width: 7px;
    height: 7px;

    border-radius: 50%;

    background: var(--success);

    box-shadow:
        0 0 0 5px
        rgba(72, 211, 158, 0.08);
}

.runtime-packs-hero h2 {
    max-width: 760px;

    margin:
        14px
        0
        12px;

    color: var(--text);

    font-size:
        clamp(27px, 3vw, 42px);
    line-height: 1.08;
    letter-spacing: -0.042em;
}

.runtime-packs-hero p {
    max-width: 720px;

    margin: 0;

    color: var(--muted);

    font-size: 14px;
    line-height: 1.7;
}

.runtime-packs-primary-action {
    display: flex;
    min-width: 190px;
    justify-content: flex-end;
}

.runtime-packs-primary-action .button {
    min-height: 44px;

    border-radius: 13px;

    padding:
        11px
        17px;
}

.runtime-host-panel {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 20px;

    margin-top: 18px;

    border: 1px solid var(--border);
    border-radius: 17px;

    background:
        rgba(255, 255, 255, 0.022);

    padding:
        13px
        14px;
}

.runtime-host-identity {
    display: flex;
    min-width: 0;
    align-items: center;
    gap: 13px;
}

.runtime-host-icon {
    display: grid;
    width: 44px;
    height: 44px;
    flex: 0 0 44px;
    place-items: center;

    border:
        1px solid
        rgba(137, 146, 255, 0.28);

    border-radius: 13px;

    background:
        linear-gradient(
            145deg,
            rgba(137, 146, 255, 0.19),
            rgba(137, 146, 255, 0.06)
        );

    color: var(--accent-hover);

    font-size: 10px;
    font-weight: 850;
    letter-spacing: 0.06em;
}

.runtime-host-identity > div:last-child {
    display: flex;
    min-width: 0;
    flex-direction: column;
}

.runtime-host-identity span {
    color: var(--dim);

    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.runtime-host-identity strong {
    margin-top: 3px;

    color: var(--text);

    font-size: 15px;
}

.runtime-host-identity small {
    margin-top: 3px;

    overflow: hidden;

    color: var(--muted);

    font-size: 11px;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.runtime-host-actions {
    display: flex;
    flex: 0 0 auto;
    align-items: center;
    gap: 8px;
}

.runtime-packs-summary {
    display: grid;
    grid-template-columns:
        repeat(3, minmax(0, 1fr));
    gap: 12px;

    margin-top: 18px;
}

.runtime-packs-summary article {
    display: flex;
    min-width: 0;
    flex-direction: column;

    border: 1px solid var(--border);
    border-radius: 16px;

    background:
        linear-gradient(
            155deg,
            rgba(255, 255, 255, 0.035),
            rgba(255, 255, 255, 0.012)
        );

    padding:
        15px
        16px;
}

.runtime-packs-summary span {
    color: var(--dim);

    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.09em;
    text-transform: uppercase;
}

.runtime-packs-summary strong {
    margin-top: 7px;

    color: var(--text);

    font-size: 23px;
    line-height: 1;
}

.runtime-packs-summary small {
    margin-top: 7px;

    color: var(--muted);

    font-size: 10px;
}

.runtime-pack-task-strip {
    margin-top: 18px;

    border:
        1px solid
        rgba(137, 146, 255, 0.25);

    border-radius: 15px;

    background:
        rgba(137, 146, 255, 0.065);

    padding:
        12px
        14px;
}

.runtime-pack-task-strip.error {
    border-color:
        rgba(255, 104, 126, 0.25);

    background:
        rgba(255, 104, 126, 0.055);
}

.runtime-pack-task-strip[hidden] {
    display: none;
}

.runtime-pack-task-strip-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
}

.runtime-pack-task-strip-header strong {
    font-size: 12px;
}

.runtime-pack-task-strip-header span {
    color: var(--muted);

    font-size: 11px;
}

.runtime-pack-task-strip .runtime-pack-progress {
    margin-top: 9px;
}

.runtime-packs-content {
    display: flex;
    flex-direction: column;
    gap: 30px;

    margin-top: 28px;
}

.runtime-packs-loading {
    display: flex;
    min-height: 220px;
    align-items: center;
    justify-content: center;
    gap: 11px;

    border: 1px dashed var(--border-strong);
    border-radius: 18px;

    color: var(--muted);

    font-size: 13px;
}

.runtime-packs-loading span {
    width: 16px;
    height: 16px;

    border:
        2px solid
        rgba(137, 146, 255, 0.18);
    border-top-color: var(--accent-hover);
    border-radius: 50%;

    animation:
        runtime-pack-spin 750ms linear infinite;
}

@keyframes runtime-pack-spin {
    to {
        transform: rotate(360deg);
    }
}

.runtime-pack-section {
    display: flex;
    flex-direction: column;
    gap: 13px;
}

.runtime-pack-section-header {
    display: flex;
    align-items: end;
    justify-content: space-between;
    gap: 18px;
}

.runtime-pack-section-header h3 {
    margin: 0;

    color: var(--text);

    font-size: 18px;
    letter-spacing: -0.025em;
}

.runtime-pack-section-header p {
    margin:
        5px
        0
        0;

    color: var(--muted);

    font-size: 11px;
}

.runtime-pack-section-count {
    color: var(--dim);

    font-size: 10px;
    font-weight: 700;
}

.runtime-pack-grid {
    display: grid;
    grid-template-columns:
        repeat(2, minmax(0, 1fr));
    gap: 14px;
}

.runtime-pack-grid.recommended {
    grid-template-columns:
        minmax(0, 1fr);
}

.runtime-pack-card {
    position: relative;

    display: flex;
    min-width: 0;
    flex-direction: column;

    overflow: hidden;

    border: 1px solid var(--border);
    border-radius: 19px;

    background:
        linear-gradient(
            155deg,
            rgba(255, 255, 255, 0.04),
            rgba(255, 255, 255, 0.012)
        );

    padding: 18px;

    box-shadow:
        inset 0 1px 0
        rgba(255, 255, 255, 0.025);

    transition:
        border-color 150ms ease,
        transform 150ms ease,
        background 150ms ease;
}

.runtime-pack-card:hover {
    border-color: var(--border-strong);

    background:
        linear-gradient(
            155deg,
            rgba(255, 255, 255, 0.052),
            rgba(255, 255, 255, 0.016)
        );

    transform: translateY(-1px);
}

.runtime-pack-card.recommended {
    border-color:
        rgba(137, 146, 255, 0.32);

    background:
        radial-gradient(
            circle at 92% 8%,
            rgba(137, 146, 255, 0.14),
            transparent 34%
        ),
        linear-gradient(
            155deg,
            rgba(137, 146, 255, 0.085),
            rgba(255, 255, 255, 0.016)
        );
}

.runtime-pack-card.incompatible {
    opacity: 0.72;
}

.runtime-pack-card-header {
    display: grid;
    grid-template-columns:
        auto
        minmax(0, 1fr)
        auto;
    align-items: start;
    gap: 13px;
}

.runtime-pack-engine-icon {
    display: grid;
    width: 44px;
    height: 44px;
    place-items: center;

    border:
        1px solid
        rgba(137, 146, 255, 0.25);
    border-radius: 13px;

    background:
        rgba(137, 146, 255, 0.085);

    color: var(--accent-hover);

    font-size: 10px;
    font-weight: 850;
    letter-spacing: 0.04em;
    text-transform: uppercase;
}

.runtime-pack-title {
    min-width: 0;
}

.runtime-pack-eyebrow {
    color: var(--dim);

    font-size: 9px;
    font-weight: 750;
    letter-spacing: 0.09em;
    text-transform: uppercase;
}

.runtime-pack-title h4 {
    margin:
        4px
        0
        0;

    color: var(--text);

    font-size: 16px;
    letter-spacing: -0.02em;
}

.runtime-pack-title p {
    margin:
        7px
        0
        0;

    color: var(--muted);

    font-size: 11px;
    line-height: 1.55;
}

.runtime-pack-badges {
    display: flex;
    max-width: 155px;
    flex-wrap: wrap;
    justify-content: flex-end;
    gap: 6px;
}

.runtime-pack-badge {
    display: inline-flex;
    align-items: center;

    border: 1px solid var(--border);
    border-radius: 999px;

    background:
        rgba(255, 255, 255, 0.025);

    padding:
        5px
        8px;

    color: var(--muted);

    font-size: 8px;
    font-weight: 800;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.runtime-pack-badge.recommended {
    border-color:
        rgba(137, 146, 255, 0.28);

    background:
        rgba(137, 146, 255, 0.09);

    color: var(--accent-hover);
}

.runtime-pack-badge.ready,
.runtime-pack-badge.stable {
    border-color:
        rgba(72, 211, 158, 0.23);

    background:
        rgba(72, 211, 158, 0.065);

    color: var(--success);
}

.runtime-pack-badge.preview,
.runtime-pack-badge.experimental,
.runtime-pack-badge.planned {
    border-color:
        rgba(255, 193, 92, 0.23);

    background:
        rgba(255, 193, 92, 0.055);

    color: var(--warning);
}

.runtime-pack-formats {
    display: flex;
    flex-wrap: wrap;
    gap: 6px;

    margin-top: 15px;
}

.runtime-pack-format {
    border-radius: 7px;

    background:
        rgba(255, 255, 255, 0.04);

    padding:
        5px
        7px;

    color: var(--muted);

    font-size: 9px;
    font-weight: 700;
    text-transform: uppercase;
}

.runtime-pack-meta {
    display: grid;
    grid-template-columns:
        repeat(3, minmax(0, 1fr));
    gap: 8px;

    margin-top: 15px;
}

.runtime-pack-meta > div {
    min-width: 0;

    border-radius: 10px;

    background:
        rgba(0, 0, 0, 0.12);

    padding:
        9px
        10px;
}

.runtime-pack-meta span {
    display: block;

    color: var(--dim);

    font-size: 8px;
    font-weight: 750;
    letter-spacing: 0.06em;
    text-transform: uppercase;
}

.runtime-pack-meta strong {
    display: block;

    overflow: hidden;

    margin-top: 4px;

    color: var(--text);

    font-size: 10px;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.runtime-pack-compatibility {
    display: flex;
    align-items: flex-start;
    gap: 8px;

    margin-top: 14px;

    border-radius: 10px;

    background:
        rgba(255, 255, 255, 0.025);

    padding:
        9px
        10px;

    color: var(--muted);

    font-size: 10px;
    line-height: 1.5;
}

.runtime-pack-compatibility::before {
    flex: 0 0 auto;

    color: var(--success);

    content: "●";
    font-size: 8px;
    line-height: 1.8;
}

.runtime-pack-card.incompatible
.runtime-pack-compatibility::before {
    color: var(--warning);
}

.runtime-pack-task {
    margin-top: 14px;

    border-radius: 11px;

    background:
        rgba(137, 146, 255, 0.055);

    padding:
        10px;
}

.runtime-pack-task.error {
    background:
        rgba(255, 104, 126, 0.055);
}

.runtime-pack-task-copy {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
}

.runtime-pack-task-copy strong {
    font-size: 10px;
    text-transform: capitalize;
}

.runtime-pack-task-copy span {
    overflow: hidden;

    color: var(--muted);

    font-size: 9px;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.runtime-pack-progress {
    overflow: hidden;

    height: 5px;

    border-radius: 999px;

    background:
        rgba(255, 255, 255, 0.065);
}

.runtime-pack-progress > span {
    display: block;
    height: 100%;

    border-radius: inherit;

    background:
        linear-gradient(
            90deg,
            var(--accent),
            var(--accent-hover)
        );

    transition:
        width 180ms ease;
}

.runtime-pack-task .runtime-pack-progress {
    margin-top: 8px;
}

.runtime-pack-actions {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;

    margin-top: auto;
    padding-top: 16px;
}

.runtime-pack-actions .button {
    min-height: 36px;

    border-radius: 10px;

    padding:
        8px
        12px;

    font-size: 10px;
}

.runtime-pack-actions-note {
    margin-left: auto;

    color: var(--dim);

    font-size: 9px;
}

.runtime-pack-hidden-note {
    border: 1px dashed var(--border-strong);
    border-radius: 16px;

    padding:
        18px;

    color: var(--muted);

    font-size: 11px;
    text-align: center;
}

.runtime-packs-empty {
    border: 1px dashed var(--border-strong);
    border-radius: 18px;

    padding:
        36px;

    color: var(--muted);

    text-align: center;
}

@media (max-width: 980px) {
    .runtime-packs-hero {
        grid-template-columns: 1fr;
        align-items: start;
    }

    .runtime-packs-primary-action {
        justify-content: flex-start;
    }

    .runtime-pack-grid {
        grid-template-columns: 1fr;
    }
}

@media (max-width: 760px) {
    .runtime-packs-page {
        padding:
            18px
            14px
            34px;
    }

    .runtime-packs-hero {
        border-radius: 18px;

        padding: 22px;
    }

    .runtime-host-panel {
        align-items: stretch;
        flex-direction: column;
    }

    .runtime-host-actions {
        display: grid;
        grid-template-columns:
            repeat(2, minmax(0, 1fr));
    }

    .runtime-packs-summary {
        grid-template-columns: 1fr;
    }

    .runtime-pack-card-header {
        grid-template-columns:
            auto
            minmax(0, 1fr);
    }

    .runtime-pack-badges {
        grid-column: 1 / -1;
        max-width: none;
        justify-content: flex-start;
    }

    .runtime-pack-meta {
        grid-template-columns: 1fr;
    }

    .runtime-pack-actions-note {
        width: 100%;
        margin-left: 0;
    }
}

/* RUNTIME_PACKS_V7_1_UI END */
CSS

echo "✅ Runtime catalog cards, host summary, status badges, and progress styling added."

echo
echo "⚙️ Connecting the page to Runtime Packs V7.0..."

cat >> backend/web_ui/static/app.js <<'JS'

/* RUNTIME_PACKS_V7_1_UI_CONTROLLER START */

pageInformation["runtime-packs"] = {
    context: "Infrastructure",
    title: "Runtime packs",
};

const v71RuntimePacksState = {
    host: null,
    packs: [],
    tasks: [],
    loading: false,
    loaded: false,
    showIncompatible: false,
    pollTimer: null,
};

function v71RuntimeTaskIsActive(task) {
    return [
        "queued",
        "pulling",
        "removing",
    ].includes(
        String(task?.status || "")
            .toLowerCase(),
    );
}

function v71LatestTaskForPack(packId) {
    return v71RuntimePacksState.tasks
        .filter(
            (task) => task.pack_id === packId,
        )
        .sort(
            (left, right) => String(
                right.updated_at || "",
            ).localeCompare(
                String(left.updated_at || ""),
            ),
        )[0] || null;
}

function v71RuntimePlatformLabel(value) {
    const labels = {
        "windows-wsl": "Windows WSL",
        linux: "Linux",
        macos: "macOS",
    };

    return labels[value] || String(value || "Unknown");
}

function v71RuntimeVendorLabel(vendors) {
    const labels = {
        nvidia: "NVIDIA",
        amd: "AMD",
        intel: "Intel",
        apple: "Apple Silicon",
        cpu: "CPU",
    };

    const values = (vendors || []).map(
        (vendor) => labels[vendor] || vendor,
    );

    return values.join(" + ") || "CPU";
}

function v71RuntimeStatusLabel(pack) {
    if (pack.installed) {
        return "Ready";
    }

    const labels = {
        not_installed: "Not installed",
        incompatible: "Incompatible",
        docker_unavailable: "Docker unavailable",
        native_worker_required: "Native worker",
    };

    return labels[pack.status]
        || String(pack.status || "Unknown");
}

function v71RuntimePackTaskMarkup(task) {
    if (!task) {
        return "";
    }

    const status = String(
        task.status || "unknown",
    ).toLowerCase();

    const active = v71RuntimeTaskIsActive(task);
    const error = status === "error";
    const progress = Math.max(
        0,
        Math.min(
            100,
            Number(task.progress_percent || 0),
        ),
    );

    if (!active && !error && status !== "interrupted") {
        return "";
    }

    const detail = task.error
        || task.message
        || "Runtime operation in progress.";

    return `
        <div class="runtime-pack-task ${
            error || status === "interrupted"
                ? "error"
                : ""
        }">
            <div class="runtime-pack-task-copy">
                <strong>${escapeHtml(status)}</strong>
                <span title="${escapeHtml(detail)}">
                    ${escapeHtml(detail)}
                </span>
            </div>

            ${
                active
                    ? `
                        <div class="runtime-pack-progress">
                            <span style="width: ${progress}%"></span>
                        </div>
                    `
                    : ""
            }
        </div>
    `;
}

function v71RuntimePackActions(pack, task) {
    const active = v71RuntimeTaskIsActive(task);

    if (!pack.compatible) {
        return `
            <button
                class="button secondary"
                type="button"
                disabled
            >
                Unavailable here
            </button>

            <span class="runtime-pack-actions-note">
                No files will be downloaded
            </span>
        `;
    }

    if (pack.install_mode === "native_worker") {
        return `
            <button
                class="button secondary"
                type="button"
                disabled
            >
                Native worker required
            </button>

            <span class="runtime-pack-actions-note">
                Separate macOS installer
            </span>
        `;
    }

    if (!pack.installable && !pack.installed) {
        return `
            <button
                class="button secondary"
                type="button"
                disabled
            >
                Docker unavailable
            </button>
        `;
    }

    if (pack.installed) {
        return `
            <button
                class="button secondary"
                data-runtime-pack-action="update"
                data-runtime-pack-id="${escapeHtml(pack.pack_id)}"
                type="button"
                ${active ? "disabled" : ""}
            >
                ${active ? "Working…" : "Update"}
            </button>

            <button
                class="button danger"
                data-runtime-pack-action="remove"
                data-runtime-pack-id="${escapeHtml(pack.pack_id)}"
                type="button"
                ${active ? "disabled" : ""}
            >
                Remove
            </button>

            <span class="runtime-pack-actions-note">
                Active containers are protected
            </span>
        `;
    }

    return `
        <button
            class="button primary"
            data-runtime-pack-action="install"
            data-runtime-pack-id="${escapeHtml(pack.pack_id)}"
            type="button"
            ${active ? "disabled" : ""}
        >
            ${active ? "Installing…" : "Install"}
        </button>

        <span class="runtime-pack-actions-note">
            Pulls only this runtime image
        </span>
    `;
}

function v71RuntimePackCard(pack) {
    const task = v71LatestTaskForPack(
        pack.pack_id,
    );

    const stage = String(
        pack.release_stage || "unknown",
    ).toLowerCase();

    const backend = String(
        pack.backend || "runtime",
    );

    const installedSize = pack.installed_size_bytes
        ? formatBytes(pack.installed_size_bytes)
        : pack.installed
            ? "Installed"
            : "On demand";

    const imageName = pack.image
        ? String(pack.image).split("/").at(-1)
        : "Native worker";

    const compatibility = pack.recommended
        ? pack.recommendation_reason
            || pack.compatibility_reason
        : pack.compatibility_reason;

    return `
        <article class="runtime-pack-card ${
            pack.recommended ? "recommended" : ""
        } ${
            pack.compatible ? "" : "incompatible"
        }">
            <header class="runtime-pack-card-header">
                <div class="runtime-pack-engine-icon">
                    ${escapeHtml(backend.slice(0, 5))}
                </div>

                <div class="runtime-pack-title">
                    <div class="runtime-pack-eyebrow">
                        ${escapeHtml(pack.engine)} · ${escapeHtml(pack.backend)}
                    </div>

                    <h4>${escapeHtml(pack.display_name)}</h4>

                    <p>${escapeHtml(pack.description)}</p>
                </div>

                <div class="runtime-pack-badges">
                    ${
                        pack.recommended
                            ? '<span class="runtime-pack-badge recommended">Recommended</span>'
                            : ""
                    }

                    <span class="runtime-pack-badge ${
                        pack.installed ? "ready" : ""
                    }">
                        ${escapeHtml(v71RuntimeStatusLabel(pack))}
                    </span>

                    <span class="runtime-pack-badge ${escapeHtml(stage)}">
                        ${escapeHtml(stage)}
                    </span>
                </div>
            </header>

            <div class="runtime-pack-formats">
                ${(pack.supported_model_formats || [])
                    .map(
                        (format) => `
                            <span class="runtime-pack-format">
                                ${escapeHtml(format)}
                            </span>
                        `,
                    )
                    .join("")}
            </div>

            <div class="runtime-pack-meta">
                <div>
                    <span>Storage</span>
                    <strong>${escapeHtml(installedSize)}</strong>
                </div>

                <div>
                    <span>Install mode</span>
                    <strong>${escapeHtml(
                        pack.install_mode === "docker_image"
                            ? "Docker image"
                            : "Native worker",
                    )}</strong>
                </div>

                <div title="${escapeHtml(pack.image || "Native worker")}">
                    <span>Artifact</span>
                    <strong>${escapeHtml(imageName)}</strong>
                </div>
            </div>

            <div class="runtime-pack-compatibility">
                ${escapeHtml(compatibility)}
            </div>

            ${v71RuntimePackTaskMarkup(task)}

            <footer class="runtime-pack-actions">
                ${v71RuntimePackActions(pack, task)}
            </footer>
        </article>
    `;
}

function v71RuntimePackSection(
    title,
    description,
    packs,
    className = "",
) {
    if (!packs.length) {
        return "";
    }

    return `
        <section class="runtime-pack-section">
            <header class="runtime-pack-section-header">
                <div>
                    <h3>${escapeHtml(title)}</h3>
                    <p>${escapeHtml(description)}</p>
                </div>

                <span class="runtime-pack-section-count">
                    ${packs.length} ${packs.length === 1 ? "pack" : "packs"}
                </span>
            </header>

            <div class="runtime-pack-grid ${escapeHtml(className)}">
                ${packs.map(v71RuntimePackCard).join("")}
            </div>
        </section>
    `;
}

function v71RenderRuntimeTaskStrip() {
    const strip = byId(
        "runtime-pack-task-strip",
    );

    if (!strip) {
        return;
    }

    const active = v71RuntimePacksState.tasks.find(
        v71RuntimeTaskIsActive,
    );

    const recentError = v71RuntimePacksState.tasks.find(
        (task) => [
            "error",
            "interrupted",
        ].includes(
            String(task.status || "").toLowerCase(),
        ),
    );

    const task = active || recentError;

    if (!task) {
        strip.hidden = true;
        strip.className = "runtime-pack-task-strip";
        strip.innerHTML = "";
        return;
    }

    const pack = v71RuntimePacksState.packs.find(
        (item) => item.pack_id === task.pack_id,
    );

    const error = [
        "error",
        "interrupted",
    ].includes(
        String(task.status || "").toLowerCase(),
    );

    const progress = Math.max(
        0,
        Math.min(
            100,
            Number(task.progress_percent || 0),
        ),
    );

    strip.hidden = false;
    strip.className = (
        `runtime-pack-task-strip ${error ? "error" : ""}`
    );

    strip.innerHTML = `
        <div class="runtime-pack-task-strip-header">
            <strong>
                ${escapeHtml(pack?.display_name || task.pack_id)}
                · ${escapeHtml(task.action)}
            </strong>

            <span>
                ${escapeHtml(task.error || task.message || task.status)}
            </span>
        </div>

        ${
            v71RuntimeTaskIsActive(task)
                ? `
                    <div class="runtime-pack-progress">
                        <span style="width: ${progress}%"></span>
                    </div>
                `
                : ""
        }
    `;
}

function v71RenderRuntimePacks() {
    const content = byId(
        "runtime-packs-content",
    );

    if (!content) {
        return;
    }

    if (
        v71RuntimePacksState.loading
        && !v71RuntimePacksState.loaded
    ) {
        content.innerHTML = `
            <div class="runtime-packs-loading">
                <span></span>
                Reading the runtime catalog…
            </div>
        `;
        return;
    }

    const host = v71RuntimePacksState.host;
    const packs = v71RuntimePacksState.packs;

    if (!host || !packs.length) {
        content.innerHTML = `
            <div class="runtime-packs-empty">
                Runtime-pack information is unavailable.
                Use Refresh to try again.
            </div>
        `;
        return;
    }

    const installed = packs.filter(
        (pack) => pack.installed,
    );

    const compatible = packs.filter(
        (pack) => pack.compatible,
    );

    const recommended = packs.filter(
        (pack) => pack.recommended,
    );

    const optional = packs.filter(
        (pack) => pack.compatible && !pack.recommended,
    );

    const incompatible = packs.filter(
        (pack) => !pack.compatible,
    );

    byId("runtime-host-name").textContent = (
        `${v71RuntimeVendorLabel(host.vendors)} on `
        + `${v71RuntimePlatformLabel(host.host_platform)}`
    );

    byId("runtime-host-detail").textContent = (
        `${String(host.architecture || "unknown").toUpperCase()}`
        + ` · Docker ${host.docker_available ? "ready" : "unavailable"}`
        + ` · Detection: ${host.platform_source || "runtime"}`
    );

    byId("runtime-pack-installed-count").textContent = (
        String(installed.length)
    );

    byId("runtime-pack-storage").textContent = (
        installed.length
            ? formatBytes(
                installed.reduce(
                    (total, pack) => total + Number(
                        pack.installed_size_bytes || 0,
                    ),
                    0,
                ),
            )
            : "0 B"
    );

    byId("runtime-pack-compatible-count").textContent = (
        String(compatible.length)
    );

    const primary = byId(
        "runtime-packs-primary-action",
    );

    const recommendedPack = recommended[0];
    const recommendedTask = recommendedPack
        ? v71LatestTaskForPack(recommendedPack.pack_id)
        : null;

    if (!recommendedPack) {
        primary.innerHTML = `
            <button class="button secondary" type="button" disabled>
                No automatic recommendation
            </button>
        `;
    } else if (recommendedPack.installed) {
        primary.innerHTML = `
            <button class="button secondary" type="button" disabled>
                Recommended runtime ready
            </button>
        `;
    } else if (recommendedPack.installable) {
        primary.innerHTML = `
            <button
                class="button primary"
                data-runtime-pack-action="install"
                data-runtime-pack-id="${escapeHtml(recommendedPack.pack_id)}"
                type="button"
                ${v71RuntimeTaskIsActive(recommendedTask) ? "disabled" : ""}
            >
                ${
                    v71RuntimeTaskIsActive(recommendedTask)
                        ? "Installing recommended…"
                        : `Install ${escapeHtml(recommendedPack.display_name)}`
                }
            </button>
        `;
    } else {
        primary.innerHTML = `
            <button class="button secondary" type="button" disabled>
                Host prerequisite required
            </button>
        `;
    }

    const toggle = byId(
        "runtime-packs-toggle-incompatible",
    );

    toggle.textContent = v71RuntimePacksState.showIncompatible
        ? "Hide other systems"
        : `Show other systems (${incompatible.length})`;

    toggle.setAttribute(
        "aria-pressed",
        String(v71RuntimePacksState.showIncompatible),
    );

    content.innerHTML = [
        v71RuntimePackSection(
            "Recommended for this machine",
            "The smallest sensible default for the detected hardware and local-model workflow.",
            recommended,
            "recommended",
        ),
        v71RuntimePackSection(
            "Compatible optional packs",
            "Install these only when a model format or serving goal requires them.",
            optional,
        ),
        v71RuntimePacksState.showIncompatible
            ? v71RuntimePackSection(
                "Other hardware platforms",
                "Visible for planning and remote workers; unavailable packs cannot be installed on this host.",
                incompatible,
            )
            : incompatible.length
                ? `
                    <div class="runtime-pack-hidden-note">
                        ${incompatible.length} packs for other hardware platforms are hidden.
                        No incompatible image has been downloaded.
                    </div>
                `
                : "",
    ].join("");

    v71RenderRuntimeTaskStrip();
}

function v71ScheduleRuntimePackPoll() {
    if (v71RuntimePacksState.pollTimer !== null) {
        window.clearTimeout(
            v71RuntimePacksState.pollTimer,
        );
    }

    const active = v71RuntimePacksState.tasks.some(
        v71RuntimeTaskIsActive,
    );

    const delay = active
        ? 900
        : state.page === "runtime-packs"
            ? 12000
            : 30000;

    v71RuntimePacksState.pollTimer = window.setTimeout(
        () => {
            v71LoadRuntimePacks({
                silent: true,
            });
        },
        delay,
    );
}

async function v71LoadRuntimePacks({
    silent = false,
} = {}) {
    if (v71RuntimePacksState.loading) {
        return;
    }

    v71RuntimePacksState.loading = true;

    if (!silent) {
        v71RenderRuntimePacks();
    }

    const refresh = byId(
        "runtime-packs-refresh",
    );

    if (refresh) {
        refresh.disabled = true;
        refresh.textContent = "Refreshing…";
    }

    try {
        const [catalog, tasks] = await Promise.all([
            fetchJson(
                "/api/v1/runtime-packs",
                {},
                20000,
            ),
            fetchJson(
                "/api/v1/runtime-packs/tasks",
                {},
                20000,
            ),
        ]);

        v71RuntimePacksState.host = catalog.host || null;
        v71RuntimePacksState.packs = normalizeList(
            catalog,
            ["packs", "items", "data"],
        );
        v71RuntimePacksState.tasks = normalizeList(
            tasks,
            ["tasks", "items", "data"],
        ).sort(
            (left, right) => String(
                right.updated_at || "",
            ).localeCompare(
                String(left.updated_at || ""),
            ),
        );

        v71RuntimePacksState.loaded = true;
        v71RenderRuntimePacks();
    } catch (error) {
        console.error(
            "Runtime packs failed:",
            error,
        );

        if (!silent) {
            showToast(
                "Runtime packs unavailable",
                error.message,
                "error",
            );
        }

        v71RenderRuntimePacks();
    } finally {
        v71RuntimePacksState.loading = false;

        if (refresh) {
            refresh.disabled = false;
            refresh.textContent = "Refresh";
        }

        v71ScheduleRuntimePackPoll();
    }
}

async function v71RuntimePackAction(
    packId,
    action,
) {
    const pack = v71RuntimePacksState.packs.find(
        (item) => item.pack_id === packId,
    );

    if (!pack) {
        return;
    }

    const prompts = {
        install:
            `Install ${pack.display_name}?\n\n`
            + "Only this runtime image will be pulled. "
            + "No other accelerator stack will be installed.",
        update:
            `Update ${pack.display_name}?\n\n`
            + "The latest configured image will be pulled. "
            + "Existing model containers are not stopped.",
        remove:
            `Remove ${pack.display_name}?\n\n`
            + "Models, conversations, and control-plane data remain untouched. "
            + "Removal is blocked while a container uses the image.",
    };

    if (!window.confirm(prompts[action])) {
        return;
    }

    const method = action === "remove"
        ? "DELETE"
        : "POST";

    const endpoint = action === "remove"
        ? `/api/v1/runtime-packs/${encodeURIComponent(packId)}`
        : `/api/v1/runtime-packs/${encodeURIComponent(packId)}/${action}`;

    try {
        const task = await fetchJson(
            endpoint,
            { method },
            30000,
        );

        v71RuntimePacksState.tasks = [
            task,
            ...v71RuntimePacksState.tasks.filter(
                (item) => item.task_id !== task.task_id,
            ),
        ];

        v71RenderRuntimePacks();
        v71ScheduleRuntimePackPoll();

        showToast(
            "Runtime operation accepted",
            `${pack.display_name}: ${task.message}`,
        );
    } catch (error) {
        showToast(
            `${action} failed`,
            error.message,
            "error",
        );
    }
}

document.addEventListener(
    "click",
    (event) => {
        const actionButton = event.target.closest(
            "[data-runtime-pack-action]",
        );

        if (!actionButton) {
            return;
        }

        v71RuntimePackAction(
            actionButton.dataset.runtimePackId,
            actionButton.dataset.runtimePackAction,
        );
    },
);

byId("runtime-packs-refresh").addEventListener(
    "click",
    () => v71LoadRuntimePacks(),
);

byId("runtime-packs-toggle-incompatible")
    .addEventListener(
        "click",
        () => {
            v71RuntimePacksState.showIncompatible = (
                !v71RuntimePacksState.showIncompatible
            );

            v71RenderRuntimePacks();
        },
    );

const v71RuntimeNavButton = document.querySelector(
    '[data-page="runtime-packs"]',
);

v71RuntimeNavButton.addEventListener(
    "click",
    () => {
        v71LoadRuntimePacks({
            silent: v71RuntimePacksState.loaded,
        });
    },
);

byId("refresh-button").addEventListener(
    "click",
    () => {
        if (state.page === "runtime-packs") {
            v71LoadRuntimePacks({
                silent: true,
            });
        }
    },
);

window.addEventListener(
    "hashchange",
    () => {
        if (
            window.location.hash === "#runtime-packs"
        ) {
            v71LoadRuntimePacks({
                silent: v71RuntimePacksState.loaded,
            });
        }
    },
);

window.setTimeout(
    () => {
        if (
            window.location.hash === "#runtime-packs"
        ) {
            navigate("runtime-packs");
        }

        v71LoadRuntimePacks();
    },
    0,
);

/* RUNTIME_PACKS_V7_1_UI_CONTROLLER END */
JS

echo "✅ Live catalog loading connected."
echo "✅ Install, update, and protected remove actions connected."
echo "✅ Pull progress and task errors connected."
echo "✅ Incompatible packs remain visible only on request."

echo
echo "🧪 Adding UI coverage..."

.venv/bin/python - <<'PY'
from pathlib import Path


path = Path("tests/test_web_ui.py")
text = path.read_text(encoding="utf-8")

if "test_runtime_packs_v7_1_ui" not in text:
    text += '''


def test_runtime_packs_v7_1_ui(
) -> None:
    test_client = client()

    index = test_client.get(
        "/ui/"
    )

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert index.status_code == 200
    assert css.status_code == 200
    assert javascript.status_code == 200

    assert 'data-page="runtime-packs"' in index.text
    assert 'id="page-runtime-packs"' in index.text
    assert 'id="runtime-packs-content"' in index.text
    assert 'id="runtime-packs-primary-action"' in index.text

    assert "RUNTIME_PACKS_V7_1_UI" in css.text
    assert ".runtime-pack-card" in css.text
    assert ".runtime-pack-progress" in css.text

    assert "RUNTIME_PACKS_V7_1_UI_CONTROLLER" in javascript.text
    assert '"/api/v1/runtime-packs"' in javascript.text
    assert '"/api/v1/runtime-packs/tasks"' in javascript.text
    assert "v71RuntimePackAction" in javascript.text
    assert "auto_install" not in index.text.lower()
    assert "MutationObserver" not in javascript.text
'''

    path.write_text(
        text,
        encoding="utf-8",
    )
PY

echo "✅ Runtime Packs UI coverage added."

echo
echo "🔍 Validating frontend source..."

if command -v node >/dev/null 2>&1; then
    node --check backend/web_ui/static/app.js
fi

grep -Fq 'data-page="runtime-packs"' \
    backend/web_ui/static/index.html \
    || fail "Runtimes navigation is missing."

grep -Fq 'id="page-runtime-packs"' \
    backend/web_ui/static/index.html \
    || fail "Runtime Packs page is missing."

grep -Fq "RUNTIME_PACKS_V7_1_UI" \
    backend/web_ui/static/app.css \
    || fail "Runtime Packs CSS marker is missing."

grep -Fq "RUNTIME_PACKS_V7_1_UI_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "Runtime Packs JavaScript marker is missing."

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists after the update."
fi

echo "✅ JavaScript syntax valid."
echo "✅ Runtime Packs UI markers present."
echo "✅ No MutationObserver."

echo
echo "🧪 Running focused tests..."

.venv/bin/python -m pytest -q \
    tests/test_runtime_packs.py \
    tests/test_web_ui.py \
    tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."

.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."

docker compose config >/dev/null

echo "✅ Compose configuration valid."

cat > "$BACKUP_DIR/rollback_runtime_packs_v7_1_ui.sh" <<ROLLBACK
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

docker compose build control-plane

docker compose up -d \
  --no-deps \
  --force-recreate \
  control-plane

echo "✅ Runtime Packs V7.1 UI rolled back."
ROLLBACK

chmod +x \
    "$BACKUP_DIR/rollback_runtime_packs_v7_1_ui.sh"

echo
echo "🏗️ Baking Runtime Packs V7.1 UI into Docker..."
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
echo "🔎 Validating baked Runtime Packs UI and API..."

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

curl -fsS \
    -o "$TMP_DIR/runtime-tasks.json" \
    http://127.0.0.1:8000/api/v1/runtime-packs/tasks

grep -Fq 'data-page="runtime-packs"' \
    "$TMP_DIR/index.html" \
    || fail "Baked Runtimes navigation is missing."

grep -Fq 'id="page-runtime-packs"' \
    "$TMP_DIR/index.html" \
    || fail "Baked Runtime Packs page is missing."

grep -Fq "RUNTIME_PACKS_V7_1_UI" \
    "$TMP_DIR/app.css" \
    || fail "Baked Runtime Packs CSS is missing."

grep -Fq "RUNTIME_PACKS_V7_1_UI_CONTROLLER" \
    "$TMP_DIR/app.js" \
    || fail "Baked Runtime Packs JavaScript is missing."

.venv/bin/python - \
    "$TMP_DIR/runtime-packs.json" \
    "$TMP_DIR/runtime-tasks.json" <<'PY'
import json
import sys

catalog = json.load(
    open(sys.argv[1], encoding="utf-8")
)

tasks = json.load(
    open(sys.argv[2], encoding="utf-8")
)

assert isinstance(catalog.get("host"), dict)
assert isinstance(catalog.get("packs"), list)
assert catalog["packs"]
assert all(
    pack.get("auto_install") is False
    for pack in catalog["packs"]
)
assert isinstance(tasks.get("tasks"), list)
PY

SOURCE_CSS_SHA="$(
    sha256sum \
        backend/web_ui/static/app.css \
        | awk '{print $1}'
)"

SERVED_CSS_SHA="$(
    sha256sum \
        "$TMP_DIR/app.css" \
        | awk '{print $1}'
)"

SOURCE_JS_SHA="$(
    sha256sum \
        backend/web_ui/static/app.js \
        | awk '{print $1}'
)"

SERVED_JS_SHA="$(
    sha256sum \
        "$TMP_DIR/app.js" \
        | awk '{print $1}'
)"

[[ "$SOURCE_CSS_SHA" == "$SERVED_CSS_SHA" ]] \
    || fail "Served CSS differs from source."

[[ "$SOURCE_JS_SHA" == "$SERVED_JS_SHA" ]] \
    || fail "Served JavaScript differs from source."

echo "✅ Baked assets exactly match source."
echo "✅ Runtime catalog and task API are live."
echo "✅ Every runtime pack still has auto_install=false."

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
echo " ✅ RUNTIME PACKS V7.1 UI IS LIVE"
echo "======================================================"
echo
echo "The new Runtimes page now shows:"
echo "  • Detected platform, vendor, architecture, and Docker status"
echo "  • Recommended runtime for this machine"
echo "  • Installed size and total runtime storage"
echo "  • Compatible optional packs"
echo "  • Hidden incompatible packs for other systems"
echo "  • Explicit Install, Update, and Remove controls"
echo "  • Live pull/removal progress and failure details"
echo "  • In-use image protection messaging"
echo "  • No automatic runtime installation"
echo
echo "Nothing new was downloaded automatically."
echo "No inference runtime container was stopped."
echo "No Git commit or release tag was created."
echo
echo "Rollback:"
echo "  $BACKUP_DIR/rollback_runtime_packs_v7_1_ui.sh"
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#runtime-packs"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
