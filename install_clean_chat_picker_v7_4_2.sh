#!/usr/bin/env bash
set -Eeuo pipefail

CSS="backend/web_ui/static/app.css"
JS="backend/web_ui/static/app.js"
TESTS="tests/test_web_ui.py"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Clean Chat Picker V7.4.2"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python missing."

grep -Fq "CHAT_FIRST_V6_CONTROLLER" "$JS" \
    || fail "Chat-First V6 missing."

grep -Fq "MODEL_DISCOVERY_V7_4_CONTROLLER" "$JS" \
    || fail "Model Discovery V7.4 missing."

grep -Fq "CHAT_EXPERIENCE_V7_4_1_CONTROLLER" "$JS" \
    || fail "Chat Experience V7.4.1 missing."

if grep -Fq "CLEAN_CHAT_PICKER_V7_4_2" "$JS"; then
    fail "V7.4.2 is already installed."
fi

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver exists."
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/clean-chat-picker-v7-4-2/$STAMP"

mkdir -p \
    "$BACKUP/backend/web_ui/static" \
    "$BACKUP/tests"

cp -a "$CSS" \
    "$BACKUP/backend/web_ui/static/app.css"

cp -a "$JS" \
    "$BACKUP/backend/web_ui/static/app.js"

cp -a "$TESTS" \
    "$BACKUP/tests/test_web_ui.py"

echo "✅ Backup: $BACKUP"

cat >> "$CSS" <<'CSS'

/* CLEAN_CHAT_PICKER_V7_4_2 START */

.v742-model-status {
    display: inline-flex;
    align-items: center;
    gap: 6px;

    color: var(--muted);

    font-size: 10px;
    font-weight: 650;
    white-space: nowrap;
}

.v742-model-status::before {
    width: 5px;
    height: 5px;

    border-radius: 50%;

    background: currentColor;

    content: "";
}

.v742-model-status.running {
    color: var(--success);
}

.v742-model-status.ready {
    color: var(--muted);
}

.v742-model-status.launching {
    color: var(--accent-hover);
}

.v742-copy-badge {
    display: inline-flex;
    align-items: center;

    margin-left: 7px;

    border:
        1px solid
        rgba(255,255,255,0.07);

    border-radius: 999px;

    background:
        rgba(255,255,255,0.025);

    padding:
        3px
        6px;

    color: var(--dim);

    font-size: 8px;
    font-weight: 700;
    white-space: nowrap;
}

[data-v6-registry-model]
[data-v742-hidden-copy="true"] {
    display: none !important;
}

.v742-launching-model {
    opacity: 0.7;

    pointer-events: none;
}

.v742-launching-model
.v742-model-status {
    color: var(--accent-hover);
}

/* CLEAN_CHAT_PICKER_V7_4_2 END */
CSS

cat >> "$JS" <<'JS'

/* CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER START */

const v742PickerState = {
    sources: [],
    launching: new Set(),
};

function v742FileName(model) {
    return String(
        model?.file_name
        || model?.name
        || model?.path
        || ""
    )
        .split("/")
        .pop()
        .split("\\")
        .pop();
}

function v742IsPrimaryRunnableModel(
    model,
) {
    if (!model) {
        return false;
    }

    if (
        String(
            model.status || ""
        ).toLowerCase()
        !== "available"
    ) {
        return false;
    }

    const name = (
        v742FileName(model)
    );

    const lower = (
        name.toLowerCase()
    );

    if (
        !lower.endsWith(
            ".gguf"
        )
    ) {
        return false;
    }

    if (
        name.startsWith("._")
        || lower.startsWith("mmproj")
        || lower.includes("-mmproj")
        || lower.includes("mmproj-")
    ) {
        return false;
    }

    const shard = name.match(
        /^(.+)-([0-9]{5})-of-([0-9]{5})\.gguf$/i
    );

    if (
        shard
        && Number(shard[2]) !== 1
    ) {
        return false;
    }

    return true;
}

function v742LogicalModelKey(
    model,
) {
    const name = (
        v742FileName(model)
            .toLowerCase()
            .trim()
    );

    const size = Number(
        model?.size_bytes
        || model?.file_size_bytes
        || model?.size
        || 0
    );

    /*
     * Same filename + same byte size is a very strong
     * duplicate signal without hashing 10-30 GB files.
     *
     * If the registry does not expose size yet, filename
     * remains the logical identity.
     */
    return `${name}|${size || "unknown"}`;
}

function v742RunningEntries() {
    const candidates = [
        state?.chatModels,
        state?.chat?.models,
        state?.chat?.availableModels,
        state?.chat?.chatModels,
    ];

    return candidates
        .filter(Array.isArray)
        .flat();
}

function v742ModelIsRunning(
    model,
) {
    const entries = (
        v742RunningEntries()
    );

    const modelId = String(
        model?.model_id || ""
    );

    const path = String(
        model?.path || ""
    );

    const fileName = (
        v742FileName(model)
    );

    /*
     * Prefer precise registry ID/path matching.
     */
    for (const entry of entries) {
        const payload = (
            entry?.mgai
            || entry
            || {}
        );

        const values = JSON.stringify(
            payload
        );

        if (
            modelId
            && values.includes(modelId)
        ) {
            return true;
        }

        if (
            path
            && values.includes(path)
        ) {
            return true;
        }
    }

    /*
     * Some older compatibility responses expose only
     * model names. Use filename as the final fallback.
     */
    for (const entry of entries) {
        const text = JSON.stringify(
            entry || {}
        );

        if (
            fileName
            && text.includes(fileName)
        ) {
            return true;
        }
    }

    return false;
}

function v742SourceForModel(
    model,
) {
    const modelPath = String(
        model?.path || ""
    );

    let winner = null;

    for (
        const source
        of v742PickerState.sources
    ) {
        const root = String(
            source?.path || ""
        );

        if (!root) {
            continue;
        }

        if (
            modelPath === root
            || modelPath.startsWith(
                `${root}/`
            )
        ) {
            /*
             * Prefer the most specific matching source.
             */
            if (
                !winner
                || root.length
                    > String(
                        winner.path || ""
                    ).length
            ) {
                winner = source;
            }
        }
    }

    return winner;
}

function v742SourcePriority(
    model,
) {
    if (
        v742ModelIsRunning(
            model
        )
    ) {
        return -1000;
    }

    const source = (
        v742SourceForModel(
            model
        )
    );

    const origin = String(
        source?.origin || ""
    );

    const ranking = {
        configured: 10,
        downloads: 20,
        custom: 30,
        detected: 40,
    };

    return (
        ranking[origin]
        ?? 100
    );
}

function v742LogicalGroups() {
    const groups = new Map();

    for (
        const model
        of state.models || []
    ) {
        if (
            !v742IsPrimaryRunnableModel(
                model
            )
        ) {
            continue;
        }

        const key = (
            v742LogicalModelKey(
                model
            )
        );

        if (!groups.has(key)) {
            groups.set(
                key,
                []
            );
        }

        groups.get(key).push(
            model
        );
    }

    return groups;
}

function v742PreferredModel(
    models,
) {
    return [...models].sort(
        (left, right) => {
            const difference = (
                v742SourcePriority(left)
                - v742SourcePriority(right)
            );

            if (difference) {
                return difference;
            }

            return String(
                left.path || ""
            ).localeCompare(
                String(
                    right.path || ""
                )
            );
        },
    )[0];
}

function v742FindStatusElement(
    card,
) {
    const known = card.querySelector(
        [
            "[data-v6-model-status]",
            ".model-command-status",
            ".model-status",
            ".model-source",
        ].join(",")
    );

    if (known) {
        return known;
    }

    const leaves = [
        ...card.querySelectorAll(
            "span, small, div"
        ),
    ].filter(
        (element) =>
            element.children.length === 0
    );

    return leaves.find(
        (element) => {
            const text = (
                element.textContent
                    .trim()
                    .toLowerCase()
            );

            return [
                "local",
                "available",
                "running",
                "ready",
                "ready to launch",
            ].includes(text);
        },
    ) || null;
}

function v742SetCardStatus(
    card,
    model,
    copies,
) {
    const running = (
        v742ModelIsRunning(
            model
        )
    );

    const launching = (
        v742PickerState.launching.has(
            model.model_id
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
        + (
            launching
                ? "launching"
                : running
                    ? "running"
                    : "ready"
        )
    );

    status.textContent = (
        launching
            ? "Launching"
            : running
                ? "Running"
                : "Ready to launch"
    );

    card.classList.toggle(
        "v742-launching-model",
        launching
    );

    const oldBadge = (
        card.querySelector(
            ".v742-copy-badge"
        )
    );

    if (oldBadge) {
        oldBadge.remove();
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

    card.dataset.v742Running = (
        running
            ? "true"
            : "false"
    );

    card.dataset.v742PreferredModelId = (
        model.model_id
    );

    card.title = (
        running
            ? "Switch to this running model"
            : (
                "Launch this model with the "
                + "recommended runtime and planner settings"
            )
    );
}

function v742CleanModelPicker() {
    const cards = [
        ...document.querySelectorAll(
            "[data-v6-registry-model]"
        ),
    ];

    if (!cards.length) {
        return;
    }

    const cardById = new Map();

    for (const card of cards) {
        const modelId = (
            card.dataset
                .v6RegistryModel
        );

        cardById.set(
            modelId,
            card
        );

        /*
         * Start hidden. Valid logical representatives
         * are enabled below.
         */
        card.hidden = true;
        card.style.display = "none";
    }

    const groups = (
        v742LogicalGroups()
    );

    for (
        const models
        of groups.values()
    ) {
        const preferred = (
            v742PreferredModel(
                models
            )
        );

        /*
         * If the preferred physical copy does not have a
         * rendered card for some reason, fall back to any
         * rendered copy in the group.
         */
        let visibleModel = preferred;
        let card = cardById.get(
            preferred.model_id
        );

        if (!card) {
            visibleModel = models.find(
                (model) =>
                    cardById.has(
                        model.model_id
                    )
            );

            card = visibleModel
                ? cardById.get(
                    visibleModel.model_id
                )
                : null;
        }

        if (!card) {
            continue;
        }

        card.hidden = false;
        card.style.display = "";

        card.dataset.v742LogicalKey = (
            v742LogicalModelKey(
                visibleModel
            )
        );

        v742SetCardStatus(
            card,
            visibleModel,
            models.length,
        );
    }
}

async function v742LoadSourcePriority() {
    try {
        const overview = await fetchJson(
            "/api/v1/model-discovery/sources",
            {},
            30000,
        );

        v742PickerState.sources = (
            overview.sources || []
        );

        v742CleanModelPicker();
    } catch (error) {
        /*
         * Picker remains functional even if discovery
         * metadata is temporarily unavailable.
         */
        console.warn(
            "Model source priority unavailable:",
            error,
        );

        v742CleanModelPicker();
    }
}

function v742CloseModelPicker(
    card,
) {
    const dialog = (
        card?.closest(
            '[role="dialog"]'
        )
    );

    const closeButton = (
        dialog?.querySelector(
            [
                'button[aria-label*="close" i]',
                'button[id*="close" i]',
                '.modal-close',
            ].join(",")
        )
    );

    if (closeButton) {
        window.setTimeout(
            () => closeButton.click(),
            60,
        );
    }
}

function v742SelectRegistryModel(
    model,
) {
    if (
        typeof v6UiState
        !== "undefined"
    ) {
        v6UiState.selectedRegistryId = (
            model.model_id
        );
    }

    const legacy = byId(
        "chat-model"
    );

    if (legacy) {
        const optionValue = (
            `load:${model.model_id}`
        );

        const option = [
            ...legacy.options,
        ].find(
            (item) =>
                item.value
                === optionValue
        );

        if (option) {
            legacy.value = (
                optionValue
            );
        }
    }
}

function v742LaunchFromPicker(
    model,
    card,
) {
    if (
        v742PickerState.launching.has(
            model.model_id
        )
    ) {
        return;
    }

    v742PickerState.launching.add(
        model.model_id
    );

    v742SelectRegistryModel(
        model
    );

    v742CleanModelPicker();

    /*
     * Reuse the EXISTING Chat launch button.
     *
     * This is important:
     * V7.2 runtime checks, explicit runtime installation,
     * planner selection, launch, readiness polling, and
     * V7.4.1 loading states all remain authoritative.
     */
    if (
        typeof v6RenderModelCommand
        === "function"
    ) {
        v6RenderModelCommand();
    }

    window.setTimeout(
        () => {
            const launchButton = byId(
                "chat-model-auto-launch"
            );

            if (!launchButton) {
                v742PickerState
                    .launching
                    .delete(
                        model.model_id
                    );

                v742CleanModelPicker();

                showToast(
                    "Could not launch model",
                    "The Chat launch control is unavailable.",
                    "error",
                );

                return;
            }

            showToast(
                "Launching model",
                `${
                    model.name
                    || model.file_name
                    || "Selected model"
                } will use the recommended planner configuration.`,
            );

            launchButton.click();

            v742CloseModelPicker(
                card
            );

            /*
             * Existing Chat lifecycle code becomes
             * authoritative after this point.
             */
            window.setTimeout(
                () => {
                    v742PickerState
                        .launching
                        .delete(
                            model.model_id
                        );

                    v742CleanModelPicker();
                },
                2500,
            );
        },
        0,
    );
}

/*
 * Wrap the FINAL model-picker renderer.
 * Every search/rerender receives dedupe + clean statuses.
 */
const v742RenderModelCommandBase = (
    v6RenderModelCommand
);

v6RenderModelCommand = function
v6RenderModelCommandV742() {
    v742RenderModelCommandBase();

    window.requestAnimationFrame(
        () => {
            v742CleanModelPicker();
        },
    );
};

/*
 * Direct click behavior:
 *
 * Running model:
 *   existing switch behavior remains untouched.
 *
 * Local model:
 *   planner/runtime launch starts immediately.
 */
document.addEventListener(
    "click",
    (event) => {
        const card = (
            event.target.closest(
                "[data-v6-registry-model]"
            )
        );

        if (
            !card
            || card.hidden
        ) {
            return;
        }

        const requestedId = (
            card.dataset
                .v6RegistryModel
        );

        const requestedModel = (
            state.models.find(
                (model) =>
                    model.model_id
                    === requestedId
            )
        );

        if (
            !v742IsPrimaryRunnableModel(
                requestedModel
            )
        ) {
            event.preventDefault();
            event.stopImmediatePropagation();

            return;
        }

        const key = (
            v742LogicalModelKey(
                requestedModel
            )
        );

        const group = (
            v742LogicalGroups()
                .get(key)
            || [requestedModel]
        );

        const model = (
            v742PreferredModel(
                group
            )
        );

        /*
         * Running models keep the existing instant-switch
         * handler. Only non-running models are intercepted.
         */
        if (
            v742ModelIsRunning(
                model
            )
        ) {
            return;
        }

        event.preventDefault();
        event.stopImmediatePropagation();

        v742LaunchFromPicker(
            model,
            card,
        );
    },
    true,
);

window.setTimeout(
    () => {
        v742LoadSourcePriority();

        v742CleanModelPicker();
    },
    0,
);

/* CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER END */
JS

cat >> "$TESTS" <<'PY'


def test_clean_chat_picker_v7_4_2() -> None:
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
        "CLEAN_CHAT_PICKER_V7_4_2"
        in css.text
    )

    assert (
        "CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER"
        in javascript.text
    )

    assert (
        "v742LogicalModelKey"
        in javascript.text
    )

    assert (
        "v742PreferredModel"
        in javascript.text
    )

    assert (
        "v742IsPrimaryRunnableModel"
        in javascript.text
    )

    assert (
        "Ready to launch"
        in javascript.text
    )

    assert (
        "chat-model-auto-launch"
        in javascript.text
    )

    assert (
        "/api/v1/model-discovery/sources"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )
PY

echo
echo "🔍 Validating JavaScript..."

if command -v node >/dev/null 2>&1; then
    node --check "$JS"
fi

grep -Fq \
    "CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER" \
    "$JS" \
    || fail "V7.4.2 JS marker missing."

grep -Fq \
    "CLEAN_CHAT_PICKER_V7_4_2" \
    "$CSS" \
    || fail "V7.4.2 CSS marker missing."

if grep -Fq "MutationObserver" "$JS"; then
    fail "MutationObserver introduced."
fi

echo "✅ JavaScript valid."
echo "✅ Picker dedupe controller present."
echo "✅ Direct-launch controller present."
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

cat > "$BACKUP/rollback_clean_chat_picker_v7_4_2.sh" <<ROLLBACK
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

docker compose build control-plane

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo "✅ V7.4.2 rolled back."
ROLLBACK

chmod +x \
    "$BACKUP/rollback_clean_chat_picker_v7_4_2.sh"

echo
echo "🏗️ Baking V7.4.2..."
echo "   Existing inference containers remain untouched."

docker compose build control-plane

docker image tag \
    multi-gpu-ai-orchestrator:local \
    multi-gpu-ai-orchestrator:clean-chat-picker-v7-4-2-preview

echo
echo "♻️ Recreating ONLY mgai-control-plane..."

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
echo "🔎 Validating baked assets..."

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

curl -fsS \
    -o "$TMP/app.css" \
    http://127.0.0.1:8000/ui/assets/app.css

curl -fsS \
    -o "$TMP/app.js" \
    http://127.0.0.1:8000/ui/assets/app.js

grep -Fq \
    "CLEAN_CHAT_PICKER_V7_4_2" \
    "$TMP/app.css" \
    || fail "Baked CSS missing."

grep -Fq \
    "CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER" \
    "$TMP/app.js" \
    || fail "Baked JS missing."

echo "✅ V7.4.2 assets live."

echo
echo "🪶 Torch check..."

docker exec mgai-control-plane \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch absent")'

echo
echo "======================================================"
echo " ✅ CLEAN CHAT PICKER V7.4.2 IS LIVE"
echo "======================================================"
echo
echo "Model picker behavior:"
echo "  • duplicate D:/G: copies collapse into one row"
echo "  • configured sources are preferred"
echo "  • running physical copy wins automatically"
echo "  • ._ metadata is hidden"
echo "  • mmproj models are hidden"
echo "  • secondary GGUF shards are hidden"
echo "  • unavailable registry entries are hidden"
echo "  • only runnable GGUF models appear"
echo
echo "Chat behavior:"
echo "  • Running model → click to switch instantly"
echo "  • Local model → click to launch immediately"
echo "  • planner/runtime selection remains automatic"
echo "  • runtime downloads still require explicit confirmation"
echo "  • loading states use V7.4.1"
echo "  • no terminal launch command required"
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#chat"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
echo
echo "Rollback:"
echo "  $BACKUP/rollback_clean_chat_picker_v7_4_2.sh"
