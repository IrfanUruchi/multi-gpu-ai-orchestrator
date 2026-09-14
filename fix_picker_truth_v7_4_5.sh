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
echo " Multi-GPU AI Orchestrator — Picker Truth V7.4.5"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

grep -Fq \
  "CLEAN_CHAT_PICKER_V7_4_2_CONTROLLER" \
  "$JS" \
  || fail "V7.4.2 missing."

grep -Fq \
  "CHAT_PICKER_INSTANCE_SYNC_V7_4_3_CONTROLLER" \
  "$JS" \
  || fail "V7.4.3 missing."

if grep -Fq \
  "PICKER_TRUTH_V7_4_5" \
  "$JS"; then
    fail "V7.4.5 already installed."
fi

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/picker-truth-v7-4-5/$STAMP"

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

/* PICKER_TRUTH_V7_4_5 START */

/*
 * Final safety net: a model row can own exactly one status.
 */
.v742-model-status
~ .v742-model-status {
    display: none !important;
}

/*
 * If a logical model already exists in the Running section,
 * its registry/local copy is suppressed.
 */
.v745-running-local-duplicate {
    display: none !important;
}

/* PICKER_TRUTH_V7_4_5 END */
CSS

cat >> "$JS" <<'JS'

/* PICKER_TRUTH_V7_4_5_CONTROLLER START */

const v745PickerTruth = {
    /*
     * A newly-created instance can legitimately exist for a
     * few seconds before Docker starts it.
     *
     * An abandoned "created" record from days ago absolutely
     * must not make Chat say "Starting runtime".
     */
    staleCreatedMs: 5 * 60 * 1000,
};

function v745InstanceTimestamp(
    instance,
) {
    const raw = (
        instance?.updated_at
        || instance?.created_at
        || ""
    );

    const parsed = Date.parse(raw);

    return Number.isFinite(parsed)
        ? parsed
        : 0;
}

function v745InstanceAge(
    instance,
) {
    const timestamp = (
        v745InstanceTimestamp(
            instance
        )
    );

    if (!timestamp) {
        return Infinity;
    }

    return Math.max(
        0,
        Date.now() - timestamp,
    );
}

function v745InstanceIsRelevant(
    instance,
) {
    const status = (
        v743InstanceStatus(
            instance
        )
    );

    /*
     * Historical stopped records never represent
     * current Chat lifecycle state.
     */
    if (
        [
            "stopped",
            "removed",
            "deleted",
        ].includes(status)
    ) {
        return false;
    }

    /*
     * This is the bug exposed by inst_d9dc3347dad2:
     *
     * status=created
     * container_id=null
     * started_at=null
     * created ten days ago
     *
     * Treat only RECENT container-less records as an
     * in-progress launch.
     */
    if (
        status === "created"
        && !instance?.container_id
        && !instance?.started_at
    ) {
        return (
            v745InstanceAge(instance)
            <= v745PickerTruth
                .staleCreatedMs
        );
    }

    /*
     * Old failed records should not permanently turn a model
     * red after a later successful/retried launch.
     */
    if (
        [
            "error",
            "failed",
            "crashed",
        ].includes(status)
    ) {
        return (
            v745InstanceAge(instance)
            <= v745PickerTruth
                .staleCreatedMs
        );
    }

    return [
        "created",
        "creating",
        "provisioning",
        "queued",
        "pending",
        "starting",
        "launching",
        "running",
        "healthy",
        "up",
        "stopping",
        "removing",
    ].includes(status);
}

/*
 * Replace the V7.4.3 instance matching result with only
 * CURRENT lifecycle-relevant instances.
 */
v743MatchingInstances = function
v743MatchingInstancesV745(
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
            .filter(
                v745InstanceIsRelevant
            )
    );
};

/*
 * V7.4.2's finder understood:
 *
 *   Local
 *   Running
 *   Ready to launch
 *
 * but after V7.4.3 changed the text to "Starting runtime",
 * the next render did not recognize its own element and
 * appended ANOTHER status.
 *
 * Always reuse our explicit status class first.
 */
const v745FindStatusElementBase = (
    v742FindStatusElement
);

v742FindStatusElement = function
v742FindStatusElementV745(
    card,
) {
    const existing = (
        card.querySelector(
            ".v742-model-status"
        )
    );

    if (existing) {
        return existing;
    }

    return v745FindStatusElementBase(
        card
    );
};

function v745RemoveDuplicateStatuses(
    card,
) {
    const statuses = [
        ...card.querySelectorAll(
            ".v742-model-status"
        ),
    ];

    for (
        const duplicate
        of statuses.slice(1)
    ) {
        duplicate.remove();
    }
}

function v745DialogHasRunningSection(
    card,
) {
    const dialog = (
        card.closest(
            '[role="dialog"]'
        )
    );

    if (!dialog) {
        return false;
    }

    return [
        ...dialog.querySelectorAll(
            "span, small, div"
        ),
    ].some(
        (element) =>
            element.children.length === 0
            && String(
                element.textContent
                || ""
            )
                .trim()
                .toUpperCase()
                === "RUNNING"
    );
}

function v745UpdateLocalCount(
    card,
) {
    const dialog = (
        card?.closest(
            '[role="dialog"]'
        )
    );

    if (!dialog) {
        return;
    }

    const localCards = [
        ...dialog.querySelectorAll(
            "[data-v6-registry-model]"
        ),
    ].filter(
        (element) =>
            !element.hidden
            && element.style.display
                !== "none"
            && !element.classList.contains(
                "v745-running-local-duplicate"
            )
    );

    const label = [
        ...dialog.querySelectorAll(
            "span, small, div"
        ),
    ].find(
        (element) =>
            element.children.length === 0
            && String(
                element.textContent
                || ""
            )
                .trim()
                .toUpperCase()
                === "LOCAL MODELS"
    );

    const header = (
        label?.parentElement
    );

    if (!header) {
        return;
    }

    const numeric = [
        ...header.querySelectorAll(
            "span, small, div"
        ),
    ].find(
        (element) =>
            element !== label
            && element.children.length === 0
            && /^[0-9]+$/.test(
                String(
                    element.textContent
                    || ""
                ).trim()
            )
    );

    if (numeric) {
        numeric.textContent = (
            String(
                localCards.length
            )
        );
    }
}

/*
 * Run V7.4.2's logical dedupe first, then apply the
 * final semantic cleanup.
 */
const v745CleanPickerBase = (
    v742CleanModelPicker
);

v742CleanModelPicker = function
v742CleanModelPickerV745() {
    v745CleanPickerBase();

    const cards = [
        ...document.querySelectorAll(
            "[data-v6-registry-model]"
        ),
    ];

    for (const card of cards) {
        v745RemoveDuplicateStatuses(
            card
        );

        card.classList.remove(
            "v745-running-local-duplicate"
        );

        const modelId = (
            card.dataset
                .v6RegistryModel
        );

        const model = (
            state.models.find(
                (candidate) =>
                    candidate.model_id
                    === modelId
            )
        );

        if (!model) {
            continue;
        }

        /*
         * The Running section already owns this logical model.
         * Do not show it a second time under Local Models.
         */
        if (
            v745DialogHasRunningSection(
                card
            )
            && v742ModelIsRunning(
                model
            )
        ) {
            card.classList.add(
                "v745-running-local-duplicate"
            );

            card.hidden = true;
            card.style.display = "none";
        }
    }

    v745UpdateLocalCount(
        cards[0]
    );
};

/*
 * Reconcile immediately after installation.
 */
window.setTimeout(
    () => {
        v742CleanModelPicker();
    },
    0,
);

/* PICKER_TRUTH_V7_4_5_CONTROLLER END */
JS

cat >> "$TESTS" <<'PY'


def test_picker_truth_v7_4_5() -> None:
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
        "PICKER_TRUTH_V7_4_5"
        in css.text
    )

    assert (
        "PICKER_TRUTH_V7_4_5_CONTROLLER"
        in javascript.text
    )

    assert (
        "v745InstanceIsRelevant"
        in javascript.text
    )

    assert (
        "staleCreatedMs"
        in javascript.text
    )

    assert (
        ".v742-model-status"
        in javascript.text
    )

    assert (
        "v745-running-local-duplicate"
        in javascript.text
    )
PY

echo
echo "🔍 Validating source..."

if command -v node >/dev/null 2>&1; then
    node --check "$JS"
    echo "✅ JavaScript syntax valid."
else
    echo "ℹ️ Node.js absent; optional syntax check skipped."
fi

grep -Fq \
  "PICKER_TRUTH_V7_4_5_CONTROLLER" \
  "$JS" \
  || fail "V7.4.5 JavaScript missing."

grep -Fq \
  "PICKER_TRUTH_V7_4_5" \
  "$CSS" \
  || fail "V7.4.5 CSS missing."

echo "✅ Picker truth controller installed."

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

cat > "$BACKUP/rollback_picker_truth_v7_4_5.sh" <<ROLLBACK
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

echo "✅ V7.4.5 rolled back."
ROLLBACK

chmod +x \
  "$BACKUP/rollback_picker_truth_v7_4_5.sh"

echo
echo "🏗️ Baking Picker Truth V7.4.5..."
echo "   Existing inference containers remain untouched."

docker compose build control-plane

docker image tag \
  multi-gpu-ai-orchestrator:local \
  multi-gpu-ai-orchestrator:picker-truth-v7-4-5-preview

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
      >/tmp/mgai-v745-health.json \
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

cat /tmp/mgai-v745-health.json
echo

echo
echo "🔎 Runtime reality check..."

curl -fsS \
  http://127.0.0.1:8000/api/v1/runtime-instances \
  | jq -r '
      .instances[]
      | select(.status != "stopped")
      | [
          .instance_id,
          .model_name,
          .status,
          .health,
          (.container_id // "no-container")
        ]
      | @tsv
    '

echo
echo "🪶 Torch check..."

docker exec mgai-control-plane \
  python -c \
  'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch absent")'

echo
echo "======================================================"
echo " ✅ PICKER TRUTH V7.4.5 IS LIVE"
echo "======================================================"
echo
echo "Fixed:"
echo "  • ancient created instances no longer mean Starting"
echo "  • stopped instances never affect Chat status"
echo "  • status text can no longer duplicate every refresh"
echo "  • Running models disappear from Local Models"
echo "  • logical duplicate model copies remain collapsed"
echo "  • no runtime or model was stopped"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
