#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="runtime-aware-launch-v7-2"
CONTAINER="mgai-control-plane"
LOCAL_IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:runtime-aware-launch-v7-2-preview"

fail() { echo "❌ $*" >&2; exit 1; }

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Runtime-Aware Launch V7.2"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"
[[ -x .venv/bin/python ]] || fail ".venv/bin/python is missing."

for file in \
  backend/main.py \
  backend/model_registry/service.py \
  backend/runtime_packs/models.py \
  backend/runtime_packs/service.py \
  backend/runtime_packs/router.py \
  backend/launch/router.py \
  backend/web_ui/static/app.css \
  backend/web_ui/static/app.js \
  tests/test_runtime_packs.py \
  tests/test_web_ui.py \
  compose.yaml
do
  [[ -f "$file" ]] || fail "Required file is missing: $file"
done

grep -Fq "RUNTIME_PACKS_V7_1_UI_CONTROLLER" \
  backend/web_ui/static/app.js \
  || fail "Runtime Packs V7.1 UI is not installed."

grep -Fq "CHAT_FIRST_V6_CONTROLLER" \
  backend/web_ui/static/app.js \
  || fail "Chat-First V6 is not installed."

[[ ! -e backend/runtime_selection ]] \
  || fail "backend/runtime_selection already exists."

[[ ! -e tests/test_runtime_selection.py ]] \
  || fail "tests/test_runtime_selection.py already exists."

if grep -Fq "RUNTIME_AWARE_LAUNCH_V7_2" \
  backend/web_ui/static/app.js; then
  fail "Runtime-Aware Launch V7.2 is already installed."
fi

if grep -Fq "MutationObserver" backend/web_ui/static/app.js; then
  fail "MutationObserver exists in application JavaScript."
fi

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
  "backend/web_ui/static/index.html"
  "backend/web_ui/static/app.css"
  "backend/web_ui/static/app.js"
  "compose.yaml"
  "requirements-control-plane.txt"
  "tests/test_huggingface_download.py"
  "tests/test_runtime_packs.py"
  "tests/test_web_ui.py"
)

mapfile -t CHANGED < <(
  { git diff --name-only; git diff --cached --name-only; } | sort -u
)

for changed in "${CHANGED[@]}"; do
  ok=0
  for allowed in "${ALLOWED[@]}"; do
    [[ "$changed" == "$allowed" ]] && ok=1 && break
  done
  [[ "$ok" -eq 1 ]] || fail "Unexpected tracked change: $changed"
done

echo "✅ Existing tracked changes are expected project work."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP=".backups/${MILESTONE}/${STAMP}"

mkdir -p \
  "$BACKUP/backend/web_ui/static" \
  "$BACKUP/backend" \
  "$BACKUP/tests"

cp -a backend/main.py "$BACKUP/backend/main.py"
cp -a backend/web_ui/static/app.css \
  "$BACKUP/backend/web_ui/static/app.css"
cp -a backend/web_ui/static/app.js \
  "$BACKUP/backend/web_ui/static/app.js"
cp -a tests/test_web_ui.py "$BACKUP/tests/test_web_ui.py"

touch .git/info/exclude
grep -qxF ".backups/" .git/info/exclude \
  || printf '\n.backups/\n' >> .git/info/exclude

echo "✅ Backup: $BACKUP"

echo
echo "🧠 Creating model-aware runtime recommendation backend..."

mkdir -p backend/runtime_selection

cat > backend/runtime_selection/__init__.py <<'PY'
"""Model-aware runtime selection for safe launch gating."""
PY

cat > backend/runtime_selection/models.py <<'PY'
from __future__ import annotations

from pydantic import BaseModel, Field


class RuntimeRecommendationRequest(BaseModel):
    model_id: str | None = None
    model_format: str | None = None
    goal: str = "balanced"


class RuntimeRecommendationPack(BaseModel):
    pack_id: str
    display_name: str
    engine: str
    backend: str
    release_stage: str
    image: str | None = None
    install_mode: str
    compatible: bool
    installable: bool
    installed: bool
    status: str
    installed_size_bytes: int | None = None
    auto_install: bool = False


class RuntimeRecommendation(BaseModel):
    model_id: str | None = None
    model_name: str | None = None
    model_format: str
    goal: str
    action: str
    ready: bool
    install_required: bool
    launch_supported: bool
    pack: RuntimeRecommendationPack | None = None
    reasons: list[str] = Field(default_factory=list)
    warning: str | None = None
    auto_install: bool = False


class RuntimeFormatCatalog(BaseModel):
    formats: dict[str, list[str]]
PY

cat > backend/runtime_selection/service.py <<'PY'
from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.model_registry.service import ModelRegistryService
from backend.runtime_packs.models import RuntimePackView
from backend.runtime_packs.service import RuntimePackService
from backend.runtime_selection.models import (
    RuntimeFormatCatalog,
    RuntimeRecommendation,
    RuntimeRecommendationPack,
    RuntimeRecommendationRequest,
)


class RuntimeSelectionError(RuntimeError):
    pass


_FORMAT_ALIASES = {
    "gguf": "gguf",
    ".gguf": "gguf",
    "safetensor": "safetensors",
    "safetensors": "safetensors",
    ".safetensors": "safetensors",
    "transformer": "transformers",
    "transformers": "transformers",
    "hf": "transformers",
    "mlx": "mlx",
}

_PROVIDER_MATRIX = {
    "gguf": {
        "nvidia": "llamacpp-cuda",
        "amd": "llamacpp-rocm",
        "intel": "llamacpp-intel",
        "apple": "llamacpp-metal-native",
        "cpu": "llamacpp-cpu",
    },
    "safetensors": {
        "nvidia": "vllm-cuda",
        "amd": "vllm-rocm",
        "intel": "vllm-xpu",
        "apple": "vllm-metal-native",
    },
    "transformers": {
        "nvidia": "vllm-cuda",
        "amd": "vllm-rocm",
        "intel": "vllm-xpu",
        "apple": "vllm-metal-native",
    },
}

# Launch adapters that are genuinely production-enabled today.
_LAUNCH_ADAPTERS = {"llamacpp-cuda"}


def normalize_model_format(value: str | None) -> str:
    normalized = str(value or "").strip().lower()
    return _FORMAT_ALIASES.get(normalized, normalized or "unknown")


def detect_model_format(model: Any) -> str:
    for candidate in (
        getattr(model, "file_name", None),
        getattr(model, "path", None),
        getattr(model, "runtime_model_path", None),
    ):
        suffix = Path(str(candidate or "")).suffix.lower()
        if suffix == ".gguf":
            return "gguf"
        if suffix == ".safetensors":
            return "safetensors"

    explicit = normalize_model_format(
        getattr(model, "model_format", None)
        or getattr(model, "format", None)
    )
    return explicit


def _model_name(model: Any) -> str | None:
    for name in ("name", "file_name", "model_id"):
        value = str(getattr(model, name, "") or "").strip()
        if value:
            return value
    return None


def _pack_summary(pack: RuntimePackView) -> RuntimeRecommendationPack:
    return RuntimeRecommendationPack(
        pack_id=pack.pack_id,
        display_name=pack.display_name,
        engine=pack.engine,
        backend=pack.backend,
        release_stage=pack.release_stage,
        image=pack.image,
        install_mode=pack.install_mode,
        compatible=pack.compatible,
        installable=pack.installable,
        installed=pack.installed,
        status=pack.status,
        installed_size_bytes=pack.installed_size_bytes,
        auto_install=False,
    )


class RuntimeSelectionService:
    def __init__(
        self,
        *,
        runtime_packs: RuntimePackService | None = None,
        models: ModelRegistryService | None = None,
    ) -> None:
        self._runtime_packs = runtime_packs or RuntimePackService()
        self._models = models or ModelRegistryService()

    def formats(self) -> RuntimeFormatCatalog:
        return RuntimeFormatCatalog(
            formats={
                "gguf": [
                    "llama.cpp CUDA",
                    "llama.cpp ROCm",
                    "llama.cpp Intel SYCL",
                    "llama.cpp CPU",
                    "llama.cpp Metal Worker",
                ],
                "safetensors": [
                    "vLLM CUDA",
                    "vLLM ROCm",
                    "vLLM Intel XPU",
                    "vLLM Metal Worker",
                ],
                "transformers": [
                    "vLLM CUDA",
                    "vLLM ROCm",
                    "vLLM Intel XPU",
                    "vLLM Metal Worker",
                ],
            }
        )

    def recommend(
        self,
        request: RuntimeRecommendationRequest,
    ) -> RuntimeRecommendation:
        model_id = str(request.model_id or "").strip() or None
        model = self._models.require_model(model_id) if model_id else None

        model_format = (
            detect_model_format(model)
            if model is not None
            else normalize_model_format(request.model_format)
        )

        reasons: list[str] = []
        if model is not None:
            reasons.append(
                "Model format was detected from the registered model file."
            )

        if model_format == "unknown":
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="unknown_model_format",
                ready=False,
                install_required=False,
                launch_supported=False,
                reasons=reasons + [
                    "The model format could not be mapped to a provider."
                ],
                warning=(
                    "Choose a supported GGUF, Safetensors, "
                    "or Transformers model."
                ),
                auto_install=False,
            )

        catalog = self._runtime_packs.list_packs()
        vendors = list(catalog.host.vendors) or ["cpu"]
        matrix = _PROVIDER_MATRIX.get(model_format, {})

        pack_id = None
        selected_vendor = None
        for vendor in ("nvidia", "amd", "intel", "apple", "cpu"):
            if vendor in vendors and vendor in matrix:
                pack_id = matrix[vendor]
                selected_vendor = vendor
                break

        if pack_id is None:
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="no_compatible_provider",
                ready=False,
                install_required=False,
                launch_supported=False,
                reasons=reasons + [
                    "No provider matches this model format and host."
                ],
                warning="This model cannot run on the detected host yet.",
                auto_install=False,
            )

        pack = next(
            (item for item in catalog.packs if item.pack_id == pack_id),
            None,
        )
        if pack is None:
            raise RuntimeSelectionError(
                "The selected runtime pack is missing from the catalog."
            )

        reasons.extend(
            [
                f"{model_format.upper()} maps to {pack.engine}.",
                f"{selected_vendor.upper()} hardware was detected.",
                f"{pack.display_name} is the best matching pack.",
            ]
        )

        launch_supported = pack.pack_id in _LAUNCH_ADAPTERS

        if not pack.compatible:
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="incompatible",
                ready=False,
                install_required=False,
                launch_supported=launch_supported,
                pack=_pack_summary(pack),
                reasons=reasons + [pack.compatibility_reason],
                warning="The matching runtime is incompatible with this host.",
                auto_install=False,
            )

        if not launch_supported:
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="provider_adapter_required",
                ready=False,
                install_required=False,
                launch_supported=False,
                pack=_pack_summary(pack),
                reasons=reasons + [
                    "The pack is known, but its launch adapter "
                    "is not production-enabled yet."
                ],
                warning=(
                    f"{pack.display_name} is staged, but orchestrated "
                    "launch is not enabled in this milestone."
                ),
                auto_install=False,
            )

        if not pack.installed:
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="install_required",
                ready=False,
                install_required=True,
                launch_supported=True,
                pack=_pack_summary(pack),
                reasons=reasons + ["The required runtime is not installed."],
                warning=(
                    "Installation requires a separate explicit confirmation. "
                    "Nothing is pulled automatically."
                ),
                auto_install=False,
            )

        return RuntimeRecommendation(
            model_id=model_id,
            model_name=_model_name(model),
            model_format=model_format,
            goal=request.goal,
            action="ready",
            ready=True,
            install_required=False,
            launch_supported=True,
            pack=_pack_summary(pack),
            reasons=reasons + ["The required runtime is installed and ready."],
            auto_install=False,
        )
PY

cat > backend/runtime_selection/router.py <<'PY'
from __future__ import annotations

from fastapi import APIRouter, HTTPException, status

from backend.model_registry.service import ModelNotFoundError
from backend.runtime_selection.models import (
    RuntimeFormatCatalog,
    RuntimeRecommendation,
    RuntimeRecommendationRequest,
)
from backend.runtime_selection.service import (
    RuntimeSelectionError,
    RuntimeSelectionService,
)


router = APIRouter(
    prefix="/api/v1/runtime-selection",
    tags=["Runtime-Aware Launch"],
)
_service = RuntimeSelectionService()


@router.get("/formats", response_model=RuntimeFormatCatalog)
def runtime_formats() -> RuntimeFormatCatalog:
    return _service.formats()


@router.post("/recommend", response_model=RuntimeRecommendation)
def recommend_runtime(
    request: RuntimeRecommendationRequest,
) -> RuntimeRecommendation:
    try:
        return _service.recommend(request)
    except ModelNotFoundError as error:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=str(error),
        ) from error
    except RuntimeSelectionError as error:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=str(error),
        ) from error
PY

.venv/bin/python - <<'PY'
from pathlib import Path

path = Path("backend/main.py")
text = path.read_text(encoding="utf-8")

import_line = (
    "from backend.runtime_selection.router "
    "import router as runtime_selection_router\n"
)
if import_line not in text:
    anchor = (
        "from backend.runtime_packs.router "
        "import router as runtime_packs_router\n"
    )
    if anchor not in text:
        raise SystemExit("Runtime Packs import anchor not found.")
    text = text.replace(anchor, anchor + import_line, 1)

include_line = "app.include_router(runtime_selection_router)\n"
if include_line not in text:
    anchor = "app.include_router(runtime_packs_router)\n"
    if anchor not in text:
        raise SystemExit("Runtime Packs include anchor not found.")
    text = text.replace(anchor, anchor + include_line, 1)

path.write_text(text, encoding="utf-8")
PY

echo "✅ Runtime recommendation API registered."
echo "✅ No runtime was installed."

echo
echo "🎨 Adding runtime requirement cards..."

cat >> backend/web_ui/static/app.css <<'CSS'

/* RUNTIME_AWARE_LAUNCH_V7_2 START */

.runtime-recommendation-card {
    display: grid;
    grid-template-columns: auto minmax(0, 1fr) auto;
    align-items: center;
    gap: 12px;
    overflow: hidden;
    border: 1px solid var(--border);
    border-radius: 14px;
    background:
        linear-gradient(
            145deg,
            rgba(255, 255, 255, 0.035),
            rgba(255, 255, 255, 0.012)
        );
    padding: 12px 13px;
}

.runtime-recommendation-card.ready {
    border-color: rgba(72, 211, 158, 0.25);
    background:
        linear-gradient(
            145deg,
            rgba(72, 211, 158, 0.075),
            rgba(255, 255, 255, 0.012)
        );
}

.runtime-recommendation-card.install-required {
    border-color: rgba(255, 190, 72, 0.28);
    background:
        linear-gradient(
            145deg,
            rgba(255, 190, 72, 0.07),
            rgba(255, 255, 255, 0.012)
        );
}

.runtime-recommendation-card.blocked {
    border-color: rgba(255, 104, 126, 0.22);
}

.runtime-recommendation-symbol {
    display: grid;
    width: 39px;
    height: 39px;
    place-items: center;
    border: 1px solid rgba(137, 146, 255, 0.25);
    border-radius: 12px;
    background: rgba(137, 146, 255, 0.09);
    color: var(--accent-hover);
    font-size: 9px;
    font-weight: 850;
}

.runtime-recommendation-copy {
    display: flex;
    min-width: 0;
    flex-direction: column;
}

.runtime-recommendation-copy > span {
    color: var(--dim);
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.095em;
    text-transform: uppercase;
}

.runtime-recommendation-copy strong {
    margin-top: 3px;
    color: var(--text);
    font-size: 13px;
}

.runtime-recommendation-copy small {
    margin-top: 3px;
    color: var(--muted);
    font-size: 10px;
    line-height: 1.45;
}

.runtime-recommendation-status {
    display: inline-flex;
    min-height: 27px;
    align-items: center;
    border: 1px solid rgba(255, 255, 255, 0.09);
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.035);
    padding: 5px 9px;
    color: var(--muted);
    font-size: 9px;
    font-weight: 800;
    white-space: nowrap;
}

.runtime-recommendation-card.ready
.runtime-recommendation-status {
    color: var(--success);
}

.runtime-recommendation-action {
    min-height: 34px;
    border-radius: 10px;
    padding: 7px 11px;
    font-size: 10px;
}

.runtime-recommendation-progress {
    grid-column: 2 / -1;
    overflow: hidden;
    height: 4px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.06);
}

.runtime-recommendation-progress > span {
    display: block;
    width: var(--runtime-progress, 0%);
    height: 100%;
    border-radius: inherit;
    background: linear-gradient(90deg, #ffbd4a, #8d91ff);
    transition: width 180ms ease;
}

#chat-runtime-recommendation {
    width: 100%;
    margin: 10px 0 2px;
}

.model-command-confirm #chat-runtime-recommendation {
    grid-column: 1 / -1;
}

#launch-runtime-recommendation {
    margin: 0 0 16px;
}

.runtime-aware-launch-section {
    padding: 0 clamp(16px, 2vw, 24px);
}

@media (max-width: 760px) {
    .runtime-recommendation-card {
        grid-template-columns: auto minmax(0, 1fr);
    }

    .runtime-recommendation-status,
    .runtime-recommendation-action,
    .runtime-recommendation-progress {
        grid-column: 1 / -1;
    }

    .runtime-recommendation-action {
        width: 100%;
    }
}

/* RUNTIME_AWARE_LAUNCH_V7_2 END */
CSS

cat >> backend/web_ui/static/app.js <<'JS'

/* RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER START */

const v72RuntimeState = {
    cache: new Map(),
    pending: null,
    task: null,
    bypassChat: false,
    bypassForm: false,
};

function v72EnsurePanels() {
    if (!byId("chat-runtime-recommendation")) {
        const panel = document.createElement("div");
        panel.id = "chat-runtime-recommendation";
        panel.hidden = true;

        const button = byId("chat-model-auto-launch");
        const actions = button?.parentElement;
        if (actions?.parentElement) {
            actions.parentElement.insertBefore(panel, actions);
        }
    }

    if (!byId("launch-runtime-recommendation")) {
        const panel = document.createElement("div");
        panel.id = "launch-runtime-recommendation";
        panel.className = "runtime-aware-launch-section";
        panel.hidden = true;

        const section = byId("launch-model")?.closest(".form-section");
        section?.insertAdjacentElement("afterend", panel);
    }
}

function v72Goal() {
    return (
        state.launch?.goal
        || document.querySelector("[data-goal].active")?.dataset.goal
        || "balanced"
    );
}

function v72Key(modelId, goal) {
    return `${modelId || ""}:${goal || "balanced"}`;
}

async function v72Recommend(modelId, goal, force = false) {
    if (!modelId) return null;

    const key = v72Key(modelId, goal);
    if (!force && v72RuntimeState.cache.has(key)) {
        return v72RuntimeState.cache.get(key);
    }

    const value = await fetchJson(
        "/api/v1/runtime-selection/recommend",
        {
            method: "POST",
            body: JSON.stringify({
                model_id: modelId,
                goal,
            }),
        },
        20000,
    );

    v72RuntimeState.cache.set(key, value);
    return value;
}

function v72Status(value) {
    return {
        ready: "Ready",
        install_required: "Install required",
        provider_adapter_required: "Provider staged",
        incompatible: "Incompatible",
        no_compatible_provider: "No provider",
        unknown_model_format: "Unknown format",
    }[value?.action] || "Unavailable";
}

function v72Description(value) {
    if (value?.ready) {
        return (
            `${String(value.model_format || "").toUpperCase()} · `
            + "Installed and launch-ready"
        );
    }
    if (value?.install_required) {
        return (
            "Separate confirmation required. "
            + "Nothing downloads automatically."
        );
    }
    return (
        value?.warning
        || value?.reasons?.at(-1)
        || "Runtime is not ready."
    );
}

function v72Markup(value) {
    if (!value) {
        return `
            <div class="runtime-recommendation-card">
                <span class="runtime-recommendation-symbol">RT</span>
                <span class="runtime-recommendation-copy">
                    <span>Runtime selection</span>
                    <strong>Checking requirements…</strong>
                    <small>Matching the model to this host.</small>
                </span>
                <span class="runtime-recommendation-status">Checking</span>
            </div>
        `;
    }

    const pack = value.pack;
    const className = (
        value.ready
            ? "ready"
            : value.install_required
                ? "install-required"
                : "blocked"
    );

    const task = v72RuntimeState.task;
    const installing = Boolean(
        task
        && task.pack_id === pack?.pack_id
        && ["queued", "pulling"].includes(
            String(task.status || "").toLowerCase(),
        )
    );

    const action = (
        value.install_required
        && pack?.installable
        && !installing
            ? `
                <button
                    class="button primary runtime-recommendation-action"
                    data-v72-install-pack="${escapeHtml(pack.pack_id)}"
                    type="button"
                >
                    Install ${escapeHtml(pack.display_name)}
                </button>
            `
            : `
                <span class="runtime-recommendation-status">
                    ${escapeHtml(installing ? "Installing" : v72Status(value))}
                </span>
            `
    );

    const progress = installing
        ? `
            <div class="runtime-recommendation-progress">
                <span style="--runtime-progress:${
                    Math.max(
                        0,
                        Math.min(
                            100,
                            Number(task.progress_percent || 0),
                        ),
                    )
                }%"></span>
            </div>
        `
        : "";

    return `
        <div class="runtime-recommendation-card ${className}">
            <span class="runtime-recommendation-symbol">
                ${escapeHtml(
                    String(pack?.backend || value.model_format || "RT")
                        .slice(0, 3)
                        .toUpperCase(),
                )}
            </span>
            <span class="runtime-recommendation-copy">
                <span>Selected runtime</span>
                <strong>
                    ${escapeHtml(pack?.display_name || "No compatible runtime")}
                </strong>
                <small>${escapeHtml(v72Description(value))}</small>
            </span>
            ${action}
            ${progress}
        </div>
    `;
}

function v72Render(targetId, value) {
    const target = byId(targetId);
    if (!target) return;
    target.hidden = false;
    target.innerHTML = v72Markup(value);
}

async function v72RefreshChat(force = false) {
    v72EnsurePanels();
    const modelId = v6UiState.selectedRegistryId;

    if (!modelId) {
        const target = byId("chat-runtime-recommendation");
        if (target) target.hidden = true;
        return null;
    }

    v72Render("chat-runtime-recommendation", null);
    try {
        const value = await v72Recommend(modelId, "balanced", force);
        if (modelId === v6UiState.selectedRegistryId) {
            v72Render("chat-runtime-recommendation", value);
        }
        return value;
    } catch (error) {
        showToast("Runtime check failed", error.message, "error");
        return null;
    }
}

async function v72RefreshLaunch(force = false) {
    v72EnsurePanels();
    const modelId = byId("launch-model")?.value;

    if (!modelId) {
        const target = byId("launch-runtime-recommendation");
        if (target) target.hidden = true;
        return null;
    }

    v72Render("launch-runtime-recommendation", null);
    try {
        const value = await v72Recommend(modelId, v72Goal(), force);
        if (modelId === byId("launch-model")?.value) {
            v72Render("launch-runtime-recommendation", value);
        }
        return value;
    } catch (error) {
        showToast("Runtime check failed", error.message, "error");
        return null;
    }
}

function v72Blocked(value) {
    if (value?.install_required) {
        return (
            `${value.pack?.display_name || "The required runtime"} `
            + "must be installed explicitly first."
        );
    }
    return value?.warning || "This launch provider is not ready yet.";
}

async function v72GateChat(event) {
    if (v72RuntimeState.bypassChat) {
        v72RuntimeState.bypassChat = false;
        return;
    }

    const modelId = v6UiState.selectedRegistryId;
    if (!modelId) return;

    event.preventDefault();
    event.stopImmediatePropagation();

    const value = await v72RefreshChat(true);
    if (value?.ready && value.launch_supported) {
        v72RuntimeState.bypassChat = true;
        byId("chat-model-auto-launch").click();
        return;
    }

    v72RuntimeState.pending = {type: "chat", modelId};
    showToast(
        value?.install_required
            ? "Runtime installation required"
            : "Launch provider unavailable",
        v72Blocked(value),
        value?.install_required ? "warning" : "error",
    );
}

async function v72GateForm(event) {
    if (v72RuntimeState.bypassForm) {
        v72RuntimeState.bypassForm = false;
        return;
    }

    const modelId = byId("launch-model")?.value;
    if (!modelId) return;

    event.preventDefault();
    event.stopImmediatePropagation();

    const value = await v72RefreshLaunch(true);
    if (value?.ready && value.launch_supported) {
        v72RuntimeState.bypassForm = true;
        byId("launch-form").requestSubmit();
        return;
    }

    v72RuntimeState.pending = {type: "launch", modelId};
    showToast(
        value?.install_required
            ? "Runtime installation required"
            : "Launch provider unavailable",
        v72Blocked(value),
        value?.install_required ? "warning" : "error",
    );
}

async function v72Install(packId) {
    const accepted = window.confirm(
        `Install ${packId}?\n\n`
        + "Only this isolated runtime pack will be pulled. "
        + "No other accelerator stack will be installed.",
    );
    if (!accepted) return;

    try {
        let task = await fetchJson(
            `/api/v1/runtime-packs/${encodeURIComponent(packId)}/install`,
            {method: "POST", body: JSON.stringify({})},
            20000,
        );

        v72RuntimeState.task = task;
        showToast(
            "Runtime installation started",
            "The selected isolated runtime image is being pulled.",
        );

        while (true) {
            task = await fetchJson(
                `/api/v1/runtime-packs/tasks/${
                    encodeURIComponent(task.task_id)
                }`,
                {},
                20000,
            );
            v72RuntimeState.task = task;

            await v72RefreshChat(true);
            await v72RefreshLaunch(true);

            const status = String(task.status || "").toLowerCase();
            if (["completed", "error", "cancelled", "interrupted"].includes(status)) {
                break;
            }

            await new Promise(
                (resolve) => window.setTimeout(resolve, 850),
            );
        }

        if (String(task.status).toLowerCase() !== "completed") {
            throw new Error(
                task.error || task.message || "Runtime installation failed.",
            );
        }

        v72RuntimeState.cache.clear();
        v72RuntimeState.task = null;

        const chatValue = await v72RefreshChat(true);
        const launchValue = await v72RefreshLaunch(true);

        showToast("Runtime ready", `${packId} was installed successfully.`);

        const pending = v72RuntimeState.pending;
        v72RuntimeState.pending = null;

        if (
            pending?.type === "chat"
            && pending.modelId === v6UiState.selectedRegistryId
            && chatValue?.ready
        ) {
            v72RuntimeState.bypassChat = true;
            byId("chat-model-auto-launch").click();
        }

        if (
            pending?.type === "launch"
            && pending.modelId === byId("launch-model")?.value
            && launchValue?.ready
        ) {
            v72RuntimeState.bypassForm = true;
            byId("launch-form").requestSubmit();
        }
    } catch (error) {
        v72RuntimeState.task = null;
        showToast("Runtime installation failed", error.message, "error");
        await v72RefreshChat(true);
        await v72RefreshLaunch(true);
    }
}

const v72ModelRenderBase = v6RenderModelCommand;
v6RenderModelCommand = function v6RenderModelCommandV72() {
    v72ModelRenderBase();
    window.setTimeout(() => v72RefreshChat(), 0);
};

const v72LaunchRenderBase = renderLaunchControls;
renderLaunchControls = function renderLaunchControlsV72() {
    v72LaunchRenderBase();
    window.setTimeout(() => v72RefreshLaunch(), 0);
};

document.addEventListener("click", (event) => {
    if (event.target.closest("[data-v6-registry-model]")) {
        window.setTimeout(() => v72RefreshChat(), 0);
    }

    const install = event.target.closest("[data-v72-install-pack]");
    if (install) {
        event.preventDefault();
        event.stopPropagation();
        v72Install(install.dataset.v72InstallPack);
    }
});

byId("chat-model-auto-launch")
    .addEventListener("click", v72GateChat, true);

byId("launch-form")
    .addEventListener("submit", v72GateForm, true);

byId("launch-model")
    .addEventListener("change", () => v72RefreshLaunch(true));

document.querySelectorAll("[data-goal]").forEach(
    (button) => button.addEventListener(
        "click",
        () => window.setTimeout(() => v72RefreshLaunch(true), 0),
    ),
);

window.setTimeout(() => {
    v72EnsurePanels();
    v72RefreshChat();
    v72RefreshLaunch();
}, 0);

/* RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER END */
JS

echo "✅ Chat and Advanced Launch now show runtime requirements."
echo "✅ Missing runtimes require an explicit Install click."
echo "✅ Unsupported providers are blocked honestly."
echo "✅ Successful explicit installation can resume a pending launch."

echo
echo "🧪 Adding tests..."

cat > tests/test_runtime_selection.py <<'PY'
from __future__ import annotations

from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.runtime_packs.models import (
    RuntimeHostProfile,
    RuntimePackListResponse,
    RuntimePackView,
)
from backend.runtime_selection.models import RuntimeRecommendationRequest
from backend.runtime_selection.router import router
from backend.runtime_selection.service import (
    RuntimeSelectionService,
    detect_model_format,
)


@dataclass
class FakeModel:
    model_id: str
    name: str
    file_name: str
    path: str


class FakeModels:
    def __init__(self, item: FakeModel) -> None:
        self.item = item

    def require_model(self, model_id: str) -> FakeModel:
        assert model_id == self.item.model_id
        return self.item


class FakePacks:
    def __init__(
        self,
        vendor: str,
        pack_id: str,
        installed: bool,
    ) -> None:
        self.vendor = vendor
        self.pack_id = pack_id
        self.installed = installed

    def list_packs(self) -> RuntimePackListResponse:
        engine = "llama.cpp" if self.pack_id.startswith("llamacpp") else "vllm"
        pack = RuntimePackView(
            pack_id=self.pack_id,
            display_name=self.pack_id,
            engine=engine,
            backend=self.pack_id.rsplit("-", 1)[-1],
            description="test",
            image="example/runtime:test",
            install_mode="docker_image",
            release_stage="stable",
            supported_model_formats=["gguf", "safetensors", "transformers"],
            supported_vendors=[self.vendor],
            supported_platforms=["linux"],
            supported_architectures=["amd64"],
            required_devices=[],
            compatible=True,
            compatibility_reason="Compatible.",
            recommended=True,
            recommendation_reason="test",
            installable=True,
            installed=self.installed,
            installed_size_bytes=1024 if self.installed else None,
            image_id="sha256:test" if self.installed else None,
            status="ready" if self.installed else "not_installed",
            auto_install=False,
        )
        return RuntimePackListResponse(
            host=RuntimeHostProfile(
                host_platform="linux",
                operating_system="linux",
                architecture="amd64",
                vendors=[self.vendor],
                accelerators=[],
                docker_available=True,
                docker_operating_system="linux",
                docker_architecture="amd64",
                platform_source="test",
            ),
            packs=[pack],
        )


def fake_model(suffix: str) -> FakeModel:
    return FakeModel(
        model_id="mdl_test",
        name="Test model",
        file_name=f"model{suffix}",
        path=f"/models/model{suffix}",
    )


def test_detects_gguf() -> None:
    assert detect_model_format(fake_model(".gguf")) == "gguf"


def test_installed_cuda_gguf_is_ready() -> None:
    service = RuntimeSelectionService(
        runtime_packs=FakePacks("nvidia", "llamacpp-cuda", True),
        models=FakeModels(fake_model(".gguf")),
    )
    value = service.recommend(
        RuntimeRecommendationRequest(model_id="mdl_test")
    )
    assert value.ready is True
    assert value.action == "ready"
    assert value.pack.pack_id == "llamacpp-cuda"
    assert value.launch_supported is True
    assert value.auto_install is False


def test_missing_cuda_requires_explicit_install() -> None:
    service = RuntimeSelectionService(
        runtime_packs=FakePacks("nvidia", "llamacpp-cuda", False),
        models=FakeModels(fake_model(".gguf")),
    )
    value = service.recommend(
        RuntimeRecommendationRequest(model_id="mdl_test")
    )
    assert value.install_required is True
    assert value.action == "install_required"
    assert value.auto_install is False


def test_vllm_is_staged_not_falsely_launchable() -> None:
    service = RuntimeSelectionService(
        runtime_packs=FakePacks("nvidia", "vllm-cuda", False),
        models=FakeModels(fake_model(".safetensors")),
    )
    value = service.recommend(
        RuntimeRecommendationRequest(model_id="mdl_test")
    )
    assert value.pack.pack_id == "vllm-cuda"
    assert value.action == "provider_adapter_required"
    assert value.launch_supported is False
    assert value.install_required is False


def test_formats_route() -> None:
    app = FastAPI()
    app.include_router(router)
    response = TestClient(app).get("/api/v1/runtime-selection/formats")
    assert response.status_code == 200
    assert "gguf" in response.json()["formats"]
PY

cat >> tests/test_web_ui.py <<'PY'


def test_runtime_aware_launch_v7_2_ui() -> None:
    test_client = client()

    css = test_client.get("/ui/assets/app.css")
    javascript = test_client.get("/ui/assets/app.js")

    assert css.status_code == 200
    assert javascript.status_code == 200

    assert "RUNTIME_AWARE_LAUNCH_V7_2" in css.text
    assert ".runtime-recommendation-card" in css.text

    assert (
        "RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER"
        in javascript.text
    )
    assert (
        "/api/v1/runtime-selection/recommend"
        in javascript.text
    )
    assert "data-v72-install-pack" in javascript.text
    assert "MutationObserver" not in javascript.text
PY

echo "✅ Tests added."

echo
echo "🔍 Validating source..."

.venv/bin/python -m py_compile \
  backend/runtime_selection/models.py \
  backend/runtime_selection/service.py \
  backend/runtime_selection/router.py \
  backend/main.py

if command -v node >/dev/null 2>&1; then
  node --check backend/web_ui/static/app.js
fi

grep -Fq "RUNTIME_AWARE_LAUNCH_V7_2" \
  backend/web_ui/static/app.css \
  || fail "V7.2 CSS marker missing."

grep -Fq "RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER" \
  backend/web_ui/static/app.js \
  || fail "V7.2 JavaScript marker missing."

grep -Fq "runtime_selection_router" backend/main.py \
  || fail "Runtime selection router missing."

if grep -Fq "MutationObserver" backend/web_ui/static/app.js; then
  fail "MutationObserver exists after update."
fi

echo "✅ Source validation passed."

echo
echo "🧪 Running focused tests..."

.venv/bin/python -m pytest -q \
  tests/test_runtime_selection.py \
  tests/test_runtime_packs.py \
  tests/test_planner_launch.py \
  tests/test_web_ui.py \
  tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."

.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."

docker compose config >/dev/null
echo "✅ Compose configuration valid."

cat > "$BACKUP/rollback_runtime_aware_launch_v7_2.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp -a "$BACKUP/backend/main.py" backend/main.py
cp -a "$BACKUP/backend/web_ui/static/app.css" \
  backend/web_ui/static/app.css
cp -a "$BACKUP/backend/web_ui/static/app.js" \
  backend/web_ui/static/app.js
cp -a "$BACKUP/tests/test_web_ui.py" tests/test_web_ui.py

rm -rf backend/runtime_selection
rm -f tests/test_runtime_selection.py

.venv/bin/python -m pytest -q
docker compose config >/dev/null
docker compose build control-plane
docker compose up -d --no-deps --force-recreate control-plane

echo "✅ Runtime-Aware Launch V7.2 rolled back."
ROLLBACK

chmod +x "$BACKUP/rollback_runtime_aware_launch_v7_2.sh"

echo
echo "🏗️ Baking Runtime-Aware Launch V7.2 into Docker..."
echo "   No runtime image will be pulled."
echo "   Existing inference containers remain untouched."

docker compose build control-plane
docker image tag "$LOCAL_IMAGE" "$PREVIEW_IMAGE"

echo "✅ Preview image tagged:"
echo "   $PREVIEW_IMAGE"

echo
echo "♻️ Recreating only mgai-control-plane..."

docker compose up -d --no-deps --force-recreate control-plane

echo
echo "❤️ Waiting for control-plane health..."

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

for attempt in $(seq 1 60); do
  if curl -fsS \
    -o "$TMP/health.json" \
    http://127.0.0.1:8000/health \
    2>/dev/null; then
    break
  fi

  if [[ "$attempt" -eq 60 ]]; then
    docker compose logs --tail=180 control-plane
    fail "Control plane did not become healthy."
  fi

  sleep 1
done

cat "$TMP/health.json"
echo

echo
echo "🔎 Validating baked API and UI..."

curl -fsS -o "$TMP/openapi.json" \
  http://127.0.0.1:8000/openapi.json

curl -fsS -o "$TMP/models.json" \
  http://127.0.0.1:8000/api/v1/models

curl -fsS -o "$TMP/app.css" \
  http://127.0.0.1:8000/ui/assets/app.css

curl -fsS -o "$TMP/app.js" \
  http://127.0.0.1:8000/ui/assets/app.js

grep -Fq '/api/v1/runtime-selection/recommend' \
  "$TMP/openapi.json" \
  || fail "Runtime recommendation API missing."

grep -Fq "RUNTIME_AWARE_LAUNCH_V7_2" \
  "$TMP/app.css" \
  || fail "Baked V7.2 CSS missing."

grep -Fq "RUNTIME_AWARE_LAUNCH_V7_2_CONTROLLER" \
  "$TMP/app.js" \
  || fail "Baked V7.2 JavaScript missing."

MODEL_ID="$(
  .venv/bin/python - "$TMP/models.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
models = payload.get("models", [])
available = [
    item for item in models
    if item.get("status") == "available"
    and str(item.get("file_name", "")).lower().endswith(".gguf")
]
print(available[0]["model_id"] if available else "")
PY
)"

if [[ -n "$MODEL_ID" ]]; then
  curl -fsS \
    -o "$TMP/recommendation.json" \
    -H 'content-type: application/json' \
    -d "{\"model_id\":\"$MODEL_ID\",\"goal\":\"balanced\"}" \
    http://127.0.0.1:8000/api/v1/runtime-selection/recommend

  .venv/bin/python - "$TMP/recommendation.json" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
assert payload["model_format"] == "gguf"
assert payload["auto_install"] is False
assert payload["pack"]["pack_id"] == "llamacpp-cuda"
assert payload["launch_supported"] is True

print()
print("Live recommendation:")
print(json.dumps(payload, indent=2))
PY
else
  echo "⚠️ No available GGUF model found for live recommendation validation."
fi

[[ "$(sha256sum backend/web_ui/static/app.css | awk '{print $1}')" \
  == "$(sha256sum "$TMP/app.css" | awk '{print $1}')" ]] \
  || fail "Served CSS differs from source."

[[ "$(sha256sum backend/web_ui/static/app.js | awk '{print $1}')" \
  == "$(sha256sum "$TMP/app.js" | awk '{print $1}')" ]] \
  || fail "Served JavaScript differs from source."

echo "✅ Baked assets exactly match source."
echo "✅ Runtime recommendations never auto-install."

echo
echo "🪶 Confirming appliance remains Torch-free..."

docker exec "$CONTAINER" \
  python -c \
  'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "======================================================"
echo " ✅ RUNTIME-AWARE LAUNCH V7.2 IS LIVE"
echo "======================================================"
echo
echo "Production behavior:"
echo "  • Model format chooses the correct runtime family"
echo "  • Hardware chooses CUDA, ROCm, XPU, Metal, or CPU"
echo "  • Chat and Launch show the runtime decision"
echo "  • Missing packs require a separate explicit Install click"
echo "  • Only the selected pack is pulled"
echo "  • Pending launch can resume after explicit installation"
echo "  • Staged providers remain blocked until adapters exist"
echo "  • No runtime was downloaded by this installer"
echo "  • auto_install=false remains enforced"
echo
echo "Production launch adapter today:"
echo "  • llama.cpp CUDA"
echo
echo "Rollback:"
echo "  $BACKUP/rollback_runtime_aware_launch_v7_2.sh"
echo
echo "No inference runtime container was stopped."
echo "No Git commit or release tag was created."
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#chat"
echo "  http://127.0.0.1:8000/ui/#launch"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
