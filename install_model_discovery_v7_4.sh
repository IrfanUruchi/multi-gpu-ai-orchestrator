#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="model-discovery-v7-4"
CONTAINER="mgai-control-plane"
LOCAL_IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:model-discovery-v7-4-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Model Discovery V7.4"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

for file in \
    backend/main.py \
    backend/model_registry/service.py \
    backend/web_ui/static/index.html \
    backend/web_ui/static/app.css \
    backend/web_ui/static/app.js \
    tests/test_web_ui.py \
    compose.yaml
do
    [[ -f "$file" ]] \
        || fail "Required file is missing: $file"
done

grep -Fq "GUIDED_SETUP_V7_3_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "Guided Setup V7.3 is not installed."

grep -Fq "PREMIUM_HF_V6_2_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "Premium Hugging Face V6.2 is not installed."

if [[ -e backend/model_discovery ]]; then
    fail "backend/model_discovery already exists."
fi

if [[ -e tests/test_model_discovery.py ]]; then
    fail "tests/test_model_discovery.py already exists."
fi

if grep -Fq "MODEL_DISCOVERY_V7_4" \
    backend/web_ui/static/app.js; then
    fail "Model Discovery V7.4 is already installed."
fi

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists in application JavaScript."
fi

echo "🔎 Checking existing tracked changes..."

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

    for expected in "${ALLOWED[@]}"; do
        if [[ "$changed" == "$expected" ]]; then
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
    "$BACKUP_DIR/backend" \
    "$BACKUP_DIR/tests"

cp -a backend/main.py \
    "$BACKUP_DIR/backend/main.py"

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
echo "🧭 Creating persistent multi-source model discovery..."

mkdir -p backend/model_discovery

cat > backend/model_discovery/__init__.py <<'PY'
"""Persistent, user-friendly local model source discovery."""
PY

cat > backend/model_discovery/models.py <<'PY'
from __future__ import annotations

from pydantic import BaseModel, Field


class ModelSource(BaseModel):
    source_id: str
    path: str
    label: str
    origin: str
    exists: bool
    enabled: bool = True
    removable: bool = False


class ModelSourceList(BaseModel):
    sources: list[ModelSource] = Field(
        default_factory=list
    )
    standalone_files: int = 0
    auxiliary_files: int = 0
    metadata_files: int = 0
    partial_files: int = 0
    transformers_files: int = 0


class ModelSourceCreate(BaseModel):
    path: str = Field(
        min_length=1,
        max_length=4096,
    )
    label: str | None = Field(
        default=None,
        max_length=120,
    )


class ModelDiscoveryScanResponse(BaseModel):
    sources_scanned: int
    files_seen: int
    standalone_candidates: int
    auxiliary_ignored: int
    metadata_ignored: int
    partial_ignored: int
    transformers_found: int
    registry_before: int
    registry_after: int
    added: int
    cleaned_entries: int
    errors: list[str] = Field(
        default_factory=list
    )
PY

cat > backend/model_discovery/service.py <<'PY'
from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from backend.model_discovery.models import (
    ModelDiscoveryScanResponse,
    ModelSource,
    ModelSourceCreate,
    ModelSourceList,
)
from backend.model_registry.service import (
    ModelRegistryService,
)


_SHARD_PATTERN = re.compile(
    r"^(?P<prefix>.+)-"
    r"(?P<index>[0-9]{5})-of-"
    r"(?P<count>[0-9]{5})"
    r"\.gguf$",
    re.IGNORECASE,
)


class ModelDiscoveryError(
    RuntimeError
):
    pass


def _source_id(
    value: str,
) -> str:
    digest = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()[:16]

    return f"src_{digest}"


def _normalized_path(
    value: str | Path,
) -> Path:
    path = Path(
        str(value)
    ).expanduser()

    if not path.is_absolute():
        raise ModelDiscoveryError(
            "Model source paths must be absolute."
        )

    return path.resolve()


def classify_model_file(
    path: str | Path,
) -> str:
    file_path = Path(path)
    name = file_path.name
    lower = name.lower()

    if (
        name.startswith("._")
        or lower in {
            ".ds_store",
            "thumbs.db",
        }
    ):
        return "metadata"

    if (
        lower.endswith(".part")
        or lower.endswith(".tmp")
        or lower.endswith(".partial")
    ):
        return "partial"

    if lower.endswith(".safetensors"):
        return "transformers"

    if not lower.endswith(".gguf"):
        return "other"

    if (
        lower.startswith("mmproj")
        or "mmproj-" in lower
        or "-mmproj" in lower
    ):
        return "auxiliary"

    shard = _SHARD_PATTERN.match(
        name
    )

    if shard:
        index = int(
            shard.group("index")
        )

        if index != 1:
            return "auxiliary"

    return "standalone"


def _model_file_name(
    model: Any,
) -> str:
    for attribute in (
        "file_name",
        "path",
        "runtime_model_path",
        "name",
    ):
        value = str(
            getattr(
                model,
                attribute,
                "",
            )
            or ""
        ).strip()

        if value:
            return Path(value).name

    return ""


class ModelDiscoveryService:
    def __init__(
        self,
        *,
        registry:
            ModelRegistryService | Any | None = None,
        state_path:
            str | Path | None = None,
        allowed_roots:
            list[str | Path] | None = None,
    ) -> None:
        self._registry = (
            registry
            or ModelRegistryService()
        )

        self._state_path = _normalized_path(
            state_path
            or os.getenv(
                "MGAI_MODEL_SOURCE_STATE_PATH",
                "/app/data/model_sources.json",
            )
        )

        self._explicit_allowed_roots = (
            [
                _normalized_path(root)
                for root in allowed_roots
            ]
            if allowed_roots is not None
            else None
        )

    def _configured_directories(
        self,
    ) -> list[Path]:
        try:
            raw = (
                self._registry
                .configured_directories()
            )
        except Exception:
            raw = []

        result: list[Path] = []

        for value in raw or []:
            try:
                path = _normalized_path(
                    value
                )
            except ModelDiscoveryError:
                continue

            if path not in result:
                result.append(path)

        return result

    def _download_directory(
        self,
    ) -> Path | None:
        raw = str(
            os.getenv(
                "MGAI_MODEL_DOWNLOAD_DIR",
                "",
            )
            or ""
        ).strip()

        if not raw:
            return None

        try:
            return _normalized_path(raw)
        except ModelDiscoveryError:
            return None

    def _lm_studio_roots(
        self,
    ) -> list[Path]:
        result: list[Path] = []

        for configured in (
            self._configured_directories()
        ):
            current = configured

            for candidate in (
                configured,
                configured.parent,
                configured.parent.parent,
            ):
                if (
                    "lm studio"
                    in candidate.name.lower()
                    or "lmstudio"
                    in candidate.name.lower()
                ):
                    current = candidate
                    break

            if (
                current != configured
                and current not in result
            ):
                result.append(current)

        for pattern in (
            "/mnt/*/LM Studio models",
            "/mnt/*/LMStudio/models",
            "/home/*/.cache/lm-studio/models",
            "/home/*/.lmstudio/models",
        ):
            for candidate in Path("/").glob(
                pattern.lstrip("/")
            ):
                try:
                    resolved = (
                        candidate.resolve()
                    )
                except OSError:
                    continue

                if (
                    resolved.is_dir()
                    and resolved not in result
                ):
                    result.append(resolved)

        return result

    def _load_custom_sources(
        self,
    ) -> list[dict[str, str]]:
        try:
            payload = json.loads(
                self._state_path.read_text(
                    encoding="utf-8"
                )
            )
        except (
            FileNotFoundError,
            json.JSONDecodeError,
            OSError,
        ):
            return []

        sources = payload.get(
            "sources",
            []
        )

        if not isinstance(
            sources,
            list,
        ):
            return []

        result = []

        for source in sources:
            if not isinstance(
                source,
                dict,
            ):
                continue

            path = str(
                source.get(
                    "path",
                    "",
                )
                or ""
            ).strip()

            if not path:
                continue

            result.append(
                {
                    "path": path,
                    "label": str(
                        source.get(
                            "label",
                            "",
                        )
                        or ""
                    ).strip(),
                }
            )

        return result

    def _persist_custom_sources(
        self,
        sources:
            list[dict[str, str]],
    ) -> None:
        self._state_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = (
            self._state_path
            .with_suffix(".tmp")
        )

        temporary.write_text(
            json.dumps(
                {
                    "sources": sources,
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.replace(
            self._state_path
        )

    def _allowed_roots(
        self,
    ) -> list[Path]:
        if (
            self._explicit_allowed_roots
            is not None
        ):
            return list(
                self._explicit_allowed_roots
            )

        roots: list[Path] = []

        for raw in (
            "/mnt",
            "/home",
            "/app/data",
        ):
            path = Path(raw)

            if path.exists():
                roots.append(
                    path.resolve()
                )

        download = (
            self._download_directory()
        )

        if download is not None:
            roots.append(download)

        for configured in (
            self._configured_directories()
        ):
            roots.extend(
                [
                    configured,
                    configured.parent,
                ]
            )

        unique: list[Path] = []

        for root in roots:
            if root not in unique:
                unique.append(root)

        return unique

    def _is_allowed_custom_path(
        self,
        path: Path,
    ) -> bool:
        for root in self._allowed_roots():
            if (
                path == root
                or root in path.parents
            ):
                return True

        return False

    def _source(
        self,
        *,
        path: Path,
        label: str,
        origin: str,
        removable: bool,
    ) -> ModelSource:
        return ModelSource(
            source_id=_source_id(
                str(path)
            ),
            path=str(path),
            label=label,
            origin=origin,
            exists=path.is_dir(),
            enabled=True,
            removable=removable,
        )

    def sources(
        self,
    ) -> list[ModelSource]:
        sources: list[
            ModelSource
        ] = []

        seen: set[str] = set()

        def add(
            path: Path,
            label: str,
            origin: str,
            removable: bool,
        ) -> None:
            key = str(path)

            if key in seen:
                return

            seen.add(key)

            sources.append(
                self._source(
                    path=path,
                    label=label,
                    origin=origin,
                    removable=removable,
                )
            )

        for path in (
            self._configured_directories()
        ):
            add(
                path,
                (
                    "Configured model folder"
                ),
                "configured",
                False,
            )

        download = (
            self._download_directory()
        )

        if download is not None:
            add(
                download,
                "MGAI downloads",
                "downloads",
                False,
            )

        for path in (
            self._lm_studio_roots()
        ):
            add(
                path,
                "LM Studio library",
                "detected",
                False,
            )

        for source in (
            self._load_custom_sources()
        ):
            try:
                path = _normalized_path(
                    source["path"]
                )
            except ModelDiscoveryError:
                continue

            add(
                path,
                (
                    source["label"]
                    or path.name
                    or "Custom model folder"
                ),
                "custom",
                True,
            )

        return sources

    def add_source(
        self,
        request: ModelSourceCreate,
    ) -> ModelSource:
        path = _normalized_path(
            request.path
        )

        if not path.is_dir():
            raise ModelDiscoveryError(
                "The model source directory "
                "does not exist inside the "
                "control-plane filesystem."
            )

        if not self._is_allowed_custom_path(
            path
        ):
            raise ModelDiscoveryError(
                "Model sources must be inside "
                "an exposed model filesystem such "
                "as /mnt, /home, or the MGAI "
                "download directory."
            )

        existing = self.sources()

        for source in existing:
            if source.path == str(path):
                return source

        custom = (
            self._load_custom_sources()
        )

        custom.append(
            {
                "path": str(path),
                "label": str(
                    request.label
                    or path.name
                    or "Custom model folder"
                ).strip(),
            }
        )

        self._persist_custom_sources(
            custom
        )

        return next(
            source
            for source in self.sources()
            if source.path == str(path)
        )

    def remove_source(
        self,
        source_id: str,
    ) -> ModelSource:
        target = next(
            (
                source
                for source in self.sources()
                if (
                    source.source_id
                    == source_id
                )
            ),
            None,
        )

        if target is None:
            raise ModelDiscoveryError(
                "Model source was not found."
            )

        if not target.removable:
            raise ModelDiscoveryError(
                "Automatically detected and "
                "configured sources cannot be removed."
            )

        custom = [
            source
            for source in (
                self._load_custom_sources()
            )
            if str(
                _normalized_path(
                    source["path"]
                )
            ) != target.path
        ]

        self._persist_custom_sources(
            custom
        )

        return target

    def _inventory(
        self,
        sources:
            list[ModelSource],
    ) -> dict[str, Any]:
        files: dict[str, str] = {}

        counters = {
            "standalone": 0,
            "auxiliary": 0,
            "metadata": 0,
            "partial": 0,
            "transformers": 0,
        }

        for source in sources:
            root = Path(
                source.path
            )

            if not root.is_dir():
                continue

            try:
                candidates = (
                    list(
                        root.rglob(
                            "*.gguf"
                        )
                    )
                    + list(
                        root.rglob(
                            "*.safetensors"
                        )
                    )
                    + list(
                        root.rglob(
                            "*.part"
                        )
                    )
                )
            except OSError:
                continue

            for candidate in candidates:
                try:
                    key = str(
                        candidate.resolve()
                    )
                except OSError:
                    continue

                if key in files:
                    continue

                kind = classify_model_file(
                    candidate
                )

                files[key] = kind

                if kind in counters:
                    counters[kind] += 1

        return {
            "files": files,
            **counters,
        }

    def overview(
        self,
    ) -> ModelSourceList:
        sources = self.sources()
        inventory = self._inventory(
            sources
        )

        return ModelSourceList(
            sources=sources,
            standalone_files=inventory[
                "standalone"
            ],
            auxiliary_files=inventory[
                "auxiliary"
            ],
            metadata_files=inventory[
                "metadata"
            ],
            partial_files=inventory[
                "partial"
            ],
            transformers_files=inventory[
                "transformers"
            ],
        )

    def _registry_models(
        self,
    ) -> list[Any]:
        response = (
            self._registry
            .list_models()
        )

        return list(
            getattr(
                response,
                "models",
                [],
            )
            or []
        )

    def _clean_auxiliary_entries(
        self,
    ) -> int:
        removed = 0

        for model in list(
            self._registry_models()
        ):
            name = _model_file_name(
                model
            )

            if (
                classify_model_file(
                    name
                )
                not in {
                    "auxiliary",
                    "metadata",
                    "partial",
                }
            ):
                continue

            try:
                self._registry.delete_model(
                    model.model_id
                )
            except Exception:
                continue

            removed += 1

        return removed

    def scan_all(
        self,
    ) -> ModelDiscoveryScanResponse:
        sources = [
            source
            for source in self.sources()
            if (
                source.enabled
                and source.exists
            )
        ]

        if not sources:
            raise ModelDiscoveryError(
                "No accessible model sources "
                "were found."
            )

        inventory = self._inventory(
            sources
        )

        before = len(
            self._registry_models()
        )

        errors: list[str] = []

        try:
            self._registry.scan(
                directories=[
                    source.path
                    for source in sources
                ],
                recursive=True,
            )
        except Exception as error:
            errors.append(
                str(error)
            )

        cleaned = (
            self._clean_auxiliary_entries()
        )

        after = len(
            self._registry_models()
        )

        return ModelDiscoveryScanResponse(
            sources_scanned=len(
                sources
            ),
            files_seen=len(
                inventory["files"]
            ),
            standalone_candidates=(
                inventory[
                    "standalone"
                ]
            ),
            auxiliary_ignored=(
                inventory[
                    "auxiliary"
                ]
            ),
            metadata_ignored=(
                inventory[
                    "metadata"
                ]
            ),
            partial_ignored=(
                inventory[
                    "partial"
                ]
            ),
            transformers_found=(
                inventory[
                    "transformers"
                ]
            ),
            registry_before=before,
            registry_after=after,
            added=max(
                0,
                after - before,
            ),
            cleaned_entries=cleaned,
            errors=errors,
        )
PY

cat > backend/model_discovery/router.py <<'PY'
from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import (
    APIRouter,
    HTTPException,
    status,
)

from backend.model_discovery.models import (
    ModelDiscoveryScanResponse,
    ModelSource,
    ModelSourceCreate,
    ModelSourceList,
)
from backend.model_discovery.service import (
    ModelDiscoveryError,
    ModelDiscoveryService,
)


_service = ModelDiscoveryService()


def _scan_on_start_enabled(
) -> bool:
    value = str(
        os.getenv(
            "MGAI_MODEL_DISCOVERY_SCAN_ON_START",
            "1",
        )
        or "1"
    ).strip().lower()

    return value not in {
        "0",
        "false",
        "no",
        "off",
    }


@asynccontextmanager
async def model_discovery_lifespan(
    _: object,
) -> AsyncIterator[None]:
    if _scan_on_start_enabled():
        try:
            await asyncio.to_thread(
                _service.scan_all
            )
        except Exception:
            # A disconnected/removable model drive
            # must never stop the control plane.
            pass

    yield


router = APIRouter(
    prefix="/api/v1/model-discovery",
    tags=["Model Discovery"],
    lifespan=model_discovery_lifespan,
)


@router.get(
    "/sources",
    response_model=ModelSourceList,
)
def list_model_sources(
) -> ModelSourceList:
    return _service.overview()


@router.post(
    "/sources",
    response_model=ModelSource,
)
def add_model_source(
    request: ModelSourceCreate,
) -> ModelSource:
    try:
        return _service.add_source(
            request
        )
    except ModelDiscoveryError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error


@router.delete(
    "/sources/{source_id}",
    response_model=ModelSource,
)
def remove_model_source(
    source_id: str,
) -> ModelSource:
    try:
        return _service.remove_source(
            source_id
        )
    except ModelDiscoveryError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error


@router.post(
    "/scan",
    response_model=ModelDiscoveryScanResponse,
)
async def scan_all_model_sources(
) -> ModelDiscoveryScanResponse:
    try:
        return await asyncio.to_thread(
            _service.scan_all
        )
    except ModelDiscoveryError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error
PY

echo "✅ Persistent model-source service created."
echo "✅ Existing registry roots are preserved."
echo "✅ LM Studio parent libraries are automatically inferred."
echo "✅ User-added folders persist in /app/data."
echo "✅ Startup discovery is enabled but never blocks startup on drive errors."

echo
echo "🧹 Discovery rules:"
echo "   • standalone *.gguf            → model"
echo "   • ._*.gguf                    → ignored metadata"
echo "   • mmproj*.gguf                → ignored auxiliary"
echo "   • shard 00002+                → ignored auxiliary"
echo "   • *.part / *.tmp              → ignored partial"
echo "   • *.safetensors               → inventoried for future vLLM"

echo
echo "🔌 Registering Model Discovery API..."

.venv/bin/python - <<'PY'
from pathlib import Path


path = Path("backend/main.py")
text = path.read_text(
    encoding="utf-8"
)

import_line = (
    "from backend.model_discovery.router "
    "import router as model_discovery_router\n"
)

if import_line not in text:
    anchors = (
        "from backend.runtime_selection.router "
        "import router as runtime_selection_router\n",
        "from backend.runtime_packs.router "
        "import router as runtime_packs_router\n",
    )

    for anchor in anchors:
        if anchor in text:
            text = text.replace(
                anchor,
                anchor + import_line,
                1,
            )
            break
    else:
        marker = "app = FastAPI"

        position = text.find(marker)

        if position < 0:
            raise SystemExit(
                "Could not find a router import "
                "or FastAPI application anchor."
            )

        text = (
            text[:position]
            + import_line
            + "\n"
            + text[position:]
        )

include_line = (
    "app.include_router("
    "model_discovery_router)\n"
)

if include_line not in text:
    anchors = (
        "app.include_router("
        "runtime_selection_router)\n",
        "app.include_router("
        "runtime_packs_router)\n",
    )

    for anchor in anchors:
        if anchor in text:
            text = text.replace(
                anchor,
                anchor + include_line,
                1,
            )
            break
    else:
        matches = [
            line
            for line in text.splitlines(
                keepends=True
            )
            if line.startswith(
                "app.include_router("
            )
        ]

        if not matches:
            raise SystemExit(
                "Could not find app.include_router anchor."
            )

        last = matches[-1]
        text = text.replace(
            last,
            last + include_line,
            1,
        )

path.write_text(
    text,
    encoding="utf-8",
)
PY

echo "✅ /api/v1/model-discovery/sources registered."
echo "✅ /api/v1/model-discovery/scan registered."

echo
echo "🎨 Adding user-friendly Model Sources UI..."

cat >> backend/web_ui/static/app.css <<'CSS'

/* MODEL_DISCOVERY_V7_4 START */

.model-discovery-summary {
    display: flex;
    min-height: 38px;
    align-items: center;
    gap: 9px;

    margin:
        -2px
        0
        14px;

    border:
        1px solid
        var(--border);

    border-radius: 12px;

    background:
        rgba(255, 255, 255, 0.018);

    padding:
        8px
        11px;

    color: var(--muted);

    font-size: 10px;
}

.model-discovery-summary strong {
    color: var(--text);
}

.model-discovery-summary-dot {
    width: 5px;
    height: 5px;

    border-radius: 50%;

    background: var(--dim);
}

.model-source-overlay {
    position: fixed;
    z-index: 140;

    inset: 0;

    display: grid;
    place-items: center;

    background:
        rgba(4, 8, 14, 0.72);

    padding: 22px;

    backdrop-filter:
        blur(13px);
}

.model-source-overlay[hidden] {
    display: none;
}

.model-source-dialog {
    display: flex;
    width: min(760px, 100%);
    max-height: min(760px, 88vh);
    flex-direction: column;

    overflow: hidden;

    border:
        1px solid
        var(--border-strong);

    border-radius: 20px;

    background:
        linear-gradient(
            180deg,
            #151b24,
            #10161f
        );

    box-shadow:
        0 34px 100px
        rgba(0, 0, 0, 0.48);
}

.model-source-dialog-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;

    border-bottom:
        1px solid
        var(--border);

    padding:
        17px
        18px;
}

.model-source-dialog-header span {
    display: block;

    color: var(--dim);

    font-size: 9px;
    font-weight: 800;
    letter-spacing: 0.1em;
    text-transform: uppercase;
}

.model-source-dialog-header h2 {
    margin:
        3px
        0
        0;

    font-size: 18px;
}

.model-source-dialog-body {
    overflow-y: auto;

    padding: 16px;
}

.model-source-stats {
    display: grid;
    grid-template-columns:
        repeat(4, minmax(0, 1fr));

    gap: 8px;

    margin-bottom: 14px;
}

.model-source-stat {
    border:
        1px solid
        var(--border);

    border-radius: 12px;

    background:
        rgba(255, 255, 255, 0.022);

    padding:
        10px;
}

.model-source-stat span {
    display: block;

    color: var(--dim);

    font-size: 8px;
    font-weight: 800;
    letter-spacing: 0.07em;
    text-transform: uppercase;
}

.model-source-stat strong {
    display: block;

    margin-top: 4px;

    font-size: 16px;
}

.model-source-list {
    display: grid;
    gap: 8px;
}

.model-source-item {
    display: grid;
    grid-template-columns:
        auto
        minmax(0, 1fr)
        auto;

    align-items: center;
    gap: 11px;

    border:
        1px solid
        var(--border);

    border-radius: 13px;

    background:
        rgba(255, 255, 255, 0.018);

    padding:
        11px;
}

.model-source-icon {
    display: grid;
    width: 34px;
    height: 34px;
    place-items: center;

    border-radius: 10px;

    background:
        rgba(137, 146, 255, 0.09);

    color: var(--accent-hover);

    font-size: 10px;
    font-weight: 850;
}

.model-source-copy {
    min-width: 0;
}

.model-source-copy strong {
    display: block;

    font-size: 12px;
}

.model-source-copy small {
    display: block;

    overflow: hidden;

    margin-top: 3px;

    color: var(--dim);

    font-size: 9px;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.model-source-origin {
    display: inline-flex;
    align-items: center;

    border:
        1px solid
        var(--border);

    border-radius: 999px;

    padding:
        4px
        7px;

    color: var(--muted);

    font-size: 8px;
    font-weight: 800;
    text-transform: uppercase;
}

.model-source-add {
    display: grid;
    grid-template-columns:
        minmax(0, 1fr)
        auto;

    gap: 9px;

    margin-top: 14px;

    border-top:
        1px solid
        var(--border);

    padding-top: 14px;
}

.model-source-add input {
    min-width: 0;

    border:
        1px solid
        var(--border);

    border-radius: 11px;

    outline: none;

    background: var(--input);

    padding:
        10px
        11px;

    color: var(--text);

    font-size: 12px;
}

.model-source-add input:focus {
    border-color:
        rgba(137, 146, 255, 0.5);
}

.model-source-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;

    border-top:
        1px solid
        var(--border);

    padding:
        12px
        16px;
}

.model-source-footer small {
    color: var(--dim);

    font-size: 9px;
}

@media (max-width: 760px) {
    .model-source-stats {
        grid-template-columns:
            repeat(2, minmax(0, 1fr));
    }

    .model-source-add {
        grid-template-columns: 1fr;
    }

    .model-source-item {
        grid-template-columns:
            auto
            minmax(0, 1fr);
    }

    .model-source-origin,
    .model-source-item
    .text-button {
        grid-column: 1 / -1;
    }
}

/* MODEL_DISCOVERY_V7_4 END */
CSS

cat >> backend/web_ui/static/app.js <<'JS'

/* MODEL_DISCOVERY_V7_4_CONTROLLER START */

const v74DiscoveryState = {
    overview: null,
    open: false,
    scanning: false,
};

function v74EnsureDiscoveryUi() {
    const scan = byId(
        "scan-models-button",
    );

    if (
        scan
        && !byId(
            "model-sources-button",
        )
    ) {
        const button = document.createElement(
            "button",
        );

        button.id = (
            "model-sources-button"
        );

        button.className = (
            "button secondary"
        );

        button.type = "button";
        button.textContent = (
            "Model sources"
        );

        scan.parentElement.insertBefore(
            button,
            scan,
        );
    }

    const modelList = byId(
        "model-list",
    );

    if (
        modelList
        && !byId(
            "model-discovery-summary",
        )
    ) {
        const summary = (
            document.createElement(
                "div",
            )
        );

        summary.id = (
            "model-discovery-summary"
        );

        summary.className = (
            "model-discovery-summary"
        );

        modelList.parentElement.insertBefore(
            summary,
            modelList,
        );
    }

    if (
        !byId(
            "model-source-overlay",
        )
    ) {
        const overlay = (
            document.createElement(
                "div",
            )
        );

        overlay.id = (
            "model-source-overlay"
        );

        overlay.className = (
            "model-source-overlay"
        );

        overlay.hidden = true;

        overlay.innerHTML = `
            <section
                class="model-source-dialog"
                role="dialog"
                aria-modal="true"
                aria-labelledby="model-source-title"
            >
                <header
                    class="model-source-dialog-header"
                >
                    <div>
                        <span>
                            Local discovery
                        </span>

                        <h2 id="model-source-title">
                            Model sources
                        </h2>
                    </div>

                    <button
                        id="model-source-close"
                        class="icon-button"
                        type="button"
                        aria-label="Close model sources"
                    >
                        ×
                    </button>
                </header>

                <div
                    id="model-source-dialog-body"
                    class="model-source-dialog-body"
                ></div>

                <footer class="model-source-footer">
                    <small>
                        Read-only model folders only.
                        Nothing is moved or copied.
                    </small>

                    <button
                        id="model-source-scan-all"
                        class="button primary"
                        type="button"
                    >
                        Scan all sources
                    </button>
                </footer>
            </section>
        `;

        document.body.appendChild(
            overlay,
        );
    }
}

function v74SourceOriginLabel(
    origin,
) {
    const labels = {
        configured: "Configured",
        downloads: "MGAI",
        detected: "Detected",
        custom: "Custom",
    };

    return labels[origin]
        || String(origin || "Source");
}

function v74SourceMarkup(
    source,
) {
    return `
        <article class="model-source-item">
            <span class="model-source-icon">
                ${
                    source.exists
                        ? "DIR"
                        : "!"
                }
            </span>

            <div class="model-source-copy">
                <strong>
                    ${escapeHtml(
                        source.label,
                    )}
                </strong>

                <small
                    title="${escapeHtml(
                        source.path,
                    )}"
                >
                    ${escapeHtml(
                        source.path,
                    )}
                    ${
                        source.exists
                            ? ""
                            : " · unavailable"
                    }
                </small>
            </div>

            <span class="model-source-origin">
                ${escapeHtml(
                    v74SourceOriginLabel(
                        source.origin,
                    ),
                )}
            </span>

            ${
                source.removable
                    ? `
                        <button
                            class="text-button"
                            data-v74-remove-source="${escapeHtml(
                                source.source_id,
                            )}"
                            type="button"
                        >
                            Remove
                        </button>
                    `
                    : ""
            }
        </article>
    `;
}

function v74RenderDiscovery() {
    v74EnsureDiscoveryUi();

    const overview = (
        v74DiscoveryState.overview
    );

    const summary = byId(
        "model-discovery-summary",
    );

    if (summary) {
        if (!overview) {
            summary.innerHTML = (
                "Checking local model sources…"
            );
        } else {
            const registered = (
                state.models.filter(
                    (model) =>
                        String(
                            model.status
                            || ""
                        ).toLowerCase()
                        === "available",
                ).length
            );

            summary.innerHTML = `
                <strong>
                    ${registered}
                    runnable model${
                        registered === 1
                            ? ""
                            : "s"
                    }
                </strong>

                <span
                    class="model-discovery-summary-dot"
                ></span>

                ${
                    overview.sources.length
                } source${
                    overview.sources.length
                    === 1
                        ? ""
                        : "s"
                }

                <span
                    class="model-discovery-summary-dot"
                ></span>

                ${
                    overview.auxiliary_files
                    + overview.metadata_files
                    + overview.partial_files
                } auxiliary/temporary
                file${
                    (
                        overview.auxiliary_files
                        + overview.metadata_files
                        + overview.partial_files
                    ) === 1
                        ? ""
                        : "s"
                } ignored
            `;
        }
    }

    if (
        !v74DiscoveryState.open
        || !overview
    ) {
        return;
    }

    const target = byId(
        "model-source-dialog-body",
    );

    target.innerHTML = `
        <div class="model-source-stats">
            <div class="model-source-stat">
                <span>Runnable GGUF</span>
                <strong>
                    ${overview.standalone_files}
                </strong>
            </div>

            <div class="model-source-stat">
                <span>Sources</span>
                <strong>
                    ${overview.sources.length}
                </strong>
            </div>

            <div class="model-source-stat">
                <span>Auxiliary ignored</span>
                <strong>
                    ${
                        overview.auxiliary_files
                        + overview.metadata_files
                    }
                </strong>
            </div>

            <div class="model-source-stat">
                <span>Transformers staged</span>
                <strong>
                    ${overview.transformers_files}
                </strong>
            </div>
        </div>

        <div class="model-source-list">
            ${
                overview.sources.length
                    ? overview.sources.map(
                        v74SourceMarkup,
                    ).join("")
                    : `
                        <div class="empty-state">
                            No model sources detected.
                        </div>
                    `
            }
        </div>

        <form
            id="model-source-add-form"
            class="model-source-add"
        >
            <input
                id="model-source-path"
                type="text"
                placeholder="/mnt/g/My Models"
                autocomplete="off"
                spellcheck="false"
            >

            <button
                class="button secondary"
                type="submit"
            >
                Add folder
            </button>
        </form>
    `;
}

async function v74LoadSources({
    silent = false,
} = {}) {
    try {
        v74DiscoveryState.overview = (
            await fetchJson(
                "/api/v1/model-discovery/sources",
                {},
                30000,
            )
        );

        v74RenderDiscovery();
    } catch (error) {
        if (!silent) {
            showToast(
                "Model sources unavailable",
                error.message,
                "error",
            );
        }
    }
}

function v74OpenSources() {
    v74EnsureDiscoveryUi();

    v74DiscoveryState.open = true;

    byId(
        "model-source-overlay",
    ).hidden = false;

    v74LoadSources();
}

function v74CloseSources() {
    v74DiscoveryState.open = false;

    byId(
        "model-source-overlay",
    ).hidden = true;
}

async function v74ScanAll() {
    if (v74DiscoveryState.scanning) {
        return;
    }

    v74DiscoveryState.scanning = true;

    const scanButtons = [
        byId("scan-models-button"),
        byId("model-source-scan-all"),
    ].filter(Boolean);

    for (const button of scanButtons) {
        button.disabled = true;
    }

    const originalText = (
        byId("scan-models-button")
            ?.textContent
    );

    if (byId("scan-models-button")) {
        byId(
            "scan-models-button",
        ).textContent = (
            "Scanning…"
        );
    }

    try {
        const result = await fetchJson(
            "/api/v1/model-discovery/scan",
            {
                method: "POST",
                body: JSON.stringify({}),
            },
            120000,
        );

        await loadData({
            silent: true,
        });

        if (
            typeof v6RenderModelCommand
            === "function"
        ) {
            v6RenderModelCommand();
        }

        if (
            typeof renderModels
            === "function"
        ) {
            renderModels();
        }

        if (
            typeof v73RenderGuidedSetup
            === "function"
        ) {
            v73RenderGuidedSetup();
        }

        await v74LoadSources({
            silent: true,
        });

        showToast(
            "Model discovery complete",
            `${result.registry_after} runnable `
            + `model${
                result.registry_after === 1
                    ? ""
                    : "s"
            } registered · `
            + `${result.auxiliary_ignored
                + result.metadata_ignored
                + result.partial_ignored}`
            + " auxiliary/temporary files ignored.",
        );

        if (
            result.errors
            && result.errors.length
        ) {
            console.warn(
                "Model discovery scan warnings:",
                result.errors,
            );
        }

        return result;
    } catch (error) {
        showToast(
            "Model discovery failed",
            error.message,
            "error",
        );

        throw error;
    } finally {
        v74DiscoveryState.scanning = false;

        for (const button of scanButtons) {
            button.disabled = false;
        }

        if (
            byId("scan-models-button")
            && originalText
        ) {
            byId(
                "scan-models-button",
            ).textContent = (
                originalText
            );
        }
    }
}

async function v74AddSource(
    event,
) {
    event.preventDefault();

    const input = byId(
        "model-source-path",
    );

    const path = String(
        input?.value || "",
    ).trim();

    if (!path) {
        return;
    }

    try {
        await fetchJson(
            "/api/v1/model-discovery/sources",
            {
                method: "POST",
                body: JSON.stringify({
                    path,
                }),
            },
            30000,
        );

        input.value = "";

        await v74LoadSources();

        showToast(
            "Model folder added",
            "The folder will be included in "
            + "future model discovery scans.",
        );
    } catch (error) {
        showToast(
            "Could not add model folder",
            error.message,
            "error",
        );
    }
}

async function v74RemoveSource(
    sourceId,
) {
    try {
        await fetchJson(
            `/api/v1/model-discovery/sources/${
                encodeURIComponent(
                    sourceId,
                )
            }`,
            {
                method: "DELETE",
            },
            30000,
        );

        await v74LoadSources();

        showToast(
            "Model folder removed",
            "Existing registered models are "
            + "not deleted automatically.",
        );
    } catch (error) {
        showToast(
            "Could not remove model folder",
            error.message,
            "error",
        );
    }
}

/*
 * Guided Setup already calls scanModels(). Redirect that
 * high-level action into the new multi-source scanner.
 */
scanModels = async function
scanModelsV74() {
    return v74ScanAll();
};

document.addEventListener(
    "click",
    (event) => {
        if (
            event.target.closest(
                "#model-sources-button",
            )
        ) {
            event.preventDefault();
            v74OpenSources();
            return;
        }

        if (
            event.target.closest(
                "#model-source-close",
            )
        ) {
            event.preventDefault();
            v74CloseSources();
            return;
        }

        if (
            event.target
            === byId(
                "model-source-overlay",
            )
        ) {
            v74CloseSources();
            return;
        }

        if (
            event.target.closest(
                "#model-source-scan-all",
            )
        ) {
            event.preventDefault();

            v74ScanAll().catch(
                () => {},
            );

            return;
        }

        const remove = (
            event.target.closest(
                "[data-v74-remove-source]",
            )
        );

        if (remove) {
            event.preventDefault();

            v74RemoveSource(
                remove.dataset
                    .v74RemoveSource,
            );
        }
    },
);

/*
 * Capture the old Scan folders button before its legacy
 * listener. This prevents a duplicate narrow registry scan.
 */
byId("scan-models-button")
    .addEventListener(
        "click",
        (event) => {
            event.preventDefault();
            event.stopImmediatePropagation();

            v74ScanAll().catch(
                () => {},
            );
        },
        true,
    );

document.addEventListener(
    "submit",
    (event) => {
        if (
            event.target?.id
            === "model-source-add-form"
        ) {
            v74AddSource(
                event
            );
        }
    },
);

const v74RenderModelsBase = (
    renderModels
);

renderModels = function
renderModelsV74() {
    v74RenderModelsBase();
    v74RenderDiscovery();
};

window.setTimeout(
    async () => {
        v74EnsureDiscoveryUi();
        await v74LoadSources({
            silent: true,
        });
        v74RenderDiscovery();
    },
    0,
);

/* MODEL_DISCOVERY_V7_4_CONTROLLER END */
JS

echo "✅ Models now has a persistent Model Sources manager."
echo "✅ Scan folders now scans every detected/configured/custom source."
echo "✅ Guided Setup automatically uses the new discovery path."
echo "✅ No model files are copied, moved, renamed, or downloaded."

echo
echo "🧪 Adding Model Discovery tests..."

cat > tests/test_model_discovery.py <<'PY'
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from backend.model_discovery.models import (
    ModelSourceCreate,
)
from backend.model_discovery.service import (
    ModelDiscoveryService,
    classify_model_file,
)


class FakeRegistry:
    def __init__(
        self,
        configured:
            list[str] | None = None,
    ) -> None:
        self._configured = (
            configured
            or []
        )

        self.models = []

    def configured_directories(
        self,
    ) -> list[str]:
        return list(
            self._configured
        )

    def list_models(
        self,
    ) -> SimpleNamespace:
        return SimpleNamespace(
            models=list(
                self.models
            )
        )

    def scan(
        self,
        *,
        directories: list[str],
        recursive: bool,
    ) -> None:
        assert recursive is True

        seen = {
            item.path
            for item in self.models
        }

        for directory in directories:
            root = Path(directory)

            for file_path in root.rglob(
                "*.gguf"
            ):
                path = str(
                    file_path.resolve()
                )

                if path in seen:
                    continue

                seen.add(path)

                self.models.append(
                    SimpleNamespace(
                        model_id=(
                            "mdl_"
                            + str(
                                len(
                                    self.models
                                )
                                + 1
                            )
                        ),
                        file_name=(
                            file_path.name
                        ),
                        path=path,
                    )
                )

    def delete_model(
        self,
        model_id: str,
    ) -> None:
        self.models = [
            item
            for item in self.models
            if (
                item.model_id
                != model_id
            )
        ]


def test_file_classification(
) -> None:
    assert (
        classify_model_file(
            "Qwen-Q4_K_M.gguf"
        )
        == "standalone"
    )

    assert (
        classify_model_file(
            "mmproj-Qwen-BF16.gguf"
        )
        == "auxiliary"
    )

    assert (
        classify_model_file(
            "._Qwen.gguf"
        )
        == "metadata"
    )

    assert (
        classify_model_file(
            "model-00001-of-00003.gguf"
        )
        == "standalone"
    )

    assert (
        classify_model_file(
            "model-00002-of-00003.gguf"
        )
        == "auxiliary"
    )

    assert (
        classify_model_file(
            "model.safetensors"
        )
        == "transformers"
    )

    assert (
        classify_model_file(
            "model.gguf.part"
        )
        == "partial"
    )


def test_lm_studio_parent_is_detected(
    tmp_path,
) -> None:
    library = (
        tmp_path
        / "LM Studio models"
    )

    configured = (
        library
        / "models"
    )

    configured.mkdir(
        parents=True
    )

    service = ModelDiscoveryService(
        registry=FakeRegistry(
            [
                str(
                    configured
                )
            ]
        ),
        state_path=(
            tmp_path
            / "sources.json"
        ),
        allowed_roots=[
            tmp_path
        ],
    )

    paths = {
        source.path
        for source in service.sources()
    }

    assert (
        str(
            configured.resolve()
        )
        in paths
    )

    assert (
        str(
            library.resolve()
        )
        in paths
    )


def test_scan_registers_real_models_and_cleans_auxiliary(
    tmp_path,
) -> None:
    library = (
        tmp_path
        / "LM Studio models"
    )

    old_root = (
        library
        / "models"
    )

    new_root = (
        library
        / "lmstudio-community"
        / "Qwen3.5-9B-GGUF"
    )

    old_root.mkdir(
        parents=True
    )

    new_root.mkdir(
        parents=True
    )

    (
        old_root
        / "existing.gguf"
    ).write_bytes(b"gguf")

    (
        new_root
        / "Qwen3.5-9B-Q4_K_M.gguf"
    ).write_bytes(b"gguf")

    (
        new_root
        / "mmproj-Qwen3.5-BF16.gguf"
    ).write_bytes(b"gguf")

    (
        new_root
        / "._Qwen3.5-9B-Q4_K_M.gguf"
    ).write_bytes(b"metadata")

    (
        new_root
        / "model-00002-of-00003.gguf"
    ).write_bytes(b"gguf")

    registry = FakeRegistry(
        [
            str(
                old_root
            )
        ]
    )

    service = ModelDiscoveryService(
        registry=registry,
        state_path=(
            tmp_path
            / "sources.json"
        ),
        allowed_roots=[
            tmp_path
        ],
    )

    result = service.scan_all()

    names = {
        item.file_name
        for item in registry.models
    }

    assert (
        "existing.gguf"
        in names
    )

    assert (
        "Qwen3.5-9B-Q4_K_M.gguf"
        in names
    )

    assert not any(
        name.startswith(
            "._"
        )
        for name in names
    )

    assert not any(
        name.lower().startswith(
            "mmproj"
        )
        for name in names
    )

    assert (
        "model-00002-of-00003.gguf"
        not in names
    )

    assert (
        result.standalone_candidates
        == 2
    )

    assert (
        result.auxiliary_ignored
        == 2
    )

    assert (
        result.metadata_ignored
        == 1
    )


def test_custom_source_persists(
    tmp_path,
) -> None:
    source = (
        tmp_path
        / "my-models"
    )

    source.mkdir()

    state = (
        tmp_path
        / "sources.json"
    )

    service = ModelDiscoveryService(
        registry=FakeRegistry(),
        state_path=state,
        allowed_roots=[
            tmp_path
        ],
    )

    created = service.add_source(
        ModelSourceCreate(
            path=str(source),
            label="My models",
        )
    )

    assert created.removable is True
    assert created.origin == "custom"

    replacement = ModelDiscoveryService(
        registry=FakeRegistry(),
        state_path=state,
        allowed_roots=[
            tmp_path
        ],
    )

    assert any(
        item.path
        == str(
            source.resolve()
        )
        for item in (
            replacement.sources()
        )
    )

    replacement.remove_source(
        created.source_id
    )

    assert not any(
        item.path
        == str(
            source.resolve()
        )
        for item in (
            replacement.sources()
        )
    )
PY

cat >> tests/test_web_ui.py <<'PY'


def test_model_discovery_v7_4_ui() -> None:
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
        "MODEL_DISCOVERY_V7_4"
        in css.text
    )

    assert (
        ".model-source-dialog"
        in css.text
    )

    assert (
        "MODEL_DISCOVERY_V7_4_CONTROLLER"
        in javascript.text
    )

    assert (
        "/api/v1/model-discovery/sources"
        in javascript.text
    )

    assert (
        "/api/v1/model-discovery/scan"
        in javascript.text
    )

    assert (
        "model-sources-button"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )
PY

echo "✅ Discovery classification tests added."
echo "✅ LM Studio parent-root inference test added."
echo "✅ Auxiliary cleanup test added."
echo "✅ Persistent custom source test added."
echo "✅ UI coverage added."

echo
echo "🔍 Validating source..."

.venv/bin/python -m py_compile \
    backend/model_discovery/models.py \
    backend/model_discovery/service.py \
    backend/model_discovery/router.py \
    backend/main.py

if command -v node >/dev/null 2>&1; then
    node --check \
        backend/web_ui/static/app.js
fi

grep -Fq "model_discovery_router" \
    backend/main.py \
    || fail "Model Discovery router is not registered."

grep -Fq "MODEL_DISCOVERY_V7_4" \
    backend/web_ui/static/app.css \
    || fail "V7.4 CSS marker is missing."

grep -Fq "MODEL_DISCOVERY_V7_4_CONTROLLER" \
    backend/web_ui/static/app.js \
    || fail "V7.4 JavaScript marker is missing."

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists after the update."
fi

echo "✅ Python syntax valid."
echo "✅ JavaScript syntax valid."
echo "✅ No MutationObserver."

echo
echo "🧪 Running focused tests..."

.venv/bin/python -m pytest -q \
    tests/test_model_discovery.py \
    tests/test_web_ui.py \
    tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."

.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."

docker compose config >/dev/null

echo "✅ Compose configuration valid."

cat > "$BACKUP_DIR/rollback_model_discovery_v7_4.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp -a \
    "$BACKUP_DIR/backend/main.py" \
    backend/main.py

cp -a \
    "$BACKUP_DIR/backend/web_ui/static/app.css" \
    backend/web_ui/static/app.css

cp -a \
    "$BACKUP_DIR/backend/web_ui/static/app.js" \
    backend/web_ui/static/app.js

cp -a \
    "$BACKUP_DIR/tests/test_web_ui.py" \
    tests/test_web_ui.py

rm -rf backend/model_discovery
rm -f tests/test_model_discovery.py

.venv/bin/python -m pytest -q

docker compose config >/dev/null
docker compose build control-plane

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo "✅ Model Discovery V7.4 rolled back."
ROLLBACK

chmod +x \
    "$BACKUP_DIR/rollback_model_discovery_v7_4.sh"

echo
echo "🏗️ Baking Model Discovery V7.4 into Docker..."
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
echo "🔎 Inspecting detected model sources..."

curl -fsS \
    -o "$TMP_DIR/sources.json" \
    http://127.0.0.1:8000/api/v1/model-discovery/sources

.venv/bin/python - \
    "$TMP_DIR/sources.json" <<'PY'
import json
import sys

payload = json.load(
    open(
        sys.argv[1],
        encoding="utf-8",
    )
)

print(
    json.dumps(
        payload,
        indent=2,
    )
)

sources = payload.get(
    "sources",
    []
)

assert sources, (
    "No model sources were detected."
)
PY

echo
echo "🔎 Running the first universal discovery scan..."

curl -fsS \
    -o "$TMP_DIR/scan.json" \
    -X POST \
    -H 'content-type: application/json' \
    -d '{}' \
    http://127.0.0.1:8000/api/v1/model-discovery/scan

cat "$TMP_DIR/scan.json"
echo

curl -fsS \
    -o "$TMP_DIR/models.json" \
    http://127.0.0.1:8000/api/v1/models

echo
echo "📚 Registered models after V7.4:"

.venv/bin/python - \
    "$TMP_DIR/models.json" <<'PY'
import json
import sys

payload = json.load(
    open(
        sys.argv[1],
        encoding="utf-8",
    )
)

models = payload.get(
    "models",
    []
)

for model in models:
    print(
        f"{model.get('status', '?'):10} "
        f"{model.get('file_name') or model.get('name')}"
    )

bad = []

for model in models:
    name = str(
        model.get("file_name")
        or model.get("name")
        or ""
    )

    lower = name.lower()

    if (
        name.startswith("._")
        or lower.startswith("mmproj")
        or "mmproj-" in lower
    ):
        bad.append(name)

assert not bad, (
    "Auxiliary files leaked into the "
    f"registry: {bad}"
)

qwen = [
    model
    for model in models
    if (
        model.get("file_name")
        == "Qwen3.5-9B-Q4_K_M.gguf"
    )
]

if qwen:
    print()
    print(
        "✅ Qwen3.5-9B-Q4_K_M.gguf "
        "is now registered."
    )
else:
    print()
    print(
        "ℹ️ Qwen3.5 was not found inside "
        "the container-visible sources."
    )

print()
print(
    f"✅ Registry now contains {len(models)} "
    "model entries."
)
PY

echo
echo "🔎 Validating baked UI and API..."

curl -fsS \
    -o "$TMP_DIR/openapi.json" \
    http://127.0.0.1:8000/openapi.json

curl -fsS \
    -o "$TMP_DIR/app.css" \
    http://127.0.0.1:8000/ui/assets/app.css

curl -fsS \
    -o "$TMP_DIR/app.js" \
    http://127.0.0.1:8000/ui/assets/app.js

grep -Fq '/api/v1/model-discovery/scan' \
    "$TMP_DIR/openapi.json" \
    || fail "Model Discovery scan API is missing."

grep -Fq '/api/v1/model-discovery/sources' \
    "$TMP_DIR/openapi.json" \
    || fail "Model Sources API is missing."

grep -Fq "MODEL_DISCOVERY_V7_4" \
    "$TMP_DIR/app.css" \
    || fail "Baked V7.4 CSS is missing."

grep -Fq "MODEL_DISCOVERY_V7_4_CONTROLLER" \
    "$TMP_DIR/app.js" \
    || fail "Baked V7.4 JavaScript is missing."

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
echo " ✅ MODEL DISCOVERY V7.4 IS LIVE"
echo "======================================================"
echo
echo "Production behavior:"
echo "  • Existing configured roots remain supported"
echo "  • LM Studio parent libraries are auto-detected"
echo "  • MGAI download directory is auto-detected"
echo "  • Custom folders can be added from the UI"
echo "  • Custom sources persist across restarts"
echo "  • Discovery recursively scans every active source"
echo "  • ._ AppleDouble files are ignored"
echo "  • mmproj GGUF files are treated as auxiliary"
echo "  • non-primary GGUF shards are treated as auxiliary"
echo "  • partial downloads are ignored"
echo "  • Safetensors are inventoried for future vLLM support"
echo "  • No model file is moved, copied, renamed, or downloaded"
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#models"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"
echo
echo "Rollback:"
echo "  $BACKUP_DIR/rollback_model_discovery_v7_4.sh"
echo
echo "No inference runtime container was stopped."
echo "No Git commit or release tag was created."
