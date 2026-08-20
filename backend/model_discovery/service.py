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

        # Global host auto-discovery is appropriate in the
        # real appliance, but must not escape explicitly
        # constrained roots used by tests or isolated callers.
        if self._explicit_allowed_roots is None:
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
