from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.model_registry.gguf import (
    GGUFError,
    integer_value,
    quantization_name,
    read_gguf_metadata,
)
from backend.model_registry.models import (
    ModelRegistryListResponse,
    ModelScanResponse,
    ModelStatus,
    RegisteredModel,
    utc_now,
)
from backend.model_registry.store import (
    ModelRegistryStore,
)


class ModelRegistryError(Exception):
    pass


class ModelNotFoundError(ModelRegistryError):
    pass


class ModelScanError(ModelRegistryError):
    pass


class ModelRegistryService:
    def __init__(
        self,
        *,
        store: ModelRegistryStore | None = None,
    ) -> None:
        self.store = (
            store
            or ModelRegistryStore()
        )

    def list_models(
        self,
    ) -> ModelRegistryListResponse:
        models = self.store.list_models()

        return ModelRegistryListResponse(
            count=len(models),
            models=models,
        )

    def get_model(
        self,
        model_id: str,
    ) -> RegisteredModel | None:
        return self.store.get_model(
            model_id
        )

    def require_model(
        self,
        model_id: str,
    ) -> RegisteredModel:
        model = self.get_model(
            model_id
        )

        if model is None:
            raise ModelNotFoundError(
                f"Model '{model_id}' was not found."
            )

        return model

    def delete_model(
        self,
        model_id: str,
    ) -> RegisteredModel:
        removed = self.store.delete_model(
            model_id
        )

        if removed is None:
            raise ModelNotFoundError(
                f"Model '{model_id}' was not found."
            )

        return removed

    def configured_directories(
        self,
    ) -> list[str]:
        raw = os.getenv(
            "MGAI_MODEL_DIRECTORIES",
            "",
        )

        return [
            item.strip()
            for item in raw.split(";")
            if item.strip()
        ]

    def default_recursive(
        self,
    ) -> bool:
        raw = os.getenv(
            "MGAI_MODEL_SCAN_RECURSIVE",
            "1",
        ).strip().lower()

        return raw not in {
            "0",
            "false",
            "no",
            "off",
        }

    def scan(
        self,
        *,
        directories: list[str] | None = None,
        recursive: bool | None = None,
    ) -> ModelScanResponse:
        configured = (
            directories
            if directories is not None
            else self.configured_directories()
        )

        roots = self._resolve_roots(
            configured
        )

        if not roots:
            raise ModelScanError(
                "No model directories are configured."
            )

        recursive = (
            self.default_recursive()
            if recursive is None
            else recursive
        )

        existing_models = {
            model.model_id: model
            for model
            in self.store.list_models()
        }

        existing_by_path = {
            model.path: model
            for model
            in existing_models.values()
        }

        discovered_paths: set[str] = set()
        scanned_models: list[RegisteredModel] = []

        added = 0
        updated = 0
        unchanged = 0
        errors = 0

        for root in roots:
            iterator = (
                root.rglob("*")
                if recursive
                else root.glob("*")
            )

            for path in iterator:
                if (
                    not path.is_file()
                    or path.suffix.lower()
                    != ".gguf"
                    or path.name.startswith("._")
                ):
                    continue

                resolved_path = str(
                    path.resolve()
                )

                discovered_paths.add(
                    resolved_path
                )

                previous = existing_by_path.get(
                    resolved_path
                )

                try:
                    stat = path.stat()

                    fingerprint = (
                        f"{stat.st_size}:"
                        f"{stat.st_mtime_ns}"
                    )

                    if (
                        previous is not None
                        and previous.fingerprint
                        == fingerprint
                        and previous.status
                        == ModelStatus.AVAILABLE
                    ):
                        scanned_models.append(
                            previous
                        )

                        unchanged += 1
                        continue

                    model = self._inspect_model(
                        path,
                        previous=previous,
                    )

                except Exception as error:
                    model = self._error_model(
                        path,
                        error=str(error),
                        previous=previous,
                    )

                    errors += 1

                self.store.save_model(model)
                scanned_models.append(model)

                if previous is None:
                    added += 1
                else:
                    updated += 1

        missing = 0

        for existing in existing_models.values():
            if existing.path in discovered_paths:
                continue

            existing_path = Path(
                existing.path
            )

            belongs_to_scan = any(
                self._is_under(
                    existing_path,
                    root,
                )
                for root in roots
            )

            if not belongs_to_scan:
                continue

            if existing.status == ModelStatus.MISSING:
                continue

            missing_model = existing.model_copy(
                update={
                    "status": ModelStatus.MISSING,
                    "error": (
                        "The registered model file "
                        "no longer exists."
                    ),
                    "updated_at": utc_now(),
                    "last_scanned_at": utc_now(),
                }
            )

            self.store.save_model(
                missing_model
            )

            missing += 1

        return ModelScanResponse(
            roots=[
                str(root)
                for root in roots
            ],
            discovered=len(discovered_paths),
            added=added,
            updated=updated,
            unchanged=unchanged,
            missing=missing,
            errors=errors,
            models=sorted(
                scanned_models,
                key=lambda model: (
                    model.name.lower(),
                    model.path.lower(),
                ),
            ),
        )

    def _inspect_model(
        self,
        path: Path,
        *,
        previous: RegisteredModel | None,
    ) -> RegisteredModel:
        stat = path.stat()
        inspection = read_gguf_metadata(
            path
        )

        metadata = inspection.values

        architecture = self._string(
            metadata,
            "general.architecture",
        )

        context_length = (
            integer_value(
                metadata,
                f"{architecture}.context_length",
            )
            if architecture
            else None
        )

        embedding_length = (
            integer_value(
                metadata,
                f"{architecture}.embedding_length",
            )
            if architecture
            else None
        )

        block_count = (
            integer_value(
                metadata,
                f"{architecture}.block_count",
            )
            if architecture
            else None
        )

        expert_count = (
            integer_value(
                metadata,
                f"{architecture}.expert_count",
            )
            if architecture
            else None
        )

        expert_used_count = (
            integer_value(
                metadata,
                (
                    f"{architecture}."
                    "expert_used_count"
                ),
            )
            if architecture
            else None
        )

        chat_template = self._chat_template(
            metadata
        )

        chat_template_sha256 = None
        chat_template_preview = None

        if chat_template:
            chat_template_sha256 = (
                hashlib.sha256(
                    chat_template.encode(
                        "utf-8"
                    )
                ).hexdigest()
            )

            normalized_template = (
                " ".join(
                    chat_template.split()
                )
            )

            chat_template_preview = (
                normalized_template[:240]
            )

        file_type_code = integer_value(
            metadata,
            "general.file_type",
        )

        model_id = self._model_id(
            path
        )

        name = (
            self._string(
                metadata,
                "general.name",
            )
            or path.stem
        )

        modified_at = datetime.fromtimestamp(
            stat.st_mtime,
            tz=timezone.utc,
        )

        selected_metadata = (
            self._selected_metadata(
                metadata,
                architecture=architecture,
            )
        )

        shard_count = integer_value(
            metadata,
            "split.count",
        )

        shard_number = integer_value(
            metadata,
            "split.no",
        )

        return RegisteredModel(
            model_id=model_id,
            status=ModelStatus.AVAILABLE,
            name=name,
            file_name=path.name,
            format="gguf",
            format_version=inspection.version,
            path=str(path.resolve()),
            directory=str(
                path.parent.resolve()
            ),
            runtime_model_path=(
                f"/models/{path.name}"
            ),
            size_bytes=stat.st_size,
            modified_at=modified_at,
            fingerprint=(
                f"{stat.st_size}:"
                f"{stat.st_mtime_ns}"
            ),
            architecture=architecture,
            model_type=self._string(
                metadata,
                "general.type",
            ),
            quantization=quantization_name(
                metadata,
                path.name,
            ),
            file_type_code=file_type_code,
            quantization_version=(
                integer_value(
                    metadata,
                    (
                        "general."
                        "quantization_version"
                    ),
                )
            ),
            context_length=context_length,
            embedding_length=embedding_length,
            block_count=block_count,
            expert_count=expert_count,
            expert_used_count=(
                expert_used_count
            ),
            size_label=self._string(
                metadata,
                "general.size_label",
            ),
            finetune=self._string(
                metadata,
                "general.finetune",
            ),
            author=self._string(
                metadata,
                "general.author",
            ),
            organization=self._string(
                metadata,
                "general.organization",
            ),
            license=self._string(
                metadata,
                "general.license",
            ),
            source_url=(
                self._string(
                    metadata,
                    "general.source.repo_url",
                )
                or self._string(
                    metadata,
                    "general.repo_url",
                )
                or self._string(
                    metadata,
                    "general.url",
                )
            ),
            tokenizer_model=self._string(
                metadata,
                "tokenizer.ggml.model",
            ),
            tokenizer_pre=self._string(
                metadata,
                "tokenizer.ggml.pre",
            ),
            chat_template_present=bool(
                chat_template
            ),
            chat_template_sha256=(
                chat_template_sha256
            ),
            chat_template_preview=(
                chat_template_preview
            ),
            tags=self._string_list(
                metadata,
                "general.tags",
            ),
            languages=self._string_list(
                metadata,
                "general.languages",
            ),
            tensor_count=(
                inspection.tensor_count
            ),
            metadata_count=(
                inspection.metadata_count
            ),
            shard_count=shard_count,
            shard_number=shard_number,
            metadata=selected_metadata,
            error=None,
            created_at=(
                previous.created_at
                if previous
                else utc_now()
            ),
            updated_at=utc_now(),
            last_scanned_at=utc_now(),
        )

    def _error_model(
        self,
        path: Path,
        *,
        error: str,
        previous: RegisteredModel | None,
    ) -> RegisteredModel:
        stat = path.stat()

        return RegisteredModel(
            model_id=self._model_id(path),
            status=ModelStatus.ERROR,
            name=path.stem,
            file_name=path.name,
            path=str(path.resolve()),
            directory=str(
                path.parent.resolve()
            ),
            runtime_model_path=(
                f"/models/{path.name}"
            ),
            size_bytes=stat.st_size,
            modified_at=datetime.fromtimestamp(
                stat.st_mtime,
                tz=timezone.utc,
            ),
            fingerprint=(
                f"{stat.st_size}:"
                f"{stat.st_mtime_ns}"
            ),
            error=error,
            created_at=(
                previous.created_at
                if previous
                else utc_now()
            ),
            updated_at=utc_now(),
            last_scanned_at=utc_now(),
        )

    @staticmethod
    def _resolve_roots(
        directories: list[str],
    ) -> list[Path]:
        roots: list[Path] = []
        seen: set[str] = set()

        for raw_directory in directories:
            expanded = Path(
                raw_directory
            ).expanduser()

            try:
                resolved = expanded.resolve()
            except OSError:
                continue

            key = str(resolved)

            if key in seen:
                continue

            if (
                not resolved.exists()
                or not resolved.is_dir()
            ):
                continue

            seen.add(key)
            roots.append(resolved)

        return roots

    @staticmethod
    def _model_id(
        path: Path,
    ) -> str:
        digest = hashlib.sha256(
            str(path.resolve()).encode(
                "utf-8"
            )
        ).hexdigest()[:16]

        return f"mdl_{digest}"

    @staticmethod
    def _string(
        metadata: dict[str, Any],
        key: str,
    ) -> str | None:
        value = metadata.get(key)

        if isinstance(value, str):
            stripped = value.strip()

            if stripped:
                return stripped

        return None

    @staticmethod
    def _string_list(
        metadata: dict[str, Any],
        key: str,
    ) -> list[str]:
        value = metadata.get(key)

        if not isinstance(value, list):
            return []

        return [
            item
            for item in value
            if isinstance(item, str)
        ]

    @staticmethod
    def _chat_template(
        metadata: dict[str, Any],
    ) -> str | None:
        direct = metadata.get(
            "tokenizer.chat_template"
        )

        if isinstance(direct, str):
            return direct

        templates = metadata.get(
            "tokenizer.chat_templates"
        )

        if isinstance(templates, list):
            strings = [
                item
                for item in templates
                if isinstance(item, str)
            ]

            if strings:
                return "\n".join(strings)

        return None

    @staticmethod
    def _selected_metadata(
        metadata: dict[str, Any],
        *,
        architecture: str | None,
    ) -> dict[str, Any]:
        selected_keys = {
            "general.architecture",
            "general.type",
            "general.name",
            "general.basename",
            "general.size_label",
            "general.finetune",
            "general.file_type",
            "general.quantization_version",
            "general.author",
            "general.organization",
            "general.license",
            "general.repo_url",
            "general.source.repo_url",
            "tokenizer.ggml.model",
            "tokenizer.ggml.pre",
            "split.count",
            "split.no",
        }

        if architecture:
            selected_keys.update(
                {
                    f"{architecture}.context_length",
                    f"{architecture}.embedding_length",
                    f"{architecture}.block_count",
                    f"{architecture}.expert_count",
                    (
                        f"{architecture}."
                        "expert_used_count"
                    ),
                }
            )

        return {
            key: metadata[key]
            for key in sorted(
                selected_keys
            )
            if key in metadata
        }

    @staticmethod
    def _is_under(
        path: Path,
        root: Path,
    ) -> bool:
        try:
            path.resolve().relative_to(
                root.resolve()
            )

            return True

        except ValueError:
            return False
