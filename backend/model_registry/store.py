from __future__ import annotations

import json
import os
import threading
from pathlib import Path

from backend.model_registry.models import (
    RegisteredModel,
)


class ModelRegistryStoreError(Exception):
    pass


class ModelRegistryStore:
    def __init__(
        self,
        path: str | Path | None = None,
    ) -> None:
        configured = (
            path
            or os.getenv(
                "MGAI_MODEL_REGISTRY_PATH",
                "data/model_registry.json",
            )
        )

        self.path = Path(configured)
        self._lock = threading.RLock()

    def list_models(
        self,
    ) -> list[RegisteredModel]:
        with self._lock:
            models = list(
                self._load_unlocked().values()
            )

        return sorted(
            models,
            key=lambda model: (
                model.name.lower(),
                model.path.lower(),
            ),
        )

    def get_model(
        self,
        model_id: str,
    ) -> RegisteredModel | None:
        with self._lock:
            return self._load_unlocked().get(
                model_id
            )

    def save_model(
        self,
        model: RegisteredModel,
    ) -> RegisteredModel:
        with self._lock:
            models = self._load_unlocked()
            models[model.model_id] = model
            self._write_unlocked(models)

        return model

    def delete_model(
        self,
        model_id: str,
    ) -> RegisteredModel | None:
        with self._lock:
            models = self._load_unlocked()
            removed = models.pop(
                model_id,
                None,
            )

            if removed is not None:
                self._write_unlocked(models)

        return removed

    def _load_unlocked(
        self,
    ) -> dict[str, RegisteredModel]:
        if not self.path.exists():
            return {}

        try:
            payload = json.loads(
                self.path.read_text(
                    encoding="utf-8"
                )
            )
        except (
            OSError,
            json.JSONDecodeError,
        ) as error:
            raise ModelRegistryStoreError(
                f"Could not read model registry: "
                f"{error}"
            ) from error

        if not isinstance(payload, dict):
            raise ModelRegistryStoreError(
                "Model registry root must be "
                "a JSON object."
            )

        raw_models = payload.get(
            "models",
            [],
        )

        if not isinstance(raw_models, list):
            raise ModelRegistryStoreError(
                "Model registry models must be "
                "a JSON array."
            )

        models: dict[str, RegisteredModel] = {}

        try:
            for raw_model in raw_models:
                model = RegisteredModel.model_validate(
                    raw_model
                )

                models[model.model_id] = model

        except Exception as error:
            raise ModelRegistryStoreError(
                f"Invalid model registry data: "
                f"{error}"
            ) from error

        return models

    def _write_unlocked(
        self,
        models: dict[str, RegisteredModel],
    ) -> None:
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = {
            "version": 1,
            "models": [
                model.model_dump(
                    mode="json"
                )
                for model in sorted(
                    models.values(),
                    key=lambda item: (
                        item.name.lower(),
                        item.path.lower(),
                    ),
                )
            ],
        }

        temporary_path = self.path.with_suffix(
            self.path.suffix + ".tmp"
        )

        try:
            temporary_path.write_text(
                json.dumps(
                    payload,
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            os.replace(
                temporary_path,
                self.path,
            )

        except OSError as error:
            try:
                temporary_path.unlink(
                    missing_ok=True
                )
            except OSError:
                pass

            raise ModelRegistryStoreError(
                f"Could not write model registry: "
                f"{error}"
            ) from error
