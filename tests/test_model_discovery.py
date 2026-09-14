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
