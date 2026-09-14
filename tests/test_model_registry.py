from __future__ import annotations

import struct
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.model_registry.router as api
from backend.model_registry.gguf import (
    ARRAY,
    STRING,
    UINT16,
    UINT32,
    UINT64,
    read_gguf_metadata,
)
from backend.model_registry.models import (
    ModelStatus,
)
from backend.model_registry.service import (
    ModelRegistryService,
)
from backend.model_registry.store import (
    ModelRegistryStore,
)


def write_string(
    stream,
    value: str,
) -> None:
    encoded = value.encode("utf-8")

    stream.write(
        struct.pack("<Q", len(encoded))
    )

    stream.write(encoded)


def write_value(
    stream,
    value_type: int,
    value,
) -> None:
    if value_type == STRING:
        write_string(stream, value)
        return

    if value_type == UINT16:
        stream.write(
            struct.pack("<H", value)
        )
        return

    if value_type == UINT32:
        stream.write(
            struct.pack("<I", value)
        )
        return

    if value_type == UINT64:
        stream.write(
            struct.pack("<Q", value)
        )
        return

    if value_type == ARRAY:
        element_type, items = value

        stream.write(
            struct.pack("<I", element_type)
        )

        stream.write(
            struct.pack("<Q", len(items))
        )

        for item in items:
            write_value(
                stream,
                element_type,
                item,
            )

        return

    raise AssertionError(
        f"Unsupported test type {value_type}"
    )


def create_test_gguf(
    path: Path,
) -> None:
    metadata = [
        (
            "general.architecture",
            STRING,
            "llama",
        ),
        (
            "general.name",
            STRING,
            "Registry Test Model",
        ),
        (
            "general.type",
            STRING,
            "model",
        ),
        (
            "general.file_type",
            UINT32,
            14,
        ),
        (
            "general.quantization_version",
            UINT32,
            2,
        ),
        (
            "general.size_label",
            STRING,
            "13B",
        ),
        (
            "llama.context_length",
            UINT64,
            4096,
        ),
        (
            "llama.embedding_length",
            UINT64,
            5120,
        ),
        (
            "llama.block_count",
            UINT64,
            40,
        ),
        (
            "tokenizer.ggml.model",
            STRING,
            "llama",
        ),
        (
            "tokenizer.chat_template",
            STRING,
            "{{ messages }}",
        ),
        (
            "general.tags",
            ARRAY,
            (
                STRING,
                ["chat", "test"],
            ),
        ),
        (
            "split.count",
            UINT16,
            1,
        ),
    ]

    with path.open("wb") as stream:
        stream.write(b"GGUF")
        stream.write(
            struct.pack("<I", 3)
        )
        stream.write(
            struct.pack("<Q", 0)
        )
        stream.write(
            struct.pack(
                "<Q",
                len(metadata),
            )
        )

        for key, value_type, value in metadata:
            write_string(stream, key)

            stream.write(
                struct.pack(
                    "<I",
                    value_type,
                )
            )

            write_value(
                stream,
                value_type,
                value,
            )


def build_service(
    tmp_path,
) -> ModelRegistryService:
    return ModelRegistryService(
        store=ModelRegistryStore(
            tmp_path
            / "model_registry.json"
        )
    )


def test_reads_gguf_metadata(
    tmp_path,
) -> None:
    model_path = (
        tmp_path / "model.Q4_K_S.gguf"
    )

    create_test_gguf(model_path)

    metadata = read_gguf_metadata(
        model_path
    )

    assert metadata.version == 3
    assert metadata.tensor_count == 0
    assert (
        metadata.values[
            "general.architecture"
        ]
        == "llama"
    )
    assert (
        metadata.values[
            "llama.context_length"
        ]
        == 4096
    )
    assert metadata.values[
        "general.tags"
    ] == ["chat", "test"]


def test_scan_registers_model(
    tmp_path,
) -> None:
    models = tmp_path / "models"
    models.mkdir()

    model_path = (
        models / "model.Q4_K_S.gguf"
    )

    create_test_gguf(model_path)

    service = build_service(tmp_path)

    result = service.scan(
        directories=[str(models)]
    )

    assert result.discovered == 1
    assert result.added == 1
    assert result.errors == 0

    registered = result.models[0]

    assert registered.status == (
        ModelStatus.AVAILABLE
    )

    assert registered.name == (
        "Registry Test Model"
    )

    assert registered.architecture == (
        "llama"
    )

    assert registered.quantization == (
        "Q4_K_S"
    )

    assert registered.context_length == 4096

    assert (
        registered.chat_template_present
        is True
    )

    assert registered.runtime_model_path == (
        "/models/model.Q4_K_S.gguf"
    )


def test_unchanged_model_is_not_reparsed(
    tmp_path,
) -> None:
    models = tmp_path / "models"
    models.mkdir()

    create_test_gguf(
        models / "model.gguf"
    )

    service = build_service(tmp_path)

    first = service.scan(
        directories=[str(models)]
    )

    second = service.scan(
        directories=[str(models)]
    )

    assert first.added == 1
    assert second.unchanged == 1
    assert second.updated == 0


def test_missing_model_is_marked_missing(
    tmp_path,
) -> None:
    models = tmp_path / "models"
    models.mkdir()

    model_path = models / "model.gguf"
    create_test_gguf(model_path)

    service = build_service(tmp_path)

    first = service.scan(
        directories=[str(models)]
    )

    model_id = first.models[0].model_id

    model_path.unlink()

    second = service.scan(
        directories=[str(models)]
    )

    assert second.missing == 1

    stored = service.require_model(
        model_id
    )

    assert stored.status == (
        ModelStatus.MISSING
    )


def test_registry_persists_between_services(
    tmp_path,
) -> None:
    models = tmp_path / "models"
    models.mkdir()

    create_test_gguf(
        models / "model.gguf"
    )

    store_path = (
        tmp_path / "registry.json"
    )

    first = ModelRegistryService(
        store=ModelRegistryStore(
            store_path
        )
    )

    first.scan(
        directories=[str(models)]
    )

    second = ModelRegistryService(
        store=ModelRegistryStore(
            store_path
        )
    )

    assert second.list_models().count == 1


def test_model_registry_api(
    tmp_path,
    monkeypatch,
) -> None:
    models = tmp_path / "models"
    models.mkdir()

    create_test_gguf(
        models / "model.gguf"
    )

    service = build_service(tmp_path)

    monkeypatch.setattr(
        api,
        "_service",
        service,
    )

    app = FastAPI()
    app.include_router(api.router)

    client = TestClient(app)

    scan_response = client.post(
        "/api/v1/models/scan",
        json={
            "directories": [
                str(models)
            ],
            "recursive": True,
        },
    )

    assert scan_response.status_code == 200
    assert (
        scan_response.json()["discovered"]
        == 1
    )

    list_response = client.get(
        "/api/v1/models"
    )

    assert list_response.status_code == 200
    assert list_response.json()["count"] == 1

    model_id = (
        list_response.json()["models"][0]
        ["model_id"]
    )

    get_response = client.get(
        f"/api/v1/models/{model_id}"
    )

    assert get_response.status_code == 200
    assert (
        get_response.json()["architecture"]
        == "llama"
    )



def test_scan_ignores_appledouble_sidecars(
    tmp_path,
) -> None:
    models = tmp_path / "models"
    models.mkdir()

    create_test_gguf(
        models / "model.gguf"
    )

    (
        models / "._model.gguf"
    ).write_bytes(
        b"not-a-real-gguf"
    )

    service = build_service(tmp_path)

    result = service.scan(
        directories=[str(models)]
    )

    assert result.discovered == 1
    assert result.added == 1
    assert result.errors == 0
    assert len(result.models) == 1
    assert (
        result.models[0].file_name
        == "model.gguf"
    )
