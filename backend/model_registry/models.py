from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class ModelStatus(str, Enum):
    AVAILABLE = "available"
    MISSING = "missing"
    ERROR = "error"


class RegisteredModel(BaseModel):
    model_id: str
    status: ModelStatus

    name: str
    file_name: str
    format: str = "gguf"
    format_version: int | None = None

    path: str
    directory: str

    # Path used after mounting the model directory
    # into a llama.cpp container at /models.
    runtime_model_path: str

    size_bytes: int
    modified_at: datetime
    fingerprint: str

    architecture: str | None = None
    model_type: str | None = None
    quantization: str | None = None
    file_type_code: int | None = None
    quantization_version: int | None = None

    context_length: int | None = None
    embedding_length: int | None = None
    block_count: int | None = None
    expert_count: int | None = None
    expert_used_count: int | None = None

    size_label: str | None = None
    finetune: str | None = None
    author: str | None = None
    organization: str | None = None
    license: str | None = None
    source_url: str | None = None

    tokenizer_model: str | None = None
    tokenizer_pre: str | None = None

    chat_template_present: bool = False
    chat_template_sha256: str | None = None
    chat_template_preview: str | None = None

    tags: list[str] = Field(
        default_factory=list
    )

    languages: list[str] = Field(
        default_factory=list
    )

    tensor_count: int | None = None
    metadata_count: int | None = None

    shard_count: int | None = None
    shard_number: int | None = None

    metadata: dict[str, Any] = Field(
        default_factory=dict
    )

    error: str | None = None

    created_at: datetime = Field(
        default_factory=utc_now
    )

    updated_at: datetime = Field(
        default_factory=utc_now
    )

    last_scanned_at: datetime = Field(
        default_factory=utc_now
    )


class ModelRegistryListResponse(BaseModel):
    count: int
    models: list[RegisteredModel]


class ModelScanRequest(BaseModel):
    directories: list[str] | None = None
    recursive: bool | None = None


class ModelScanResponse(BaseModel):
    roots: list[str]

    discovered: int
    added: int
    updated: int
    unchanged: int
    missing: int
    errors: int

    models: list[RegisteredModel]
