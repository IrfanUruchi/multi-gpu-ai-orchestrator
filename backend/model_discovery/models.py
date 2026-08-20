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
