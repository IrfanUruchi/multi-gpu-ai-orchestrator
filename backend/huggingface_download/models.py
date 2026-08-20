from __future__ import annotations

from pydantic import BaseModel, Field


class HuggingFaceFile(BaseModel):
    path: str
    size_bytes: int | None = None
    sharded: bool = False
    shard_count: int | None = None


class HuggingFaceRepository(BaseModel):
    repo_id: str
    revision: str
    private: bool = False
    gated: bool = False
    token_configured: bool = False
    files: list[HuggingFaceFile] = Field(
        default_factory=list
    )


class HuggingFaceDownloadRequest(BaseModel):
    repo_id: str
    filename: str
    revision: str = "main"
    overwrite: bool = False


class HuggingFaceDownloadTask(BaseModel):
    task_id: str
    repo_id: str
    revision: str
    files: list[str]
    destination_directory: str
    status: str
    current_file: str | None = None
    bytes_downloaded: int = 0
    bytes_total: int = 0
    progress_percent: float = 0.0
    error: str | None = None
    created_at: str
    updated_at: str


class HuggingFaceDownloadList(BaseModel):
    downloads: list[HuggingFaceDownloadTask] = Field(
        default_factory=list
    )


class HuggingFaceAuthRequest(BaseModel):
    token: str = Field(
        min_length=8,
        max_length=4096,
    )


class HuggingFaceAuthStatus(BaseModel):
    configured: bool
    source: str
    masked_token: str | None = None
