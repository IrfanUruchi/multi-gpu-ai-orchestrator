from __future__ import annotations

import pytest

from backend.huggingface_download.service import (
    HuggingFaceDownloadError,
    expand_sharded_files,
    safe_relative_file,
    validate_repo_id,
    validate_revision,
)


def test_repo_id_validation(
) -> None:
    assert validate_repo_id(
        "bartowski/Qwen3-8B-GGUF"
    ) == "bartowski/Qwen3-8B-GGUF"

    with pytest.raises(
        HuggingFaceDownloadError
    ):
        validate_repo_id(
            "not-a-repository"
        )


def test_revision_validation(
) -> None:
    assert validate_revision(
        "main"
    ) == "main"

    assert validate_revision(
        "refs/pr/12"
    ) == "refs/pr/12"

    with pytest.raises(
        HuggingFaceDownloadError
    ):
        validate_revision(
            "../secret"
        )


def test_only_safe_gguf_paths_are_allowed(
) -> None:
    assert str(
        safe_relative_file(
            "Q4_K_M/model.gguf"
        )
    ) == "Q4_K_M/model.gguf"

    for unsafe in (
        "../model.gguf",
        "/model.gguf",
        "model.safetensors",
    ):
        with pytest.raises(
            HuggingFaceDownloadError
        ):
            safe_relative_file(
                unsafe
            )


def test_sharded_gguf_selection_expands(
) -> None:
    files = [
        "model-00001-of-00003.gguf",
        "model-00002-of-00003.gguf",
        "model-00003-of-00003.gguf",
        "other.gguf",
    ]

    assert expand_sharded_files(
        files,
        "model-00002-of-00003.gguf",
    ) == files[:3]


def test_incomplete_shard_set_is_rejected(
) -> None:
    with pytest.raises(
        HuggingFaceDownloadError
    ):
        expand_sharded_files(
            [
                "model-00001-of-00003.gguf",
                "model-00003-of-00003.gguf",
            ],
            "model-00001-of-00003.gguf",
        )


def test_ui_token_is_persisted_and_masked(
    tmp_path,
    monkeypatch,
) -> None:
    from backend.huggingface_download.service import (
        HuggingFaceDownloadService,
    )

    auth_path = (
        tmp_path
        / "huggingface_auth.json"
    )

    state_path = (
        tmp_path
        / "huggingface_downloads.json"
    )

    monkeypatch.setenv(
        "MGAI_HF_AUTH_PATH",
        str(auth_path),
    )

    monkeypatch.setenv(
        "MGAI_HF_DOWNLOAD_STATE_PATH",
        str(state_path),
    )

    monkeypatch.delenv(
        "HF_TOKEN",
        raising=False,
    )

    monkeypatch.delenv(
        "HUGGING_FACE_HUB_TOKEN",
        raising=False,
    )

    service = (
        HuggingFaceDownloadService()
    )

    initial = service.auth_status()

    assert initial.configured is False
    assert initial.source == "none"

    saved = service.save_token(
        "hf_example_local_token_123456"
    )

    assert saved.configured is True
    assert saved.source == "ui"
    assert saved.masked_token
    assert (
        "example_local_token"
        not in saved.masked_token
    )

    assert auth_path.exists()

    if hasattr(
        auth_path.stat(),
        "st_mode",
    ):
        assert (
            auth_path.stat().st_mode
            & 0o777
        ) == 0o600

    cleared = service.clear_token()

    assert cleared.configured is False
    assert cleared.source == "none"
    assert not auth_path.exists()


def test_environment_token_is_fallback(
    tmp_path,
    monkeypatch,
) -> None:
    from backend.huggingface_download.service import (
        HuggingFaceDownloadService,
    )

    monkeypatch.setenv(
        "MGAI_HF_AUTH_PATH",
        str(
            tmp_path
            / "auth.json"
        ),
    )

    monkeypatch.setenv(
        "MGAI_HF_DOWNLOAD_STATE_PATH",
        str(
            tmp_path
            / "downloads.json"
        ),
    )

    monkeypatch.setenv(
        "HF_TOKEN",
        "hf_environment_token_123456",
    )

    service = (
        HuggingFaceDownloadService()
    )

    status = service.auth_status()

    assert status.configured is True
    assert status.source == "environment"

    override = service.save_token(
        "hf_ui_override_token_123456"
    )

    assert override.source == "ui"

    fallback = service.clear_token()

    assert fallback.configured is True
    assert fallback.source == "environment"
