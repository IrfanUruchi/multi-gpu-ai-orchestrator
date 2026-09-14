#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="premium-ui-huggingface-v6-2"
IMAGE_LOCAL="multi-gpu-ai-orchestrator:local"
IMAGE_PREVIEW="multi-gpu-ai-orchestrator:premium-v6-2-preview"
CONTAINER="mgai-control-plane"

TRACKED_FILES=(
  "backend/main.py"
  "backend/web_ui/static/index.html"
  "backend/web_ui/static/app.css"
  "backend/web_ui/static/app.js"
  "tests/test_web_ui.py"
  "requirements-control-plane.txt"
  "compose.yaml"
)

OPTIONAL_TRACKED_FILES=(
  ".env.example"
)

NEW_PATHS=(
  "backend/huggingface_download"
  "tests/test_huggingface_download.py"
)

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "=========================================================="
echo " Multi-GPU AI Orchestrator — Premium UI + Hugging Face V6.2"
echo "=========================================================="
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
  || fail ".venv/bin/python is missing."

[[ -f backend/web_ui/static/app.js ]] \
  || fail "Current frontend source is missing."

grep -Fq "CHAT_FIRST_V6_CONTROLLER" \
  backend/web_ui/static/app.js \
  || fail "Chat-First V6 is not installed."

grep -Fq "CHAT_FIRST_V6_1_READABILITY" \
  backend/web_ui/static/app.css \
  || fail "V6.1 readability pass is not installed."

echo "🔎 Verifying the working tree..."

ALLOWED_EXISTING=(
  "backend/web_ui/static/index.html"
  "backend/web_ui/static/app.css"
  "backend/web_ui/static/app.js"
  "tests/test_web_ui.py"
)

mapfile -t EXISTING_CHANGES < <(
  {
    git diff --name-only
    git diff --cached --name-only
  } | sort -u
)

for changed in "${EXISTING_CHANGES[@]}"; do
    allowed=0

    for expected in "${ALLOWED_EXISTING[@]}"; do
        if [[ "$changed" == "$expected" ]]; then
            allowed=1
            break
        fi
    done

    [[ "$allowed" -eq 1 ]] \
      || fail "Unexpected tracked change exists: $changed"
done

echo "✅ Existing changes are limited to the approved V6 preview files."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP_DIR=".backups/${MILESTONE}/${STAMP}"
mkdir -p "$BACKUP_DIR"

touch .git/info/exclude
grep -qxF ".backups/" .git/info/exclude \
  || printf '\n.backups/\n' >> .git/info/exclude

echo
echo "📦 Backing up the current project state..."

for file in "${TRACKED_FILES[@]}"; do
    [[ -f "$file" ]] || fail "Required file is missing: $file"

    mkdir -p "$BACKUP_DIR/$(dirname "$file")"
    cp -a "$file" "$BACKUP_DIR/$file"
done

for file in "${OPTIONAL_TRACKED_FILES[@]}"; do
    if [[ -f "$file" ]]; then
        mkdir -p "$BACKUP_DIR/$(dirname "$file")"
        cp -a "$file" "$BACKUP_DIR/$file"
    fi
done

if [[ -f .env ]]; then
    cp -a .env "$BACKUP_DIR/.env"
    touch "$BACKUP_DIR/.env.existed"
fi

for path in "${NEW_PATHS[@]}"; do
    if [[ -e "$path" ]]; then
        fail "New V6.2 path already exists: $path"
    fi
done

echo "✅ Backup created at $BACKUP_DIR"

echo
echo "📁 Configuring a Docker-safe model download directory..."

CURRENT_DOWNLOAD_DIR="$(
    awk -F= '
        $1 == "MGAI_MODEL_DOWNLOAD_DIR" {
            sub(/^[^=]*=/, "")
            print
            exit
        }
    ' .env 2>/dev/null || true
)"

if [[ -n "$CURRENT_DOWNLOAD_DIR" ]]; then
    DOWNLOAD_DIR="$CURRENT_DOWNLOAD_DIR"
elif [[ -d /mnt/g && -w /mnt/g ]]; then
    DOWNLOAD_DIR="/mnt/g/MGAI/models"
else
    DOWNLOAD_DIR="$(pwd)/data/downloaded-models"
fi

[[ "$DOWNLOAD_DIR" = /* ]] \
  || fail "MGAI_MODEL_DOWNLOAD_DIR must be an absolute path."

mkdir -p "$DOWNLOAD_DIR"

touch .env

if grep -q '^MGAI_MODEL_DOWNLOAD_DIR=' .env; then
    sed -i \
      "s|^MGAI_MODEL_DOWNLOAD_DIR=.*$|MGAI_MODEL_DOWNLOAD_DIR=$DOWNLOAD_DIR|" \
      .env
else
    printf '\nMGAI_MODEL_DOWNLOAD_DIR=%s\n' "$DOWNLOAD_DIR" >> .env
fi

export MGAI_MODEL_DOWNLOAD_DIR="$DOWNLOAD_DIR"

echo "✅ Downloads will be stored at:"
echo "   $DOWNLOAD_DIR"
echo
echo "   Public Hugging Face repositories need no token."
echo "   For private/gated repositories, set HF_TOKEN in .env."

echo
echo "🧠 Installing the Hugging Face download backend..."

mkdir -p backend/huggingface_download

cat > backend/huggingface_download/__init__.py <<'PY'
"""Hugging Face GGUF discovery and download support."""
PY

cat > backend/huggingface_download/models.py <<'PY'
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
PY

cat > backend/huggingface_download/service.py <<'PY'
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

import httpx
from huggingface_hub import HfApi, hf_hub_url

from backend.huggingface_download.models import (
    HuggingFaceDownloadList,
    HuggingFaceDownloadRequest,
    HuggingFaceDownloadTask,
    HuggingFaceFile,
    HuggingFaceRepository,
)
from backend.model_registry.service import (
    ModelRegistryService,
)


_REPO_ID_PATTERN = re.compile(
    r"^[A-Za-z0-9][A-Za-z0-9_.-]*/"
    r"[A-Za-z0-9][A-Za-z0-9_.-]*$"
)

_SHARD_PATTERN = re.compile(
    r"^(?P<prefix>.+)-"
    r"(?P<index>[0-9]{5})-of-"
    r"(?P<count>[0-9]{5})"
    r"\.gguf$",
    re.IGNORECASE,
)

_TERMINAL_STATUSES = {
    "completed",
    "cancelled",
    "error",
    "interrupted",
}


class HuggingFaceDownloadError(
    RuntimeError
):
    pass


def utc_now() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def validate_repo_id(
    repo_id: str,
) -> str:
    value = str(repo_id or "").strip()

    if not _REPO_ID_PATTERN.fullmatch(
        value
    ):
        raise HuggingFaceDownloadError(
            "Repository must use the form "
            "'owner/model-name'."
        )

    return value


def validate_revision(
    revision: str,
) -> str:
    value = str(
        revision or "main"
    ).strip()

    if (
        not value
        or value.startswith("/")
        or ".." in value.split("/")
        or "\x00" in value
    ):
        raise HuggingFaceDownloadError(
            "Invalid repository revision."
        )

    return value


def safe_relative_file(
    filename: str,
) -> PurePosixPath:
    value = str(filename or "").strip()
    path = PurePosixPath(value)

    if (
        not value
        or path.is_absolute()
        or any(
            part in {"", ".", ".."}
            for part in path.parts
        )
        or path.suffix.lower() != ".gguf"
    ):
        raise HuggingFaceDownloadError(
            "Only safe GGUF repository paths "
            "can be downloaded."
        )

    return path


def safe_slug(
    value: str,
) -> str:
    normalized = re.sub(
        r"[^A-Za-z0-9_.-]+",
        "--",
        value,
    ).strip("-.")

    return normalized or "model"


def file_size_from_sibling(
    sibling: Any,
) -> int | None:
    direct = getattr(
        sibling,
        "size",
        None,
    )

    if isinstance(direct, int):
        return direct

    lfs = getattr(
        sibling,
        "lfs",
        None,
    )

    if isinstance(lfs, dict):
        size = lfs.get("size")

        if isinstance(size, int):
            return size

    size = getattr(
        lfs,
        "size",
        None,
    )

    if isinstance(size, int):
        return size

    return None


def expand_sharded_files(
    filenames: list[str],
    selected: str,
) -> list[str]:
    selected_path = safe_relative_file(
        selected
    )

    selected_name = (
        selected_path.name
    )

    match = _SHARD_PATTERN.match(
        selected_name
    )

    if not match:
        return [str(selected_path)]

    expected_count = int(
        match.group("count")
    )

    parent = selected_path.parent
    prefix = match.group("prefix")

    candidates: list[
        tuple[int, str]
    ] = []

    for filename in filenames:
        try:
            path = safe_relative_file(
                filename
            )
        except HuggingFaceDownloadError:
            continue

        if path.parent != parent:
            continue

        candidate = _SHARD_PATTERN.match(
            path.name
        )

        if not candidate:
            continue

        if (
            candidate.group("prefix")
            != prefix
            or int(
                candidate.group("count")
            )
            != expected_count
        ):
            continue

        candidates.append(
            (
                int(
                    candidate.group(
                        "index"
                    )
                ),
                str(path),
            )
        )

    candidates.sort(
        key=lambda item: item[0]
    )

    if len(candidates) != expected_count:
        raise HuggingFaceDownloadError(
            "The selected GGUF shard set is "
            "incomplete on Hugging Face."
        )

    return [
        filename
        for _, filename
        in candidates
    ]


class HuggingFaceDownloadService:
    def __init__(
        self,
    ) -> None:
        self._lock = threading.RLock()
        self._tasks: dict[
            str,
            dict[str, Any],
        ] = {}

        self._cancel_events: dict[
            str,
            threading.Event,
        ] = {}

        self._state_path = Path(
            os.getenv(
                "MGAI_HF_DOWNLOAD_STATE_PATH",
                "/app/data/"
                "huggingface_downloads.json",
            )
        )

        self._load_state()

    def _token(
        self,
    ) -> str | None:
        value = (
            os.getenv("HF_TOKEN")
            or os.getenv(
                "HUGGING_FACE_HUB_TOKEN"
            )
            or ""
        ).strip()

        return value or None

    def download_root(
        self,
    ) -> Path:
        path = Path(
            os.getenv(
                "MGAI_MODEL_DOWNLOAD_DIR",
                "/var/lib/mgai/models",
            )
        ).expanduser()

        if not path.is_absolute():
            raise HuggingFaceDownloadError(
                "MGAI_MODEL_DOWNLOAD_DIR "
                "must be absolute."
            )

        path.mkdir(
            parents=True,
            exist_ok=True,
        )

        return path.resolve()

    def _load_state(
        self,
    ) -> None:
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
            payload = {}

        downloads = payload.get(
            "downloads",
            [],
        )

        if not isinstance(
            downloads,
            list,
        ):
            downloads = []

        for task in downloads:
            if (
                not isinstance(task, dict)
                or not isinstance(
                    task.get("task_id"),
                    str,
                )
            ):
                continue

            if task.get("status") in {
                "queued",
                "downloading",
            }:
                task["status"] = (
                    "interrupted"
                )

                task["error"] = (
                    "The control plane restarted. "
                    "Start the same download again "
                    "to resume its partial file."
                )

                task["updated_at"] = (
                    utc_now()
                )

            self._tasks[
                task["task_id"]
            ] = task

    def _persist_state(
        self,
    ) -> None:
        self._state_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = (
            self._state_path
            .with_suffix(".tmp")
        )

        payload = {
            "downloads": list(
                self._tasks.values()
            )[-100:],
        }

        temporary.write_text(
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.replace(
            self._state_path
        )

    def _task_model(
        self,
        task: dict[str, Any],
    ) -> HuggingFaceDownloadTask:
        return (
            HuggingFaceDownloadTask
            .model_validate(task)
        )

    def inspect_repository(
        self,
        repo_id: str,
        revision: str = "main",
    ) -> HuggingFaceRepository:
        repo_id = validate_repo_id(
            repo_id
        )

        revision = validate_revision(
            revision
        )

        api = HfApi(
            token=self._token(),
        )

        try:
            information = api.model_info(
                repo_id=repo_id,
                revision=revision,
                files_metadata=True,
                token=self._token(),
            )
        except Exception as error:
            raise HuggingFaceDownloadError(
                "Hugging Face repository "
                f"inspection failed: {error}"
            ) from error

        files: list[
            HuggingFaceFile
        ] = []

        for sibling in (
            information.siblings
            or []
        ):
            path = str(
                getattr(
                    sibling,
                    "rfilename",
                    "",
                )
                or ""
            )

            if not path.lower().endswith(
                ".gguf"
            ):
                continue

            try:
                safe_relative_file(path)
            except HuggingFaceDownloadError:
                continue

            shard = _SHARD_PATTERN.match(
                PurePosixPath(path).name
            )

            files.append(
                HuggingFaceFile(
                    path=path,
                    size_bytes=(
                        file_size_from_sibling(
                            sibling
                        )
                    ),
                    sharded=bool(shard),
                    shard_count=(
                        int(
                            shard.group(
                                "count"
                            )
                        )
                        if shard
                        else None
                    ),
                )
            )

        files.sort(
            key=lambda item: (
                item.path.lower()
            )
        )

        return HuggingFaceRepository(
            repo_id=repo_id,
            revision=revision,
            private=bool(
                getattr(
                    information,
                    "private",
                    False,
                )
            ),
            gated=bool(
                getattr(
                    information,
                    "gated",
                    False,
                )
            ),
            token_configured=bool(
                self._token()
            ),
            files=files,
        )

    def list_downloads(
        self,
    ) -> HuggingFaceDownloadList:
        with self._lock:
            ordered = sorted(
                self._tasks.values(),
                key=lambda task:
                    task.get(
                        "created_at",
                        "",
                    ),
                reverse=True,
            )

            return (
                HuggingFaceDownloadList(
                    downloads=[
                        self._task_model(
                            task
                        )
                        for task in ordered
                    ],
                )
            )

    def require_download(
        self,
        task_id: str,
    ) -> HuggingFaceDownloadTask:
        with self._lock:
            task = self._tasks.get(
                task_id
            )

            if task is None:
                raise (
                    HuggingFaceDownloadError(
                        "Download task was "
                        "not found."
                    )
                )

            return self._task_model(
                task
            )

    def create_download(
        self,
        request:
            HuggingFaceDownloadRequest,
    ) -> HuggingFaceDownloadTask:
        repository = (
            self.inspect_repository(
                request.repo_id,
                request.revision,
            )
        )

        available = {
            file.path: file
            for file in repository.files
        }

        selected = str(
            safe_relative_file(
                request.filename
            )
        )

        if selected not in available:
            raise HuggingFaceDownloadError(
                "The selected GGUF file is "
                "not present in the repository."
            )

        selected_files = (
            expand_sharded_files(
                list(available),
                selected,
            )
        )

        root = self.download_root()

        destination = (
            root
            / safe_slug(
                repository.repo_id
            )
            / safe_slug(
                repository.revision
            )
        ).resolve()

        if (
            root != destination
            and root not in
                destination.parents
        ):
            raise HuggingFaceDownloadError(
                "Unsafe download destination."
            )

        destination.mkdir(
            parents=True,
            exist_ok=True,
        )

        total = sum(
            int(
                available[
                    filename
                ].size_bytes
                or 0
            )
            for filename
            in selected_files
        )

        if total > 0:
            free = shutil.disk_usage(
                destination
            ).free

            reserve = max(
                512 * 1024 * 1024,
                int(total * 0.05),
            )

            if free < total + reserve:
                raise HuggingFaceDownloadError(
                    "Not enough free disk space "
                    "for this model."
                )

        task_id = (
            "hf_"
            + uuid4().hex[:16]
        )

        now = utc_now()

        task: dict[str, Any] = {
            "task_id": task_id,
            "repo_id":
                repository.repo_id,
            "revision":
                repository.revision,
            "files": selected_files,
            "destination_directory":
                str(destination),
            "status": "queued",
            "current_file": None,
            "bytes_downloaded": 0,
            "bytes_total": total,
            "progress_percent": 0.0,
            "error": None,
            "created_at": now,
            "updated_at": now,
            "_overwrite":
                bool(request.overwrite),
            "_sizes": {
                filename: int(
                    available[
                        filename
                    ].size_bytes
                    or 0
                )
                for filename
                in selected_files
            },
        }

        cancel_event = (
            threading.Event()
        )

        with self._lock:
            self._tasks[task_id] = task
            self._cancel_events[
                task_id
            ] = cancel_event
            self._persist_state()

        thread = threading.Thread(
            target=self._run_download,
            args=(
                task_id,
                cancel_event,
            ),
            daemon=True,
            name=(
                "mgai-hf-download-"
                + task_id
            ),
        )

        thread.start()

        return self.require_download(
            task_id
        )

    def cancel_download(
        self,
        task_id: str,
    ) -> HuggingFaceDownloadTask:
        with self._lock:
            task = self._tasks.get(
                task_id
            )

            if task is None:
                raise (
                    HuggingFaceDownloadError(
                        "Download task was "
                        "not found."
                    )
                )

            if task["status"] in (
                _TERMINAL_STATUSES
            ):
                return self._task_model(
                    task
                )

            event = (
                self._cancel_events.get(
                    task_id
                )
            )

            if event is not None:
                event.set()

            task["status"] = (
                "cancelling"
            )

            task["updated_at"] = (
                utc_now()
            )

            self._persist_state()

            return self._task_model(
                task
            )

    def _set_task(
        self,
        task_id: str,
        **changes: Any,
    ) -> None:
        with self._lock:
            task = self._tasks[
                task_id
            ]

            task.update(changes)
            task["updated_at"] = (
                utc_now()
            )

            downloaded = int(
                task.get(
                    "bytes_downloaded",
                    0,
                )
                or 0
            )

            total = int(
                task.get(
                    "bytes_total",
                    0,
                )
                or 0
            )

            task[
                "progress_percent"
            ] = (
                min(
                    100.0,
                    downloaded
                    / total
                    * 100.0,
                )
                if total > 0
                else 0.0
            )

    def _persist_task(
        self,
    ) -> None:
        with self._lock:
            self._persist_state()

    def _run_download(
        self,
        task_id: str,
        cancel_event:
            threading.Event,
    ) -> None:
        with self._lock:
            task = dict(
                self._tasks[
                    task_id
                ]
            )

        destination = Path(
            task[
                "destination_directory"
            ]
        )

        sizes = dict(
            task.get(
                "_sizes",
                {},
            )
        )

        completed_before = 0

        try:
            self._set_task(
                task_id,
                status="downloading",
                error=None,
            )

            for filename in task[
                "files"
            ]:
                if cancel_event.is_set():
                    raise InterruptedError

                expected_size = int(
                    sizes.get(
                        filename,
                        0,
                    )
                    or 0
                )

                relative = (
                    safe_relative_file(
                        filename
                    )
                )

                target = (
                    destination
                    / Path(
                        *relative.parts
                    )
                ).resolve()

                if (
                    destination
                    != target
                    and destination
                    not in target.parents
                ):
                    raise (
                        HuggingFaceDownloadError(
                            "Unsafe destination path."
                        )
                    )

                target.parent.mkdir(
                    parents=True,
                    exist_ok=True,
                )

                self._set_task(
                    task_id,
                    current_file=filename,
                    bytes_downloaded=(
                        completed_before
                    ),
                )

                downloaded = (
                    self._download_file(
                        repo_id=task[
                            "repo_id"
                        ],
                        revision=task[
                            "revision"
                        ],
                        filename=filename,
                        destination=target,
                        expected_size=(
                            expected_size
                        ),
                        overwrite=bool(
                            task.get(
                                "_overwrite",
                                False,
                            )
                        ),
                        cancel_event=(
                            cancel_event
                        ),
                        progress=lambda
                            file_downloaded,
                            file_total:
                            self._progress(
                                task_id,
                                completed_before,
                                file_downloaded,
                                file_total,
                            ),
                    )
                )

                completed_before += (
                    downloaded
                )

                self._set_task(
                    task_id,
                    bytes_downloaded=(
                        completed_before
                    ),
                )

                self._persist_task()

            if cancel_event.is_set():
                raise InterruptedError

            try:
                ModelRegistryService().scan(
                    directories=[
                        str(destination)
                    ],
                    recursive=True,
                )
            except Exception as error:
                raise (
                    HuggingFaceDownloadError(
                        "Model downloaded but "
                        "registry scanning failed: "
                        f"{error}"
                    )
                ) from error

            self._set_task(
                task_id,
                status="completed",
                current_file=None,
                bytes_downloaded=max(
                    completed_before,
                    int(
                        task.get(
                            "bytes_total",
                            0,
                        )
                        or 0
                    ),
                ),
                error=None,
                progress_percent=100.0,
            )

        except InterruptedError:
            self._set_task(
                task_id,
                status="cancelled",
                error=None,
            )

        except Exception as error:
            self._set_task(
                task_id,
                status="error",
                error=str(error),
            )

        finally:
            with self._lock:
                stored = self._tasks[
                    task_id
                ]

                stored.pop(
                    "_overwrite",
                    None,
                )

                stored.pop(
                    "_sizes",
                    None,
                )

                self._cancel_events.pop(
                    task_id,
                    None,
                )

                self._persist_state()

    def _progress(
        self,
        task_id: str,
        completed_before: int,
        file_downloaded: int,
        file_total: int,
    ) -> None:
        with self._lock:
            task = self._tasks[
                task_id
            ]

            if (
                int(
                    task.get(
                        "bytes_total",
                        0,
                    )
                    or 0
                )
                <= 0
                and file_total > 0
            ):
                task[
                    "bytes_total"
                ] = (
                    completed_before
                    + file_total
                )

        self._set_task(
            task_id,
            bytes_downloaded=(
                completed_before
                + file_downloaded
            ),
        )

    def _download_file(
        self,
        *,
        repo_id: str,
        revision: str,
        filename: str,
        destination: Path,
        expected_size: int,
        overwrite: bool,
        cancel_event:
            threading.Event,
        progress: Any,
    ) -> int:
        partial = destination.with_name(
            destination.name + ".part"
        )

        if overwrite:
            destination.unlink(
                missing_ok=True
            )

            partial.unlink(
                missing_ok=True
            )

        if destination.exists():
            current = (
                destination.stat().st_size
            )

            if (
                expected_size <= 0
                or current
                == expected_size
            ):
                progress(
                    current,
                    current,
                )

                return current

            destination.unlink()

        existing = (
            partial.stat().st_size
            if partial.exists()
            else 0
        )

        url = hf_hub_url(
            repo_id=repo_id,
            filename=filename,
            revision=revision,
        )

        headers = {
            "user-agent":
                "multi-gpu-ai-orchestrator/"
                "huggingface-download-v1",
        }

        token = self._token()

        if token:
            headers[
                "authorization"
            ] = f"Bearer {token}"

        if existing > 0:
            headers["range"] = (
                f"bytes={existing}-"
            )

        timeout = httpx.Timeout(
            connect=30.0,
            read=None,
            write=60.0,
            pool=30.0,
        )

        with httpx.Client(
            follow_redirects=True,
            timeout=timeout,
        ) as client:
            with client.stream(
                "GET",
                url,
                headers=headers,
            ) as response:
                if (
                    response.status_code
                    == 416
                    and partial.exists()
                    and expected_size > 0
                    and existing
                    == expected_size
                ):
                    partial.replace(
                        destination
                    )

                    progress(
                        expected_size,
                        expected_size,
                    )

                    return expected_size

                response.raise_for_status()

                resumed = (
                    existing > 0
                    and response.status_code
                    == 206
                )

                if resumed:
                    mode = "ab"
                    downloaded = existing
                else:
                    mode = "wb"
                    downloaded = 0
                    existing = 0

                content_length = int(
                    response.headers.get(
                        "content-length",
                        "0",
                    )
                    or 0
                )

                total = (
                    existing
                    + content_length
                    if content_length > 0
                    else expected_size
                )

                last_persist = (
                    time.monotonic()
                )

                with partial.open(
                    mode
                ) as output:
                    for chunk in (
                        response.iter_bytes(
                            chunk_size=(
                                1024
                                * 1024
                            )
                        )
                    ):
                        if (
                            cancel_event
                            .is_set()
                        ):
                            raise (
                                InterruptedError
                            )

                        if not chunk:
                            continue

                        output.write(chunk)
                        downloaded += len(
                            chunk
                        )

                        progress(
                            downloaded,
                            total,
                        )

                        now = (
                            time.monotonic()
                        )

                        if (
                            now
                            - last_persist
                            >= 0.75
                        ):
                            self._persist_task()
                            last_persist = (
                                now
                            )

                if (
                    expected_size > 0
                    and downloaded
                    != expected_size
                ):
                    raise (
                        HuggingFaceDownloadError(
                            "Downloaded file size "
                            "does not match Hugging "
                            "Face metadata."
                        )
                    )

                partial.replace(
                    destination
                )

                progress(
                    downloaded,
                    downloaded,
                )

                return downloaded
PY

cat > backend/huggingface_download/router.py <<'PY'
from __future__ import annotations

import asyncio

from fastapi import (
    APIRouter,
    HTTPException,
    Query,
    status,
)

from backend.huggingface_download.models import (
    HuggingFaceDownloadList,
    HuggingFaceDownloadRequest,
    HuggingFaceDownloadTask,
    HuggingFaceRepository,
)
from backend.huggingface_download.service import (
    HuggingFaceDownloadError,
    HuggingFaceDownloadService,
)


router = APIRouter(
    prefix="/api/v1/huggingface",
    tags=["Hugging Face Models"],
)

_service = (
    HuggingFaceDownloadService()
)


def _http_error(
    error: HuggingFaceDownloadError,
) -> HTTPException:
    return HTTPException(
        status_code=(
            status.HTTP_400_BAD_REQUEST
        ),
        detail=str(error),
    )


@router.get(
    "/repository",
    response_model=
        HuggingFaceRepository,
)
async def inspect_repository(
    repo_id: str = Query(
        min_length=3,
    ),
    revision: str = Query(
        default="main",
        min_length=1,
    ),
) -> HuggingFaceRepository:
    try:
        return await asyncio.to_thread(
            _service.inspect_repository,
            repo_id,
            revision,
        )

    except HuggingFaceDownloadError as error:
        raise _http_error(
            error
        ) from error


@router.get(
    "/downloads",
    response_model=
        HuggingFaceDownloadList,
)
def list_downloads(
) -> HuggingFaceDownloadList:
    return _service.list_downloads()


@router.post(
    "/downloads",
    response_model=
        HuggingFaceDownloadTask,
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
async def create_download(
    request:
        HuggingFaceDownloadRequest,
) -> HuggingFaceDownloadTask:
    try:
        return await asyncio.to_thread(
            _service.create_download,
            request,
        )

    except HuggingFaceDownloadError as error:
        raise _http_error(
            error
        ) from error


@router.get(
    "/downloads/{task_id}",
    response_model=
        HuggingFaceDownloadTask,
)
def get_download(
    task_id: str,
) -> HuggingFaceDownloadTask:
    try:
        return _service.require_download(
            task_id
        )

    except HuggingFaceDownloadError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(error),
        ) from error


@router.post(
    "/downloads/{task_id}/cancel",
    response_model=
        HuggingFaceDownloadTask,
)
def cancel_download(
    task_id: str,
) -> HuggingFaceDownloadTask:
    try:
        return _service.cancel_download(
            task_id
        )

    except HuggingFaceDownloadError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(error),
        ) from error
PY

echo "✅ Hugging Face backend files created."

echo
echo "🔌 Registering the new API and Docker storage..."

.venv/bin/python - <<'PY'
from pathlib import Path

main_path = Path("backend/main.py")
main = main_path.read_text(
    encoding="utf-8"
)

import_line = (
    "from backend.huggingface_download.router "
    "import router as huggingface_download_router\n"
)

if import_line not in main:
    anchor = (
        "from backend.model_registry.router "
        "import router as model_registry_router\n"
    )

    if anchor not in main:
        raise SystemExit(
            "Could not find model registry import anchor."
        )

    main = main.replace(
        anchor,
        anchor + import_line,
        1,
    )

include_line = (
    "app.include_router("
    "huggingface_download_router)\n"
)

if include_line not in main:
    anchor = (
        "app.include_router("
        "model_registry_router)\n"
    )

    if anchor not in main:
        raise SystemExit(
            "Could not find model registry include anchor."
        )

    main = main.replace(
        anchor,
        anchor + include_line,
        1,
    )

main_path.write_text(
    main,
    encoding="utf-8",
)

requirements = Path(
    "requirements-control-plane.txt"
)

content = requirements.read_text(
    encoding="utf-8"
)

dependency = (
    "huggingface-hub>=0.34,<2"
)

if dependency not in content:
    content = (
        content.rstrip()
        + "\n"
        + dependency
        + "\n"
    )

requirements.write_text(
    content,
    encoding="utf-8",
)

compose_path = Path("compose.yaml")
compose = compose_path.read_text(
    encoding="utf-8"
)

environment_anchor = (
    '      MGAI_MODEL_DIRECTORIES: '
    '"${MGAI_MODEL_DIRECTORIES:-}"\n'
)

environment_patch = (
    '      MGAI_MODEL_DOWNLOAD_DIR: '
    '"${MGAI_MODEL_DOWNLOAD_DIR:-'
    '/var/lib/mgai/models}"\n'
    '      MGAI_HF_DOWNLOAD_STATE_PATH: '
    '"/app/data/huggingface_downloads.json"\n'
    '      HF_TOKEN: "${HF_TOKEN:-}"\n'
)

if (
    "MGAI_MODEL_DOWNLOAD_DIR:"
    not in compose
):
    if environment_anchor not in compose:
        raise SystemExit(
            "Could not find Compose environment anchor."
        )

    compose = compose.replace(
        environment_anchor,
        environment_anchor
        + environment_patch,
        1,
    )

volume_anchor = (
    "      - /home:/home:ro\n"
)

volume_patch = (
    "\n"
    "      # Writable model downloads. The same absolute\n"
    "      # path exists on the Docker host and inside\n"
    "      # the control plane so child runtime mounts\n"
    "      # remain valid.\n"
    "      - type: bind\n"
    "        source: "
    '"${MGAI_MODEL_DOWNLOAD_DIR:-'
    '/var/lib/mgai/models}"\n'
    "        target: "
    '"${MGAI_MODEL_DOWNLOAD_DIR:-'
    '/var/lib/mgai/models}"\n'
)

if (
    "# Writable model downloads."
    not in compose
):
    if volume_anchor not in compose:
        raise SystemExit(
            "Could not find Compose volume anchor."
        )

    compose = compose.replace(
        volume_anchor,
        volume_anchor + volume_patch,
        1,
    )

compose_path.write_text(
    compose,
    encoding="utf-8",
)

example = Path(".env.example")

if example.exists():
    text = example.read_text(
        encoding="utf-8"
    )

    additions = []

    if (
        "MGAI_MODEL_DOWNLOAD_DIR="
        not in text
    ):
        additions.extend(
            [
                "",
                "# Absolute host path mounted at the",
                "# same path inside the control plane.",
                "MGAI_MODEL_DOWNLOAD_DIR="
                "/var/lib/mgai/models",
            ]
        )

    if "HF_TOKEN=" not in text:
        additions.extend(
            [
                "",
                "# Optional read token for private",
                "# or gated Hugging Face models.",
                "HF_TOKEN=",
            ]
        )

    if additions:
        example.write_text(
            text.rstrip()
            + "\n"
            + "\n".join(additions)
            + "\n",
            encoding="utf-8",
        )
PY

echo "✅ API registered."
echo "✅ Docker model directory mounted read/write at the same host path."
echo "✅ huggingface-hub added without adding Torch or CUDA packages."

echo
echo "🎨 Installing the premium V6.2 frontend..."

.venv/bin/python - <<'PY'
from pathlib import Path
import re


index_path = Path(
    "backend/web_ui/static/index.html"
)

index = index_path.read_text(
    encoding="utf-8"
)

old_intro = """                    <button
                        id="scan-models-button"
                        class="button secondary"
                        type="button"
                    >
                        Scan folders
                    </button>
"""

new_intro = """                    <div class="page-intro-actions">
                        <button
                            id="huggingface-button"
                            class="button primary"
                            type="button"
                        >
                            Download from Hugging Face
                        </button>

                        <button
                            id="scan-models-button"
                            class="button secondary"
                            type="button"
                        >
                            Scan folders
                        </button>
                    </div>
"""

if (
    'id="huggingface-button"'
    not in index
):
    if old_intro not in index:
        raise SystemExit(
            "Models page action anchor was not found."
        )

    index = index.replace(
        old_intro,
        new_intro,
        1,
    )

command_list = """            <div
                id="chat-model-command-list"
                class="model-command-list"
            ></div>
"""

command_hub = command_list + """
            <button
                id="chat-huggingface-button"
                class="model-command-hub"
                type="button"
            >
                <span class="model-command-hub-icon">HF</span>

                <span>
                    <strong>Download a new model</strong>
                    <small>
                        Browse GGUF files from Hugging Face
                    </small>
                </span>

                <span aria-hidden="true">→</span>
            </button>
"""

if (
    'id="chat-huggingface-button"'
    not in index
):
    if command_list not in index:
        raise SystemExit(
            "Model command list anchor was not found."
        )

    index = index.replace(
        command_list,
        command_hub,
        1,
    )

drawer_anchor = """    <div
        id="drawer-overlay"
        class="drawer-overlay"
        hidden
    ></div>
"""

hub_markup = r'''    <div
        id="huggingface-overlay"
        class="huggingface-overlay"
        hidden
    >
        <section
            class="huggingface-dialog"
            role="dialog"
            aria-modal="true"
            aria-labelledby="huggingface-title"
        >
            <header class="huggingface-header">
                <div>
                    <span>Model downloads</span>

                    <h2 id="huggingface-title">
                        Hugging Face
                    </h2>

                    <p>
                        Inspect a model repository, choose a GGUF
                        file, and add it directly to the local library.
                    </p>
                </div>

                <button
                    id="huggingface-close"
                    class="icon-button"
                    type="button"
                    aria-label="Close Hugging Face downloads"
                >
                    <svg viewBox="0 0 24 24" aria-hidden="true">
                        <path d="m6 6 12 12M18 6 6 18"/>
                    </svg>
                </button>
            </header>

            <div class="huggingface-body">
                <form
                    id="huggingface-repository-form"
                    class="huggingface-repository-form"
                >
                    <label class="field">
                        <span>Repository</span>

                        <input
                            id="huggingface-repository"
                            type="text"
                            placeholder="bartowski/Qwen3-8B-GGUF"
                            autocomplete="off"
                            required
                        >
                    </label>

                    <label class="field revision-field">
                        <span>Revision</span>

                        <input
                            id="huggingface-revision"
                            type="text"
                            value="main"
                            autocomplete="off"
                            required
                        >
                    </label>

                    <button
                        id="huggingface-inspect"
                        class="button primary"
                        type="submit"
                    >
                        Inspect repository
                    </button>
                </form>

                <div
                    id="huggingface-auth-note"
                    class="huggingface-auth-note"
                >
                    Public repositories work immediately. Set
                    <code>HF_TOKEN</code> in <code>.env</code>
                    for private or gated models.
                </div>

                <section
                    id="huggingface-repository-result"
                    class="huggingface-repository-result"
                    hidden
                >
                    <div class="huggingface-result-header">
                        <div>
                            <span>Repository</span>
                            <strong id="huggingface-result-name">
                                —
                            </strong>
                        </div>

                        <span
                            id="huggingface-result-count"
                            class="badge"
                        >
                            0 GGUF files
                        </span>
                    </div>

                    <div
                        id="huggingface-file-list"
                        class="huggingface-file-list"
                    ></div>
                </section>

                <section class="huggingface-downloads">
                    <div class="huggingface-downloads-header">
                        <div>
                            <span>Download queue</span>
                            <strong>Local models</strong>
                        </div>

                        <button
                            id="huggingface-refresh-downloads"
                            class="text-button"
                            type="button"
                        >
                            Refresh
                        </button>
                    </div>

                    <div
                        id="huggingface-download-list"
                        class="huggingface-download-list"
                    ></div>
                </section>
            </div>
        </section>
    </div>

'''

if (
    'id="huggingface-overlay"'
    not in index
):
    if drawer_anchor not in index:
        raise SystemExit(
            "Drawer overlay anchor was not found."
        )

    index = index.replace(
        drawer_anchor,
        hub_markup + drawer_anchor,
        1,
    )

index_path.write_text(
    index,
    encoding="utf-8",
)


css_path = Path(
    "backend/web_ui/static/app.css"
)

css = css_path.read_text(
    encoding="utf-8"
)

css = re.sub(
    r"\n?/\* PREMIUM_HF_V6_2 START \*/"
    r".*?"
    r"/\* PREMIUM_HF_V6_2 END \*/\s*\Z",
    "",
    css,
    flags=re.DOTALL,
).rstrip()

css_patch = r'''
/* PREMIUM_HF_V6_2 START */

/*
 * Premium conversation renderer and first-class
 * Hugging Face model acquisition.
 */

.page-intro-actions {
    display: flex;
    align-items: center;
    gap: 10px;
}

/* Premium conversation */

.chat-messages {
    gap: 34px;

    padding:
        38px
        clamp(24px, 6vw, 96px)
        34px;
}

.premium-message {
    display: flex;
    width: min(940px, 100%);
    align-self: center;
}

.premium-message.user {
    justify-content: flex-end;
}

.premium-user-bubble {
    width: fit-content;
    max-width: min(680px, 78%);

    border: 1px solid var(--border-strong);
    border-radius:
        20px
        20px
        7px
        20px;

    background:
        linear-gradient(
            145deg,
            rgba(141, 145, 255, 0.16),
            rgba(255, 255, 255, 0.045)
        );

    padding:
        12px
        16px;

    box-shadow:
        inset 0 1px 0
        rgba(255, 255, 255, 0.04);
}

.premium-user-bubble .message-content {
    color: var(--text);
    font-size: 16px;
    line-height: 1.62;
}

.premium-message.assistant {
    align-items: flex-start;
    gap: 14px;
}

.premium-assistant-avatar {
    display: grid;
    width: 38px;
    height: 38px;
    flex: none;
    place-items: center;

    border: 1px solid
        rgba(141, 145, 255, 0.28);

    border-radius: 12px;

    background:
        linear-gradient(
            145deg,
            rgba(141, 145, 255, 0.18),
            rgba(141, 145, 255, 0.08)
        );

    color: var(--accent-hover);
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.04em;
}

.premium-assistant-content {
    min-width: 0;
    max-width:
        min(
            860px,
            calc(100% - 52px)
        );

    padding-top: 2px;
}

.premium-message-header {
    display: flex;
    min-height: 30px;
    align-items: center;
    justify-content: space-between;
    gap: 18px;

    margin-bottom: 6px;
}

.premium-message-header strong {
    color: var(--muted);
    font-size: 13px;
    font-weight: 680;
}

.premium-copy-button {
    border: 0;
    border-radius: 8px;

    background: transparent;
    padding: 5px 8px;

    color: var(--dim);
    font-size: 11px;
    cursor: pointer;
}

.premium-copy-button:hover {
    background:
        rgba(255, 255, 255, 0.045);

    color: var(--text);
}

.premium-assistant-content
.message-content {
    color: #e8eaf0;
    font-size: 16.5px;
    line-height: 1.76;
}

.premium-assistant-content
.message-content pre {
    margin:
        14px
        0;

    border-color: var(--border-strong);
    border-radius: 14px;

    background: #090d13;
    padding: 16px;
}

.chat-composer-wrap {
    padding-bottom: 22px;
}

.chat-composer {
    width: min(940px, 100%);

    border-color:
        rgba(170, 179, 202, 0.22);

    border-radius: 20px;

    background:
        linear-gradient(
            180deg,
            #141a23,
            #11161e
        );

    box-shadow:
        0 24px 70px
        rgba(0, 0, 0, 0.34),
        inset 0 1px 0
        rgba(255, 255, 255, 0.045);
}

.chat-composer:focus-within {
    border-color:
        rgba(141, 145, 255, 0.48);

    box-shadow:
        0 24px 70px
        rgba(0, 0, 0, 0.36),
        0 0 0 3px
        rgba(141, 145, 255, 0.08),
        inset 0 1px 0
        rgba(255, 255, 255, 0.05);
}

.chat-composer textarea {
    min-height: 62px;
    padding:
        16px
        17px
        8px;

    font-size: 16px;
}

/* Truthful all-model picker */

.model-command {
    width: min(720px, 100%);
}

.model-command-list {
    max-height:
        min(
            50vh,
            480px
        );
}

.model-command-item.unavailable {
    opacity: 0.62;
    cursor: default;
}

.model-command-item-status.missing::before,
.model-command-item-status.error::before {
    background: var(--danger);
}

.model-command-item-status.missing,
.model-command-item-status.error {
    color: var(--danger);
}

.model-command-hub {
    display: grid;
    grid-template-columns:
        auto
        minmax(0, 1fr)
        auto;

    width: calc(100% - 28px);
    align-items: center;
    gap: 12px;

    margin:
        5px
        14px
        14px;

    border: 1px solid
        rgba(141, 145, 255, 0.24);

    border-radius: 14px;

    background:
        rgba(141, 145, 255, 0.075);

    padding:
        11px
        12px;

    color: var(--text);
    text-align: left;
    cursor: pointer;
}

.model-command-hub:hover {
    border-color:
        rgba(141, 145, 255, 0.42);

    background:
        rgba(141, 145, 255, 0.12);
}

.model-command-hub-icon {
    display: grid;
    width: 38px;
    height: 38px;
    place-items: center;

    border-radius: 11px;

    background:
        linear-gradient(
            145deg,
            #ffd75e,
            #ff9f43
        );

    color: #21170a;
    font-size: 10px;
    font-weight: 900;
}

.model-command-hub > span:nth-child(2) {
    display: flex;
    min-width: 0;
    flex-direction: column;
}

.model-command-hub strong {
    font-size: 13px;
}

.model-command-hub small {
    margin-top: 3px;

    color: var(--dim);
    font-size: 11px;
}

/* Hugging Face dialog */

.huggingface-overlay {
    position: fixed;
    inset: 0;
    z-index: 140;

    display: grid;
    place-items: center;

    background:
        rgba(3, 6, 11, 0.76);

    padding: 22px;
    backdrop-filter: blur(16px);
}

.huggingface-overlay[hidden] {
    display: none;
}

.huggingface-dialog {
    display: flex;
    width: min(980px, 100%);
    max-height:
        min(
            880px,
            calc(100vh - 44px)
        );

    flex-direction: column;
    overflow: hidden;

    border: 1px solid var(--border-strong);
    border-radius: 24px;

    background:
        linear-gradient(
            180deg,
            #141a23,
            #0f141c
        );

    box-shadow:
        0 36px 120px
        rgba(0, 0, 0, 0.58),
        inset 0 1px 0
        rgba(255, 255, 255, 0.045);
}

.huggingface-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 20px;

    border-bottom: 1px solid var(--border);

    padding:
        22px
        24px;
}

.huggingface-header > div {
    min-width: 0;
}

.huggingface-header span {
    color: #f6c84c;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.14em;
    text-transform: uppercase;
}

.huggingface-header h2 {
    margin:
        5px
        0
        0;

    font-size: 27px;
    letter-spacing: -0.03em;
}

.huggingface-header p {
    max-width: 620px;

    margin:
        7px
        0
        0;

    color: var(--dim);
    font-size: 13px;
    line-height: 1.55;
}

.huggingface-body {
    display: flex;
    min-height: 0;
    flex: 1;
    flex-direction: column;
    gap: 18px;

    overflow-y: auto;

    padding:
        22px
        24px
        26px;
}

.huggingface-repository-form {
    display: grid;
    grid-template-columns:
        minmax(0, 1fr)
        150px
        auto;

    align-items: end;
    gap: 12px;
}

.huggingface-auth-note {
    border: 1px solid var(--border);
    border-radius: 13px;

    background:
        rgba(255, 255, 255, 0.025);

    padding:
        11px
        13px;

    color: var(--dim);
    font-size: 12px;
    line-height: 1.5;
}

.huggingface-auth-note.authenticated {
    border-color:
        rgba(72, 211, 158, 0.22);

    background:
        rgba(72, 211, 158, 0.07);

    color: var(--success);
}

.huggingface-auth-note code {
    color: var(--muted);
}

.huggingface-repository-result,
.huggingface-downloads {
    border: 1px solid var(--border);
    border-radius: 17px;

    background:
        rgba(255, 255, 255, 0.018);

    padding: 16px;
}

.huggingface-result-header,
.huggingface-downloads-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;

    margin-bottom: 12px;
}

.huggingface-result-header > div,
.huggingface-downloads-header > div {
    display: flex;
    min-width: 0;
    flex-direction: column;
}

.huggingface-result-header span:first-child,
.huggingface-downloads-header span {
    color: var(--dim);
    font-size: 10px;
    font-weight: 720;
    letter-spacing: 0.09em;
    text-transform: uppercase;
}

.huggingface-result-header strong,
.huggingface-downloads-header strong {
    margin-top: 4px;

    overflow: hidden;

    font-size: 15px;

    text-overflow: ellipsis;
    white-space: nowrap;
}

.huggingface-file-list,
.huggingface-download-list {
    display: flex;
    flex-direction: column;
    gap: 8px;
}

.huggingface-file {
    display: grid;
    grid-template-columns:
        minmax(0, 1fr)
        auto
        auto;

    align-items: center;
    gap: 12px;

    border: 1px solid var(--border);
    border-radius: 13px;

    background:
        rgba(255, 255, 255, 0.018);

    padding:
        11px
        12px;
}

.huggingface-file-copy {
    min-width: 0;
}

.huggingface-file-copy strong {
    display: block;
    overflow: hidden;

    font-size: 13px;

    text-overflow: ellipsis;
    white-space: nowrap;
}

.huggingface-file-copy small {
    display: block;

    margin-top: 4px;

    color: var(--dim);
    font-size: 10px;
}

.huggingface-file-size {
    color: var(--muted);
    font-size: 12px;
    white-space: nowrap;
}

.huggingface-download {
    border: 1px solid var(--border);
    border-radius: 14px;

    padding: 12px;
}

.huggingface-download.error {
    border-color:
        rgba(240, 125, 148, 0.28);
}

.huggingface-download.completed {
    border-color:
        rgba(72, 211, 158, 0.23);
}

.huggingface-download-header {
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
}

.huggingface-download-header > div {
    min-width: 0;
}

.huggingface-download-header strong {
    display: block;
    overflow: hidden;

    font-size: 13px;

    text-overflow: ellipsis;
    white-space: nowrap;
}

.huggingface-download-header small {
    display: block;

    margin-top: 4px;

    color: var(--dim);
    font-size: 10px;
}

.huggingface-progress {
    height: 7px;

    margin-top: 11px;
    overflow: hidden;

    border-radius: 999px;

    background:
        rgba(255, 255, 255, 0.07);
}

.huggingface-progress span {
    display: block;
    height: 100%;

    border-radius: inherit;

    background:
        linear-gradient(
            90deg,
            #ffbd4a,
            #8d91ff
        );

    transition:
        width 180ms ease;
}

.huggingface-download-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;

    margin-top: 8px;

    color: var(--dim);
    font-size: 10px;
}

.huggingface-download-error {
    margin-top: 9px;

    color: var(--danger);
    font-size: 11px;
    line-height: 1.45;
}

.huggingface-empty {
    display: grid;
    min-height: 90px;
    place-items: center;

    color: var(--dim);
    font-size: 12px;
    text-align: center;
}

@media (max-width: 760px) {
    .page-intro-actions {
        width: 100%;
        align-items: stretch;
        flex-direction: column;
    }

    .huggingface-repository-form {
        grid-template-columns: 1fr;
    }

    .huggingface-file {
        grid-template-columns:
            minmax(0, 1fr)
            auto;
    }

    .huggingface-file .button {
        grid-column: 1 / -1;
    }

    .premium-user-bubble {
        max-width: 88%;
    }
}

/* PREMIUM_HF_V6_2 END */
'''

css_path.write_text(
    css
    + "\n\n"
    + css_patch.strip()
    + "\n",
    encoding="utf-8",
)


js_path = Path(
    "backend/web_ui/static/app.js"
)

js = js_path.read_text(
    encoding="utf-8"
)

js = re.sub(
    r"\n?/\* PREMIUM_HF_V6_2_CONTROLLER START \*/"
    r".*?"
    r"/\* PREMIUM_HF_V6_2_CONTROLLER END \*/\s*\Z",
    "",
    js,
    flags=re.DOTALL,
).rstrip()

js_patch = r'''
/* PREMIUM_HF_V6_2_CONTROLLER START */

const v62State = {
    hubOpen: false,
    repository: null,
    downloads: [],
    pollTimer: null,
    completedSeen: new Set(),
};

function v62NormalizePath(value) {
    return String(value || "")
        .replaceAll("\\", "/")
        .replace(/\/+/g, "/")
        .toLowerCase()
        .replace(/\.gguf$/i, "");
}

function v62Basename(value) {
    return v62NormalizePath(value)
        .split("/")
        .filter(Boolean)
        .at(-1)
        || "";
}

/*
 * Strict identity matching fixes the catalog bug where
 * one running model could accidentally hide unrelated
 * registry models.
 */
chatModelMatchesRegistry = function
chatModelMatchesRegistryV62(
    chatModel,
    registryModel,
) {
    if (!chatModel || !registryModel) {
        return false;
    }

    const activeRegistryId = String(
        chatModel.registry_model_id
        || chatModel.mgai?.registry_model_id
        || "",
    );

    if (
        activeRegistryId
        && activeRegistryId
        === String(
            registryModel.model_id
            || ""
        )
    ) {
        return true;
    }

    const activePaths = [
        chatModel.mgai?.model_path,
        chatModel.root,
    ]
        .map(v62NormalizePath)
        .filter(Boolean);

    const registryPaths = [
        registryModel.path,
        registryModel.runtime_model_path,
    ]
        .map(v62NormalizePath)
        .filter(Boolean);

    if (
        activePaths.some(
            (activePath) =>
                registryPaths.includes(
                    activePath,
                ),
        )
    ) {
        return true;
    }

    const activeNames = new Set(
        [
            chatModel.id,
            chatModel.mgai?.model_name,
            chatModel.mgai?.model_path,
            chatModel.root,
        ]
            .map(v62Basename)
            .filter(Boolean),
    );

    const registryNames = [
        registryModel.file_name,
        registryModel.path,
        registryModel.runtime_model_path,
        registryModel.name,
    ]
        .map(v62Basename)
        .filter(Boolean);

    return registryNames.some(
        (name) =>
            activeNames.has(name),
    );
};

v6RegistryModelForActive = function
v6RegistryModelForActiveV62(
    activeModel,
) {
    if (!activeModel) {
        return null;
    }

    return state.models.find(
        (registryModel) =>
            chatModelMatchesRegistry(
                activeModel,
                registryModel,
            ),
    ) || null;
};

function v62UnavailableModelMarkup(
    model,
) {
    const status = String(
        model.status || "missing",
    ).toLowerCase();

    const meta = [
        model.quantization || "unknown",
        formatBytes(model.size_bytes),
        status,
    ]
        .filter(Boolean)
        .join(" · ");

    return `
        <div
            class="
                model-command-item
                unavailable
            "
        >
            <span class="model-command-item-icon">
                ${escapeHtml(
                    v6ModelInitials(
                        v6ModelDisplayName(
                            model,
                        ),
                    ),
                )}
            </span>

            <span class="model-command-item-copy">
                <strong>
                    ${escapeHtml(
                        v6ModelDisplayName(
                            model,
                        ),
                    )}
                </strong>

                <small>
                    ${escapeHtml(meta)}
                </small>
            </span>

            <span
                class="
                    model-command-item-status
                    ${escapeHtml(status)}
                "
            >
                ${escapeHtml(status)}
            </span>
        </div>
    `;
}

v6AvailableModelMarkup = function
v6AvailableModelMarkupV62(
    model,
) {
    const selected = (
        model.model_id
        === v6UiState.selectedRegistryId
    );

    const meta = [
        model.quantization || "unknown",
        formatBytes(model.size_bytes),
        formatContext(
            model.context_length,
        ),
    ]
        .filter(Boolean)
        .join(" · ");

    return `
        <button
            class="
                model-command-item
                ${selected ? "selected" : ""}
            "
            data-v6-registry-model="${escapeHtml(
                model.model_id,
            )}"
            type="button"
        >
            <span class="model-command-item-icon">
                ${escapeHtml(
                    v6ModelInitials(
                        v6ModelDisplayName(
                            model,
                        ),
                    ),
                )}
            </span>

            <span class="model-command-item-copy">
                <strong>
                    ${escapeHtml(
                        v6ModelDisplayName(
                            model,
                        ),
                    )}
                </strong>

                <small>
                    ${escapeHtml(meta)}
                </small>
            </span>

            <span class="model-command-item-status">
                Local
            </span>
        </button>
    `;
};

v6RenderModelCommand = function
v6RenderModelCommandV62() {
    if (!v6UiState.modelCommandOpen) {
        return;
    }

    const target = byId(
        "chat-model-command-list",
    );

    const query = v6UiState.modelSearch
        .trim()
        .toLowerCase();

    const includesQuery = (
        values,
    ) => (
        !query
        || values
            .filter(Boolean)
            .join(" ")
            .toLowerCase()
            .includes(query)
    );

    const running = state.chatModels.filter(
        (model) => {
            const registry = (
                v6RegistryModelForActive(
                    model,
                )
            );

            return includesQuery(
                [
                    model.id,
                    registry?.name,
                    registry?.file_name,
                    registry?.quantization,
                ],
            );
        },
    );

    const matchedRegistryIds = new Set(
        running
            .map(
                (model) =>
                    v6RegistryModelForActive(
                        model,
                    )?.model_id,
            )
            .filter(Boolean),
    );

    const local = state.models.filter(
        (model) =>
            !matchedRegistryIds.has(
                model.model_id,
            )
            && includesQuery(
                [
                    model.name,
                    model.file_name,
                    model.architecture,
                    model.quantization,
                    model.status,
                ],
            ),
    );

    const available = local.filter(
        (model) =>
            String(
                model.status,
            ).toLowerCase()
            === "available",
    );

    const unavailable = local.filter(
        (model) =>
            String(
                model.status,
            ).toLowerCase()
            !== "available",
    );

    const sections = [];

    if (running.length) {
        sections.push(`
            <section class="model-command-section">
                <div class="model-command-section-title">
                    <span>Running</span>
                    <span>${running.length}</span>
                </div>

                ${running.map(
                    v6RunningModelMarkup,
                ).join("")}
            </section>
        `);
    }

    if (available.length) {
        sections.push(`
            <section class="model-command-section">
                <div class="model-command-section-title">
                    <span>Local models</span>
                    <span>${available.length}</span>
                </div>

                ${available.map(
                    v6AvailableModelMarkup,
                ).join("")}
            </section>
        `);
    }

    if (unavailable.length) {
        sections.push(`
            <section class="model-command-section">
                <div class="model-command-section-title">
                    <span>Unavailable</span>
                    <span>${unavailable.length}</span>
                </div>

                ${unavailable.map(
                    v62UnavailableModelMarkup,
                ).join("")}
            </section>
        `);
    }

    target.innerHTML = sections.length
        ? sections.join("")
        : `
            <div class="model-command-empty">
                No matching local models.
            </div>
        `;

    const selected = state.models.find(
        (model) =>
            model.model_id
            === v6UiState.selectedRegistryId,
    );

    const confirm = byId(
        "chat-model-confirm",
    );

    confirm.hidden = !selected;

    if (selected) {
        byId(
            "chat-model-confirm-name",
        ).textContent = (
            v6ModelDisplayName(
                selected,
            )
        );

        byId(
            "chat-model-confirm-meta",
        ).textContent = [
            selected.quantization
            || "unknown",
            formatBytes(
                selected.size_bytes,
            ),
            "Automatic balanced plan",
        ].join(" · ");
    }

    const autoLaunch = byId(
        "chat-model-auto-launch",
    );

    const configure = byId(
        "chat-model-configure",
    );

    autoLaunch.disabled = (
        !selected
        || v6UiState.modelLaunchBusy
    );

    configure.disabled = (
        !selected
        || v6UiState.modelLaunchBusy
    );

    autoLaunch.textContent = (
        v6UiState.modelLaunchBusy
            ? "Launching…"
            : "Launch automatically"
    );
};


/* Premium Chat renderer */

const v62EmptyChatRenderer = (
    renderChatMessages
);

function v62AssistantName() {
    const live = v6CurrentLiveModel();

    const registry = live
        ? v6RegistryModelForActive(
            live,
        )
        : v6RegistryModelForIdentity(
            v6CurrentConversationIdentity(),
        );

    return (
        v6ModelDisplayName(registry)
        || live?.id
        || "Assistant"
    );
}

renderChatMessages = function
renderChatMessagesV62() {
    const target = byId(
        "chat-messages",
    );

    if (!state.chat.messages.length) {
        v62EmptyChatRenderer();
        return;
    }

    const assistantName = (
        v62AssistantName()
    );

    target.innerHTML = (
        state.chat.messages.map(
            (message) => {
                if (
                    message.role
                    === "user"
                ) {
                    return `
                        <article
                            class="
                                premium-message
                                user
                            "
                            data-message-id="${escapeHtml(
                                message.id,
                            )}"
                        >
                            <div class="premium-user-bubble">
                                <div class="message-content">
                                    ${escapeHtml(
                                        message.content,
                                    )}
                                </div>
                            </div>
                        </article>
                    `;
                }

                return `
                    <article
                        class="
                            premium-message
                            assistant
                        "
                        data-message-id="${escapeHtml(
                            message.id,
                        )}"
                    >
                        <div class="premium-assistant-avatar">
                            ${escapeHtml(
                                v6ModelInitials(
                                    assistantName,
                                ),
                            )}
                        </div>

                        <div class="premium-assistant-content">
                            <div class="premium-message-header">
                                <strong>
                                    ${escapeHtml(
                                        assistantName,
                                    )}
                                </strong>

                                ${
                                    message.content
                                        ? `
                                            <button
                                                class="premium-copy-button"
                                                data-copy-message="${escapeHtml(
                                                    message.id,
                                                )}"
                                                type="button"
                                            >
                                                Copy
                                            </button>
                                        `
                                        : ""
                                }
                            </div>

                            <div class="message-content">
                                ${renderMarkdown(
                                    message.content
                                    || "Generating…",
                                )}
                            </div>
                        </div>
                    </article>
                `;
            },
        ).join("")
    );

    requestAnimationFrame(
        () => {
            target.scrollTop = (
                target.scrollHeight
            );
        },
    );
};


/* Hugging Face dialog */

function v62OpenHub() {
    if (v6UiState.modelCommandOpen) {
        v6CloseModelCommand();
    }

    v62State.hubOpen = true;

    byId(
        "huggingface-overlay",
    ).hidden = false;

    v62LoadDownloads();

    window.setTimeout(
        () => byId(
            "huggingface-repository",
        ).focus(),
        0,
    );
}

function v62CloseHub() {
    v62State.hubOpen = false;

    byId(
        "huggingface-overlay",
    ).hidden = true;
}

function v62RepositoryFileMarkup(
    file,
) {
    const parts = String(
        file.path,
    ).split("/");

    const name = (
        parts.at(-1)
        || file.path
    );

    const meta = [
        file.sharded
            ? `${
                file.shard_count
            }-file shard set`
            : "Single GGUF",
        file.size_bytes
            ? formatBytes(
                file.size_bytes,
            )
            : "Size unavailable",
    ].join(" · ");

    return `
        <article class="huggingface-file">
            <div class="huggingface-file-copy">
                <strong title="${escapeHtml(
                    file.path,
                )}">
                    ${escapeHtml(name)}
                </strong>

                <small>
                    ${escapeHtml(meta)}
                </small>
            </div>

            <span class="huggingface-file-size">
                ${escapeHtml(
                    file.size_bytes
                        ? formatBytes(
                            file.size_bytes,
                        )
                        : "—",
                )}
            </span>

            <button
                class="button primary"
                data-huggingface-download="${escapeHtml(
                    file.path,
                )}"
                type="button"
            >
                Download
            </button>
        </article>
    `;
}

function v62RenderRepository() {
    const repository = (
        v62State.repository
    );

    const section = byId(
        "huggingface-repository-result",
    );

    if (!repository) {
        section.hidden = true;
        return;
    }

    section.hidden = false;

    byId(
        "huggingface-result-name",
    ).textContent = (
        `${repository.repo_id}`
        + ` · ${repository.revision}`
    );

    byId(
        "huggingface-result-count",
    ).textContent = (
        `${repository.files.length}`
        + ` GGUF file${
            repository.files.length
            === 1
                ? ""
                : "s"
        }`
    );

    const authNote = byId(
        "huggingface-auth-note",
    );

    authNote.classList.toggle(
        "authenticated",
        Boolean(
            repository.token_configured,
        ),
    );

    authNote.innerHTML = (
        repository.token_configured
            ? `
                Server authentication is configured.
                Private or gated repositories can be
                accessed when your token has permission.
            `
            : `
                Public repositories work immediately.
                Set <code>HF_TOKEN</code> in
                <code>.env</code> for private or
                gated models.
            `
    );

    byId(
        "huggingface-file-list",
    ).innerHTML = (
        repository.files.length
            ? repository.files.map(
                v62RepositoryFileMarkup,
            ).join("")
            : `
                <div class="huggingface-empty">
                    This repository does not expose
                    any GGUF files.
                </div>
            `
    );
}

async function v62InspectRepository(
    event,
) {
    event.preventDefault();

    const repoId = byId(
        "huggingface-repository",
    ).value.trim();

    const revision = byId(
        "huggingface-revision",
    ).value.trim()
        || "main";

    if (!repoId) {
        return;
    }

    const button = byId(
        "huggingface-inspect",
    );

    button.disabled = true;
    button.textContent = (
        "Inspecting…"
    );

    try {
        const query = (
            new URLSearchParams({
                repo_id: repoId,
                revision,
            })
        );

        v62State.repository = (
            await fetchJson(
                `/api/v1/huggingface/repository?${
                    query.toString()
                }`,
                {},
                60000,
            )
        );

        v62RenderRepository();

        showToast(
            "Repository ready",
            `${
                v62State.repository
                    .files.length
            } GGUF files found.`,
        );
    } catch (error) {
        v62State.repository = null;
        v62RenderRepository();

        showToast(
            "Repository inspection failed",
            error.message,
            "error",
        );
    } finally {
        button.disabled = false;
        button.textContent = (
            "Inspect repository"
        );
    }
}

async function v62StartDownload(
    filename,
) {
    const repository = (
        v62State.repository
    );

    if (!repository) {
        return;
    }

    try {
        await fetchJson(
            "/api/v1/huggingface/downloads",
            {
                method: "POST",
                body: JSON.stringify({
                    repo_id:
                        repository.repo_id,
                    revision:
                        repository.revision,
                    filename,
                    overwrite: false,
                }),
            },
            90000,
        );

        showToast(
            "Download started",
            String(filename)
                .split("/")
                .at(-1),
        );

        await v62LoadDownloads();
    } catch (error) {
        showToast(
            "Download failed to start",
            error.message,
            "error",
        );
    }
}

function v62DownloadStatusBadge(
    status,
) {
    const normalized = String(
        status || "unknown",
    ).toLowerCase();

    const variant = (
        normalized === "completed"
            ? "success"
            : [
                "error",
                "cancelled",
                "interrupted",
            ].includes(normalized)
                ? "danger"
                : "accent"
    );

    return `
        <span class="badge ${variant}">
            ${escapeHtml(normalized)}
        </span>
    `;
}

function v62RenderDownloads() {
    const target = byId(
        "huggingface-download-list",
    );

    if (!v62State.downloads.length) {
        target.innerHTML = `
            <div class="huggingface-empty">
                No Hugging Face downloads yet.
            </div>
        `;

        return;
    }

    target.innerHTML = (
        v62State.downloads.map(
            (task) => {
                const progress = Math.max(
                    0,
                    Math.min(
                        100,
                        Number(
                            task.progress_percent
                            || 0,
                        ),
                    ),
                );

                const cancellable = [
                    "queued",
                    "downloading",
                    "cancelling",
                ].includes(
                    String(
                        task.status,
                    ).toLowerCase(),
                );

                const displayFile = (
                    task.current_file
                    || task.files?.[0]
                    || task.repo_id
                );

                return `
                    <article
                        class="
                            huggingface-download
                            ${escapeHtml(
                                task.status,
                            )}
                        "
                    >
                        <div class="huggingface-download-header">
                            <div>
                                <strong>
                                    ${escapeHtml(
                                        String(
                                            displayFile,
                                        )
                                        .split("/")
                                        .at(-1),
                                    )}
                                </strong>

                                <small>
                                    ${escapeHtml(
                                        task.repo_id,
                                    )}
                                    ·
                                    ${escapeHtml(
                                        task.revision,
                                    )}
                                </small>
                            </div>

                            ${v62DownloadStatusBadge(
                                task.status,
                            )}
                        </div>

                        <div class="huggingface-progress">
                            <span
                                style="width:${
                                    progress
                                }%"
                            ></span>
                        </div>

                        <div class="huggingface-download-footer">
                            <span>
                                ${
                                    formatBytes(
                                        task.bytes_downloaded,
                                    )
                                }
                                ${
                                    task.bytes_total
                                        ? `of ${
                                            formatBytes(
                                                task.bytes_total,
                                            )
                                        }`
                                        : ""
                                }
                                ·
                                ${progress.toFixed(1)}%
                            </span>

                            ${
                                cancellable
                                    ? `
                                        <button
                                            class="text-button"
                                            data-huggingface-cancel="${escapeHtml(
                                                task.task_id,
                                            )}"
                                            type="button"
                                        >
                                            Cancel
                                        </button>
                                    `
                                    : ""
                            }
                        </div>

                        ${
                            task.error
                                ? `
                                    <div class="huggingface-download-error">
                                        ${escapeHtml(
                                            task.error,
                                        )}
                                    </div>
                                `
                                : ""
                        }
                    </article>
                `;
            },
        ).join("")
    );
}

async function v62LoadDownloads() {
    try {
        const payload = await fetchJson(
            "/api/v1/huggingface/downloads",
            {},
            15000,
        );

        v62State.downloads = (
            Array.isArray(
                payload.downloads,
            )
                ? payload.downloads
                : []
        );

        let newlyCompleted = false;

        for (
            const task
            of v62State.downloads
        ) {
            if (
                task.status
                === "completed"
                && !v62State
                    .completedSeen
                    .has(
                        task.task_id,
                    )
            ) {
                v62State
                    .completedSeen
                    .add(
                        task.task_id,
                    );

                newlyCompleted = true;

                showToast(
                    "Model added",
                    "The GGUF file is now "
                    + "available in the local library.",
                );
            }
        }

        v62RenderDownloads();

        if (newlyCompleted) {
            await loadData({
                silent: true,
            });

            v6RenderModelCommand();
        }

        const active = (
            v62State.downloads.some(
                (task) =>
                    [
                        "queued",
                        "downloading",
                        "cancelling",
                    ].includes(
                        task.status,
                    ),
            )
        );

        window.clearTimeout(
            v62State.pollTimer,
        );

        if (active) {
            v62State.pollTimer = (
                window.setTimeout(
                    v62LoadDownloads,
                    1000,
                )
            );
        }
    } catch (error) {
        if (v62State.hubOpen) {
            showToast(
                "Download queue unavailable",
                error.message,
                "error",
            );
        }
    }
}

async function v62CancelDownload(
    taskId,
) {
    try {
        await fetchJson(
            `/api/v1/huggingface/downloads/${
                encodeURIComponent(
                    taskId,
                )
            }/cancel`,
            {
                method: "POST",
                body: JSON.stringify({}),
            },
            15000,
        );

        await v62LoadDownloads();
    } catch (error) {
        showToast(
            "Cancellation failed",
            error.message,
            "error",
        );
    }
}

byId("huggingface-button")
    .addEventListener(
        "click",
        v62OpenHub,
    );

byId("chat-huggingface-button")
    .addEventListener(
        "click",
        v62OpenHub,
    );

byId("huggingface-close")
    .addEventListener(
        "click",
        v62CloseHub,
    );

byId("huggingface-overlay")
    .addEventListener(
        "click",
        (event) => {
            if (
                event.target.id
                === "huggingface-overlay"
            ) {
                v62CloseHub();
            }
        },
    );

byId("huggingface-repository-form")
    .addEventListener(
        "submit",
        v62InspectRepository,
    );

byId("huggingface-refresh-downloads")
    .addEventListener(
        "click",
        v62LoadDownloads,
    );

document.addEventListener(
    "click",
    (event) => {
        const download = (
            event.target.closest(
                "[data-huggingface-download]",
            )
        );

        if (download) {
            v62StartDownload(
                download.dataset
                    .huggingfaceDownload,
            );

            return;
        }

        const cancel = (
            event.target.closest(
                "[data-huggingface-cancel]",
            )
        );

        if (cancel) {
            v62CancelDownload(
                cancel.dataset
                    .huggingfaceCancel,
            );
        }
    },
);

document.addEventListener(
    "keydown",
    (event) => {
        if (
            event.key === "Escape"
            && v62State.hubOpen
        ) {
            event.preventDefault();
            event.stopImmediatePropagation();

            v62CloseHub();
        }
    },
    true,
);

window.setTimeout(
    () => {
        renderChatMessages();
        v62LoadDownloads();
    },
    0,
);

/* PREMIUM_HF_V6_2_CONTROLLER END */
'''

js_path.write_text(
    js
    + "\n\n"
    + js_patch.strip()
    + "\n",
    encoding="utf-8",
)
PY

echo "✅ Premium Chat renderer installed."
echo "✅ Model picker now shows Running, all Local models, and unavailable records."
echo "✅ Hugging Face repository inspector and download queue installed."

echo
echo "🧪 Adding focused tests..."

cat > tests/test_huggingface_download.py <<'PY'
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
PY

cat >> tests/test_web_ui.py <<'PY'


def test_premium_huggingface_v6_2_ui(
) -> None:
    test_client = client()

    index = test_client.get(
        "/ui/"
    )

    css = test_client.get(
        "/ui/assets/app.css"
    )

    javascript = test_client.get(
        "/ui/assets/app.js"
    )

    assert index.status_code == 200
    assert css.status_code == 200
    assert javascript.status_code == 200

    assert (
        'id="huggingface-button"'
        in index.text
    )

    assert (
        'id="huggingface-overlay"'
        in index.text
    )

    assert (
        'id="chat-huggingface-button"'
        in index.text
    )

    assert (
        "PREMIUM_HF_V6_2"
        in css.text
    )

    assert (
        ".premium-user-bubble"
        in css.text
    )

    assert (
        ".premium-assistant-content"
        in css.text
    )

    assert (
        "PREMIUM_HF_V6_2_CONTROLLER"
        in javascript.text
    )

    assert (
        "/api/v1/huggingface/repository"
        in javascript.text
    )

    assert (
        "/api/v1/huggingface/downloads"
        in javascript.text
    )

    assert (
        "chatModelMatchesRegistryV62"
        in javascript.text
    )

    assert (
        "renderChatMessagesV62"
        in javascript.text
    )

    assert (
        "MutationObserver"
        not in javascript.text
    )
PY

echo "✅ Backend and frontend coverage added."

echo
echo "🔍 Validating source structure..."

if grep -Fq "MutationObserver" \
    backend/web_ui/static/app.js; then
    fail "MutationObserver exists in application JavaScript."
fi

CSS_REFERENCES="$(
    grep -c 'rel="stylesheet"' \
      backend/web_ui/static/index.html
)"

JS_REFERENCES="$(
    grep -c '<script ' \
      backend/web_ui/static/index.html
)"

[[ "$CSS_REFERENCES" -eq 1 ]] \
  || fail "Expected one CSS application."

[[ "$JS_REFERENCES" -eq 1 ]] \
  || fail "Expected one JavaScript application."

.venv/bin/python -m py_compile \
  backend/huggingface_download/models.py \
  backend/huggingface_download/service.py \
  backend/huggingface_download/router.py

if command -v node >/dev/null 2>&1; then
    node --check \
      backend/web_ui/static/app.js
fi

echo "✅ Python syntax valid."
echo "✅ JavaScript syntax valid."
echo "✅ One CSS and one JavaScript application."
echo "✅ No MutationObserver."

if [[ "${MGAI_PATCH_ONLY:-0}" == "1" ]]; then
    echo
    echo "✅ Patch-only mode complete."
    exit 0
fi

echo
echo "📦 Installing the lightweight Hugging Face client locally..."

.venv/bin/python -m pip install \
  "huggingface-hub>=0.34,<2"

echo
echo "🧪 Running focused tests..."

.venv/bin/python -m pytest -q \
  tests/test_huggingface_download.py \
  tests/test_web_ui.py \
  tests/test_control_plane_without_torch.py

echo
echo "🧪 Running the complete suite..."

.venv/bin/python -m pytest -q

echo
echo "🔍 Validating Compose..."

docker compose config >/dev/null
echo "✅ Compose configuration valid."

cat > "$BACKUP_DIR/rollback_premium_hf_v6_2.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

echo "Restoring the V6.1 source..."

for file in \
  backend/main.py \
  backend/web_ui/static/index.html \
  backend/web_ui/static/app.css \
  backend/web_ui/static/app.js \
  tests/test_web_ui.py \
  requirements-control-plane.txt \
  compose.yaml
do
    cp -a \
      "$BACKUP_DIR/\$file" \
      "\$file"
done

if [[ -f "$BACKUP_DIR/.env.example" ]]; then
    cp -a \
      "$BACKUP_DIR/.env.example" \
      .env.example
fi

if [[ -f "$BACKUP_DIR/.env.existed" ]]; then
    cp -a "$BACKUP_DIR/.env" .env
else
    rm -f .env
fi

rm -rf backend/huggingface_download
rm -f tests/test_huggingface_download.py

.venv/bin/python -m pytest -q \
  tests/test_web_ui.py \
  tests/test_control_plane_without_torch.py

.venv/bin/python -m pytest -q

docker compose config >/dev/null
docker compose build control-plane

docker compose up -d \
  --no-deps \
  --force-recreate \
  control-plane

for attempt in \$(seq 1 60); do
    if curl -fsS \
      http://127.0.0.1:8000/health \
      >/dev/null 2>&1; then
        echo "✅ Premium Hugging Face V6.2 rolled back."
        exit 0
    fi

    sleep 1
done

docker compose logs --tail=150 control-plane
exit 1
ROLLBACK

chmod +x \
  "$BACKUP_DIR/rollback_premium_hf_v6_2.sh"

echo
echo "🏗️ Baking V6.2 into the published Docker appliance..."
echo "   The control plane remains Torch-free."
echo "   Inference runtime containers remain untouched."

docker compose build control-plane
docker image tag \
  "$IMAGE_LOCAL" \
  "$IMAGE_PREVIEW"

echo "✅ Preview image tagged:"
echo "   $IMAGE_PREVIEW"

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
echo "🔎 Validating the baked frontend and API..."

curl -fsS \
  -o "$TMP_DIR/index.html" \
  http://127.0.0.1:8000/ui/

curl -fsS \
  -o "$TMP_DIR/app.css" \
  http://127.0.0.1:8000/ui/assets/app.css

curl -fsS \
  -o "$TMP_DIR/app.js" \
  http://127.0.0.1:8000/ui/assets/app.js

curl -fsS \
  -o "$TMP_DIR/openapi.json" \
  http://127.0.0.1:8000/openapi.json

grep -Fq "PREMIUM_HF_V6_2" \
  "$TMP_DIR/app.css" \
  || fail "Baked CSS marker is missing."

grep -Fq "PREMIUM_HF_V6_2_CONTROLLER" \
  "$TMP_DIR/app.js" \
  || fail "Baked JavaScript marker is missing."

grep -Fq 'id="huggingface-overlay"' \
  "$TMP_DIR/index.html" \
  || fail "Baked Hugging Face dialog is missing."

grep -Fq '/api/v1/huggingface/repository' \
  "$TMP_DIR/openapi.json" \
  || fail "Hugging Face repository API is missing."

grep -Fq '/api/v1/huggingface/downloads' \
  "$TMP_DIR/openapi.json" \
  || fail "Hugging Face download API is missing."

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

echo "✅ Baked assets exactly match repository source."
echo "✅ Hugging Face endpoints appear in OpenAPI."

echo
echo "🪶 Confirming the appliance remains Torch-free..."

docker exec "$CONTAINER" \
  python -c \
  'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "🐳 Current container state:"
docker compose ps

echo
echo "📋 Repository state:"
git status --short

echo
echo "=========================================================="
echo " ✅ PREMIUM UI + HUGGING FACE V6.2 IS BAKED INTO DOCKER"
echo "=========================================================="
echo
echo "What changed:"
echo "  • Premium compact user bubbles"
echo "  • Borderless readable assistant responses"
echo "  • Model identity stays attached to each conversation"
echo "  • Picker shows every running and local registry model"
echo "  • Strict matching prevents unrelated models being hidden"
echo "  • Hugging Face GGUF repository inspection"
echo "  • Single-file and sharded GGUF downloads"
echo "  • Progress, cancellation, partial-file resume"
echo "  • Automatic Model Registry scan after completion"
echo "  • Docker-safe same-path model storage"
echo "  • Optional HF_TOKEN for gated/private repositories"
echo
echo "Model download directory:"
echo "  $DOWNLOAD_DIR"
echo
echo "Rollback:"
echo "  $BACKUP_DIR/rollback_premium_hf_v6_2.sh"
echo
echo "No Git commit or release tag was created."
echo "No inference runtime container was stopped."
echo
echo "Open:"
echo "  http://127.0.0.1:8000/ui/#chat"
echo
echo "Hard refresh:"
echo "  Ctrl + Shift + R"