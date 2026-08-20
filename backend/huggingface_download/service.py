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
    HuggingFaceAuthStatus,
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

        self._auth_path = Path(
            os.getenv(
                "MGAI_HF_AUTH_PATH",
                "/app/data/"
                "huggingface_auth.json",
            )
        )

        self._load_state()

    def _environment_token(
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

    def _stored_token(
        self,
    ) -> str | None:
        try:
            payload = json.loads(
                self._auth_path.read_text(
                    encoding="utf-8"
                )
            )
        except (
            FileNotFoundError,
            json.JSONDecodeError,
            OSError,
        ):
            return None

        value = str(
            payload.get("token", "")
            if isinstance(payload, dict)
            else ""
        ).strip()

        return value or None

    def _token(
        self,
    ) -> str | None:
        return (
            self._stored_token()
            or self._environment_token()
        )

    def auth_status(
        self,
    ) -> HuggingFaceAuthStatus:
        stored = self._stored_token()
        environment = (
            self._environment_token()
        )

        token = stored or environment

        source = (
            "ui"
            if stored
            else "environment"
            if environment
            else "none"
        )

        masked = None

        if token:
            if len(token) <= 10:
                masked = (
                    token[:3]
                    + "…"
                    + token[-2:]
                )
            else:
                masked = (
                    token[:5]
                    + "…"
                    + token[-4:]
                )

        return HuggingFaceAuthStatus(
            configured=bool(token),
            source=source,
            masked_token=masked,
        )

    def save_token(
        self,
        token: str,
    ) -> HuggingFaceAuthStatus:
        value = str(token or "").strip()

        if (
            len(value) < 8
            or len(value) > 4096
            or any(
                character.isspace()
                for character in value
            )
        ):
            raise HuggingFaceDownloadError(
                "Enter a valid Hugging Face "
                "access token."
            )

        self._auth_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = (
            self._auth_path
            .with_suffix(".tmp")
        )

        temporary.write_text(
            json.dumps(
                {
                    "token": value,
                    "updated_at": utc_now(),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        try:
            temporary.chmod(0o600)
        except OSError:
            pass

        temporary.replace(
            self._auth_path
        )

        try:
            self._auth_path.chmod(
                0o600
            )
        except OSError:
            pass

        return self.auth_status()

    def clear_token(
        self,
    ) -> HuggingFaceAuthStatus:
        try:
            self._auth_path.unlink(
                missing_ok=True
            )
        except OSError as error:
            raise HuggingFaceDownloadError(
                "Could not remove the saved "
                f"Hugging Face token: {error}"
            ) from error

        return self.auth_status()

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
