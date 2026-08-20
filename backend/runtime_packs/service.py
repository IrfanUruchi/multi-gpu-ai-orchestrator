from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.runtime_packs.catalog import (
    RuntimePackDefinition,
    require_definition,
    runtime_pack_catalog,
)
from backend.runtime_packs.detector import (
    detect_runtime_host,
)
from backend.runtime_packs.docker_engine import (
    DockerEngineClient,
    DockerEngineError,
    DockerImageInUseError,
)
from backend.runtime_packs.models import (
    RuntimeHostProfile,
    RuntimePackListResponse,
    RuntimePackTask,
    RuntimePackTaskList,
    RuntimePackView,
)


class RuntimePackError(
    RuntimeError
):
    pass


class RuntimePackNotFoundError(
    RuntimePackError
):
    pass


class RuntimePackCompatibilityError(
    RuntimePackError
):
    pass


class RuntimePackUnavailableError(
    RuntimePackError
):
    pass


class RuntimePackInUseError(
    RuntimePackError
):
    pass


def utc_now(
) -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


class RuntimePackService:
    def __init__(
        self,
        docker: DockerEngineClient | None = None,
    ) -> None:
        self._docker = (
            docker
            or DockerEngineClient()
        )

        self._lock = threading.RLock()

        self._tasks: dict[
            str,
            dict[str, Any],
        ] = {}

        self._state_path = Path(
            os.getenv(
                "MGAI_RUNTIME_PACK_STATE_PATH",
                "/app/data/runtime_pack_tasks.json",
            )
        )

        self._load_tasks()

    def _load_tasks(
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

        tasks = payload.get(
            "tasks",
            [],
        )

        if not isinstance(
            tasks,
            list,
        ):
            tasks = []

        for task in tasks:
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
                "pulling",
                "removing",
            }:
                task["status"] = "interrupted"
                task["message"] = (
                    "The control plane restarted "
                    "during this operation."
                )
                task["updated_at"] = utc_now()

            self._tasks[
                task["task_id"]
            ] = task

    def _persist_tasks(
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

        temporary.write_text(
            json.dumps(
                {
                    "tasks": list(
                        self._tasks.values()
                    )[-100:],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.replace(
            self._state_path
        )

    def host_profile(
        self,
    ) -> RuntimeHostProfile:
        return detect_runtime_host(
            self._docker
        )

    def _definition(
        self,
        pack_id: str,
    ) -> RuntimePackDefinition:
        try:
            return require_definition(
                pack_id
            )
        except KeyError as error:
            raise RuntimePackNotFoundError(
                f"Runtime pack '{pack_id}' "
                "is not registered."
            ) from error

    def _compatibility(
        self,
        definition: RuntimePackDefinition,
        host: RuntimeHostProfile,
    ) -> tuple[
        bool,
        str,
        bool,
        str | None,
    ]:
        platform_ok = (
            host.host_platform
            in definition.supported_platforms
        )

        architecture_ok = (
            host.architecture
            in definition.supported_architectures
        )

        vendor_ok = (
            "cpu"
            in definition.supported_vendors
            or bool(
                set(
                    host.vendors
                )
                & set(
                    definition.supported_vendors
                )
            )
        )

        if not platform_ok:
            return (
                False,
                (
                    f"Requires one of "
                    f"{', '.join(definition.supported_platforms)}; "
                    f"detected {host.host_platform}."
                ),
                False,
                None,
            )

        if not architecture_ok:
            return (
                False,
                (
                    f"Requires one of "
                    f"{', '.join(definition.supported_architectures)}; "
                    f"detected {host.architecture}."
                ),
                False,
                None,
            )

        if not vendor_ok:
            return (
                False,
                (
                    f"Requires "
                    f"{', '.join(definition.supported_vendors)} "
                    f"hardware; detected "
                    f"{', '.join(host.vendors)}."
                ),
                False,
                None,
            )

        primary = {
            "nvidia": "llamacpp-cuda",
            "amd": "llamacpp-rocm",
            "intel": "llamacpp-intel",
            "apple": "llamacpp-metal-native",
            "cpu": "llamacpp-cpu",
        }

        recommended_id = next(
            (
                primary[vendor]
                for vendor in (
                    "nvidia",
                    "amd",
                    "intel",
                    "apple",
                    "cpu",
                )
                if vendor in host.vendors
            ),
            "llamacpp-cpu",
        )

        recommended = (
            definition.pack_id
            == recommended_id
        )

        recommendation_reason = (
            (
                "Recommended lightweight default "
                "for the detected hardware."
            )
            if recommended
            else None
        )

        return (
            True,
            "Compatible with the detected host.",
            recommended,
            recommendation_reason,
        )

    def _view(
        self,
        definition: RuntimePackDefinition,
        host: RuntimeHostProfile,
    ) -> RuntimePackView:
        (
            compatible,
            compatibility_reason,
            recommended,
            recommendation_reason,
        ) = self._compatibility(
            definition,
            host,
        )

        installed = False
        installed_size = None
        image_id = None

        if (
            definition.install_mode
            == "docker_image"
            and definition.image
            and host.docker_available
        ):
            try:
                inspection = (
                    self._docker.inspect_image(
                        definition.image
                    )
                )
            except DockerEngineError:
                inspection = None

            if inspection is not None:
                installed = True
                installed_size = int(
                    inspection.get(
                        "Size",
                        0,
                    )
                    or 0
                ) or None
                image_id = str(
                    inspection.get(
                        "Id",
                        "",
                    )
                ) or None

        installable = (
            compatible
            and definition.install_mode
            == "docker_image"
            and host.docker_available
            and bool(definition.image)
        )

        if installed:
            status = "ready"
        elif (
            definition.install_mode
            == "native_worker"
        ):
            status = "native_worker_required"
        elif not compatible:
            status = "incompatible"
        elif not host.docker_available:
            status = "docker_unavailable"
        else:
            status = "not_installed"

        return RuntimePackView(
            pack_id=definition.pack_id,
            display_name=definition.display_name,
            engine=definition.engine,
            backend=definition.backend,
            description=definition.description,
            image=definition.image,
            install_mode=definition.install_mode,
            release_stage=definition.release_stage,
            supported_model_formats=list(
                definition.supported_model_formats
            ),
            supported_vendors=list(
                definition.supported_vendors
            ),
            supported_platforms=list(
                definition.supported_platforms
            ),
            supported_architectures=list(
                definition.supported_architectures
            ),
            required_devices=list(
                definition.required_devices
            ),
            compatible=compatible,
            compatibility_reason=(
                compatibility_reason
            ),
            recommended=recommended,
            recommendation_reason=(
                recommendation_reason
            ),
            installable=installable,
            installed=installed,
            installed_size_bytes=(
                installed_size
            ),
            image_id=image_id,
            status=status,
            auto_install=False,
        )

    def list_packs(
        self,
    ) -> RuntimePackListResponse:
        host = self.host_profile()

        views = [
            self._view(
                definition,
                host,
            )
            for definition
            in runtime_pack_catalog()
        ]

        views.sort(
            key=lambda item: (
                not item.recommended,
                not item.compatible,
                item.engine,
                item.display_name.lower(),
            )
        )

        return RuntimePackListResponse(
            host=host,
            packs=views,
        )

    def get_pack(
        self,
        pack_id: str,
    ) -> RuntimePackView:
        definition = self._definition(
            pack_id
        )

        return self._view(
            definition,
            self.host_profile(),
        )

    def list_tasks(
        self,
    ) -> RuntimePackTaskList:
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

            return RuntimePackTaskList(
                tasks=[
                    RuntimePackTask.model_validate(
                        task
                    )
                    for task in ordered
                ]
            )

    def get_task(
        self,
        task_id: str,
    ) -> RuntimePackTask:
        with self._lock:
            task = self._tasks.get(
                task_id
            )

            if task is None:
                raise RuntimePackNotFoundError(
                    "Runtime pack task "
                    "was not found."
                )

            return RuntimePackTask.model_validate(
                task
            )

    def _new_task(
        self,
        *,
        pack_id: str,
        action: str,
        message: str,
    ) -> RuntimePackTask:
        now = utc_now()

        task = {
            "task_id": (
                "rpt_"
                + uuid4().hex[:16]
            ),
            "pack_id": pack_id,
            "action": action,
            "status": "queued",
            "progress_percent": 0.0,
            "message": message,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }

        with self._lock:
            self._tasks[
                task["task_id"]
            ] = task
            self._persist_tasks()

        return RuntimePackTask.model_validate(
            task
        )

    def _update_task(
        self,
        task_id: str,
        **changes: Any,
    ) -> None:
        with self._lock:
            task = self._tasks[
                task_id
            ]

            task.update(changes)
            task["updated_at"] = utc_now()
            self._persist_tasks()

    def install(
        self,
        pack_id: str,
        *,
        update: bool = False,
    ) -> RuntimePackTask:
        pack = self.get_pack(
            pack_id
        )

        if not pack.compatible:
            raise RuntimePackCompatibilityError(
                pack.compatibility_reason
            )

        if pack.install_mode != "docker_image":
            raise RuntimePackUnavailableError(
                "This runtime requires a native "
                "worker installer rather than a "
                "Docker image."
            )

        if not pack.installable:
            raise RuntimePackUnavailableError(
                "Docker Engine is unavailable or "
                "this pack cannot be installed on "
                "the detected host."
            )

        if pack.installed and not update:
            task = self._new_task(
                pack_id=pack_id,
                action="install",
                message=(
                    "Runtime image is already ready."
                ),
            )

            self._update_task(
                task.task_id,
                status="completed",
                progress_percent=100.0,
            )

            return self.get_task(
                task.task_id
            )

        task = self._new_task(
            pack_id=pack_id,
            action=(
                "update"
                if update
                else "install"
            ),
            message=(
                "Waiting to pull the runtime image."
            ),
        )

        thread = threading.Thread(
            target=self._pull_worker,
            args=(
                task.task_id,
                pack_id,
            ),
            daemon=True,
            name=(
                "mgai-runtime-pack-"
                + task.task_id
            ),
        )

        thread.start()

        return task

    def _pull_worker(
        self,
        task_id: str,
        pack_id: str,
    ) -> None:
        try:
            definition = self._definition(
                pack_id
            )

            if not definition.image:
                raise RuntimePackUnavailableError(
                    "Runtime pack has no image."
                )

            self._update_task(
                task_id,
                status="pulling",
                message=(
                    f"Pulling {definition.image}"
                ),
            )

            def progress(
                percent: float,
                message: str,
            ) -> None:
                self._update_task(
                    task_id,
                    status="pulling",
                    progress_percent=(
                        max(
                            0.0,
                            min(
                                100.0,
                                float(percent),
                            ),
                        )
                    ),
                    message=message,
                )

            self._docker.pull_image(
                definition.image,
                progress,
            )

            self._update_task(
                task_id,
                status="completed",
                progress_percent=100.0,
                message=(
                    "Runtime image is installed "
                    "and ready."
                ),
                error=None,
            )
        except Exception as error:
            self._update_task(
                task_id,
                status="error",
                message=(
                    "Runtime image operation failed."
                ),
                error=str(error),
            )

    def remove(
        self,
        pack_id: str,
    ) -> RuntimePackTask:
        pack = self.get_pack(
            pack_id
        )

        if (
            pack.install_mode
            != "docker_image"
            or not pack.image
        ):
            raise RuntimePackUnavailableError(
                "This runtime is not managed as "
                "a Docker image."
            )

        task = self._new_task(
            pack_id=pack_id,
            action="remove",
            message=(
                "Waiting to remove the runtime image."
            ),
        )

        thread = threading.Thread(
            target=self._remove_worker,
            args=(
                task.task_id,
                pack_id,
            ),
            daemon=True,
            name=(
                "mgai-runtime-pack-remove-"
                + task.task_id
            ),
        )

        thread.start()

        return task

    def _remove_worker(
        self,
        task_id: str,
        pack_id: str,
    ) -> None:
        try:
            definition = self._definition(
                pack_id
            )

            if not definition.image:
                raise RuntimePackUnavailableError(
                    "Runtime pack has no image."
                )

            self._update_task(
                task_id,
                status="removing",
                progress_percent=25.0,
                message=(
                    "Checking runtime image usage."
                ),
            )

            self._docker.remove_image(
                definition.image
            )

            self._update_task(
                task_id,
                status="completed",
                progress_percent=100.0,
                message=(
                    "Runtime image was removed. "
                    "Models and conversations were "
                    "not deleted."
                ),
                error=None,
            )
        except DockerImageInUseError as error:
            self._update_task(
                task_id,
                status="error",
                message=(
                    "Runtime image is still in use."
                ),
                error=str(error),
            )
        except Exception as error:
            self._update_task(
                task_id,
                status="error",
                message=(
                    "Runtime image removal failed."
                ),
                error=str(error),
            )
