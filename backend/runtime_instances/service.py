from __future__ import annotations

import re
from pathlib import Path
from uuid import uuid4

from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceCreate,
    RuntimeInstanceHealth,
    RuntimeInstanceListResponse,
    RuntimeInstanceStatus,
    RuntimeInstanceUpdate,
    utc_now,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


class RuntimeInstanceNotFoundError(Exception):
    pass


class RuntimeInstanceConflictError(Exception):
    pass


class RuntimeInstanceValidationError(Exception):
    pass


class RuntimeInstanceService:
    def __init__(
        self,
        *,
        store: RuntimeInstanceStore | None = None,
    ) -> None:
        self.store = (
            store or RuntimeInstanceStore()
        )

    def list_instances(
        self,
    ) -> RuntimeInstanceListResponse:
        instances = sorted(
            self.store.list_instances(),
            key=lambda item: item.created_at,
            reverse=True,
        )

        return RuntimeInstanceListResponse(
            instances=instances,
            count=len(instances),
        )

    def get_instance(
        self,
        instance_id: str,
    ) -> RuntimeInstance | None:
        return self.store.get_instance(
            instance_id
        )

    def require_instance(
        self,
        instance_id: str,
    ) -> RuntimeInstance:
        instance = self.get_instance(instance_id)

        if instance is None:
            raise RuntimeInstanceNotFoundError(
                instance_id
            )

        return instance

    def create_instance(
        self,
        request: RuntimeInstanceCreate,
    ) -> RuntimeInstance:
        self._ensure_port_available(
            request.host_port
        )

        instance_id = (
            f"inst_{uuid4().hex[:12]}"
        )

        model_name = (
            request.model_name
            or self._derive_model_name(
                request.model_path
            )
        )

        container_name = self._container_name(
            model_name=model_name,
            instance_id=instance_id,
        )

        now = utc_now()

        instance = RuntimeInstance(
            instance_id=instance_id,
            runtime_id=request.runtime_id,
            model_path=request.model_path,
            model_name=model_name,
            status=RuntimeInstanceStatus.CREATED,
            health=RuntimeInstanceHealth.UNKNOWN,
            container_id=None,
            container_name=container_name,
            host_port=request.host_port,
            gpu_devices=request.gpu_devices,
            tensor_split=request.tensor_split,
            context_size=request.context_size,
            fit_target_mb=request.fit_target_mb,
            scheduler_reserve_mb=(
                request.scheduler_reserve_mb
            ),
            placement_authority=(
                request.placement_authority
            ),
            gpu_layers=request.gpu_layers,
            offload_units=request.offload_units,
            planner_id=request.planner_id,
            created_at=now,
            updated_at=now,
            metadata=request.metadata,
        )

        return self.store.save_instance(
            instance
        )

    def update_instance(
        self,
        instance_id: str,
        request: RuntimeInstanceUpdate,
    ) -> RuntimeInstance:
        instance = self.require_instance(
            instance_id
        )

        if (
            request.host_port is not None
            and request.host_port
            != instance.host_port
        ):
            self._ensure_port_available(
                request.host_port,
                exclude_instance_id=instance_id,
            )

        updates = request.model_dump(
            exclude_unset=True
        )

        updates["updated_at"] = utc_now()

        updated = instance.model_copy(
            update=updates
        )

        return self.store.save_instance(
            updated
        )

    def delete_instance(
        self,
        instance_id: str,
    ) -> RuntimeInstance:
        instance = self.require_instance(
            instance_id
        )

        if instance.status in {
            RuntimeInstanceStatus.STARTING,
            RuntimeInstanceStatus.RUNNING,
            RuntimeInstanceStatus.STOPPING,
            RuntimeInstanceStatus.RESTARTING,
        }:
            raise RuntimeInstanceConflictError(
                f"Instance '{instance_id}' is "
                f"currently {instance.status.value}. "
                "Stop it before deleting its record."
            )

        deleted = self.store.delete_instance(
            instance_id
        )

        if not deleted:
            raise RuntimeInstanceNotFoundError(
                instance_id
            )

        return instance

    def mark_starting(
        self,
        instance_id: str,
    ) -> RuntimeInstance:
        return self.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                status=RuntimeInstanceStatus.STARTING,
                health=RuntimeInstanceHealth.STARTING,
                error=None,
            ),
        )

    def mark_running(
        self,
        instance_id: str,
        *,
        container_id: str,
        image: str | None = None,
        image_id: str | None = None,
    ) -> RuntimeInstance:
        now = utc_now()

        return self.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                status=RuntimeInstanceStatus.RUNNING,
                health=RuntimeInstanceHealth.HEALTHY,
                container_id=container_id,
                image=image,
                image_id=image_id,
                started_at=now,
                stopped_at=None,
                error=None,
            ),
        )

    def mark_stopped(
        self,
        instance_id: str,
    ) -> RuntimeInstance:
        return self.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                status=RuntimeInstanceStatus.STOPPED,
                health=RuntimeInstanceHealth.UNKNOWN,
                stopped_at=utc_now(),
                error=None,
            ),
        )

    def mark_error(
        self,
        instance_id: str,
        *,
        error: str,
    ) -> RuntimeInstance:
        if not error.strip():
            raise RuntimeInstanceValidationError(
                "error must not be empty"
            )

        return self.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                status=RuntimeInstanceStatus.ERROR,
                health=RuntimeInstanceHealth.UNHEALTHY,
                error=error.strip(),
            ),
        )

    def _ensure_port_available(
        self,
        host_port: int,
        *,
        exclude_instance_id: str | None = None,
    ) -> None:
        for instance in self.store.list_instances():
            if (
                instance.instance_id
                == exclude_instance_id
            ):
                continue

            if instance.host_port != host_port:
                continue

            if instance.status in {
                RuntimeInstanceStatus.STOPPED,
                RuntimeInstanceStatus.ERROR,
            }:
                continue

            raise RuntimeInstanceConflictError(
                f"Host port {host_port} is already "
                f"reserved by instance "
                f"'{instance.instance_id}'."
            )

    @staticmethod
    def _derive_model_name(
        model_path: str,
    ) -> str:
        name = Path(model_path).name

        lowered = name.lower()

        for suffix in (
            ".gguf",
            ".safetensors",
            ".bin",
            ".pt",
            ".pth",
        ):
            if lowered.endswith(suffix):
                name = name[
                    : -len(suffix)
                ]
                break

        name = name.strip()

        return name or "model"

    @staticmethod
    def _container_name(
        *,
        model_name: str,
        instance_id: str,
    ) -> str:
        slug = model_name.lower()

        slug = re.sub(
            r"[^a-z0-9]+",
            "-",
            slug,
        )

        slug = slug.strip("-")

        if not slug:
            slug = "model"

        slug = slug[:40].rstrip("-")

        suffix = instance_id.removeprefix(
            "inst_"
        )[-6:]

        return f"mgai-{slug}-{suffix}"
