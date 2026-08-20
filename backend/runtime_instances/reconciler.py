from __future__ import annotations

import asyncio
import os
from collections.abc import (
    Awaitable,
    Callable,
)
from dataclasses import dataclass
from typing import Any

import httpx

from backend.runtime_instances.docker import (
    ContainerInspection,
    RuntimeInstanceDockerManager,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceHealth,
    RuntimeInstanceStatus,
    RuntimeInstanceUpdate,
    utc_now,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)


@dataclass(frozen=True)
class HealthProbeResult:
    reachable: bool
    ready: bool
    status_code: int | None = None
    detail: str | None = None


@dataclass(frozen=True)
class ReconcileOutcome:
    instance_id: str
    state: str
    updated: bool
    error: str | None = None


@dataclass(frozen=True)
class ReconciliationSummary:
    scanned: int
    updated: int
    healthy: int
    starting: int
    unhealthy: int
    stopped: int
    skipped: int
    errors: int
    started_at: str
    completed_at: str

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "scanned": self.scanned,
            "updated": self.updated,
            "healthy": self.healthy,
            "starting": self.starting,
            "unhealthy": self.unhealthy,
            "stopped": self.stopped,
            "skipped": self.skipped,
            "errors": self.errors,
            "started_at": self.started_at,
            "completed_at": self.completed_at,
        }


HealthProbe = Callable[
    [RuntimeInstance],
    Awaitable[HealthProbeResult],
]


class RuntimeInstanceReconciler:
    def __init__(
        self,
        *,
        instance_service: (
            RuntimeInstanceService | None
        ) = None,
        docker_manager: (
            RuntimeInstanceDockerManager | None
        ) = None,
        health_probe: HealthProbe | None = None,
        upstream_host: str | None = None,
        health_timeout_seconds: float | None = None,
    ) -> None:
        self.instance_service = (
            instance_service
            or RuntimeInstanceService()
        )

        self.docker_manager = (
            docker_manager
            or RuntimeInstanceDockerManager()
        )

        self.upstream_host = (
            upstream_host
            or os.getenv(
                "MGAI_UPSTREAM_HOST",
                "127.0.0.1",
            )
        )

        timeout_value = (
            health_timeout_seconds
            if health_timeout_seconds is not None
            else float(
                os.getenv(
                    "MGAI_RECONCILE_HEALTH_TIMEOUT_SECONDS",
                    "2.0",
                )
            )
        )

        self.health_timeout_seconds = max(
            0.2,
            min(timeout_value, 30.0),
        )

        self.health_probe = (
            health_probe
            or self._probe_http_health
        )

        self._lock = asyncio.Lock()

    async def reconcile_once(
        self,
    ) -> ReconciliationSummary:
        async with self._lock:
            started_at = utc_now()
            response = (
                self.instance_service.list_instances()
            )

            outcomes: list[ReconcileOutcome] = []

            for instance in response.instances:
                try:
                    outcome = (
                        await self.reconcile_instance(
                            instance
                        )
                    )

                except Exception as error:
                    outcome = ReconcileOutcome(
                        instance_id=(
                            instance.instance_id
                        ),
                        state="error",
                        updated=False,
                        error=str(error),
                    )

                outcomes.append(outcome)

            completed_at = utc_now()

            return ReconciliationSummary(
                scanned=len(outcomes),
                updated=sum(
                    outcome.updated
                    for outcome in outcomes
                ),
                healthy=sum(
                    outcome.state == "healthy"
                    for outcome in outcomes
                ),
                starting=sum(
                    outcome.state == "starting"
                    for outcome in outcomes
                ),
                unhealthy=sum(
                    outcome.state == "unhealthy"
                    for outcome in outcomes
                ),
                stopped=sum(
                    outcome.state == "stopped"
                    for outcome in outcomes
                ),
                skipped=sum(
                    outcome.state == "skipped"
                    for outcome in outcomes
                ),
                errors=sum(
                    outcome.state == "error"
                    for outcome in outcomes
                ),
                started_at=started_at.isoformat(),
                completed_at=(
                    completed_at.isoformat()
                ),
            )

    async def reconcile_instance(
        self,
        instance: RuntimeInstance,
    ) -> ReconcileOutcome:
        reference = (
            instance.container_id
            or instance.container_name
        )

        inspection = await asyncio.to_thread(
            self.docker_manager.inspect_container,
            reference,
        )

        if inspection.error:
            return ReconcileOutcome(
                instance_id=instance.instance_id,
                state="error",
                updated=False,
                error=inspection.error,
            )

        if not inspection.exists:
            # A generated container name exists before
            # provisioning. Do not mark a never-provisioned
            # instance as broken.
            if instance.container_id is None:
                return ReconcileOutcome(
                    instance_id=(
                        instance.instance_id
                    ),
                    state="skipped",
                    updated=False,
                )

            _, updated = self._update_instance(
                instance,
                container_id=None,
                status=RuntimeInstanceStatus.ERROR,
                health=(
                    RuntimeInstanceHealth.UNHEALTHY
                ),
                error=(
                    "The managed Docker container "
                    "no longer exists."
                ),
            )

            return ReconcileOutcome(
                instance_id=instance.instance_id,
                state="error",
                updated=updated,
                error=(
                    "The managed Docker container "
                    "no longer exists."
                ),
            )

        instance, metadata_updated = (
            self._apply_container_metadata(
                instance,
                inspection,
            )
        )

        if not inspection.running:
            return self._reconcile_stopped_container(
                instance,
                inspection,
                metadata_updated=metadata_updated,
            )

        if inspection.health == "unhealthy":
            _, state_updated = self._update_instance(
                instance,
                status=RuntimeInstanceStatus.RUNNING,
                health=(
                    RuntimeInstanceHealth.UNHEALTHY
                ),
                error=(
                    "Docker reports the managed "
                    "container as unhealthy."
                ),
            )

            return ReconcileOutcome(
                instance_id=instance.instance_id,
                state="unhealthy",
                updated=(
                    metadata_updated
                    or state_updated
                ),
            )

        probe = await self.health_probe(
            instance
        )

        if probe.ready:
            changes: dict[str, Any] = {
                "status": (
                    RuntimeInstanceStatus.RUNNING
                ),
                "health": (
                    RuntimeInstanceHealth.HEALTHY
                ),
                "error": None,
                "stopped_at": None,
            }

            if instance.started_at is None:
                changes["started_at"] = utc_now()

            _, state_updated = self._update_instance(
                instance,
                **changes,
            )

            return ReconcileOutcome(
                instance_id=instance.instance_id,
                state="healthy",
                updated=(
                    metadata_updated
                    or state_updated
                ),
            )

        if (
            instance.status
            == RuntimeInstanceStatus.RUNNING
        ):
            detail = (
                probe.detail
                or (
                    "The inference health endpoint "
                    "is not responding."
                )
            )

            _, state_updated = self._update_instance(
                instance,
                status=RuntimeInstanceStatus.RUNNING,
                health=(
                    RuntimeInstanceHealth.UNHEALTHY
                ),
                error=detail,
            )

            return ReconcileOutcome(
                instance_id=instance.instance_id,
                state="unhealthy",
                updated=(
                    metadata_updated
                    or state_updated
                ),
            )

        _, state_updated = self._update_instance(
            instance,
            status=RuntimeInstanceStatus.STARTING,
            health=RuntimeInstanceHealth.STARTING,
            error=None,
        )

        return ReconcileOutcome(
            instance_id=instance.instance_id,
            state="starting",
            updated=(
                metadata_updated
                or state_updated
            ),
        )

    def _reconcile_stopped_container(
        self,
        instance: RuntimeInstance,
        inspection: ContainerInspection,
        *,
        metadata_updated: bool,
    ) -> ReconcileOutcome:
        exit_code = inspection.exit_code

        if exit_code not in {None, 0}:
            error = (
                "Managed container exited with "
                f"code {exit_code}."
            )

            _, state_updated = self._update_instance(
                instance,
                status=RuntimeInstanceStatus.ERROR,
                health=(
                    RuntimeInstanceHealth.UNHEALTHY
                ),
                stopped_at=(
                    instance.stopped_at
                    or utc_now()
                ),
                error=error,
            )

            return ReconcileOutcome(
                instance_id=instance.instance_id,
                state="error",
                updated=(
                    metadata_updated
                    or state_updated
                ),
                error=error,
            )

        _, state_updated = self._update_instance(
            instance,
            status=RuntimeInstanceStatus.STOPPED,
            health=RuntimeInstanceHealth.UNKNOWN,
            stopped_at=(
                instance.stopped_at
                or utc_now()
            ),
            error=None,
        )

        return ReconcileOutcome(
            instance_id=instance.instance_id,
            state="stopped",
            updated=(
                metadata_updated
                or state_updated
            ),
        )

    def _apply_container_metadata(
        self,
        instance: RuntimeInstance,
        inspection: ContainerInspection,
    ) -> tuple[RuntimeInstance, bool]:
        changes: dict[str, Any] = {}

        if inspection.container_id:
            changes["container_id"] = (
                inspection.container_id
            )

        if inspection.container_name:
            changes["container_name"] = (
                inspection.container_name
            )

        if inspection.image:
            changes["image"] = inspection.image

        if inspection.image_id:
            changes["image_id"] = (
                inspection.image_id
            )

        return self._update_instance(
            instance,
            **changes,
        )

    def _update_instance(
        self,
        instance: RuntimeInstance,
        **changes: Any,
    ) -> tuple[RuntimeInstance, bool]:
        changed_fields = {
            field: value
            for field, value in changes.items()
            if getattr(instance, field) != value
        }

        if not changed_fields:
            return instance, False

        updated = (
            self.instance_service.update_instance(
                instance.instance_id,
                RuntimeInstanceUpdate(
                    **changed_fields
                ),
            )
        )

        return updated, True

    async def _probe_http_health(
        self,
        instance: RuntimeInstance,
    ) -> HealthProbeResult:
        url = (
            f"http://{self.upstream_host}:"
            f"{instance.host_port}/health"
        )

        timeout = httpx.Timeout(
            self.health_timeout_seconds
        )

        try:
            async with httpx.AsyncClient(
                timeout=timeout
            ) as client:
                response = await client.get(url)

        except httpx.RequestError as error:
            return HealthProbeResult(
                reachable=False,
                ready=False,
                detail=str(error),
            )

        status_value: str | None = None

        try:
            payload = response.json()

            if isinstance(payload, dict):
                raw_status = payload.get("status")

                if isinstance(raw_status, str):
                    status_value = (
                        raw_status.strip().lower()
                    )

        except ValueError:
            payload = None

        ready_states = {
            "ok",
            "ready",
            "healthy",
        }

        ready = (
            response.status_code == 200
            and (
                status_value is None
                or status_value in ready_states
            )
        )

        detail = None

        if not ready:
            detail = (
                "Inference health check returned "
                f"HTTP {response.status_code}"
            )

            if status_value:
                detail += (
                    f" with status "
                    f"'{status_value}'."
                )
            else:
                detail += "."

        return HealthProbeResult(
            reachable=True,
            ready=ready,
            status_code=response.status_code,
            detail=detail,
        )


class RuntimeInstanceReconciliationWorker:
    def __init__(
        self,
        reconciler: RuntimeInstanceReconciler,
        *,
        interval_seconds: float | None = None,
        enabled: bool | None = None,
    ) -> None:
        interval = (
            interval_seconds
            if interval_seconds is not None
            else float(
                os.getenv(
                    "MGAI_RECONCILE_INTERVAL_SECONDS",
                    "5",
                )
            )
        )

        self.interval_seconds = max(
            1.0,
            min(interval, 3600.0),
        )

        if enabled is None:
            raw_enabled = os.getenv(
                "MGAI_RECONCILER_ENABLED",
                "1",
            ).strip().lower()

            enabled = raw_enabled not in {
                "0",
                "false",
                "no",
                "off",
            }

        self.enabled = enabled
        self.reconciler = reconciler

        self.last_summary: (
            ReconciliationSummary | None
        ) = None

        self.last_error: str | None = None

        self._task: asyncio.Task[None] | None = None
        self._stop_event = asyncio.Event()

    @property
    def running(
        self,
    ) -> bool:
        return (
            self._task is not None
            and not self._task.done()
        )

    async def start(
        self,
    ) -> None:
        if not self.enabled or self.running:
            return

        self._stop_event = asyncio.Event()

        self._task = asyncio.create_task(
            self._run_loop(),
            name=(
                "runtime-instance-reconciliation"
            ),
        )

    async def stop(
        self,
    ) -> None:
        if self._task is None:
            return

        self._stop_event.set()

        try:
            await self._task

        finally:
            self._task = None

    async def run_once(
        self,
    ) -> ReconciliationSummary:
        summary = (
            await self.reconciler.reconcile_once()
        )

        self.last_summary = summary
        self.last_error = None

        return summary

    def status(
        self,
    ) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "running": self.running,
            "interval_seconds": (
                self.interval_seconds
            ),
            "last_error": self.last_error,
            "last_summary": (
                self.last_summary.to_dict()
                if self.last_summary
                else None
            ),
        }

    async def _run_loop(
        self,
    ) -> None:
        while not self._stop_event.is_set():
            try:
                await self.run_once()

            except Exception as error:
                self.last_error = str(error)

            try:
                await asyncio.wait_for(
                    self._stop_event.wait(),
                    timeout=self.interval_seconds,
                )

            except asyncio.TimeoutError:
                continue
