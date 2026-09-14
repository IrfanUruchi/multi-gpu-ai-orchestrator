from __future__ import annotations

import asyncio

from backend.runtime_instances.docker import (
    ContainerInspection,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
    RuntimeInstanceHealth,
    RuntimeInstanceStatus,
    RuntimeInstanceUpdate,
)
from backend.runtime_instances.reconciler import (
    HealthProbeResult,
    RuntimeInstanceReconciler,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


class FakeDockerManager:
    def __init__(
        self,
        inspection: ContainerInspection,
    ) -> None:
        self.inspection = inspection

    def inspect_container(
        self,
        container_reference: str,
    ) -> ContainerInspection:
        return self.inspection


def build_instance(
    tmp_path,
    *,
    status: RuntimeInstanceStatus,
    health: RuntimeInstanceHealth,
):
    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "instances.json"
        )
    )

    instance = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="test-model",
            host_port=8091,
        )
    )

    instance = service.update_instance(
        instance.instance_id,
        RuntimeInstanceUpdate(
            container_id="container-123",
            status=status,
            health=health,
        ),
    )

    return service, instance


def running_inspection(
) -> ContainerInspection:
    return ContainerInspection(
        exists=True,
        container_id="container-123",
        container_name="mgai-test-model",
        image="llamacpp-test",
        image_id="sha256:test",
        state="running",
        running=True,
        health="starting",
        exit_code=0,
    )


def test_ready_endpoint_marks_instance_healthy(
    tmp_path,
) -> None:
    service, instance = build_instance(
        tmp_path,
        status=RuntimeInstanceStatus.STARTING,
        health=RuntimeInstanceHealth.STARTING,
    )

    async def ready_probe(
        _,
    ) -> HealthProbeResult:
        return HealthProbeResult(
            reachable=True,
            ready=True,
            status_code=200,
        )

    reconciler = RuntimeInstanceReconciler(
        instance_service=service,
        docker_manager=FakeDockerManager(
            running_inspection()
        ),
        health_probe=ready_probe,
    )

    asyncio.run(
        reconciler.reconcile_once()
    )

    updated = service.require_instance(
        instance.instance_id
    )

    assert updated.status == (
        RuntimeInstanceStatus.RUNNING
    )

    assert updated.health == (
        RuntimeInstanceHealth.HEALTHY
    )

    assert updated.error is None


def test_loading_instance_remains_starting(
    tmp_path,
) -> None:
    service, instance = build_instance(
        tmp_path,
        status=RuntimeInstanceStatus.STARTING,
        health=RuntimeInstanceHealth.STARTING,
    )

    async def loading_probe(
        _,
    ) -> HealthProbeResult:
        return HealthProbeResult(
            reachable=True,
            ready=False,
            status_code=503,
            detail="Model is loading.",
        )

    reconciler = RuntimeInstanceReconciler(
        instance_service=service,
        docker_manager=FakeDockerManager(
            running_inspection()
        ),
        health_probe=loading_probe,
    )

    asyncio.run(
        reconciler.reconcile_once()
    )

    updated = service.require_instance(
        instance.instance_id
    )

    assert updated.status == (
        RuntimeInstanceStatus.STARTING
    )

    assert updated.health == (
        RuntimeInstanceHealth.STARTING
    )


def test_running_instance_health_loss_is_unhealthy(
    tmp_path,
) -> None:
    service, instance = build_instance(
        tmp_path,
        status=RuntimeInstanceStatus.RUNNING,
        health=RuntimeInstanceHealth.HEALTHY,
    )

    async def failed_probe(
        _,
    ) -> HealthProbeResult:
        return HealthProbeResult(
            reachable=False,
            ready=False,
            detail="Connection refused.",
        )

    reconciler = RuntimeInstanceReconciler(
        instance_service=service,
        docker_manager=FakeDockerManager(
            running_inspection()
        ),
        health_probe=failed_probe,
    )

    asyncio.run(
        reconciler.reconcile_once()
    )

    updated = service.require_instance(
        instance.instance_id
    )

    assert updated.status == (
        RuntimeInstanceStatus.RUNNING
    )

    assert updated.health == (
        RuntimeInstanceHealth.UNHEALTHY
    )

    assert updated.error == (
        "Connection refused."
    )


def test_cleanly_exited_container_becomes_stopped(
    tmp_path,
) -> None:
    service, instance = build_instance(
        tmp_path,
        status=RuntimeInstanceStatus.RUNNING,
        health=RuntimeInstanceHealth.HEALTHY,
    )

    inspection = ContainerInspection(
        exists=True,
        container_id="container-123",
        container_name="mgai-test-model",
        image="llamacpp-test",
        image_id="sha256:test",
        state="exited",
        running=False,
        health=None,
        exit_code=0,
    )

    async def unused_probe(
        _,
    ) -> HealthProbeResult:
        raise AssertionError(
            "Health probe should not run."
        )

    reconciler = RuntimeInstanceReconciler(
        instance_service=service,
        docker_manager=FakeDockerManager(
            inspection
        ),
        health_probe=unused_probe,
    )

    asyncio.run(
        reconciler.reconcile_once()
    )

    updated = service.require_instance(
        instance.instance_id
    )

    assert updated.status == (
        RuntimeInstanceStatus.STOPPED
    )

    assert updated.health == (
        RuntimeInstanceHealth.UNKNOWN
    )


def test_missing_tracked_container_becomes_error(
    tmp_path,
) -> None:
    service, instance = build_instance(
        tmp_path,
        status=RuntimeInstanceStatus.RUNNING,
        health=RuntimeInstanceHealth.HEALTHY,
    )

    inspection = ContainerInspection(
        exists=False
    )

    async def unused_probe(
        _,
    ) -> HealthProbeResult:
        raise AssertionError(
            "Health probe should not run."
        )

    reconciler = RuntimeInstanceReconciler(
        instance_service=service,
        docker_manager=FakeDockerManager(
            inspection
        ),
        health_probe=unused_probe,
    )

    asyncio.run(
        reconciler.reconcile_once()
    )

    updated = service.require_instance(
        instance.instance_id
    )

    assert updated.status == (
        RuntimeInstanceStatus.ERROR
    )

    assert updated.health == (
        RuntimeInstanceHealth.UNHEALTHY
    )

    assert updated.container_id is None
