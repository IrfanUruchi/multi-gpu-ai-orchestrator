from __future__ import annotations

import pytest

from backend.runtime_instances.docker import (
    ContainerInspection,
    ContainerOperationResult,
)
from backend.runtime_instances.lifecycle import (
    RuntimeInstanceConflictError,
    RuntimeInstanceLifecycleService,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
    RuntimeInstanceHealth,
    RuntimeInstanceStatus,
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
        *,
        exists: bool = True,
        running: bool = True,
        health: str | None = "healthy",
        state: str = "running",
        exit_code: int | None = 0,
    ) -> None:
        self.exists = exists
        self.running = running
        self.health = health
        self.state = state
        self.exit_code = exit_code
        self.removed = False

    def inspect_container(
        self,
        container_reference: str,
    ) -> ContainerInspection:
        if self.removed or not self.exists:
            return ContainerInspection(
                exists=False
            )

        return ContainerInspection(
            exists=True,
            container_id="docker-abc123",
            container_name="existing-container",
            image=(
                "ghcr.io/ggml-org/"
                "llama.cpp:server-cuda"
            ),
            image_id="sha256:test-image",
            state=self.state,
            running=self.running,
            health=self.health,
            exit_code=self.exit_code,
        )

    def start_container(
        self,
        container_reference: str,
    ) -> ContainerOperationResult:
        self.running = True
        self.state = "running"
        self.health = "healthy"

        return ContainerOperationResult(
            success=True,
            output="started",
        )

    def stop_container(
        self,
        container_reference: str,
        *,
        timeout_seconds: int = 20,
    ) -> ContainerOperationResult:
        self.running = False
        self.state = "exited"
        self.health = None
        self.exit_code = 0

        return ContainerOperationResult(
            success=True,
            output="stopped",
        )

    def restart_container(
        self,
        container_reference: str,
        *,
        timeout_seconds: int = 20,
    ) -> ContainerOperationResult:
        self.running = True
        self.state = "running"
        self.health = "healthy"

        return ContainerOperationResult(
            success=True,
            output="restarted",
        )

    def remove_container(
        self,
        container_reference: str,
    ) -> ContainerOperationResult:
        self.removed = True

        return ContainerOperationResult(
            success=True,
            output="removed",
        )

    def container_logs(
        self,
        container_reference: str,
        *,
        tail: int = 200,
    ) -> ContainerOperationResult:
        return ContainerOperationResult(
            success=True,
            output=(
                f"logs:{container_reference}:"
                f"tail={tail}"
            ),
        )


def build_lifecycle(
    tmp_path,
    docker: FakeDockerManager,
):
    instance_service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "instances.json"
        )
    )

    lifecycle = RuntimeInstanceLifecycleService(
        instance_service=instance_service,
        docker_manager=docker,
    )

    instance = instance_service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            host_port=8090,
        )
    )

    return (
        lifecycle,
        instance_service,
        instance,
    )


def test_adopt_running_container(
    tmp_path,
) -> None:
    docker = FakeDockerManager(
        running=True
    )

    lifecycle, _, instance = build_lifecycle(
        tmp_path,
        docker,
    )

    adopted = lifecycle.adopt_container(
        instance.instance_id,
        container_reference=(
            "existing-container"
        ),
    )

    assert adopted.container_id == (
        "docker-abc123"
    )
    assert adopted.status == (
        RuntimeInstanceStatus.RUNNING
    )
    assert adopted.health == (
        RuntimeInstanceHealth.HEALTHY
    )


def test_stop_instance(
    tmp_path,
) -> None:
    docker = FakeDockerManager(
        running=True
    )

    lifecycle, _, instance = build_lifecycle(
        tmp_path,
        docker,
    )

    lifecycle.adopt_container(
        instance.instance_id,
        container_reference=(
            "existing-container"
        ),
    )

    stopped = lifecycle.stop_instance(
        instance.instance_id
    )

    assert stopped.status == (
        RuntimeInstanceStatus.STOPPED
    )
    assert stopped.health == (
        RuntimeInstanceHealth.UNKNOWN
    )


def test_start_stopped_instance(
    tmp_path,
) -> None:
    docker = FakeDockerManager(
        running=False,
        health=None,
        state="exited",
    )

    lifecycle, _, instance = build_lifecycle(
        tmp_path,
        docker,
    )

    lifecycle.adopt_container(
        instance.instance_id,
        container_reference=(
            "existing-container"
        ),
    )

    started = lifecycle.start_instance(
        instance.instance_id
    )

    assert started.status == (
        RuntimeInstanceStatus.RUNNING
    )
    assert started.health == (
        RuntimeInstanceHealth.HEALTHY
    )


def test_restart_instance(
    tmp_path,
) -> None:
    docker = FakeDockerManager(
        running=True
    )

    lifecycle, _, instance = build_lifecycle(
        tmp_path,
        docker,
    )

    lifecycle.adopt_container(
        instance.instance_id,
        container_reference=(
            "existing-container"
        ),
    )

    restarted = lifecycle.restart_instance(
        instance.instance_id
    )

    assert restarted.status == (
        RuntimeInstanceStatus.RUNNING
    )


def test_running_container_cannot_be_removed(
    tmp_path,
) -> None:
    docker = FakeDockerManager(
        running=True
    )

    lifecycle, _, instance = build_lifecycle(
        tmp_path,
        docker,
    )

    lifecycle.adopt_container(
        instance.instance_id,
        container_reference=(
            "existing-container"
        ),
    )

    with pytest.raises(
        RuntimeInstanceConflictError
    ):
        lifecycle.remove_container(
            instance.instance_id
        )


def test_stopped_container_can_be_removed(
    tmp_path,
) -> None:
    docker = FakeDockerManager(
        running=False,
        health=None,
        state="exited",
    )

    lifecycle, _, instance = build_lifecycle(
        tmp_path,
        docker,
    )

    lifecycle.adopt_container(
        instance.instance_id,
        container_reference=(
            "existing-container"
        ),
    )

    removed = lifecycle.remove_container(
        instance.instance_id
    )

    assert removed.container_id is None
    assert removed.status == (
        RuntimeInstanceStatus.STOPPED
    )


def test_reconcile_missing_container(
    tmp_path,
) -> None:
    docker = FakeDockerManager(
        running=True
    )

    lifecycle, _, instance = build_lifecycle(
        tmp_path,
        docker,
    )

    lifecycle.adopt_container(
        instance.instance_id,
        container_reference=(
            "existing-container"
        ),
    )

    docker.exists = False

    reconciled = lifecycle.reconcile_instance(
        instance.instance_id
    )

    assert reconciled.status == (
        RuntimeInstanceStatus.ERROR
    )
    assert reconciled.health == (
        RuntimeInstanceHealth.UNHEALTHY
    )
    assert reconciled.container_id is None


def test_instance_logs(
    tmp_path,
) -> None:
    docker = FakeDockerManager(
        running=True
    )

    lifecycle, _, instance = build_lifecycle(
        tmp_path,
        docker,
    )

    lifecycle.adopt_container(
        instance.instance_id,
        container_reference=(
            "existing-container"
        ),
    )

    logs = lifecycle.get_logs(
        instance.instance_id,
        tail=50,
    )

    assert "tail=50" in logs
    assert "docker-abc123" in logs
