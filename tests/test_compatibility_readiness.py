from types import SimpleNamespace

import backend.compatibility.router as compatibility
from backend.runtime_instances.models import (
    RuntimeInstanceStatus,
)


def fake_instance(
    *,
    instance_id: str,
    status,
    health: str,
    error=None,
    container_id="container",
    host_port=8090,
):
    return SimpleNamespace(
        instance_id=instance_id,
        status=status,
        health=health,
        error=error,
        container_id=container_id,
        host_port=host_port,
    )


def install_instances(
    monkeypatch,
    instances,
):
    monkeypatch.setattr(
        compatibility
        ._instance_service,
        "list_instances",
        lambda: SimpleNamespace(
            instances=instances
        ),
    )


def test_starting_instance_is_not_advertised(
    monkeypatch,
) -> None:
    install_instances(
        monkeypatch,
        [
            fake_instance(
                instance_id="starting",
                status=(
                    RuntimeInstanceStatus
                    .STARTING
                ),
                health="starting",
            ),
        ],
    )

    assert (
        compatibility
        ._active_instances()
        == []
    )


def test_running_but_not_healthy_is_not_advertised(
    monkeypatch,
) -> None:
    install_instances(
        monkeypatch,
        [
            fake_instance(
                instance_id="loading",
                status=(
                    RuntimeInstanceStatus
                    .RUNNING
                ),
                health="starting",
            ),
        ],
    )

    assert (
        compatibility
        ._active_instances()
        == []
    )


def test_running_unhealthy_is_not_advertised(
    monkeypatch,
) -> None:
    install_instances(
        monkeypatch,
        [
            fake_instance(
                instance_id="broken",
                status=(
                    RuntimeInstanceStatus
                    .RUNNING
                ),
                health="unhealthy",
            ),
        ],
    )

    assert (
        compatibility
        ._active_instances()
        == []
    )


def test_running_healthy_instance_is_advertised(
    monkeypatch,
) -> None:
    ready = fake_instance(
        instance_id="ready",
        status=(
            RuntimeInstanceStatus
            .RUNNING
        ),
        health="healthy",
    )

    install_instances(
        monkeypatch,
        [ready],
    )

    assert (
        compatibility
        ._active_instances()
        == [ready]
    )


def test_errored_instance_is_not_advertised(
    monkeypatch,
) -> None:
    install_instances(
        monkeypatch,
        [
            fake_instance(
                instance_id="error",
                status=(
                    RuntimeInstanceStatus
                    .RUNNING
                ),
                health="healthy",
                error="runtime failed",
            ),
        ],
    )

    assert (
        compatibility
        ._active_instances()
        == []
    )
