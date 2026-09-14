from __future__ import annotations

import pytest

from backend.runtime_instances.docker import (
    ContainerInspection,
    ContainerOperationResult,
    ManagedContainerSpec,
)
from backend.runtime_instances.lifecycle import (
    RuntimeInstanceImageMissingError,
    RuntimeInstanceLifecycleService,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
    RuntimeInstanceStatus,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


class FakeProvisioningDocker:
    def __init__(self) -> None:
        self.image_installed = False
        self.container_exists = False
        self.running = False

        self.pull_count = 0
        self.create_count = 0
        self.start_count = 0

        self.container_name = "mgai-test"
        self.image = "test-image"

    def inspect_container(
        self,
        container_reference: str,
    ) -> ContainerInspection:
        if not self.container_exists:
            return ContainerInspection(
                exists=False
            )

        return ContainerInspection(
            exists=True,
            container_id="container-123",
            container_name=self.container_name,
            image=self.image,
            image_id="sha256:test",
            state=(
                "running"
                if self.running
                else "created"
            ),
            running=self.running,
            health=(
                "healthy"
                if self.running
                else None
            ),
            exit_code=0,
        )

    def image_exists(
        self,
        image: str,
    ) -> bool:
        return self.image_installed

    def pull_image(
        self,
        image: str,
    ) -> ContainerOperationResult:
        self.pull_count += 1
        self.image_installed = True

        return ContainerOperationResult(
            success=True,
            output="pulled",
        )

    def ensure_image(
        self,
        image: str,
    ) -> ContainerOperationResult:
        if self.image_exists(image):
            return ContainerOperationResult(
                success=True,
                output="already installed",
            )

        return self.pull_image(image)

    def create_container(
        self,
        spec: ManagedContainerSpec,
    ) -> ContainerOperationResult:
        self.create_count += 1
        self.container_exists = True
        self.container_name = (
            spec.container_name
        )
        self.image = spec.image

        return ContainerOperationResult(
            success=True,
            output="container-123",
        )

    def start_container(
        self,
        container_reference: str,
    ) -> ContainerOperationResult:
        self.start_count += 1
        self.running = True

        return ContainerOperationResult(
            success=True,
            output="started",
        )


def build_services(tmp_path):
    instance_service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "instances.json"
        )
    )

    docker = FakeProvisioningDocker()

    lifecycle = RuntimeInstanceLifecycleService(
        instance_service=instance_service,
        docker_manager=docker,
    )

    instance = instance_service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="test",
            host_port=8090,
        )
    )

    spec = ManagedContainerSpec(
        image="test-image",
        container_name=(
            instance.container_name
        ),
        host_port=8090,
        command=(
            "--model",
            "/models/test.gguf",
        ),
    )

    return (
        lifecycle,
        docker,
        instance,
        spec,
    )


def test_missing_image_requires_runtime_pack(
    tmp_path,
) -> None:
    (
        lifecycle,
        docker,
        instance,
        spec,
    ) = build_services(tmp_path)

    with pytest.raises(
        RuntimeInstanceImageMissingError
    ) as caught:
        lifecycle.provision_and_start(
            instance.instance_id,
            spec=spec,
        )

    assert "Runtime Pack" in str(
        caught.value
    )

    # Absolutely no implicit installation.
    assert docker.pull_count == 0

    # And provisioning stops BEFORE Docker create/start.
    assert docker.create_count == 0
    assert docker.start_count == 0

    assert docker.image_installed is False
    assert docker.container_exists is False


def test_second_launch_reuses_container(
    tmp_path,
) -> None:
    (
        lifecycle,
        docker,
        instance,
        spec,
    ) = build_services(tmp_path)

    # Runtime Pack installation happened before
    # managed lifecycle was asked to provision.
    docker.image_installed = True

    lifecycle.provision_and_start(
        instance.instance_id,
        spec=spec,
    )

    lifecycle.provision_and_start(
        instance.instance_id,
        spec=spec,
    )

    assert docker.pull_count == 0
    assert docker.create_count == 1
    assert docker.start_count == 1


def test_installed_image_is_not_pulled(
    tmp_path,
) -> None:
    (
        lifecycle,
        docker,
        instance,
        spec,
    ) = build_services(tmp_path)

    docker.image_installed = True

    lifecycle.provision_and_start(
        instance.instance_id,
        spec=spec,
    )

    assert docker.pull_count == 0
    assert docker.create_count == 1
    assert docker.start_count == 1
