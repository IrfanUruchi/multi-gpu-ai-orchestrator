from __future__ import annotations

import pytest

from backend.runtimes.docker import (
    DockerContainerInspection,
    DockerContainerRecord,
    DockerImageInspection,
    DockerOperationResult,
)
from backend.runtimes.service import (
    RuntimeMutationDeprecatedError,
    RuntimeService,
)
from backend.schemas.runtime_registry import (
    RuntimeLifecycleStatus,
)


class FakeDockerManager:
    def __init__(
        self,
        *,
        installed: bool,
        running_instances: int = 0,
        image_error: str | None = None,
        container_error: str | None = None,
        pull_success: bool = True,
        remove_success: bool = True,
    ) -> None:
        self.installed = installed
        self.running_instances = running_instances
        self.image_error = image_error
        self.container_error = container_error
        self.pull_success = pull_success
        self.remove_success = remove_success

    def inspect_image(
        self,
        image: str,
    ) -> DockerImageInspection:
        if self.image_error:
            return DockerImageInspection(
                installed=False,
                error=self.image_error,
            )

        if not self.installed:
            return DockerImageInspection(
                installed=False,
            )

        return DockerImageInspection(
            installed=True,
            details={
                "Id": "sha256:test-image",
                "RepoDigests": [
                    f"{image}@sha256:test-digest"
                ],
                "RepoTags": [image],
                "Created": "2026-07-28T10:00:00Z",
                "Size": 123456789,
            },
        )

    def count_running_containers(
        self,
        image: str,
    ) -> DockerContainerInspection:
        return DockerContainerInspection(
            running_instances=(
                self.running_instances
            ),
            error=self.container_error,
        )

    def list_running_containers(
        self,
        image: str,
    ) -> list[DockerContainerRecord] | str:
        if self.container_error:
            return self.container_error

        return [
            DockerContainerRecord(
                container_id=f"container-{index}",
                container_name=f"runtime-{index}",
            )
            for index
            in range(self.running_instances)
        ]

    def pull_image(
        self,
        image: str,
    ) -> DockerOperationResult:
        if not self.pull_success:
            return DockerOperationResult(
                success=False,
                error="Pull failed",
            )

        self.installed = True

        return DockerOperationResult(
            success=True,
            output="Pull complete",
        )

    def remove_image(
        self,
        image: str,
    ) -> DockerOperationResult:
        if not self.remove_success:
            return DockerOperationResult(
                success=False,
                error="Removal failed",
            )

        self.installed = False

        return DockerOperationResult(
            success=True,
            output="Removed",
        )

    def container_logs(
        self,
        container_id: str,
        *,
        tail: int = 200,
    ) -> DockerOperationResult:
        return DockerOperationResult(
            success=True,
            output=(
                f"logs:{container_id}:tail={tail}"
            ),
        )


def test_registry_lists_llamacpp_cuda() -> None:
    service = RuntimeService(
        docker_manager=FakeDockerManager(
            installed=True,
        )
    )

    response = service.list_runtimes()

    assert response.count == 1
    assert response.runtimes[0].runtime_id == (
        "llamacpp-cuda"
    )
    assert response.runtimes[0].installed is True
    assert response.runtimes[0].status == (
        RuntimeLifecycleStatus.READY
    )


def test_not_installed_runtime_status() -> None:
    service = RuntimeService(
        docker_manager=FakeDockerManager(
            installed=False,
        )
    )

    runtime = service.get_runtime(
        "llamacpp-cuda"
    )

    assert runtime is not None
    assert runtime.installed is False
    assert runtime.status == (
        RuntimeLifecycleStatus.NOT_INSTALLED
    )


def test_running_runtime_status() -> None:
    service = RuntimeService(
        docker_manager=FakeDockerManager(
            installed=True,
            running_instances=2,
        )
    )

    runtime = service.get_runtime(
        "llamacpp-cuda"
    )

    assert runtime is not None
    assert runtime.running_instances == 2
    assert runtime.status == (
        RuntimeLifecycleStatus.RUNNING
    )


def test_runtime_image_details() -> None:
    service = RuntimeService(
        docker_manager=FakeDockerManager(
            installed=True,
        )
    )

    runtime = service.get_runtime(
        "llamacpp-cuda"
    )

    assert runtime is not None
    assert runtime.image_details is not None
    assert runtime.image_details.image_id == (
        "sha256:test-image"
    )
    assert runtime.image_details.size_bytes == (
        123456789
    )


def test_unknown_runtime_returns_none() -> None:
    service = RuntimeService(
        docker_manager=FakeDockerManager(
            installed=True,
        )
    )

    assert service.get_runtime(
        "does-not-exist"
    ) is None


def test_docker_error_sets_error_status() -> None:
    service = RuntimeService(
        docker_manager=FakeDockerManager(
            installed=False,
            image_error="Docker unavailable",
        )
    )

    runtime = service.get_runtime(
        "llamacpp-cuda"
    )

    assert runtime is not None
    assert runtime.status == (
        RuntimeLifecycleStatus.ERROR
    )
    assert runtime.error == "Docker unavailable"


def test_runtime_logs_include_each_container() -> None:
    service = RuntimeService(
        docker_manager=FakeDockerManager(
            installed=True,
            running_instances=2,
        )
    )

    result = service.get_runtime_logs(
        "llamacpp-cuda",
        tail=50,
    )

    assert result.count == 2
    assert result.containers[0].logs == (
        "logs:container-0:tail=50"
    )


def test_runtime_logs_return_all_instances() -> None:
    service = RuntimeService(
        docker_manager=FakeDockerManager(
            installed=True,
            running_instances=2,
        )
    )

    result = service.get_runtime_logs(
        "llamacpp-cuda",
        tail=20,
    )

    assert result.count == 2
    assert result.containers[0].container_id == (
        "container-0"
    )
    assert result.containers[1].container_id == (
        "container-1"
    )
    assert "tail=20" in result.containers[0].logs


# RUNTIME_PACK_AUTHORITY_V2_1A3_TESTS


@pytest.mark.parametrize(
    ("method_name", "action"),
    [
        ("install_runtime", "install"),
        ("update_runtime", "update"),
        ("remove_runtime", "remove"),
    ],
)
def test_legacy_service_image_mutations_are_disabled(
    method_name: str,
    action: str,
) -> None:
    docker = FakeDockerManager(
        installed=False,
    )

    service = RuntimeService(
        docker_manager=docker
    )

    method = getattr(
        service,
        method_name,
    )

    with pytest.raises(
        RuntimeMutationDeprecatedError
    ) as caught:
        method(
            "llamacpp-cuda"
        )

    message = str(
        caught.value
    )

    assert "Runtime Packs" in message

    assert (
        "/api/v1/runtime-packs/"
        "llamacpp-cuda"
        in message
    )

    # Legacy RuntimeService is now read-only.
    assert docker.installed is False
