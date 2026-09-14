from __future__ import annotations

from dataclasses import replace

import pytest

from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionRequest,
    derive_vulkan_multi_device_execution_evidence,
)
from backend.runtime_binding.vulkan_execution_executor import (
    VulkanExecutionLifecycleError,
    VulkanExecutionLifecycleExecutor,
)
from backend.runtime_instances.docker import (
    ContainerInspection,
    ContainerOperationResult,
    ManagedContainerSpec,
)


IMAGE = "ghcr.io/ggml-org/llama.cpp:server-vulkan"
IMAGE_ID = "sha256:c2d2a-test-image"

COMMAND = (
    "--model",
    "/models/test.gguf",
    "--device",
    "Vulkan9,Vulkan2",
    "--fit",
    "on",
    "--split-mode",
    "layer",
    "--ctx-size",
    "4096",
)

PATHS = (
    "/dev/dri/renderD129",
    "/dev/dri/renderD128",
)


def _request() -> VulkanMultiDeviceExecutionRequest:
    return VulkanMultiDeviceExecutionRequest(
        image=IMAGE,
        image_id=IMAGE_ID,
        model_path="/models/test.gguf",
        physical_device_ids=[
            "gpu-b",
            "gpu-a",
        ],
        container_device_paths=list(
            PATHS
        ),
        runtime_device_names=[
            "Vulkan9",
            "Vulkan2",
        ],
        command=list(
            COMMAND
        ),
    )


def _spec() -> ManagedContainerSpec:
    return ManagedContainerSpec(
        image=IMAGE,
        container_name="mgai-c2d2a-proof",
        host_port=18099,
        command=COMMAND,
        gpu_devices=(),
        container_device_paths=PATHS,
        volumes=(
            "/models:/models:ro",
        ),
        labels=(
            "mgai.instance_id=c2d2a",
            "mgai.runtime_id=llamacpp-vulkan",
        ),
    )


class FakeDockerManager:
    def __init__(
        self,
        *,
        image_id: str | None = IMAGE_ID,
        existing: bool = False,
        observed_paths: tuple[str, ...] = PATHS,
        observed_command: tuple[str, ...] = COMMAND,
        device_requests=None,
        stop_success: bool = True,
        remove_success: bool = True,
    ) -> None:
        self._image_id = image_id
        self.exists = existing
        self.running = existing

        self.observed_paths = (
            observed_paths
        )

        self.observed_command = (
            observed_command
        )

        self.device_requests = (
            device_requests
        )

        self.stop_success = (
            stop_success
        )

        self.remove_success = (
            remove_success
        )

        self.calls: list[str] = []

    def image_id(
        self,
        image: str,
    ) -> str | None:
        self.calls.append(
            "image_id"
        )

        assert image == IMAGE

        return self._image_id

    def inspect_container(
        self,
        reference: str,
    ) -> ContainerInspection:
        self.calls.append(
            "inspect"
        )

        if not self.exists:
            return ContainerInspection(
                exists=False,
            )

        return ContainerInspection(
            exists=True,
            container_id="container-c2d2a",
            container_name=reference,
            image=IMAGE,
            image_id=IMAGE_ID,
            state=(
                "running"
                if self.running
                else "exited"
            ),
            running=self.running,
            health=None,
            exit_code=(
                None
                if self.running
                else 0
            ),
            raw={
                "Config": {
                    "Image": IMAGE,
                    "Cmd": list(
                        self.observed_command
                    ),
                },
                "HostConfig": {
                    "DeviceRequests":
                        self.device_requests,
                    "Devices": [
                        {
                            "PathOnHost":
                                path,
                            "PathInContainer":
                                path,
                        }
                        for path
                        in self.observed_paths
                    ],
                },
                "Image": IMAGE_ID,
            },
        )

    def create_container(
        self,
        spec: ManagedContainerSpec,
    ) -> ContainerOperationResult:
        self.calls.append(
            "create"
        )

        self.exists = True
        self.running = False

        return ContainerOperationResult(
            success=True,
            output="container-c2d2a",
        )

    def start_container(
        self,
        reference: str,
    ) -> ContainerOperationResult:
        self.calls.append(
            "start"
        )

        self.running = True

        return ContainerOperationResult(
            success=True,
            output=reference,
        )

    def container_logs(
        self,
        reference: str,
        *,
        tail: int = 200,
    ) -> ContainerOperationResult:
        self.calls.append(
            "logs"
        )

        return ContainerOperationResult(
            success=True,
            output=(
                "llama_model_loader: model loaded\n"
                "server is listening"
            ),
        )

    def stop_container(
        self,
        reference: str,
        *,
        timeout_seconds: int = 20,
    ) -> ContainerOperationResult:
        self.calls.append(
            "stop"
        )

        if not self.stop_success:
            return ContainerOperationResult(
                success=False,
                error="synthetic stop failure",
            )

        self.running = False

        return ContainerOperationResult(
            success=True,
        )

    def remove_container(
        self,
        reference: str,
    ) -> ContainerOperationResult:
        self.calls.append(
            "remove"
        )

        if not self.remove_success:
            return ContainerOperationResult(
                success=False,
                error="synthetic remove failure",
            )

        self.exists = False
        self.running = False

        return ContainerOperationResult(
            success=True,
        )


def _healthy_probe(
    *,
    host_port: int,
):
    assert host_port == 18099

    return {
        "status": "ok",
    }


def _inference_probe(
    *,
    host_port: int,
):
    assert host_port == 18099

    return {
        "content": "OK",
        "response": {
            "content": "OK",
        },
    }


def test_successful_real_lifecycle_observation(
) -> None:
    docker = FakeDockerManager()

    executor = VulkanExecutionLifecycleExecutor(
        docker_manager=docker,
        health_probe=_healthy_probe,
        inference_probe=_inference_probe,
    )

    observation = executor.execute(
        request=_request(),
        spec=_spec(),
    )

    assert observation.process_started is True
    assert observation.model_loaded is True
    assert observation.server_ready is True
    assert observation.inference_succeeded is True

    # C2D2A has no activity authority.
    assert (
        observation.active_runtime_device_names
        == []
    )

    assert docker.exists is False
    assert docker.running is False

    assert docker.calls == [
        "image_id",
        "inspect",
        "create",
        "start",
        "inspect",
        "logs",
        "stop",
        "remove",
        "inspect",
    ]


def test_c2d2a_success_still_cannot_prove_multidevice_execution(
) -> None:
    docker = FakeDockerManager()

    observation = (
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
            health_probe=_healthy_probe,
            inference_probe=_inference_probe,
        )
        .execute(
            request=_request(),
            spec=_spec(),
        )
    )

    evidence = (
        derive_vulkan_multi_device_execution_evidence(
            observation=observation
        )
    )

    assert evidence.status == "not_proven"


def test_wrong_local_image_identity_is_rejected_before_create(
) -> None:
    docker = FakeDockerManager(
        image_id="sha256:wrong-image",
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="image identity",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
        ).execute(
            request=_request(),
            spec=_spec(),
        )

    assert "create" not in docker.calls


def test_existing_container_is_never_reused(
) -> None:
    docker = FakeDockerManager(
        existing=True,
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="refuses to reuse",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
        ).execute(
            request=_request(),
            spec=_spec(),
        )

    assert "create" not in docker.calls


def test_changed_spec_device_paths_are_rejected(
) -> None:
    spec = replace(
        _spec(),
        container_device_paths=(
            "/dev/dri/renderD200",
            "/dev/dri/renderD201",
        ),
    )

    with pytest.raises(
        ValueError,
        match="device-path authority",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=FakeDockerManager(),
        ).execute(
            request=_request(),
            spec=spec,
        )


def test_changed_spec_command_is_rejected(
) -> None:
    spec = replace(
        _spec(),
        command=COMMAND + (
            "--extra-forbidden-change",
        ),
    )

    with pytest.raises(
        ValueError,
        match="spec command",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=FakeDockerManager(),
        ).execute(
            request=_request(),
            spec=spec,
        )


def test_nvidia_docker_gpu_authority_is_rejected(
) -> None:
    spec = replace(
        _spec(),
        gpu_devices=(
            "GPU-not-allowed",
        ),
    )

    with pytest.raises(
        ValueError,
        match="NVIDIA",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=FakeDockerManager(),
        ).execute(
            request=_request(),
            spec=spec,
        )


def test_started_container_rejects_docker_gpu_device_request(
) -> None:
    docker = FakeDockerManager(
        device_requests=[
            {
                "Driver": "nvidia",
            },
        ],
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="DeviceRequest",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
            health_probe=_healthy_probe,
            inference_probe=_inference_probe,
        ).execute(
            request=_request(),
            spec=_spec(),
        )

    assert docker.exists is False


def test_started_container_rejects_wrong_device_paths(
) -> None:
    docker = FakeDockerManager(
        observed_paths=(
            "/dev/dri/renderD129",
            "/dev/dri/renderD999",
        ),
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="device paths",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
            health_probe=_healthy_probe,
            inference_probe=_inference_probe,
        ).execute(
            request=_request(),
            spec=_spec(),
        )

    assert docker.exists is False


def test_started_container_rejects_changed_runtime_command(
) -> None:
    docker = FakeDockerManager(
        observed_command=(
            "--model",
            "/models/test.gguf",
            "--device",
            "Vulkan2,Vulkan9",
            "--fit",
            "on",
            "--split-mode",
            "layer",
        ),
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="running container command",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
            health_probe=_healthy_probe,
            inference_probe=_inference_probe,
        ).execute(
            request=_request(),
            spec=_spec(),
        )

    assert docker.exists is False


def test_health_failure_cleans_up_container(
) -> None:
    docker = FakeDockerManager()

    def broken_health(
        *,
        host_port: int,
    ):
        raise RuntimeError(
            "synthetic health failure"
        )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="synthetic health failure",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
            health_probe=broken_health,
            inference_probe=_inference_probe,
        ).execute(
            request=_request(),
            spec=_spec(),
        )

    assert docker.exists is False
    assert "stop" in docker.calls
    assert "remove" in docker.calls


def test_empty_inference_cleans_up_container(
) -> None:
    docker = FakeDockerManager()

    def empty_inference(
        *,
        host_port: int,
    ):
        return {
            "content": "",
        }

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="no generated content",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
            health_probe=_healthy_probe,
            inference_probe=empty_inference,
        ).execute(
            request=_request(),
            spec=_spec(),
        )

    assert docker.exists is False
    assert "stop" in docker.calls
    assert "remove" in docker.calls


def test_cleanup_failure_invalidates_successful_lifecycle(
) -> None:
    docker = FakeDockerManager(
        remove_success=False,
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="cleanup verification failed",
    ):
        VulkanExecutionLifecycleExecutor(
            docker_manager=docker,
            health_probe=_healthy_probe,
            inference_probe=_inference_probe,
        ).execute(
            request=_request(),
            spec=_spec(),
        )

    # No observation is returned from a dirty proof run.
    assert docker.exists is True
