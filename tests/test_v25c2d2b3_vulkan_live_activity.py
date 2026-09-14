from __future__ import annotations

from dataclasses import replace

import pytest

from backend.runtime_binding.drm_fdinfo_activity import (
    DrmClientEngineUsage,
    DrmProcessFdinfoSnapshot,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionRequest,
)
from backend.runtime_binding.vulkan_execution_executor import (
    VulkanExecutionLifecycleError,
)
from backend.runtime_binding.vulkan_live_activity_executor import (
    VulkanLiveActivityExecutor,
)
from backend.runtime_instances.docker import (
    ContainerInspection,
    ContainerOperationResult,
    ManagedContainerSpec,
)


IMAGE = "ghcr.io/ggml-org/llama.cpp:server-vulkan"
IMAGE_ID = "sha256:c2d2b3-test-image"

PID = 4321

PATHS = (
    "/dev/dri/renderD129",
    "/dev/dri/renderD128",
)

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


def _request() -> VulkanMultiDeviceExecutionRequest:
    return VulkanMultiDeviceExecutionRequest(
        image=IMAGE,
        image_id=IMAGE_ID,
        model_path="/models/test.gguf",
        physical_device_ids=[
            "amd-b",
            "amd-a",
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
        container_name="mgai-c2d2b3-proof",
        host_port=18100,
        command=COMMAND,
        gpu_devices=(),
        container_device_paths=PATHS,
        volumes=(
            "/models:/models:ro",
        ),
        labels=(
            "mgai.instance_id=c2d2b3",
            "mgai.runtime_id=llamacpp-vulkan",
        ),
    )


def _access() -> list[
    PhysicalDeviceAccessEvidence
]:
    return [
        PhysicalDeviceAccessEvidence(
            physical_device_id="amd-b",
            vendor="amd",
            pci_bus_id="0000:04:00.0",
            status="resolved",
            candidate_device_paths=[
                "/dev/dri/renderD129",
            ],
            container_device_paths=[
                "/dev/dri/renderD129",
            ],
        ),
        PhysicalDeviceAccessEvidence(
            physical_device_id="amd-a",
            vendor="amd",
            pci_bus_id="0000:03:00.0",
            status="resolved",
            candidate_device_paths=[
                "/dev/dri/renderD128",
            ],
            container_device_paths=[
                "/dev/dri/renderD128",
            ],
        ),
    ]


def _client(
    *,
    pci_bus_id: str,
    client_id: int,
    value: int,
) -> DrmClientEngineUsage:
    return DrmClientEngineUsage(
        driver="amdgpu",
        pci_bus_id=pci_bus_id,
        client_id=client_id,
        engine_busy_ns=(
            (
                "gfx",
                value,
            ),
        ),
    )


def _snapshot(
    *,
    first: int,
    second: int,
    errors: tuple[str, ...] = (),
) -> DrmProcessFdinfoSnapshot:
    return DrmProcessFdinfoSnapshot(
        pid=PID,
        clients=(
            _client(
                pci_bus_id="0000:04:00.0",
                client_id=41,
                value=first,
            ),
            _client(
                pci_bus_id="0000:03:00.0",
                client_id=31,
                value=second,
            ),
        ),
        read_errors=errors,
    )


class SnapshotSequence:
    def __init__(
        self,
        *snapshots: DrmProcessFdinfoSnapshot,
        error: Exception | None = None,
    ) -> None:
        self.snapshots = list(
            snapshots
        )
        self.error = error
        self.pids: list[int] = []

    def __call__(
        self,
        *,
        pid: int,
    ) -> DrmProcessFdinfoSnapshot:
        self.pids.append(
            pid
        )

        if self.error is not None:
            raise self.error

        if not self.snapshots:
            raise AssertionError(
                "unexpected extra fdinfo snapshot"
            )

        snapshot = self.snapshots.pop(
            0
        )

        assert snapshot.pid == pid

        return snapshot


class FakeDockerManager:
    def __init__(
        self,
        *,
        pid: object = PID,
        inference_boundary_paths: (
            tuple[str, ...]
            | None
        ) = None,
    ) -> None:
        self.exists = False
        self.running = False

        self.pid = pid

        self.inference_boundary_paths = (
            inference_boundary_paths
        )

        self.running_inspections = 0
        self.calls: list[str] = []

    def image_id(
        self,
        image: str,
    ) -> str | None:
        self.calls.append(
            "image_id"
        )

        assert image == IMAGE

        return IMAGE_ID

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

        self.running_inspections += 1

        observed_paths = PATHS

        if (
            self.running_inspections >= 2
            and self.inference_boundary_paths
            is not None
        ):
            observed_paths = (
                self.inference_boundary_paths
            )

        return ContainerInspection(
            exists=True,
            container_id="container-c2d2b3",
            container_name=reference,
            image=IMAGE,
            image_id=IMAGE_ID,
            state=(
                "running"
                if self.running
                else "exited"
            ),
            running=self.running,
            raw={
                "State": {
                    "Pid": self.pid,
                },
                "Config": {
                    "Image": IMAGE,
                    "Cmd": list(
                        COMMAND
                    ),
                },
                "HostConfig": {
                    "DeviceRequests": None,
                    "Devices": [
                        {
                            "PathOnHost": path,
                            "PathInContainer": path,
                        }
                        for path
                        in observed_paths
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

        return ContainerOperationResult(
            success=True,
            output="container-c2d2b3",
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

        self.exists = False
        self.running = False

        return ContainerOperationResult(
            success=True,
        )


def _health(
    *,
    host_port: int,
):
    assert host_port == 18100

    return {
        "status": "ok",
    }


def _inference(
    *,
    host_port: int,
):
    assert host_port == 18100

    return {
        "content": "OK",
        "response": {
            "content": "OK",
        },
    }


def test_live_window_proves_both_selected_amd_devices(
) -> None:
    docker = FakeDockerManager()

    snapshots = SnapshotSequence(
        _snapshot(
            first=100,
            second=200,
        ),
        _snapshot(
            first=180,
            second=260,
        ),
    )

    result = (
        VulkanLiveActivityExecutor(
            docker_manager=docker,
            health_probe=_health,
            inference_probe=_inference,
            snapshot_reader=snapshots,
        )
        .execute(
            request=_request(),
            spec=_spec(),
            physical_access=_access(),
            window_id="live-window",
        )
    )

    assert result.host_pid == PID

    assert result.lifecycle_observation.process_started
    assert result.lifecycle_observation.model_loaded
    assert result.lifecycle_observation.server_ready
    assert result.lifecycle_observation.inference_succeeded

    # Physical activity proof does not grant VulkanN identity.
    assert (
        result.lifecycle_observation
        .active_runtime_device_names
        == []
    )

    assert result.drm_activity_window.valid
    assert result.physical_activity.status == "proven"

    assert all(
        evidence.status == "proven"
        for evidence
        in result.physical_activity.device_evidence
    )

    assert snapshots.pids == [
        PID,
        PID,
    ]

    assert docker.exists is False
    assert docker.running is False

    assert docker.calls == [
        "image_id",
        "inspect",
        "create",
        "start",
        "inspect",
        "inspect",
        "logs",
        "stop",
        "remove",
        "inspect",
    ]


def test_one_inactive_selected_device_keeps_domain_not_proven(
) -> None:
    snapshots = SnapshotSequence(
        _snapshot(
            first=100,
            second=200,
        ),
        _snapshot(
            first=180,
            second=200,
        ),
    )

    result = (
        VulkanLiveActivityExecutor(
            docker_manager=FakeDockerManager(),
            health_probe=_health,
            inference_probe=_inference,
            snapshot_reader=snapshots,
        )
        .execute(
            request=_request(),
            spec=_spec(),
            physical_access=_access(),
            window_id="live-window",
        )
    )

    assert (
        result.physical_activity.status
        == "not_proven"
    )

    statuses = {
        evidence.physical_device_id:
            evidence.status
        for evidence
        in result.physical_activity.device_evidence
    }

    assert statuses == {
        "amd-b": "proven",
        "amd-a": "not_proven",
    }


def test_fdinfo_read_error_fails_activity_closed(
) -> None:
    snapshots = SnapshotSequence(
        _snapshot(
            first=100,
            second=200,
            errors=(
                "fd 9 unreadable",
            ),
        ),
        _snapshot(
            first=180,
            second=260,
        ),
    )

    result = (
        VulkanLiveActivityExecutor(
            docker_manager=FakeDockerManager(),
            health_probe=_health,
            inference_probe=_inference,
            snapshot_reader=snapshots,
        )
        .execute(
            request=_request(),
            spec=_spec(),
            physical_access=_access(),
            window_id="live-window",
        )
    )

    assert (
        result.lifecycle_observation
        .inference_succeeded
    )

    assert not result.drm_activity_window.valid

    assert (
        result.physical_activity.status
        == "not_proven"
    )


def test_invalid_container_pid_fails_and_still_cleans_up(
) -> None:
    docker = FakeDockerManager(
        pid=0,
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="positive host PID",
    ):
        VulkanLiveActivityExecutor(
            docker_manager=docker,
            health_probe=_health,
            inference_probe=_inference,
            snapshot_reader=SnapshotSequence(),
        ).execute(
            request=_request(),
            spec=_spec(),
            physical_access=_access(),
            window_id="live-window",
        )

    assert docker.exists is False
    assert docker.running is False
    assert "stop" in docker.calls
    assert "remove" in docker.calls


def test_inference_boundary_geometry_drift_fails_and_cleans_up(
) -> None:
    docker = FakeDockerManager(
        inference_boundary_paths=(
            "/dev/dri/renderD129",
            "/dev/dri/renderD999",
        ),
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="device paths",
    ):
        VulkanLiveActivityExecutor(
            docker_manager=docker,
            health_probe=_health,
            inference_probe=_inference,
            snapshot_reader=SnapshotSequence(),
        ).execute(
            request=_request(),
            spec=_spec(),
            physical_access=_access(),
            window_id="live-window",
        )

    assert docker.exists is False
    assert docker.running is False
    assert "stop" in docker.calls
    assert "remove" in docker.calls


def test_snapshot_reader_exception_still_gets_cleanup(
) -> None:
    docker = FakeDockerManager()

    snapshots = SnapshotSequence(
        error=RuntimeError(
            "synthetic snapshot explosion"
        ),
    )

    with pytest.raises(
        VulkanExecutionLifecycleError,
        match="snapshot explosion",
    ):
        VulkanLiveActivityExecutor(
            docker_manager=docker,
            health_probe=_health,
            inference_probe=_inference,
            snapshot_reader=snapshots,
        ).execute(
            request=_request(),
            spec=_spec(),
            physical_access=_access(),
            window_id="live-window",
        )

    assert docker.exists is False
    assert docker.running is False
    assert "stop" in docker.calls
    assert "remove" in docker.calls


def test_wrong_physical_render_binding_rejected_before_docker(
) -> None:
    docker = FakeDockerManager()

    access = _access()

    access[0] = PhysicalDeviceAccessEvidence(
        physical_device_id="amd-b",
        vendor="amd",
        pci_bus_id="0000:04:00.0",
        status="resolved",
        candidate_device_paths=[
            "/dev/dri/renderD999",
        ],
        container_device_paths=[
            "/dev/dri/renderD999",
        ],
    )

    with pytest.raises(
        ValueError,
        match="physical/render-path binding",
    ):
        VulkanLiveActivityExecutor(
            docker_manager=docker,
        ).execute(
            request=_request(),
            spec=_spec(),
            physical_access=access,
            window_id="live-window",
        )

    assert docker.calls == []


def test_empty_window_id_rejected_before_docker(
) -> None:
    docker = FakeDockerManager()

    with pytest.raises(
        ValueError,
        match="non-empty inference window ID",
    ):
        VulkanLiveActivityExecutor(
            docker_manager=docker,
        ).execute(
            request=_request(),
            spec=_spec(),
            physical_access=_access(),
            window_id=" ",
        )

    assert docker.calls == []
