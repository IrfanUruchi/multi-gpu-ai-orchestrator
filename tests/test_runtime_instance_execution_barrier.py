from __future__ import annotations

import subprocess
from types import SimpleNamespace

import pytest

from backend.runtime_instances.docker import (
    ContainerInspection,
    ContainerOperationResult,
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)
from backend.runtime_instances.execution_barrier import (
    RuntimeInstanceExecutionBarrier,
    RuntimeInstanceImageIdentityError,
)
from backend.runtime_instances.launch_gate import (
    RuntimeInstanceLaunchPreparation,
)
from backend.runtime_instances.lifecycle import (
    RuntimeInstanceDockerError,
    RuntimeInstanceImageMissingError,
    RuntimeInstanceLifecycleService,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
    RuntimeInstanceStatus,
)
from backend.runtime_instances.service import (
    RuntimeInstanceConflictError,
    RuntimeInstanceService,
    RuntimeInstanceValidationError,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


# RUNTIME_INSTANCE_EXECUTION_BARRIER_V2_4D4D4A3D2_TESTS


VULKAN_TAG = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server-vulkan"
)

EXPECTED_ID = (
    "sha256:"
    + "a" * 64
)

OTHER_ID = (
    "sha256:"
    + "b" * 64
)

LEGACY_IMAGE = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server-cuda"
)

LEGACY_ID = (
    "sha256:"
    + "c" * 64
)

PHYSICAL = (
    "amd-pci-0000:03:00.0"
)

RENDER = (
    "/dev/dri/renderD199"
)


class FakeDocker:
    def __init__(
        self,
    ) -> None:
        self.container_exists = False
        self.running = False
        self.state = "exited"

        self.container_id = (
            "container-old"
        )

        self.container_name = None
        self.container_image = None
        self.container_image_id = None

        self.labels = {}

        self.image_id_values = []

        self.installed_refs = {
            VULKAN_TAG: EXPECTED_ID,
            EXPECTED_ID: EXPECTED_ID,
            LEGACY_IMAGE: LEGACY_ID,
            LEGACY_ID: LEGACY_ID,
        }

        self.create_success = True
        self.start_success = True
        self.remove_success = True

        self.create_count = 0
        self.start_count = 0
        self.remove_count = 0
        self.image_id_count = 0

        self.created_specs = []
        self.events = []

    def inspect_container(
        self,
        container_reference: str,
    ) -> ContainerInspection:
        self.events.append(
            (
                "inspect",
                container_reference,
            )
        )

        if (
            not self.container_exists
            or container_reference
            not in {
                self.container_id,
                self.container_name,
            }
        ):
            return ContainerInspection(
                exists=False
            )

        return ContainerInspection(
            exists=True,
            container_id=(
                self.container_id
            ),
            container_name=(
                self.container_name
            ),
            image=self.container_image,
            image_id=(
                self.container_image_id
            ),
            state=self.state,
            running=self.running,
            health=(
                "healthy"
                if self.running
                else None
            ),
            exit_code=(
                None
                if self.running
                else 0
            ),
            raw={
                "Config": {
                    "Labels": dict(
                        self.labels
                    ),
                },
            },
        )

    def image_id(
        self,
        image: str,
    ) -> str | None:
        self.image_id_count += 1

        self.events.append(
            (
                "image_id",
                image,
            )
        )

        if self.image_id_values:
            return self.image_id_values.pop(
                0
            )

        return self.installed_refs.get(
            image
        )

    def image_exists(
        self,
        image: str,
    ) -> bool:
        self.events.append(
            (
                "image_exists",
                image,
            )
        )

        return (
            image
            in self.installed_refs
        )

    def create_container(
        self,
        spec: ManagedContainerSpec,
    ) -> ContainerOperationResult:
        self.create_count += 1
        self.created_specs.append(
            spec
        )

        self.events.append(
            (
                "create",
                spec.image,
            )
        )

        if self.container_exists:
            return ContainerOperationResult(
                success=False,
                error=(
                    "container name already exists"
                ),
            )

        if not self.create_success:
            return ContainerOperationResult(
                success=False,
                error="synthetic create failure",
            )

        self.container_exists = True
        self.running = False
        self.state = "created"

        self.container_id = (
            "container-new"
        )

        self.container_name = (
            spec.container_name
        )

        self.container_image = (
            spec.image
        )

        self.container_image_id = (
            self.installed_refs.get(
                spec.image,
                spec.image
                if spec.image.startswith(
                    "sha256:"
                )
                else None,
            )
        )

        labels = {
            "mgai.managed": "true",
        }

        for value in spec.labels:
            key, item = value.split(
                "=",
                1,
            )

            labels[key] = item

        self.labels = labels

        return ContainerOperationResult(
            success=True,
            output=self.container_id,
        )

    def start_container(
        self,
        container_reference: str,
    ) -> ContainerOperationResult:
        self.start_count += 1

        self.events.append(
            (
                "start",
                container_reference,
            )
        )

        if not self.start_success:
            return ContainerOperationResult(
                success=False,
                error="synthetic start failure",
            )

        self.running = True
        self.state = "running"

        return ContainerOperationResult(
            success=True,
            output="started",
        )

    def remove_container(
        self,
        container_reference: str,
    ) -> ContainerOperationResult:
        self.remove_count += 1

        self.events.append(
            (
                "remove",
                container_reference,
            )
        )

        if not self.remove_success:
            return ContainerOperationResult(
                success=False,
                error="synthetic remove failure",
            )

        self.container_exists = False
        self.running = False
        self.state = "exited"

        return ContainerOperationResult(
            success=True,
            output="removed",
        )

    def stop_container(
        self,
        container_reference: str,
        *,
        timeout_seconds: int = 20,
    ) -> ContainerOperationResult:
        del container_reference
        del timeout_seconds

        raise AssertionError(
            "Normal D2 start must never stop "
            "a running container."
        )

    def restart_container(
        self,
        container_reference: str,
        *,
        timeout_seconds: int = 20,
    ) -> ContainerOperationResult:
        del container_reference
        del timeout_seconds

        raise AssertionError(
            "D2 must never raw-restart Vulkan."
        )

    def container_logs(
        self,
        container_reference: str,
        *,
        tail: int = 200,
    ) -> ContainerOperationResult:
        del container_reference
        del tail

        return ContainerOperationResult(
            success=True,
            output="",
        )


def _build(
    tmp_path,
    *,
    runtime_id: str,
):
    docker = FakeDocker()

    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path
            / "runtime-instances.json"
        )
    )

    gpu_devices = (
        [PHYSICAL]
        if runtime_id
        == "llamacpp-vulkan"
        else (
            ["GPU-A"]
            if runtime_id
            == "llamacpp-cuda"
            else []
        )
    )

    instance = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id=runtime_id,
            model_path=(
                "/models/test.gguf"
            ),
            model_name="test.gguf",
            host_port=8099,
            gpu_devices=gpu_devices,
            tensor_split=(
                [1.0]
                if gpu_devices
                else []
            ),
        )
    )

    lifecycle = (
        RuntimeInstanceLifecycleService(
            instance_service=service,
            docker_manager=docker,
        )
    )

    barrier = (
        RuntimeInstanceExecutionBarrier(
            lifecycle_service=lifecycle,
        )
    )

    return (
        barrier,
        lifecycle,
        service,
        docker,
        instance,
    )


def _vulkan_spec(
    instance,
) -> ManagedContainerSpec:
    return ManagedContainerSpec(
        image=VULKAN_TAG,
        container_name=(
            instance.container_name
        ),
        host_port=instance.host_port,
        container_device_paths=(
            RENDER,
        ),
        command=(
            "--model",
            "/models/test.gguf",
            "--device",
            "Vulkan7",
        ),
        labels=(
            "mgai.instance_id="
            + instance.instance_id,
            "mgai.runtime_id="
            + instance.runtime_id,
            "mgai.model_name=test.gguf",
        ),
    )


def _vulkan_preparation(
    instance,
    *,
    expected_image_id: str = (
        EXPECTED_ID
    ),
) -> RuntimeInstanceLaunchPreparation:
    spec = _vulkan_spec(
        instance
    )

    evidence = SimpleNamespace(
        authorized=True,
        spec=spec,
        pack_after=SimpleNamespace(
            image_id=expected_image_id,
        ),
    )

    return RuntimeInstanceLaunchPreparation(
        instance_id=(
            instance.instance_id
        ),
        runtime_id=(
            "llamacpp-vulkan"
        ),
        mode=(
            "vulkan_fresh_reprovision"
        ),
        spec=spec,
        replace_existing_container=True,
        expected_image_id=(
            expected_image_id
        ),
        vulkan_preparation=evidence,
    )


def _legacy_preparation(
    instance,
) -> RuntimeInstanceLaunchPreparation:
    spec = ManagedContainerSpec(
        image=LEGACY_IMAGE,
        container_name=(
            instance.container_name
        ),
        host_port=instance.host_port,
        gpu_devices=(
            "GPU-A",
        ),
        labels=(
            "mgai.instance_id="
            + instance.instance_id,
            "mgai.runtime_id="
            + instance.runtime_id,
        ),
    )

    return RuntimeInstanceLaunchPreparation(
        instance_id=(
            instance.instance_id
        ),
        runtime_id=(
            instance.runtime_id
        ),
        mode="legacy_provision",
        spec=spec,
        replace_existing_container=False,
        expected_image_id=None,
        vulkan_preparation=None,
    )


def _set_owned_existing(
    docker: FakeDocker,
    instance,
    *,
    running: bool,
) -> None:
    docker.container_exists = True
    docker.running = running

    docker.state = (
        "running"
        if running
        else "exited"
    )

    docker.container_id = (
        "container-old"
    )

    docker.container_name = (
        instance.container_name
    )

    docker.container_image = (
        VULKAN_TAG
    )

    docker.container_image_id = (
        EXPECTED_ID
    )

    docker.labels = {
        "mgai.managed": "true",
        "mgai.instance_id": (
            instance.instance_id
        ),
        "mgai.runtime_id": (
            instance.runtime_id
        ),
    }


def test_legacy_cuda_delegates_unchanged(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-cuda",
    )

    preparation = (
        _legacy_preparation(
            instance
        )
    )

    result = barrier.execute(
        preparation
    )

    assert result.status == (
        RuntimeInstanceStatus.RUNNING
    )

    assert docker.create_count == 1
    assert docker.start_count == 1

    assert docker.created_specs[
        0
    ] is preparation.spec

    # Legacy path performs no D2 image-ID authority
    # checks whatsoever.
    assert docker.image_id_count == 0


def test_vulkan_missing_container_uses_pinned_image(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    result = barrier.execute(
        _vulkan_preparation(
            instance
        )
    )

    assert result.status == (
        RuntimeInstanceStatus.RUNNING
    )

    assert docker.remove_count == 0
    assert docker.create_count == 1
    assert docker.start_count == 1

    assert docker.image_id_count == 2

    created = docker.created_specs[
        0
    ]

    assert created.image == (
        EXPECTED_ID
    )

    assert (
        created.container_device_paths
        == (
            RENDER,
        )
    )

    index = created.command.index(
        "--device"
    )

    assert (
        created.command[
            index + 1
        ]
        == "Vulkan7"
    )


def test_stopped_owned_vulkan_container_is_removed_then_recreated(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    _set_owned_existing(
        docker,
        instance,
        running=False,
    )

    result = barrier.execute(
        _vulkan_preparation(
            instance
        )
    )

    assert result.status == (
        RuntimeInstanceStatus.RUNNING
    )

    assert docker.remove_count == 1
    assert docker.create_count == 1
    assert docker.start_count == 1

    assert docker.created_specs[
        0
    ].image == EXPECTED_ID


def test_running_vulkan_container_fails_closed(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    _set_owned_existing(
        docker,
        instance,
        running=True,
    )

    with pytest.raises(
        RuntimeInstanceConflictError,
        match="running",
    ):
        barrier.execute(
            _vulkan_preparation(
                instance
            )
        )

    assert docker.remove_count == 0
    assert docker.create_count == 0
    assert docker.start_count == 0


def test_unowned_stopped_container_is_never_removed(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    _set_owned_existing(
        docker,
        instance,
        running=False,
    )

    docker.labels = {
        "mgai.managed": "true",
        "mgai.instance_id": (
            "another-instance"
        ),
        "mgai.runtime_id": (
            "llamacpp-vulkan"
        ),
    }

    with pytest.raises(
        RuntimeInstanceConflictError,
        match="ownership",
    ):
        barrier.execute(
            _vulkan_preparation(
                instance
            )
        )

    assert docker.remove_count == 0
    assert docker.create_count == 0
    assert docker.start_count == 0


def test_initial_image_identity_mismatch_fails_before_removal(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    _set_owned_existing(
        docker,
        instance,
        running=False,
    )

    docker.image_id_values = [
        OTHER_ID,
    ]

    with pytest.raises(
        RuntimeInstanceImageIdentityError,
        match="identity changed",
    ):
        barrier.execute(
            _vulkan_preparation(
                instance
            )
        )

    assert docker.remove_count == 0
    assert docker.create_count == 0


def test_image_identity_drift_after_removal_fails_before_create(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        service,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    _set_owned_existing(
        docker,
        instance,
        running=False,
    )

    docker.image_id_values = [
        EXPECTED_ID,
        OTHER_ID,
    ]

    with pytest.raises(
        RuntimeInstanceImageIdentityError,
        match="identity changed",
    ):
        barrier.execute(
            _vulkan_preparation(
                instance
            )
        )

    assert docker.remove_count == 1
    assert docker.create_count == 0
    assert docker.start_count == 0

    stored = service.require_instance(
        instance.instance_id
    )

    assert stored.container_id is None
    assert stored.status == (
        RuntimeInstanceStatus.STOPPED
    )


def test_missing_current_image_identity_fails_closed(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    docker.image_id_values = [
        None,
    ]

    with pytest.raises(
        RuntimeInstanceImageMissingError,
        match="Runtime Packs",
    ):
        barrier.execute(
            _vulkan_preparation(
                instance
            )
        )

    assert docker.create_count == 0
    assert docker.start_count == 0


def test_invalid_expected_image_identity_is_rejected(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    with pytest.raises(
        RuntimeInstanceValidationError,
        match="sha256",
    ):
        barrier.execute(
            _vulkan_preparation(
                instance,
                expected_image_id="latest",
            )
        )

    assert docker.image_id_count == 0
    assert docker.create_count == 0


def test_fresh_lifecycle_never_reuses_existing_stopped_container(
    tmp_path,
) -> None:
    (
        _,
        lifecycle,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    _set_owned_existing(
        docker,
        instance,
        running=False,
    )

    spec = _vulkan_spec(
        instance
    )

    with pytest.raises(
        RuntimeInstanceConflictError,
        match="Fresh provisioning",
    ):
        lifecycle.provision_fresh_and_start(
            instance.instance_id,
            spec=spec,
        )

    assert docker.create_count == 0
    assert docker.start_count == 0


def test_fresh_lifecycle_missing_image_never_creates(
    tmp_path,
) -> None:
    (
        _,
        lifecycle,
        _,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    docker.installed_refs.pop(
        EXPECTED_ID,
        None,
    )

    spec = _vulkan_spec(
        instance
    )

    pinned = ManagedContainerSpec(
        image=EXPECTED_ID,
        container_name=(
            spec.container_name
        ),
        host_port=spec.host_port,
        container_port=(
            spec.container_port
        ),
        command=spec.command,
        gpu_devices=spec.gpu_devices,
        container_device_paths=(
            spec.container_device_paths
        ),
        volumes=spec.volumes,
        environment=spec.environment,
        labels=spec.labels,
        ipc_host=spec.ipc_host,
        shm_size=spec.shm_size,
    )

    with pytest.raises(
        RuntimeInstanceImageMissingError,
    ):
        lifecycle.provision_fresh_and_start(
            instance.instance_id,
            spec=pinned,
        )

    assert docker.create_count == 0
    assert docker.start_count == 0


def test_create_failure_marks_instance_error(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        service,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    docker.create_success = False

    with pytest.raises(
        RuntimeInstanceDockerError,
        match="create failure",
    ):
        barrier.execute(
            _vulkan_preparation(
                instance
            )
        )

    stored = service.require_instance(
        instance.instance_id
    )

    assert stored.status == (
        RuntimeInstanceStatus.ERROR
    )

    assert "create failure" in (
        stored.error
        or ""
    )


def test_start_failure_marks_instance_error(
    tmp_path,
) -> None:
    (
        barrier,
        _,
        service,
        docker,
        instance,
    ) = _build(
        tmp_path,
        runtime_id="llamacpp-vulkan",
    )

    docker.start_success = False

    with pytest.raises(
        RuntimeInstanceDockerError,
        match="start failure",
    ):
        barrier.execute(
            _vulkan_preparation(
                instance
            )
        )

    stored = service.require_instance(
        instance.instance_id
    )

    assert stored.status == (
        RuntimeInstanceStatus.ERROR
    )

    assert "start failure" in (
        stored.error
        or ""
    )


def test_docker_create_geometry_accepts_pinned_image_id(
    monkeypatch,
) -> None:
    manager = (
        RuntimeInstanceDockerManager()
    )

    captured = {}

    def fake_run(
        command,
        *,
        timeout=None,
    ):
        del timeout

        captured[
            "command"
        ] = list(
            command
        )

        return subprocess.CompletedProcess(
            command,
            0,
            "container-id\n",
            "",
        )

    monkeypatch.setattr(
        manager,
        "_run",
        fake_run,
    )

    spec = ManagedContainerSpec(
        image=EXPECTED_ID,
        container_name=(
            "mgai-pinned-proof"
        ),
        host_port=8099,
        container_device_paths=(
            RENDER,
        ),
        command=(
            "--device",
            "Vulkan7",
        ),
    )

    result = manager.create_container(
        spec
    )

    assert result.success

    command = captured[
        "command"
    ]

    assert EXPECTED_ID in command
    assert VULKAN_TAG not in command

    image_index = command.index(
        EXPECTED_ID
    )

    assert command[
        image_index + 1:
    ] == [
        "--device",
        "Vulkan7",
    ]
