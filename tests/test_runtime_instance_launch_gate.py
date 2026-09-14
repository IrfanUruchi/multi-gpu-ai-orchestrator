from __future__ import annotations

from dataclasses import asdict
from types import SimpleNamespace

import pytest

from backend.runtime_instances.docker import (
    ManagedContainerSpec,
)
from backend.runtime_instances.launch_gate import (
    RuntimeInstanceLaunchGate,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
    RuntimeInstanceValidationError,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


# RUNTIME_INSTANCE_LAUNCH_GATE_V2_4D4D4A3D1_TESTS


PHYSICAL = (
    "amd-pci-0000:03:00.0"
)

RENDER = (
    "/dev/dri/renderD199"
)


def _service(
    tmp_path,
) -> RuntimeInstanceService:
    return RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path
            / "runtime-instances.json"
        )
    )


def _create(
    service: RuntimeInstanceService,
    *,
    runtime_id: str,
    gpu_devices=None,
    host_port: int = 8099,
):
    return service.create_instance(
        RuntimeInstanceCreate(
            runtime_id=runtime_id,
            model_path=(
                "/models/test.gguf"
            ),
            model_name="test.gguf",
            host_port=host_port,
            gpu_devices=(
                list(
                    gpu_devices
                    or []
                )
            ),
            tensor_split=(
                [1.0]
                if gpu_devices
                else []
            ),
        )
    )


class FakeVulkanOrchestrator:
    def __init__(
        self,
        preparation,
    ) -> None:
        self.preparation = preparation
        self.calls = []

    def prepare(
        self,
        **kwargs,
    ):
        self.calls.append(
            kwargs
        )

        return self.preparation


def _authorized_vulkan_preparation(
    instance,
):
    spec = ManagedContainerSpec(
        image=(
            "ghcr.io/ggml-org/"
            "llama.cpp:server-vulkan"
        ),
        container_name=(
            instance.container_name
        ),
        host_port=instance.host_port,
        gpu_devices=(),
        container_device_paths=(
            RENDER,
        ),
        command=(
            "--model",
            "/models/test.gguf",
            "--device",
            "Vulkan7",
        ),
    )

    return SimpleNamespace(
        authorized=True,
        reason="authorized",
        spec=spec,
        pack_after=SimpleNamespace(
            image_id=(
                "sha256:"
                "vulkan-verified-image"
            ),
        ),
    )


def test_cuda_start_preparation_is_builder_identical(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    instance = _create(
        service,
        runtime_id="llamacpp-cuda",
        gpu_devices=[
            "GPU-A",
            "GPU-B",
        ],
    )

    gate = RuntimeInstanceLaunchGate(
        instance_service=service,
    )

    prepared = gate.prepare_start(
        instance.instance_id,
        host_models_directory=str(
            tmp_path
        ),
    )

    direct = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert asdict(
        prepared.spec
    ) == asdict(
        direct
    )

    assert prepared.mode == (
        "legacy_provision"
    )

    assert (
        prepared.replace_existing_container
        is False
    )

    assert prepared.expected_image_id is None
    assert prepared.vulkan_preparation is None


def test_cpu_start_preparation_is_builder_identical(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    instance = _create(
        service,
        runtime_id="llamacpp-cpu",
    )

    prepared = RuntimeInstanceLaunchGate(
        instance_service=service,
    ).prepare_start(
        instance.instance_id,
        host_models_directory=str(
            tmp_path
        ),
    )

    direct = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert asdict(
        prepared.spec
    ) == asdict(
        direct
    )

    assert prepared.mode == (
        "legacy_provision"
    )

    assert not (
        prepared.replace_existing_container
    )


def test_vulkan_start_requires_fresh_reprovision(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    instance = _create(
        service,
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            PHYSICAL,
        ],
    )

    activation = (
        _authorized_vulkan_preparation(
            instance
        )
    )

    orchestrator = (
        FakeVulkanOrchestrator(
            activation
        )
    )

    prepared = RuntimeInstanceLaunchGate(
        instance_service=service,
        vulkan_orchestrator=orchestrator,
    ).prepare_start(
        instance.instance_id,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert prepared.mode == (
        "vulkan_fresh_reprovision"
    )

    assert (
        prepared.replace_existing_container
        is True
    )

    assert prepared.expected_image_id == (
        "sha256:"
        "vulkan-verified-image"
    )

    assert (
        prepared.vulkan_preparation
        is activation
    )

    assert prepared.spec is (
        activation.spec
    )

    assert len(
        orchestrator.calls
    ) == 1

    assert (
        orchestrator.calls[
            0
        ][
            "instance"
        ]
        .instance_id
        == instance.instance_id
    )


def test_denied_vulkan_preparation_fails_closed(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    instance = _create(
        service,
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            PHYSICAL,
        ],
    )

    orchestrator = FakeVulkanOrchestrator(
        SimpleNamespace(
            authorized=False,
            reason=(
                "Runtime Pack incompatible."
            ),
            spec=None,
            pack_after=None,
        )
    )

    with pytest.raises(
        RuntimeInstanceValidationError,
        match="denied",
    ):
        RuntimeInstanceLaunchGate(
            instance_service=service,
            vulkan_orchestrator=(
                orchestrator
            ),
        ).prepare_start(
            instance.instance_id,
            host_models_directory=str(
                tmp_path
            ),
        )


def test_authorized_vulkan_requires_verified_image_id(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    instance = _create(
        service,
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            PHYSICAL,
        ],
    )

    preparation = (
        _authorized_vulkan_preparation(
            instance
        )
    )

    preparation.pack_after.image_id = None

    with pytest.raises(
        RuntimeInstanceValidationError,
        match="immutable image ID",
    ):
        RuntimeInstanceLaunchGate(
            instance_service=service,
            vulkan_orchestrator=(
                FakeVulkanOrchestrator(
                    preparation
                )
            ),
        ).prepare_start(
            instance.instance_id,
            host_models_directory=str(
                tmp_path
            ),
        )


def test_unsupported_runtime_is_rejected(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    instance = _create(
        service,
        runtime_id="llamacpp-rocm",
        gpu_devices=[
            "amd-pci-0000:03:00.0",
        ],
    )

    with pytest.raises(
        RuntimeInstanceValidationError,
        match="currently supports",
    ):
        RuntimeInstanceLaunchGate(
            instance_service=service,
        ).prepare_start(
            instance.instance_id,
            host_models_directory=str(
                tmp_path
            ),
        )


def test_cuda_and_cpu_restart_keep_legacy_raw_restart(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    cuda = _create(
        service,
        runtime_id="llamacpp-cuda",
        gpu_devices=[
            "GPU-A",
        ],
    )

    cpu = _create(
        service,
        runtime_id="llamacpp-cpu",
        host_port=8100,
    )

    gate = RuntimeInstanceLaunchGate(
        instance_service=service,
    )

    assert gate.restart_mode(
        cuda.instance_id
    ) == "legacy_raw_restart"

    assert gate.restart_mode(
        cpu.instance_id
    ) == "legacy_raw_restart"


def test_vulkan_restart_requires_fresh_reprovision(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    instance = _create(
        service,
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            PHYSICAL,
        ],
    )

    gate = RuntimeInstanceLaunchGate(
        instance_service=service,
    )

    assert gate.restart_mode(
        instance.instance_id
    ) == (
        "vulkan_fresh_reprovision"
    )
