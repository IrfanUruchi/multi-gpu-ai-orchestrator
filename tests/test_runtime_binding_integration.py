from __future__ import annotations

from datetime import (
    datetime,
    timezone,
)

from backend.runtime_binding.models import (
    RuntimeBindingPlan,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
)
from backend.runtimes.llamacpp.adapter import (
    build_llamacpp_launch_spec,
)
from backend.schemas.capabilities import (
    GpuCapabilityProfile,
    HardwareCapabilitySnapshot,
)
from backend.schemas.runtime import (
    LlamaCppLaunchSpecRequest,
)


# RUNTIME_BINDING_INTEGRATION_V2_4D4C_TESTS


def _instance(
    *,
    gpu_devices: list[str],
    tensor_split: list[float],
    runtime_id: str = "llamacpp-cuda",
    authority=(
        RuntimePlacementAuthority.RUNTIME_FIT
    ),
    gpu_layers: int | None = None,
) -> RuntimeInstance:
    return RuntimeInstance.model_construct(
        instance_id="inst_d4c",
        runtime_id=runtime_id,
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-d4c",
        host_port=8099,
        gpu_devices=gpu_devices,
        tensor_split=tensor_split,
        context_size=4096,
        fit_target_mb=[
            512
            for _
            in gpu_devices
        ],
        placement_authority=authority,
        gpu_layers=gpu_layers,
        offload_units=41,
        image=None,
        planner_id="registry-auto-v2",
    )


def _capabilities(
) -> HardwareCapabilitySnapshot:
    now = datetime.now(
        timezone.utc
    )

    return HardwareCapabilitySnapshot(
        generated_at=now,
        source_generated_at=now,
        reserve_policy="D4C test",
        total_physical_vram_mb=14295,
        total_free_vram_mb=12232,
        total_allocatable_vram_mb=11067,
        gpus=[
            GpuCapabilityProfile(
                id="gpu-3050",
                provider_index=0,
                vendor="nvidia",
                name="RTX 3050",
                uuid="gpu-3050",
                total_vram_mb=6144,
                free_vram_mb=5277,
                reserved_vram_mb=512,
                allocatable_vram_mb=4765,
                supports_cuda=True,
                planner_eligible=True,
                planning_status="ready",
                capacity_rank=2,
                benchmark_status="complete",
                relative_compute_score=37.28,
            ),
            GpuCapabilityProfile(
                id="gpu-5060",
                provider_index=1,
                vendor="nvidia",
                name="RTX 5060",
                uuid="gpu-5060",
                total_vram_mb=8151,
                free_vram_mb=6955,
                reserved_vram_mb=653,
                allocatable_vram_mb=6302,
                supports_cuda=True,
                planner_eligible=True,
                planning_status="ready",
                capacity_rank=1,
                benchmark_status="complete",
                relative_compute_score=100.0,
            ),
        ],
        warnings=[],
    )


def test_managed_multi_gpu_uses_binding_contract(
    tmp_path,
) -> None:
    instance = _instance(
        gpu_devices=[
            "GPU-3050",
            "GPU-5060",
        ],
        tensor_split=[
            0.4,
            0.6,
        ],
    )

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert spec.gpu_devices == (
        "GPU-3050",
        "GPU-5060",
    )

    assert spec.environment == (
        (
            "CUDA_VISIBLE_DEVICES="
            "GPU-3050,GPU-5060"
        ),
    )

    index = spec.command.index(
        "--device"
    )

    assert (
        spec.command[index + 1]
        == "CUDA0,CUDA1"
    )


def test_managed_reversed_order_remains_authoritative(
    tmp_path,
) -> None:
    instance = _instance(
        gpu_devices=[
            "GPU-5060",
            "GPU-3050",
        ],
        tensor_split=[
            0.6,
            0.4,
        ],
    )

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert spec.gpu_devices == (
        "GPU-5060",
        "GPU-3050",
    )

    assert spec.environment == (
        (
            "CUDA_VISIBLE_DEVICES="
            "GPU-5060,GPU-3050"
        ),
    )


def test_managed_explicit_gpu_layers_survive_binding(
    tmp_path,
) -> None:
    instance = _instance(
        gpu_devices=[
            "GPU-5060",
            "GPU-3050",
        ],
        tensor_split=[
            0.572222,
            0.427778,
        ],
        authority=(
            RuntimePlacementAuthority.MGAI_EXPLICIT
        ),
        gpu_layers=36,
    )

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(
            tmp_path
        ),
    )

    index = spec.command.index(
        "--gpu-layers"
    )

    assert spec.command[index + 1] == "36"

    fit_index = spec.command.index(
        "--fit"
    )

    assert spec.command[fit_index + 1] == "off"

    split_index = spec.command.index(
        "--tensor-split"
    )

    assert (
        spec.command[split_index + 1]
        == "0.572222,0.427778"
    )


def test_managed_cpu_binding_stays_empty(
    tmp_path,
) -> None:
    instance = _instance(
        gpu_devices=[],
        tensor_split=[],
        runtime_id="llamacpp-cpu",
    )

    instance.fit_target_mb = []

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert spec.gpu_devices == ()
    assert spec.environment == ()
    assert "--device" not in spec.command


def test_direct_adapter_uses_binding_runtime_names(
    tmp_path,
    monkeypatch,
) -> None:
    model = (
        tmp_path
        / "test-model.gguf"
    )

    model.write_bytes(
        b"GGUF"
    )

    import backend.runtimes.llamacpp.adapter as module

    original = (
        module.derive_current_runtime_binding
    )

    def wrapped(
        *,
        runtime_id,
        backend,
        physical_device_ids,
    ):
        binding = original(
            runtime_id=runtime_id,
            backend=backend,
            physical_device_ids=(
                physical_device_ids
            ),
        )

        assert binding is not None

        return binding.model_copy(
            update={
                "runtime_device_names": [
                    "CUDA7",
                    "CUDA8",
                ],
            }
        )

    monkeypatch.setattr(
        module,
        "derive_current_runtime_binding",
        wrapped,
    )

    spec = build_llamacpp_launch_spec(
        LlamaCppLaunchSpecRequest(
            model_path=str(model),
            model_vram_mb=8000,
        ),
        _capabilities(),
    )

    index = spec.server_arguments.index(
        "--device"
    )

    assert (
        spec.server_arguments[index + 1]
        == "CUDA7,CUDA8"
    )


def test_managed_builder_consumes_binding_output(
    tmp_path,
    monkeypatch,
) -> None:
    import backend.runtime_instances.llamacpp as module

    original = (
        module.derive_current_runtime_binding
    )

    def wrapped(
        *,
        runtime_id,
        backend,
        physical_device_ids,
    ):
        binding = original(
            runtime_id=runtime_id,
            backend=backend,
            physical_device_ids=(
                physical_device_ids
            ),
        )

        assert binding is not None

        return RuntimeBindingPlan(
            runtime_id=binding.runtime_id,
            backend=binding.backend,
            physical_device_ids=(
                binding.physical_device_ids
            ),
            docker_gpu_device_ids=[
                "GPU-docker-a",
                "GPU-docker-b",
            ],
            container_device_paths=[],
            environment={
                "CUDA_VISIBLE_DEVICES":
                    "GPU-app-a,GPU-app-b",
            },
            runtime_device_names=[
                "CUDA7",
                "CUDA8",
            ],
        )

    monkeypatch.setattr(
        module,
        "derive_current_runtime_binding",
        wrapped,
    )

    instance = _instance(
        gpu_devices=[
            "GPU-physical-a",
            "GPU-physical-b",
        ],
        tensor_split=[
            0.4,
            0.6,
        ],
    )

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=str(
            tmp_path
        ),
    )

    assert spec.gpu_devices == (
        "GPU-docker-a",
        "GPU-docker-b",
    )

    assert spec.environment == (
        (
            "CUDA_VISIBLE_DEVICES="
            "GPU-app-a,GPU-app-b"
        ),
    )

    index = spec.command.index(
        "--device"
    )

    assert (
        spec.command[index + 1]
        == "CUDA7,CUDA8"
    )
