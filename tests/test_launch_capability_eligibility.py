from __future__ import annotations

# CAPABILITY_ELIGIBILITY_V2_4B1_TESTS

import pytest

from backend.launch.models import (
    DeviceRuntimeCapability,
    GPUDevice,
    GPUInventory,
    LaunchRequest,
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)
from backend.launch.planner import (
    LaunchPlannerError,
    RegistryLaunchPlanner,
)
from backend.model_registry.models import (
    ModelStatus,
    RegisteredModel,
)


PRIMARY = "GPU-B1-PRIMARY"
SECONDARY = "GPU-B1-SECONDARY"


def model(
    *,
    model_format: str = "gguf",
) -> RegisteredModel:
    return RegisteredModel.model_construct(
        model_id="mdl_b1",
        status=ModelStatus.AVAILABLE,
        name="B1 Test Model",
        file_name=(
            "b1-model.gguf"
            if model_format == "gguf"
            else "b1-model.safetensors"
        ),
        format=model_format,
        path=(
            "/models/b1-model.gguf"
            if model_format == "gguf"
            else (
                "/models/"
                "b1-model.safetensors"
            )
        ),
        directory="/models",
        runtime_model_path=(
            "/models/b1-model.gguf"
            if model_format == "gguf"
            else (
                "/models/"
                "b1-model.safetensors"
            )
        ),
        size_bytes=(
            1024
            * 1024
            * 1024
        ),
        context_length=8192,
        block_count=32,
        quantization="Q4_K_M",
    )


def inventory() -> GPUInventory:
    return GPUInventory(
        devices=[
            GPUDevice(
                device_id=PRIMARY,
                name="B1 Faster GPU",
                total_vram_mb=8192,
                used_vram_mb=500,
                free_vram_mb=7692,
                performance_score=2.0,
                vendor="nvidia",
            ),
            GPUDevice(
                device_id=SECONDARY,
                name="B1 Slower GPU",
                total_vram_mb=6144,
                used_vram_mb=500,
                free_vram_mb=5644,
                performance_score=1.0,
                vendor="nvidia",
            ),
        ]
    )


def runtime(
    runtime_id: str,
    *,
    formats: list[str],
    compatible: bool = True,
    installed: bool = True,
    status: str = "ready",
) -> RuntimeCapabilityCandidate:
    backend = (
        "cpu"
        if runtime_id
        == "llamacpp-cpu"
        else "cuda"
    )

    vendors = (
        ["cpu"]
        if backend == "cpu"
        else ["nvidia"]
    )

    return RuntimeCapabilityCandidate(
        runtime_id=runtime_id,
        engine="llama.cpp",
        backend=backend,
        install_mode="docker_image",
        release_stage="stable",
        supported_model_formats=formats,
        supported_vendors=vendors,
        compatible=compatible,
        compatibility_reason=(
            "Compatible."
            if compatible
            else "Synthetic incompatible host."
        ),
        recommended=True,
        recommendation_reason="test",
        installable=True,
        installed=installed,
        status=status,
        auto_install=False,
    )


def context(
    *,
    primary_cuda: bool = True,
    secondary_cuda: bool = True,
    cuda_compatible: bool = True,
    cuda_installed: bool = True,
    cuda_status: str = "ready",
    cuda_formats: (
        list[str] | None
    ) = None,
    cpu_formats: (
        list[str] | None
    ) = None,
) -> PlannerCapabilityContext:
    return PlannerCapabilityContext(
        host_platform="linux",
        operating_system="linux",
        architecture="amd64",
        vendors=["nvidia"],
        docker_available=True,
        runtimes=[
            runtime(
                "llamacpp-cuda",
                formats=(
                    cuda_formats
                    or ["gguf"]
                ),
                compatible=(
                    cuda_compatible
                ),
                installed=(
                    cuda_installed
                ),
                status=cuda_status,
            ),
            runtime(
                "llamacpp-cpu",
                formats=(
                    cpu_formats
                    or ["gguf"]
                ),
            ),
        ],
        devices=[
            DeviceRuntimeCapability(
                device_id=PRIMARY,
                vendor="nvidia",
                compatible_runtime_ids=(
                    ["llamacpp-cuda"]
                    if primary_cuda
                    and cuda_compatible
                    else []
                ),
                ready_runtime_ids=(
                    ["llamacpp-cuda"]
                    if (
                        primary_cuda
                        and cuda_compatible
                        and cuda_installed
                        and cuda_status
                        == "ready"
                    )
                    else []
                ),
                installable_runtime_ids=(
                    ["llamacpp-cuda"]
                    if (
                        primary_cuda
                        and cuda_compatible
                        and not cuda_installed
                    )
                    else []
                ),
            ),
            DeviceRuntimeCapability(
                device_id=SECONDARY,
                vendor="nvidia",
                compatible_runtime_ids=(
                    ["llamacpp-cuda"]
                    if secondary_cuda
                    and cuda_compatible
                    else []
                ),
                ready_runtime_ids=(
                    ["llamacpp-cuda"]
                    if (
                        secondary_cuda
                        and cuda_compatible
                        and cuda_installed
                        and cuda_status
                        == "ready"
                    )
                    else []
                ),
                installable_runtime_ids=(
                    ["llamacpp-cuda"]
                    if (
                        secondary_cuda
                        and cuda_compatible
                        and not cuda_installed
                    )
                    else []
                ),
            ),
        ],
    )


def without_capability(
    plan,
) -> dict:
    return plan.model_dump(
        exclude={
            "capability_evidence",
            "execution_domain_candidates",
        }
    )


def test_current_compatible_context_preserves_legacy_plan(
) -> None:
    planner = RegistryLaunchPlanner()

    request = LaunchRequest(
        model_id="mdl_b1",
        goal="balanced",
    )

    baseline = planner.plan(
        model=model(),
        request=request,
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    observed = planner.plan(
        model=model(),
        request=request,
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=context(),
    )

    assert (
        without_capability(observed)
        == without_capability(baseline)
    )

    assert observed.runtime_id == (
        "llamacpp-cuda"
    )

    assert observed.gpu_devices == [
        PRIMARY
    ]


def test_auto_filters_incompatible_gpu_before_placement(
) -> None:
    planner = RegistryLaunchPlanner()

    value = planner.plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_b1",
            goal="balanced",
        ),
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=context(
            primary_cuda=False,
            secondary_cuda=True,
        ),
    )

    # Faster PRIMARY would normally win.
    # Capability truth removes it before
    # placement ranking.
    assert value.gpu_devices == [
        SECONDARY
    ]

    assert (
        value.runtime_id
        == "llamacpp-cuda"
    )


def test_explicit_incompatible_gpu_fails_clearly(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match=(
            "not capability-compatible"
        ),
    ):
        RegistryLaunchPlanner().plan(
            model=model(),
            request=LaunchRequest(
                model_id="mdl_b1",
                gpu_mode="single",
                gpu_device_ids=[
                    PRIMARY
                ],
            ),
            inventory=inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=context(
                primary_cuda=False,
                secondary_cuda=True,
            ),
        )


def test_installable_not_ready_runtime_remains_plan_eligible(
) -> None:
    value = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_b1",
        ),
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=context(
            cuda_installed=False,
            cuda_status="not_installed",
        ),
    )

    assert (
        value.runtime_id
        == "llamacpp-cuda"
    )

    assert value.gpu_devices

    candidate = next(
        item
        for item
        in value.
        capability_evidence.runtimes
        if (
            item.runtime_id
            == "llamacpp-cuda"
        )
    )

    assert candidate.compatible is True
    assert candidate.installed is False


def test_cpu_only_rejects_unsupported_model_format(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match=(
            "does not support model format"
        ),
    ):
        RegistryLaunchPlanner().plan(
            model=model(
                model_format=(
                    "safetensors"
                )
            ),
            request=LaunchRequest(
                model_id="mdl_b1",
                execution_target=(
                    "cpu_only"
                ),
            ),
            inventory=inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=context(
                cpu_formats=["gguf"],
            ),
        )


def test_active_reuse_remains_authoritative_before_capability_gate(
) -> None:
    planner = RegistryLaunchPlanner()

    item = model()

    request = LaunchRequest(
        model_id=item.model_id,
        goal="balanced",
    )

    initial = planner.plan(
        model=item,
        request=request,
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    resident = {
        "instance_id":
            "inst_b1_reuse",
        "model_id":
            item.model_id,
        "model_path":
            item.runtime_model_path,
        "model_name":
            item.file_name,
        "host_port":
            initial.host_port,
        "planner_id":
            initial.planner_id,
        "runtime_id":
            initial.runtime_id,
        "status":
            "running",
        "health":
            "healthy",
        "gpu_devices":
            list(
                initial.gpu_devices
            ),
        "tensor_split":
            list(
                initial.tensor_split
            ),
        "context_size":
            initial.context_length,
        "fit_target_mb": [
            allocation.
            reserved_vram_mb
            for allocation
            in initial.selected_gpus
        ],
        "placement_authority":
            initial.
            placement_authority.value,
        "gpu_layers":
            initial.gpu_layers,
        "offload_units":
            initial.offload_units,
        "metadata": {
            "execution_mode":
                initial.
                execution_mode.value,
            "goal":
                initial.goal.value,
            "gpu_mode":
                initial.
                requested_gpu_mode.value,
            "registry_model_id":
                item.model_id,
            "planner_id":
                initial.planner_id,
        },
    }

    # Deliberately deny CUDA for every fresh
    # placement. A running compatible managed
    # execution contract must still win first.
    blocked_context = context(
        primary_cuda=False,
        secondary_cuda=False,
    )

    value = planner.plan(
        model=item,
        request=request,
        inventory=inventory(),
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
        capability_context=(
            blocked_context
        ),
    )

    assert (
        value.reusable_instance_id
        == "inst_b1_reuse"
    )

    assert (
        value.runtime_id
        == initial.runtime_id
    )

    assert (
        value.gpu_devices
        == initial.gpu_devices
    )


def test_auto_cpu_fallback_validates_final_cpu_runtime(
) -> None:
    """
    Existing Smart AUTO may choose CPU_ONLY after VRAM math.

    B1 does not create or change that fallback.

    It must, however, validate the CPU runtime selected by
    the existing fallback just as it validates an explicitly
    requested CPU_ONLY execution contract.
    """
    base_inventory = inventory()

    starved = GPUInventory(
        devices=[
            device.model_copy(
                update={
                    "used_vram_mb":
                        device.total_vram_mb,
                    "free_vram_mb": 0,
                }
            )
            for device
            in base_inventory.devices
        ]
    )

    complete = context()

    missing_cpu = (
        complete.model_copy(
            update={
                "runtimes": [
                    runtime
                    for runtime
                    in complete.runtimes
                    if runtime.runtime_id
                    != "llamacpp-cpu"
                ]
            }
        )
    )

    with pytest.raises(
        LaunchPlannerError,
        match=(
            "Capability truth does not contain "
            "runtime 'llamacpp-cpu'"
        ),
    ):
        RegistryLaunchPlanner().plan(
            model=model(),
            request=LaunchRequest(
                model_id="mdl_b1",
                goal="balanced",
                gpu_mode="auto",
                execution_target="auto",
            ),
            inventory=starved,
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=(
                missing_cpu
            ),
        )

    # With complete capability truth, frozen Smart AUTO
    # behavior remains CPU_ONLY.
    value = (
        RegistryLaunchPlanner().
        plan(
            model=model(),
            request=LaunchRequest(
                model_id="mdl_b1",
                goal="balanced",
                gpu_mode="auto",
                execution_target="auto",
            ),
            inventory=starved,
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=(
                complete
            ),
        )
    )

    assert (
        value.runtime_id
        == "llamacpp-cpu"
    )

    assert value.gpu_devices == []

    assert (
        value.execution_mode.value
        == "cpu_only"
    )
