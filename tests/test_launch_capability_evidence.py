from __future__ import annotations

# CAPABILITY_EVIDENCE_V2_4A2_TESTS

import asyncio
from types import SimpleNamespace

import pytest

from backend.launch.admission import (
    TransitionalResourceBusyError,
)
from backend.launch.models import (
    GPUDevice,
    GPUInventory,
    LaunchRequest,
    PlannerCapabilityContext,
    DeviceRuntimeCapability,
    RuntimeCapabilityCandidate,
)
from backend.launch.planner import (
    RegistryLaunchPlanner,
)
from backend.launch.service import (
    PlannerLaunchService,
)
from backend.model_registry.models import (
    ModelStatus,
    RegisteredModel,
)
from backend.runtime_packs.models import (
    RuntimeHostProfile,
    RuntimePackListResponse,
    RuntimePackView,
)


PRIMARY = "GPU-A2-PRIMARY"
SECONDARY = "GPU-A2-SECONDARY"


def model() -> RegisteredModel:
    # model_construct keeps this fixture decoupled from
    # unrelated registry serialization requirements while
    # supplying every field consumed by the launch planner.
    return RegisteredModel.model_construct(
        model_id="mdl_a2",
        name="A2 Test Model",
        file_name="a2-test.gguf",
        path="/models/a2-test.gguf",
        directory="/models",
        runtime_model_path=(
            "/models/a2-test.gguf"
        ),
        size_bytes=(
            1024
            * 1024
            * 1024
        ),
        status=ModelStatus.AVAILABLE,
        context_length=8192,
        quantization="Q4_K_M",
        metadata={},
    )


def inventory(
    *,
    two: bool = True,
) -> GPUInventory:
    devices = [
        GPUDevice(
            device_id=PRIMARY,
            name="A2 Primary",
            total_vram_mb=8192,
            used_vram_mb=700,
            free_vram_mb=7492,
            performance_score=2.0,
            vendor="nvidia",
            provider_index=0,
            uuid=PRIMARY,
            cuda_compute_capability="12.0",
            pcie_bus_id=(
                "00000000:01:00.0"
            ),
            pcie_generation_max=5,
            pcie_width_max=8,
        ),
    ]

    if two:
        devices.append(
            GPUDevice(
                device_id=SECONDARY,
                name="A2 Secondary",
                total_vram_mb=6144,
                used_vram_mb=500,
                free_vram_mb=5644,
                performance_score=1.0,
                vendor="nvidia",
                provider_index=1,
                uuid=SECONDARY,
                cuda_compute_capability="8.6",
                pcie_bus_id=(
                    "00000000:04:00.0"
                ),
                pcie_generation_max=4,
                pcie_width_max=16,
            )
        )

    return GPUInventory(
        devices=devices
    )


def capability_context(
    *,
    device_ids: list[str] | None = None,
) -> PlannerCapabilityContext:
    ids = (
        device_ids
        or [
            PRIMARY,
            SECONDARY,
        ]
    )

    return PlannerCapabilityContext(
        host_platform="linux",
        operating_system="linux",
        architecture="amd64",
        vendors=["nvidia"],
        docker_available=True,
        runtimes=[
            RuntimeCapabilityCandidate(
                runtime_id=(
                    "llamacpp-cuda"
                ),
                engine="llama.cpp",
                backend="cuda",
                install_mode="docker_image",
                release_stage="stable",
                supported_model_formats=[
                    "gguf"
                ],
                supported_vendors=[
                    "nvidia"
                ],
                compatible=True,
                compatibility_reason=(
                    "Compatible."
                ),
                recommended=True,
                installable=True,
                installed=True,
                status="ready",
                auto_install=False,
            ),
            # B1_COMPLETE_CAPABILITY_FIXTURE
            # Real Runtime Pack capability snapshots contain the
            # CPU execution contract as well as GPU contracts.
            RuntimeCapabilityCandidate(
                runtime_id="llamacpp-cpu",
                engine="llama.cpp",
                backend="cpu",
                install_mode="docker_image",
                release_stage="stable",
                supported_model_formats=[
                    "gguf"
                ],
                supported_vendors=[
                    "cpu"
                ],
                compatible=True,
                compatibility_reason=(
                    "Compatible."
                ),
                recommended=False,
                recommendation_reason=None,
                installable=True,
                installed=True,
                status="ready",
                auto_install=False,
            ),
        ],
        devices=[
            DeviceRuntimeCapability(
                device_id=device_id,
                vendor="nvidia",
                compatible_runtime_ids=[
                    "llamacpp-cuda"
                ],
                ready_runtime_ids=[
                    "llamacpp-cuda"
                ],
                installable_runtime_ids=[],
            )
            for device_id in ids
        ],
    )


def pack_response() -> RuntimePackListResponse:
    pack = RuntimePackView(
        pack_id="llamacpp-cuda",
        display_name="llama.cpp CUDA",
        engine="llama.cpp",
        backend="cuda",
        description="test",
        image="example/cuda:test",
        install_mode="docker_image",
        release_stage="stable",
        supported_model_formats=[
            "gguf"
        ],
        supported_vendors=[
            "nvidia"
        ],
        supported_platforms=[
            "linux"
        ],
        supported_architectures=[
            "amd64"
        ],
        required_devices=[],
        compatible=True,
        compatibility_reason=(
            "Compatible."
        ),
        recommended=True,
        recommendation_reason=(
            "Test default."
        ),
        installable=True,
        installed=True,
        installed_size_bytes=1024,
        image_id="sha256:test",
        status="ready",
        auto_install=False,
    )

    # B1_COMPLETE_RUNTIME_PACK_FIXTURE
    #
    # V2.4B1 makes capability truth authoritative.
    #
    # Transitional admission masking can temporarily cause
    # the projected plan to choose CPU_ONLY before the raw
    # re-plan proves that a GPU transition caused fallback.
    #
    # The real Runtime Pack catalog contains a compatible
    # llamacpp-cpu contract, so this service fixture must
    # model that truth as well.
    cpu_pack = RuntimePackView(
        pack_id="llamacpp-cpu",
        display_name="llama.cpp CPU",
        engine="llama.cpp",
        backend="cpu",
        description="test CPU runtime",
        image="example/cpu:test",
        install_mode="docker_image",
        release_stage="stable",
        supported_model_formats=[
            "gguf"
        ],
        supported_vendors=[
            "cpu"
        ],
        supported_platforms=[
            "linux"
        ],
        supported_architectures=[
            "amd64"
        ],
        required_devices=[],
        compatible=True,
        compatibility_reason=(
            "Compatible."
        ),
        recommended=False,
        recommendation_reason=(
            "Synthetic CPU fallback runtime."
        ),
        installable=True,
        installed=False,
        installed_size_bytes=0,
        image_id=None,
        status="not_installed",
        auto_install=False,
    )

    return RuntimePackListResponse(
        host=RuntimeHostProfile(
            host_platform="linux",
            operating_system="linux",
            architecture="amd64",
            vendors=["nvidia"],
            accelerators=[],
            docker_available=True,
            docker_operating_system="linux",
            docker_architecture="amd64",
            platform_source="test",
        ),
        packs=[
            pack,
            cpu_pack,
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


def test_capability_evidence_is_observational_for_fresh_plans(
) -> None:
    planner = RegistryLaunchPlanner()

    item = model()
    value = inventory()
    evidence = capability_context()

    requests = [
        LaunchRequest(
            model_id=item.model_id,
            goal="balanced",
        ),
        LaunchRequest(
            model_id=item.model_id,
            goal="capacity",
        ),
        LaunchRequest(
            model_id=item.model_id,
            goal="throughput",
        ),
        LaunchRequest(
            model_id=item.model_id,
            gpu_mode="single",
            gpu_device_ids=[
                PRIMARY
            ],
        ),
        LaunchRequest(
            model_id=item.model_id,
            gpu_mode="multi",
            gpu_device_ids=[
                PRIMARY,
                SECONDARY,
            ],
        ),
        LaunchRequest(
            model_id=item.model_id,
            execution_target="cpu_only",
        ),
    ]

    for request in requests:
        baseline = planner.plan(
            model=item,
            request=request,
            inventory=value,
            runtime_instances=[],
            ram_available_mb=64000,
        )

        observed = planner.plan(
            model=item,
            request=request,
            inventory=value,
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=evidence,
        )

        assert (
            observed.capability_evidence
            == evidence
        )

        assert (
            without_capability(
                observed
            )
            == without_capability(
                baseline
            )
        )


def test_capability_evidence_preserves_active_reuse_contract(
) -> None:
    planner = RegistryLaunchPlanner()

    item = model()
    value = inventory()

    request = LaunchRequest(
        model_id=item.model_id,
        goal="balanced",
    )

    initial = planner.plan(
        model=item,
        request=request,
        inventory=value,
        runtime_instances=[],
        ram_available_mb=64000,
    )

    resident = {
        "instance_id":
            "inst_a2_reuse",
        "model_id":
            item.model_id,

        # A2_REALISTIC_ACTIVE_REUSE_FIXTURE
        #
        # Active reuse is intentionally stricter than
        # same-model residency. Model identity alone is not
        # enough; emulate the persisted managed-runtime shape
        # produced by the real runtime layer.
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
        "placement_authority": (
            initial.
            placement_authority.value
        ),
        "gpu_layers":
            initial.gpu_layers,
        "offload_units":
            initial.offload_units,
        "metadata": {
            "execution_mode":
                initial.execution_mode.value,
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

    baseline = planner.plan(
        model=item,
        request=request,
        inventory=value,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    evidence = capability_context()

    observed = planner.plan(
        model=item,
        request=request,
        inventory=value,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
        capability_context=evidence,
    )

    assert (
        baseline.reusable_instance_id
        == "inst_a2_reuse"
    )

    assert (
        observed.reusable_instance_id
        == "inst_a2_reuse"
    )

    assert (
        observed.capability_evidence
        == evidence
    )

    assert (
        without_capability(
            observed
        )
        == without_capability(
            baseline
        )
    )


class FakeRegistry:
    def __init__(
        self,
        item: RegisteredModel,
    ) -> None:
        self.item = item

    def require_model(
        self,
        model_id: str,
    ) -> RegisteredModel:
        assert (
            model_id
            == self.item.model_id
        )

        return self.item


class FakeRuntimeAPI:
    def __init__(
        self,
        instances=None,
    ) -> None:
        self.instances = (
            list(instances or [])
        )

    async def list_instances(
        self,
    ):
        return [
            dict(instance)
            for instance
            in self.instances
        ]


class FakePacks:
    def __init__(
        self,
    ) -> None:
        self.calls = 0

    def list_packs(
        self,
    ) -> RuntimePackListResponse:
        self.calls += 1

        return pack_response()


class BrokenPacks:
    def list_packs(
        self,
    ):
        raise RuntimeError(
            "synthetic evidence failure"
        )


def patch_host(
    monkeypatch,
    value: GPUInventory,
) -> None:
    monkeypatch.setattr(
        "backend.launch.service."
        "load_gpu_inventory",
        lambda: value,
    )

    monkeypatch.setattr(
        "backend.launch.service."
        "detect_system",
        lambda: SimpleNamespace(
            ram_available_mb=64000
        ),
    )


def test_service_threads_one_runtime_pack_snapshot_into_plan(
    monkeypatch,
) -> None:
    item = model()
    value = inventory()

    patch_host(
        monkeypatch,
        value,
    )

    packs = FakePacks()

    service = PlannerLaunchService(
        registry=FakeRegistry(
            item
        ),
        planner=RegistryLaunchPlanner(),
        runtime_api=FakeRuntimeAPI(),
        runtime_packs=packs,
        calibrator=object(),
    )

    plan = asyncio.run(
        service.plan(
            LaunchRequest(
                model_id=item.model_id,
                goal="balanced",
            )
        )
    )

    assert packs.calls == 1

    assert (
        plan.capability_evidence
        is not None
    )

    assert (
        plan.capability_evidence.source
        == "runtime_packs_v2_4a1"
    )

    assert (
        plan.capability_evidence.
        devices[
            0
        ].device_id
        == PRIMARY
    )

    assert (
        plan.admission_evidence
        is not None
    )


def test_capability_evidence_failure_does_not_change_old_plan_success(
    monkeypatch,
) -> None:
    item = model()
    value = inventory()

    patch_host(
        monkeypatch,
        value,
    )

    service = PlannerLaunchService(
        registry=FakeRegistry(
            item
        ),
        planner=RegistryLaunchPlanner(),
        runtime_api=FakeRuntimeAPI(),
        runtime_packs=BrokenPacks(),
        calibrator=object(),
    )

    plan = asyncio.run(
        service.plan(
            LaunchRequest(
                model_id=item.model_id,
            )
        )
    )

    assert (
        plan.capability_evidence
        is None
    )

    assert (
        plan.gpu_devices
        == [
            PRIMARY
        ]
    )


class RecordingPlanner(
    RegistryLaunchPlanner
):
    def __init__(
        self,
    ) -> None:
        super().__init__()

        self.contexts = []

    def plan(
        self,
        **kwargs,
    ):
        self.contexts.append(
            kwargs.get(
                "capability_context"
            )
        )

        return super().plan(
            **kwargs
        )


def test_transitional_raw_replan_receives_same_capability_snapshot(
    monkeypatch,
) -> None:
    item = model()

    value = inventory(
        two=False
    )

    patch_host(
        monkeypatch,
        value,
    )

    planner = RecordingPlanner()

    packs = FakePacks()

    transitional = {
        "instance_id":
            "inst_a2_transition",
        "model_id":
            "mdl_other",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "starting",
        "health":
            "starting",
        "gpu_devices": [
            PRIMARY
        ],
    }

    service = PlannerLaunchService(
        registry=FakeRegistry(
            item
        ),
        planner=planner,
        runtime_api=FakeRuntimeAPI(
            [
                transitional
            ]
        ),
        runtime_packs=packs,
        calibrator=object(),
    )

    with pytest.raises(
        TransitionalResourceBusyError
    ):
        asyncio.run(
            service.plan(
                LaunchRequest(
                    model_id=(
                        item.model_id
                    ),
                    goal="balanced",
                    gpu_mode="auto",
                    execution_target="auto",
                    conflict_policy="coexist",
                )
            )
        )

    assert packs.calls == 1

    assert len(
        planner.contexts
    ) == 2

    assert (
        planner.contexts[0]
        is not None
    )

    # Critical A2 rule:
    # transitional capacity masking gets a different
    # planning inventory, but the hardware/runtime
    # capability snapshot is the SAME object.
    assert (
        planner.contexts[0]
        is planner.contexts[1]
    )
