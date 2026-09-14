from __future__ import annotations

import asyncio

from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.launch.router as launch_api
from backend.launch.inventory import (
    load_gpu_inventory,
)
from backend.launch.models import (
    ConflictPolicy,
    ExecutionMode,
    ExecutionTarget,
    GPUDevice,
    GPUInventory,
    LaunchGoal,
    LaunchPlan,
    LaunchRequest,
    LaunchResponse,
)
from backend.launch.planner import (
    RegistryLaunchPlanner,
)
from backend.launch.runtime_api import (
    RuntimeInstanceAPI,
)
from backend.model_registry.models import (
    ModelStatus,
    RegisteredModel,
)


GPU_5060 = (
    "GPU-1c08f954-f4b9-1633-42e2-2fa869f82f1f"
)

GPU_3050 = (
    "GPU-dbd6ee2f-94da-1543-6f67-a7c6c24195da"
)


def inventory() -> GPUInventory:
    return GPUInventory(
        devices=[
            GPUDevice(
                device_id=GPU_5060,
                name="NVIDIA GeForce RTX 5060",
                total_vram_mb=8192,
                performance_score=1.99,
            ),
            GPUDevice(
                device_id=GPU_3050,
                name="NVIDIA GeForce RTX 3050",
                total_vram_mb=6144,
                performance_score=1.0,
            ),
        ]
    )


def model(
    *,
    model_id: str = "mdl_test",
    file_name: str = "model.gguf",
    size_mb: int = 1024,
    context_length: int = 32768,
    embedding_length: int = 2048,
    block_count: int = 32,
) -> RegisteredModel:
    now = datetime.now(timezone.utc)

    return RegisteredModel(
        model_id=model_id,
        status=ModelStatus.AVAILABLE,
        name="Planner Test Model",
        file_name=file_name,
        path=f"/models/{file_name}",
        directory="/models",
        runtime_model_path=(
            f"/models/{file_name}"
        ),
        size_bytes=size_mb * 1024 * 1024,
        modified_at=now,
        fingerprint="test",
        architecture="llama",
        quantization="Q4_K_M",
        context_length=context_length,
        embedding_length=embedding_length,
        block_count=block_count,
    )


def test_inventory_file_loads(
    tmp_path: Path,
) -> None:
    path = tmp_path / "inventory.json"

    path.write_text(
        inventory().model_dump_json(
            indent=2
        ),
        encoding="utf-8",
    )

    loaded = load_gpu_inventory(path)

    assert len(loaded.devices) == 2
    assert (
        loaded.devices[0].device_id
        == GPU_5060
    )


def test_small_model_uses_single_gpu(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(size_mb=1024),
        request=LaunchRequest(
            model_id="mdl_test"
        ),
        inventory=inventory(),
        runtime_instances=[],
    )

    assert (
        plan.execution_mode
        == ExecutionMode.SINGLE_GPU
    )

    assert plan.gpu_devices == [
        GPU_5060
    ]

    assert plan.tensor_split == [1.0]


def test_claude_size_uses_heterogeneous_split(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(
            file_name="claude.gguf",
            size_mb=7071,
            context_length=4096,
            embedding_length=5120,
            block_count=40,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            goal=LaunchGoal.BALANCED,
        ),
        inventory=inventory(),
        runtime_instances=[],
    )

    assert (
        plan.execution_mode
        == ExecutionMode.
        HETEROGENEOUS_SHARDING
    )

    assert plan.gpu_devices == [
        GPU_5060,
        GPU_3050,
    ]

    assert plan.tensor_split == [
        0.6,
        0.4,
    ]


def test_oversized_model_enables_cpu_offload(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=30000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            goal=LaunchGoal.CAPACITY,
        ),
        inventory=inventory(),
        runtime_instances=[],
    )

    assert (
        plan.execution_mode
        == ExecutionMode.
        HYBRID_CPU_OFFLOAD
    )

    assert (
        plan.estimated_cpu_offload_mb
        > 0
    )


def test_running_matching_instance_is_reused(
) -> None:
    runtime_instance = {
        "instance_id": "inst_existing",
        "runtime_id": "llamacpp-cuda",
        "status": "running",
        "health": "healthy",
        "model_path": (
            "/models/model.gguf"
        ),
        "host_port": 8091,
        "gpu_devices": [
            GPU_5060
        ],
        "tensor_split": [1.0],
        "context_size": 4096,
        "fit_target_mb": [655],
        "placement_authority":
            "runtime_fit",
        "gpu_layers": None,
        "metadata": {
            "execution_mode":
                "single_gpu",
        },
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.FAIL
            ),
        ),
        inventory=inventory(),
        runtime_instances=[
            runtime_instance
        ],
    )

    assert (
        plan.reusable_instance_id
        == "inst_existing"
    )

    assert plan.host_port == 8091

    assert (
        plan.conflicting_instance_ids
        == []
    )


def test_gpu_conflict_is_detected(
) -> None:
    runtime_instance = {
        "instance_id": "inst_other",
        "status": "running",
        "model_path": (
            "/models/other.gguf"
        ),
        "host_port": 8091,
        "gpu_devices": [
            GPU_5060
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.REPLACE
            ),
        ),
        inventory=inventory(),
        runtime_instances=[
            runtime_instance
        ],
    )

    assert (
        plan.conflicting_instance_ids
        == ["inst_other"]
    )

    assert plan.host_port == 8092


class FakeLaunchService:
    async def plan(
        self,
        request: LaunchRequest,
    ) -> LaunchPlan:
        return RegistryLaunchPlanner().plan(
            model=model(
                model_id=request.model_id
            ),
            request=request,
            inventory=inventory(),
            runtime_instances=[],
        )

    async def launch(
        self,
        request: LaunchRequest,
    ) -> LaunchResponse:
        plan = await self.plan(request)

        return LaunchResponse(
            plan=plan,
            instance={
                "instance_id": "inst_test",
                "status": "starting",
            },
            reused=False,
        )

    def goals(self):
        from backend.launch.models import (
            LaunchGoalsResponse,
        )

        return LaunchGoalsResponse(
            goals={
                "balanced": "Balanced"
            }
        )

    def inventory(self):
        from backend.launch.models import (
            GPUInventoryResponse,
        )

        return GPUInventoryResponse(
            inventory=inventory()
        )


def test_launch_router(
    monkeypatch,
) -> None:
    monkeypatch.setattr(
        launch_api,
        "_service",
        FakeLaunchService(),
    )

    app = FastAPI()
    app.include_router(
        launch_api.router
    )

    client = TestClient(app)

    plan_response = client.post(
        "/api/v1/launch/plan",
        json={
            "model_id": "mdl_test",
            "goal": "balanced",
        },
    )

    assert plan_response.status_code == 200
    assert (
        plan_response.json()["planner_id"]
        == "registry-auto-v2"
    )

    launch_response = client.post(
        "/api/v1/launch",
        json={
            "model_id": "mdl_test",
            "goal": "balanced",
        },
    )

    assert (
        launch_response.status_code
        == 200
    )

    assert (
        launch_response.json()
        ["instance"]["instance_id"]
        == "inst_test"
    )



class CapturingRuntimeAPI(
    RuntimeInstanceAPI
):
    def __init__(self) -> None:
        super().__init__(
            base_url="http://unused"
        )

        self.create_payload = None

    async def _filtered_payload(
        self,
        *,
        path,
        method,
        candidates,
    ):
        return candidates

    async def _request_schema(
        self,
        *,
        path,
        method,
    ):
        # B4A2C_TEST_SCHEMA_COMPAT
        #
        # This historical capture double tests launch payload
        # translation, not OpenAPI transport. B4A2C now asks
        # for the create contract before fresh-launch side
        # effects, so expose the real local typed schema.
        if (
            path
            == "/api/v1/runtime-instances"
            and method.lower()
            == "post"
        ):
            from backend.runtime_instances.models import (
                RuntimeInstanceCreate,
            )

            return (
                RuntimeInstanceCreate
                .model_json_schema()
            )

        return None


    async def _request_json(
        self,
        method,
        path,
        *,
        json=None,
    ):
        if (
            method == "POST"
            and path
            == "/api/v1/runtime-instances"
        ):
            self.create_payload = json

            return {
                "instance_id": "inst_fresh",
                "status": "starting",
                "health": "starting",
            }

        raise AssertionError(
            f"Unexpected request: "
            f"{method} {path}"
        )


def test_fresh_launch_uses_container_model_path(
) -> None:
    registered = model(
        file_name="fresh-model.gguf",
        size_mb=1024,
    ).model_copy(
        update={
            "path": (
                "/mnt/g/models/"
                "fresh-model.gguf"
            ),
            "directory": (
                "/mnt/g/models"
            ),
            "runtime_model_path": (
                "/models/fresh-model.gguf"
            ),
        }
    )

    plan = RegistryLaunchPlanner().plan(
        model=registered,
        request=LaunchRequest(
            model_id=registered.model_id
        ),
        inventory=inventory(),
        runtime_instances=[],
    )

    runtime_api = CapturingRuntimeAPI()

    instance, reused = asyncio.run(
        runtime_api.execute_plan(plan)
    )

    assert reused is False

    assert (
        instance["instance_id"]
        == "inst_fresh"
    )

    assert runtime_api.create_payload is not None

    assert (
        runtime_api.create_payload[
            "model_path"
        ]
        == "/models/fresh-model.gguf"
    )

    assert (
        runtime_api.create_payload[
            "host_model_path"
        ]
        == (
            "/mnt/g/models/"
            "fresh-model.gguf"
        )
    )

    assert (
        runtime_api.create_payload[
            "host_models_directory"
        ]
        == "/mnt/g/models"
    )


def test_explicit_single_gpu_selection(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=9000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            gpu_mode="single",
            gpu_device_ids=[
                GPU_3050
            ],
        ),
        inventory=inventory(),
        runtime_instances=[],
    )

    assert plan.requested_gpu_mode == "single"

    assert plan.gpu_devices == [
        GPU_3050
    ]

    assert (
        plan.execution_mode
        == ExecutionMode.
        HYBRID_CPU_OFFLOAD
    )

    assert (
        plan.estimated_cpu_offload_mb
        > 0
    )


def test_explicit_multi_gpu_custom_split(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1024,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            gpu_mode="multi",
            gpu_device_ids=[
                GPU_5060,
                GPU_3050,
            ],
            tensor_split=[
                60,
                40,
            ],
        ),
        inventory=inventory(),
        runtime_instances=[],
    )

    assert plan.requested_gpu_mode == "multi"

    assert (
        plan.execution_mode
        == ExecutionMode.
        HETEROGENEOUS_SHARDING
    )

    assert plan.tensor_split == [
        0.6,
        0.4,
    ]

    assert plan.custom_tensor_split is True



# MULTI_RESIDENT_V1_TESTS


def _set_live_allocatable(
    device: GPUDevice,
    allocatable_mb: int,
) -> None:
    """
    Give a fixture an exact planner-safe allocatable value.

    This mirrors the planner reserve boundary so tests can
    reason about post-telemetry capacity directly.
    """
    reserve_mb = round(
        device.total_vram_mb * 0.08
    )

    reserve_mb = max(
        512,
        min(
            reserve_mb,
            1024,
        ),
    )

    free_mb = (
        reserve_mb
        + allocatable_mb
    )

    assert free_mb <= device.total_vram_mb

    device.free_vram_mb = free_mb
    device.used_vram_mb = (
        device.total_vram_mb
        - free_mb
    )


def test_default_conflict_policy_is_coexist(
) -> None:
    request = LaunchRequest(
        model_id="mdl_test",
    )

    assert (
        request.conflict_policy
        == ConflictPolicy.COEXIST
    )


def test_coexist_auto_prefers_idle_gpu_when_capacity_ties(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    primary = ordered[0]
    secondary = ordered[1]

    # Both GPUs expose exactly the same safe allocatable
    # capacity. In that case the idle GPU remains the
    # preferred tie-break.
    _set_live_allocatable(
        primary,
        4000,
    )

    _set_live_allocatable(
        secondary,
        4000,
    )

    resident = {
        "instance_id": "inst_resident",
        "status": "running",
        "model_path": (
            "/models/resident.gguf"
        ),
        "host_port": 8091,
        "gpu_devices": [
            primary.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
    )

    assert (
        plan.estimated_working_set_mb
        < 4000
    )

    assert plan.gpu_devices == [
        secondary.device_id
    ]

    assert (
        plan.conflicting_instance_ids
        == []
    )

    assert plan.host_port == 8092


# CAPACITY_AWARE_COEXIST_V2_3B1_TESTS


def test_best_fit_preserves_larger_contiguous_gpu_block(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    primary = ordered[0]
    secondary = ordered[1]

    # Both GPUs fit.
    #
    # Primary has more safe capacity, but secondary is the
    # tighter sufficient fit. Choosing secondary preserves
    # the larger contiguous block on primary.
    _set_live_allocatable(
        primary,
        4200,
    )

    _set_live_allocatable(
        secondary,
        3000,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_id":
            "mdl_other",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            primary.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    working_set = (
        plan.estimated_working_set_mb
    )

    assert working_set < 3000

    assert (
        3000 - working_set
        < 4200 - working_set
    )

    assert plan.gpu_devices == [
        secondary.device_id
    ]

    assert (
        plan.selected_gpus[
            0
        ].allocatable_vram_mb
        == 3000
    )

    assert (
        plan.conflicting_instance_ids
        == []
    )


def test_best_fit_can_pack_resident_gpu_when_it_is_tighter_fit(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    primary = ordered[0]
    secondary = ordered[1]

    # Both fit, but resident primary is tighter.
    _set_live_allocatable(
        primary,
        3000,
    )

    _set_live_allocatable(
        secondary,
        4200,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_id":
            "mdl_other",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            primary.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    working_set = (
        plan.estimated_working_set_mb
    )

    assert working_set < 3000

    assert (
        3000 - working_set
        < 4200 - working_set
    )

    assert plan.gpu_devices == [
        primary.device_id
    ]

    assert (
        plan.conflicting_instance_ids
        == ["inst_resident"]
    )


def test_best_fit_keeps_capacity_descending_when_no_gpu_fits(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    primary = ordered[0]
    secondary = ordered[1]

    _set_live_allocatable(
        primary,
        3500,
    )

    _set_live_allocatable(
        secondary,
        2500,
    )

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=12000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            gpu_mode="auto",
            execution_target="hybrid",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.estimated_working_set_mb
        > 3500
    )

    assert plan.gpu_devices == [
        primary.device_id,
        secondary.device_id,
    ]


def test_coexist_auto_uses_resident_gpu_when_idle_gpu_cannot_fit(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    primary = ordered[0]
    secondary = ordered[1]

    _set_live_allocatable(
        primary,
        3200,
    )

    _set_live_allocatable(
        secondary,
        1200,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_id":
            "mdl_other",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            primary.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.estimated_working_set_mb
        > 1200
    )

    assert (
        plan.estimated_working_set_mb
        < 3200
    )

    assert plan.gpu_devices == [
        primary.device_id
    ]

    assert (
        plan.selected_gpus[
            0
        ].allocatable_vram_mb
        == 3200
    )


def test_replace_policy_still_eviction_plans(
) -> None:
    gpu_inventory = inventory()

    primary = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )[0]

    resident = {
        "instance_id": "inst_resident",
        "status": "running",
        "model_path": (
            "/models/resident.gguf"
        ),
        "host_port": 8091,
        "gpu_devices": [
            primary.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.REPLACE
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
    )

    assert plan.gpu_devices == [
        primary.device_id
    ]

    assert (
        plan.conflicting_instance_ids
        == ["inst_resident"]
    )


def test_coexist_ignores_stopped_layout_under_best_fit(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    primary = ordered[0]
    secondary = ordered[1]

    # Stopped history must not reserve GPU capacity.
    #
    # Live resident primary is intentionally the tighter
    # sufficient fit.
    _set_live_allocatable(
        primary,
        3000,
    )

    _set_live_allocatable(
        secondary,
        4200,
    )

    old_matching_instance = {
        "instance_id":
            "inst_old_model",
        "status":
            "stopped",
        "model_path":
            "/models/model.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            primary.device_id
        ],
    }

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8092,
        "gpu_devices": [
            primary.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            old_matching_instance,
            resident,
        ],
    )

    assert (
        plan.estimated_working_set_mb
        < 3000
    )

    assert plan.gpu_devices == [
        primary.device_id
    ]

    assert plan.reusable_instance_id is None

    assert (
        plan.conflicting_instance_ids
        == ["inst_resident"]
    )



# EXECUTION_TARGET_V2_0B_TESTS


def test_default_execution_target_is_auto(
) -> None:
    request = LaunchRequest(
        model_id="mdl_test"
    )

    assert (
        request.execution_target
        == ExecutionTarget.AUTO
    )


def test_cpu_only_uses_cpu_runtime(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.CPU_ONLY
            ),
        ),
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert plan.runtime_id == "llamacpp-cpu"
    assert plan.gpu_devices == []
    assert plan.selected_gpus == []
    assert plan.tensor_split == []

    assert (
        plan.estimated_cpu_offload_mb
        == plan.estimated_working_set_mb
    )


def test_cpu_only_checks_available_ram(
) -> None:
    try:
        RegistryLaunchPlanner().plan(
            model=model(
                size_mb=30000,
            ),
            request=LaunchRequest(
                model_id="mdl_test",
                execution_target=(
                    ExecutionTarget.CPU_ONLY
                ),
            ),
            inventory=inventory(),
            runtime_instances=[],
            ram_available_mb=4096,
        )
    except Exception as error:
        assert (
            "system RAM reserve"
            in str(error)
        )
    else:
        raise AssertionError(
            "CPU-only launch ignored RAM capacity."
        )


def test_gpu_only_rejects_cpu_spill(
) -> None:
    try:
        RegistryLaunchPlanner().plan(
            model=model(
                size_mb=30000,
            ),
            request=LaunchRequest(
                model_id="mdl_test",
                execution_target=(
                    ExecutionTarget.GPU_ONLY
                ),
            ),
            inventory=inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
        )
    except Exception as error:
        assert (
            "GPU-only execution"
            in str(error)
        )
    else:
        raise AssertionError(
            "GPU-only launch accepted CPU spill."
        )


def test_hybrid_allows_cpu_spill(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=30000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.HYBRID
            ),
        ),
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.execution_mode
        == ExecutionMode.HYBRID_CPU_OFFLOAD
    )

    assert plan.runtime_id == "llamacpp-cuda"

    assert (
        plan.estimated_cpu_offload_mb
        > 0
    )


def test_cpu_only_does_not_reuse_cuda_instance(
) -> None:
    runtime_instance = {
        "instance_id": "inst_cuda_existing",
        "runtime_id": "llamacpp-cuda",
        "status": "running",
        "model_path": "/models/model.gguf",
        "host_port": 8091,
        "gpu_devices": [
            GPU_5060
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.CPU_ONLY
            ),
        ),
        inventory=inventory(),
        runtime_instances=[
            runtime_instance
        ],
        ram_available_mb=64000,
    )

    assert plan.reusable_instance_id is None
    assert plan.runtime_id == "llamacpp-cpu"



# LIVE_VRAM_V2_0C2_TESTS


def test_live_free_vram_limits_planner_capacity(
) -> None:
    value = inventory()

    for device in value.devices:
        if device.device_id == GPU_5060:
            device.free_vram_mb = 83
            device.used_vram_mb = (
                device.total_vram_mb - 83
            )

        if device.device_id == GPU_3050:
            device.free_vram_mb = 1128
            device.used_vram_mb = (
                device.total_vram_mb - 1128
            )

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=12000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.AUTO
            ),
        ),
        inventory=value,
        runtime_instances=[],
        ram_available_mb=64000,
    )

    # The 5060 has no safe allocatable VRAM.
    # The 3050 contributes only a tiny fraction of
    # this model's working set, so Smart AUTO should
    # leave both GPUs free and run CPU-only.
    assert plan.gpu_devices == []
    assert plan.tensor_split == []

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert (
        plan.estimated_cpu_offload_mb
        == plan.estimated_working_set_mb
    )

    assert (
        "available GPU contribution"
        in plan.reason
    )

def test_live_free_vram_can_force_auto_cpu_only(
) -> None:
    value = inventory()

    for device in value.devices:
        device.free_vram_mb = 64
        device.used_vram_mb = (
            device.total_vram_mb - 64
        )

    plan = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.AUTO
            ),
        ),
        inventory=value,
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert plan.gpu_devices == []
    assert plan.tensor_split == []

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert (
        plan.estimated_cpu_offload_mb
        == plan.estimated_working_set_mb
    )


def test_static_inventory_keeps_legacy_capacity_fallback(
) -> None:
    value = inventory()

    for device in value.devices:
        device.free_vram_mb = None
        device.used_vram_mb = None

    plan = RegistryLaunchPlanner().plan(
        model=model(),
        request=LaunchRequest(
            model_id="mdl_test",
        ),
        inventory=value,
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert plan.gpu_devices
    assert (
        plan.execution_mode
        != ExecutionMode.CPU_ONLY
    )



# SMART_AUTO_V2_1B_TESTS


def test_auto_keeps_hybrid_when_gpu_contribution_is_useful(
) -> None:
    value = inventory()

    for device in value.devices:
        if device.device_id == GPU_5060:
            device.free_vram_mb = 64
            device.used_vram_mb = (
                device.total_vram_mb - 64
            )

        if device.device_id == GPU_3050:
            device.free_vram_mb = 3500
            device.used_vram_mb = (
                device.total_vram_mb - 3500
            )

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=12000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.AUTO
            ),
        ),
        inventory=value,
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert plan.gpu_devices == [
        GPU_3050
    ]

    assert (
        plan.execution_mode
        == ExecutionMode.HYBRID_CPU_OFFLOAD
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )

    assert (
        plan.estimated_cpu_offload_mb
        > 0
    )


def test_explicit_hybrid_keeps_tiny_gpu_contribution(
) -> None:
    value = inventory()

    for device in value.devices:
        if device.device_id == GPU_3050:
            device.free_vram_mb = 1128
            device.used_vram_mb = (
                device.total_vram_mb - 1128
            )

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=12000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.HYBRID
            ),
            gpu_mode="single",
            gpu_device_ids=[
                GPU_3050
            ],
        ),
        inventory=value,
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert plan.gpu_devices == [
        GPU_3050
    ]

    assert (
        plan.execution_mode
        == ExecutionMode.HYBRID_CPU_OFFLOAD
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )


def test_smart_auto_cpu_fallback_preserves_healthy_residents(
) -> None:
    value = inventory()

    for device in value.devices:
        if device.device_id == GPU_5060:
            device.free_vram_mb = 64
            device.used_vram_mb = (
                device.total_vram_mb - 64
            )

        if device.device_id == GPU_3050:
            device.free_vram_mb = 1128
            device.used_vram_mb = (
                device.total_vram_mb - 1128
            )

    resident = {
        "instance_id": "inst_resident",
        "runtime_id": "llamacpp-cuda",
        "status": "running",
        "health": "healthy",
        "model_path": "/models/resident.gguf",
        "host_port": 8091,
        "gpu_devices": [
            GPU_3050
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=12000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.AUTO
            ),
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=value,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert plan.gpu_devices == []

    # CPU-only placement must not create a GPU
    # conflict with the healthy resident.
    assert (
        plan.conflicting_instance_ids
        == []
    )



# CONTRACT_AWARE_REUSE_V2_2A1_TESTS


def test_stopped_instance_reuse_requires_exact_execution_contract(
) -> None:
    planner = RegistryLaunchPlanner()

    item = model(
        size_mb=12000,
    )

    request = LaunchRequest(
        model_id=item.model_id,
        gpu_mode="multi",
        execution_target="auto",
        conflict_policy="coexist",
    )

    value = inventory()

    baseline = planner.plan(
        model=item,
        request=request,
        inventory=value,
        runtime_instances=[],
        ram_available_mb=64000,
    )

    expected_fit_target_mb = [
        allocation.reserved_vram_mb
        for allocation
        in baseline.selected_gpus
    ]

    legacy = {
        "instance_id": "inst_legacy_contract",
        "model_id": item.model_id,
        "runtime_id": baseline.runtime_id,
        "status": "stopped",
        "health": "unknown",
        "host_port": 8099,
        "gpu_devices": list(
            baseline.gpu_devices
        ),
        "tensor_split": list(
            baseline.tensor_split
        ),
        "context_size": (
            baseline.context_length
        ),

        # Pre-V2.2A instance:
        # no scheduler-derived fit margins.
        "fit_target_mb": [],
    }

    stale_plan = planner.plan(
        model=item,
        request=request,
        inventory=value,
        runtime_instances=[
            legacy
        ],
        ram_available_mb=64000,
    )

    assert (
        stale_plan.reusable_instance_id
        is None
    )

    matching = {
        **legacy,
        "fit_target_mb": (
            expected_fit_target_mb
        ),
    }

    matching_plan = planner.plan(
        model=item,
        request=request,
        inventory=value,
        runtime_instances=[
            matching
        ],
        ram_available_mb=64000,
    )

    assert (
        matching_plan.reusable_instance_id
        == "inst_legacy_contract"
    )

    # Positional GPU ordering is part of the execution
    # contract because CUDA indices, split shares, and
    # fit margins are aligned by index.
    wrong_order = {
        **matching,
        "gpu_devices": list(
            reversed(
                baseline.gpu_devices
            )
        ),
    }

    wrong_order_plan = planner.plan(
        model=item,
        request=request,
        inventory=value,
        runtime_instances=[
            wrong_order
        ],
        ram_available_mb=64000,
    )

    assert (
        wrong_order_plan.reusable_instance_id
        is None
    )


# ACTIVE_REUSE_AUTHORITY_V2_2E1_TESTS


def _e1_low_free_inventory() -> GPUInventory:
    value = inventory()

    for device in value.devices:
        device.free_vram_mb = 64
        device.used_vram_mb = (
            device.total_vram_mb - 64
        )

    return value


def _e1_active_hybrid_instance(
    *,
    instance_id: str = "inst_active_qwen",
    status: str = "running",
    context_size: int = 4096,
) -> dict:
    return {
        "instance_id": instance_id,
        "runtime_id": "llamacpp-cuda",
        "status": status,
        "health": (
            "healthy"
            if status == "running"
            else "unknown"
        ),
        "model_id": "mdl_test",
        "model_path": "/models/model.gguf",
        "model_name": "model.gguf",
        "host_port": 8099,
        "gpu_devices": [
            GPU_5060,
            GPU_3050,
        ],
        "tensor_split": [
            0.561996,
            0.438004,
        ],
        "context_size": context_size,
        "fit_target_mb": [
            655,
            492,
        ],
        "placement_authority":
            "mgai_explicit",
        "gpu_layers": 36,
        "offload_units": 41,
        "metadata": {
            "execution_mode":
                "hybrid_cpu_offload",
        },
    }


def test_active_reuse_owns_placement_before_live_vram_fallback(
) -> None:
    item = model(
        size_mb=12000,
        block_count=40,
    )

    plan = RegistryLaunchPlanner().plan(
        model=item,
        request=LaunchRequest(
            model_id=item.model_id,
            execution_target="auto",
            conflict_policy="coexist",
        ),
        inventory=_e1_low_free_inventory(),
        runtime_instances=[
            _e1_active_hybrid_instance()
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.reusable_instance_id
        == "inst_active_qwen"
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )

    assert (
        plan.execution_mode
        == ExecutionMode.
        HYBRID_CPU_OFFLOAD
    )

    assert plan.gpu_devices == [
        GPU_5060,
        GPU_3050,
    ]

    assert plan.tensor_split == [
        0.561996,
        0.438004,
    ]

    assert plan.host_port == 8099
    assert plan.gpu_layers == 36
    assert plan.offload_units == 41

    assert (
        plan.calibration_source
        == "active_reuse"
    )

    assert (
        "persisted llamacpp-cuda "
        "execution contract"
        in plan.reason
    )


def test_explicit_cpu_only_does_not_reuse_active_cuda(
) -> None:
    item = model(
        size_mb=12000,
        block_count=40,
    )

    plan = RegistryLaunchPlanner().plan(
        model=item,
        request=LaunchRequest(
            model_id=item.model_id,
            execution_target="cpu_only",
            conflict_policy="coexist",
        ),
        inventory=_e1_low_free_inventory(),
        runtime_instances=[
            _e1_active_hybrid_instance()
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.reusable_instance_id
        is None
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )


def test_active_match_wins_over_stopped_matching_ancestor(
) -> None:
    item = model(
        size_mb=12000,
        block_count=40,
    )

    stopped = (
        _e1_active_hybrid_instance(
            instance_id="inst_old_stopped",
            status="stopped",
        )
    )

    active = (
        _e1_active_hybrid_instance(
            instance_id="inst_current_active",
        )
    )

    plan = RegistryLaunchPlanner().plan(
        model=item,
        request=LaunchRequest(
            model_id=item.model_id,
            execution_target="auto",
            conflict_policy="coexist",
        ),
        inventory=_e1_low_free_inventory(),
        # Deliberately put stale stopped record FIRST.
        runtime_instances=[
            stopped,
            active,
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.reusable_instance_id
        == "inst_current_active"
    )


def test_active_context_mismatch_is_not_reused(
) -> None:
    item = model(
        size_mb=12000,
        block_count=40,
    )

    plan = RegistryLaunchPlanner().plan(
        model=item,
        request=LaunchRequest(
            model_id=item.model_id,
            execution_target="auto",
            context_length=8192,
            conflict_policy="coexist",
        ),
        inventory=_e1_low_free_inventory(),
        runtime_instances=[
            _e1_active_hybrid_instance(
                context_size=4096,
            )
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.reusable_instance_id
        is None
    )

    # With no compatible reuse and negligible free VRAM,
    # existing Smart AUTO behavior remains authoritative.
    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )


def test_no_active_match_preserves_smart_auto_cpu_fallback(
) -> None:
    item = model(
        size_mb=12000,
        block_count=40,
    )

    unrelated = {
        **_e1_active_hybrid_instance(),
        "instance_id": "inst_other_model",
        "model_id": "mdl_other",
        "model_path": "/models/other.gguf",
        "model_name": "other.gguf",
    }

    plan = RegistryLaunchPlanner().plan(
        model=item,
        request=LaunchRequest(
            model_id=item.model_id,
            execution_target="auto",
            conflict_policy="coexist",
        ),
        inventory=_e1_low_free_inventory(),
        runtime_instances=[
            unrelated
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.reusable_instance_id
        is None
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )


# OFFLOAD_GEOMETRY_V2_2E2_PLANNER_TESTS


def test_active_reuse_uses_persisted_empirical_offload_units(
) -> None:
    # Deliberately make registry metadata disagree with the
    # empirical runtime contract. Persisted runtime evidence
    # must win.
    item = model(
        size_mb=12000,
        block_count=99,
    )

    active = (
        _e1_active_hybrid_instance()
    )

    active["offload_units"] = 41

    plan = RegistryLaunchPlanner().plan(
        model=item,
        request=LaunchRequest(
            model_id=item.model_id,
            execution_target="auto",
            conflict_policy="coexist",
        ),
        inventory=_e1_low_free_inventory(),
        runtime_instances=[
            active
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.reusable_instance_id
        == "inst_active_qwen"
    )

    assert plan.gpu_layers == 36

    # NOT model.block_count + 1 == 100.
    assert plan.offload_units == 41



# POOL_PRESSURE_EVIDENCE_V2_3D1_TESTS


def test_pool_pressure_evidence_explains_best_fit_preservation(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    primary = ordered[0]
    secondary = ordered[1]

    _set_live_allocatable(
        primary,
        4200,
    )

    _set_live_allocatable(
        secondary,
        3000,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            primary.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            gpu_mode="auto",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    assert plan.gpu_devices == [
        secondary.device_id
    ]

    evidence = (
        plan.pool_pressure_evidence
    )

    assert evidence is not None

    working = (
        plan.estimated_working_set_mb
    )

    assert evidence.working_set_mb == working

    assert evidence.selected_gpu_ids == [
        secondary.device_id
    ]

    assert (
        evidence.largest_block_before_mb
        == 4200
    )

    assert (
        evidence.largest_block_after_mb
        == 4200
    )

    assert (
        evidence.selected_residual_mb
        == 3000 - working
    )

    assert (
        evidence.total_safe_allocatable_before_mb
        == 7200
    )

    assert (
        evidence.total_safe_allocatable_after_mb
        == 7200 - working
    )

    assert (
        evidence.fitting_gpu_count_before
        == 2
    )

    assert (
        evidence.fitting_gpu_count_after
        == 1
    )

    assert (
        evidence.largest_block_preserved
        is True
    )

    states = {
        item.device_id: item
        for item
        in evidence.gpu_states
    }

    assert (
        states[
            primary.device_id
        ].resident_count
        == 1
    )

    assert (
        states[
            secondary.device_id
        ].resident_count
        == 0
    )

    assert (
        states[
            secondary.device_id
        ].selected
        is True
    )


def test_pool_pressure_evidence_reports_resident_pack_pressure(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    primary = ordered[0]
    secondary = ordered[1]

    _set_live_allocatable(
        primary,
        3000,
    )

    _set_live_allocatable(
        secondary,
        4200,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            primary.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            gpu_mode="auto",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    assert plan.gpu_devices == [
        primary.device_id
    ]

    evidence = (
        plan.pool_pressure_evidence
    )

    assert evidence is not None

    states = {
        item.device_id: item
        for item
        in evidence.gpu_states
    }

    assert (
        states[
            primary.device_id
        ].resident_count
        == 1
    )

    assert (
        states[
            primary.device_id
        ].selected
        is True
    )

    assert (
        states[
            secondary.device_id
        ].projected_residual_mb
        == 4200
    )

    assert (
        evidence.largest_block_after_mb
        == 4200
    )

    assert (
        evidence.largest_block_preserved
        is True
    )


def test_pool_pressure_evidence_is_inactive_without_residents(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1024,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
        ),
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.pool_pressure_evidence
        is None
    )

    # D1 is observational and must not expand C's placement
    # activation scope on an empty pool.
    assert plan.gpu_devices == [
        GPU_5060
    ]



# GOAL_AWARE_RESIDENT_PRESSURE_V2_3D2_TESTS


def test_throughput_prefers_idle_gpu_over_tighter_resident_fit(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    resident_gpu = ordered[0]
    idle_gpu = ordered[1]

    # Both GPUs fit. Under C/BALANCED the resident GPU is the
    # tighter fit and would win. THROUGHPUT must instead use
    # the idle accelerator.
    _set_live_allocatable(
        resident_gpu,
        3000,
    )

    _set_live_allocatable(
        idle_gpu,
        4200,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_id":
            "mdl_other",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            resident_gpu.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            goal="throughput",
            gpu_mode="auto",
            context_length=2048,
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.estimated_working_set_mb
        < 3000
    )

    assert plan.gpu_devices == [
        idle_gpu.device_id
    ]

    evidence = (
        plan.pool_pressure_evidence
    )

    assert evidence is not None

    assert evidence.policy == (
        "throughput_idle_first"
    )

    states = {
        item.device_id: item
        for item
        in evidence.gpu_states
    }

    assert (
        states[
            resident_gpu.device_id
        ].resident_count
        == 1
    )

    assert (
        states[
            idle_gpu.device_id
        ].resident_count
        == 0
    )

    assert (
        states[
            idle_gpu.device_id
        ].selected
        is True
    )


def test_balanced_keeps_fragmentation_first_resident_fit(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    resident_gpu = ordered[0]
    idle_gpu = ordered[1]

    _set_live_allocatable(
        resident_gpu,
        3000,
    )

    _set_live_allocatable(
        idle_gpu,
        4200,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_id":
            "mdl_other",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            resident_gpu.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            goal="balanced",
            gpu_mode="auto",
            context_length=2048,
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    assert plan.gpu_devices == [
        resident_gpu.device_id
    ]

    evidence = (
        plan.pool_pressure_evidence
    )

    assert evidence is not None

    assert evidence.policy == (
        "fragmentation_aware_best_fit"
    )


def test_capacity_keeps_fragmentation_first_resident_fit(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    resident_gpu = ordered[0]
    idle_gpu = ordered[1]

    _set_live_allocatable(
        resident_gpu,
        3000,
    )

    _set_live_allocatable(
        idle_gpu,
        4200,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_id":
            "mdl_other",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            resident_gpu.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            goal="capacity",
            gpu_mode="auto",
            # Fix context so this test isolates placement goal
            # instead of CAPACITY's larger default context.
            context_length=2048,
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    assert plan.gpu_devices == [
        resident_gpu.device_id
    ]

    evidence = (
        plan.pool_pressure_evidence
    )

    assert evidence is not None

    assert evidence.policy == (
        "fragmentation_aware_best_fit"
    )


def test_throughput_uses_resident_gpu_when_idle_cannot_fit(
) -> None:
    gpu_inventory = inventory()

    ordered = sorted(
        gpu_inventory.devices,
        key=lambda device: (
            device.performance_score,
            device.total_vram_mb,
        ),
        reverse=True,
    )

    resident_gpu = ordered[0]
    idle_gpu = ordered[1]

    _set_live_allocatable(
        resident_gpu,
        3200,
    )

    _set_live_allocatable(
        idle_gpu,
        1200,
    )

    resident = {
        "instance_id":
            "inst_resident",
        "runtime_id":
            "llamacpp-cuda",
        "status":
            "running",
        "health":
            "healthy",
        "model_id":
            "mdl_other",
        "model_path":
            "/models/resident.gguf",
        "host_port":
            8091,
        "gpu_devices": [
            resident_gpu.device_id
        ],
    }

    plan = RegistryLaunchPlanner().plan(
        model=model(
            size_mb=1000,
        ),
        request=LaunchRequest(
            model_id="mdl_test",
            goal="throughput",
            gpu_mode="auto",
            context_length=2048,
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        inventory=gpu_inventory,
        runtime_instances=[
            resident
        ],
        ram_available_mb=64000,
    )

    assert (
        plan.estimated_working_set_mb
        > 1200
    )

    assert (
        plan.estimated_working_set_mb
        < 3200
    )

    assert plan.gpu_devices == [
        resident_gpu.device_id
    ]

    assert (
        plan.conflicting_instance_ids
        == ["inst_resident"]
    )
