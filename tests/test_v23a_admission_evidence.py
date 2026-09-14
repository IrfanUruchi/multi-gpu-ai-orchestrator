from __future__ import annotations

import asyncio
from types import SimpleNamespace

from backend.launch.models import (
    ExecutionMode,
    GPUDevice,
    GPUInventory,
    LaunchPlan,
    LaunchRequest,
)
from backend.launch.service import (
    PlannerLaunchService,
)


# V2_3A4_INTEGRATION_TESTS


class FakeRegistry:
    def require_model(
        self,
        model_id: str,
    ):
        return object()


class FakeRuntimeAPI:
    async def list_instances(
        self,
    ):
        return []


class FakePlanner:
    def plan(
        self,
        *,
        model,
        request,
        inventory,
        runtime_instances,
        ram_available_mb,
    ):
        return LaunchPlan.model_construct(
            model_id=request.model_id,
            gpu_devices=[],
            reusable_instance_id=None,
            execution_mode=(
                ExecutionMode.CPU_ONLY
            ),
        )


def test_service_attaches_admission_evidence(
    monkeypatch,
) -> None:
    inventory = GPUInventory(
        devices=[
            GPUDevice(
                device_id="GPU-A",
                name="GPU A",
                total_vram_mb=8192,
                used_vram_mb=2048,
                free_vram_mb=6144,
            )
        ]
    )

    monkeypatch.setattr(
        "backend.launch.service.load_gpu_inventory",
        lambda: inventory,
    )

    monkeypatch.setattr(
        "backend.launch.service.detect_system",
        lambda: SimpleNamespace(
            ram_available_mb=48000
        ),
    )

    service = PlannerLaunchService(
        registry=FakeRegistry(),
        planner=FakePlanner(),
        runtime_api=FakeRuntimeAPI(),
        runtime_packs=object(),
        calibrator=object(),
    )

    plan = asyncio.run(
        service.plan(
            LaunchRequest(
                model_id="mdl_test",
                execution_target="cpu_only",
            )
        )
    )

    assert (
        plan.admission_evidence
        is not None
    )

    evidence = plan.admission_evidence

    assert (
        evidence.live_free_vram_mb
        == {
            "GPU-A": 6144,
        }
    )

    assert (
        evidence.live_used_vram_mb
        == {
            "GPU-A": 2048,
        }
    )

    assert (
        evidence.ram_available_mb
        == 48000
    )

    assert (
        evidence.selected_gpu_ids
        == []
    )
