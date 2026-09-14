from __future__ import annotations

# CAPABILITY_INTELLIGENCE_V2_4A1_TESTS

from datetime import (
    datetime,
    timezone,
)
from types import SimpleNamespace

import backend.launch.inventory as inventory_module
from backend.launch.models import (
    GPUDevice,
    GPUInventory,
)


def live_gpu(
    *,
    device_id: str,
    provider_index: int,
    name: str,
    total: int,
    used: int,
    free: int,
    capability: str,
    bus: str,
    generation_max: int,
    width_max: int,
):
    return SimpleNamespace(
        id=device_id,
        provider_index=provider_index,
        vendor="nvidia",
        name=name,
        uuid=device_id,
        vram_total_mb=total,
        vram_used_mb=used,
        vram_free_mb=free,
        cuda_compute_capability=(
            capability
        ),
        pcie_bus_id=bus,
        pcie_generation_max=(
            generation_max
        ),
        pcie_width_max=width_max,
    )


def test_live_inventory_overlays_stable_hardware_facts_without_losing_score(
    monkeypatch,
) -> None:
    existing_id = (
        "GPU-existing"
    )

    new_id = (
        "GPU-new"
    )

    snapshot = SimpleNamespace(
        generated_at=datetime.now(
            timezone.utc
        ),
        gpus=[
            live_gpu(
                device_id=existing_id,
                provider_index=0,
                name="RTX Existing Live",
                total=8192,
                used=1000,
                free=7192,
                capability="12.0",
                bus="00000000:01:00.0",
                generation_max=5,
                width_max=8,
            ),
            live_gpu(
                device_id=new_id,
                provider_index=1,
                name="RTX New Live",
                total=6144,
                used=700,
                free=5444,
                capability="8.6",
                bus="00000000:04:00.0",
                generation_max=4,
                width_max=16,
            ),
        ],
    )

    monkeypatch.setattr(
        inventory_module,
        "detect_hardware",
        lambda: snapshot,
    )

    persisted = GPUInventory(
        devices=[
            GPUDevice(
                device_id=existing_id,
                name="Persisted name",
                total_vram_mb=8192,
                used_vram_mb=None,
                free_vram_mb=None,
                performance_score=1.9,
                vendor="nvidia",
            )
        ]
    )

    merged = (
        inventory_module.
        _with_live_telemetry(
            persisted
        )
    )

    by_id = {
        item.device_id: item
        for item in merged.devices
    }

    existing = by_id[
        existing_id
    ]

    assert (
        existing.performance_score
        == 1.9
    )

    assert (
        existing.provider_index
        == 0
    )
    assert (
        existing.uuid
        == existing_id
    )
    assert (
        existing.cuda_compute_capability
        == "12.0"
    )
    assert (
        existing.pcie_bus_id
        == "00000000:01:00.0"
    )
    assert (
        existing.pcie_generation_max
        == 5
    )
    assert (
        existing.pcie_width_max
        == 8
    )

    new = by_id[
        new_id
    ]

    # Existing V2.x behavior for a newly
    # discovered GPU stays unchanged.
    assert (
        new.performance_score
        == 1.0
    )

    assert (
        new.provider_index
        == 1
    )
    assert new.uuid == new_id
    assert (
        new.cuda_compute_capability
        == "8.6"
    )
    assert (
        new.pcie_width_max
        == 16
    )

    # Live policy metrics deliberately stay
    # outside GPUDevice in A1.
    assert (
        "temperature_c"
        not in GPUDevice.model_fields
    )
    assert (
        "power_draw_w"
        not in GPUDevice.model_fields
    )
    assert (
        "gpu_utilization_percent"
        not in GPUDevice.model_fields
    )
