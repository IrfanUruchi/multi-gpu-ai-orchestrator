from __future__ import annotations

import json

from datetime import (
    datetime,
    timezone,
)
from pathlib import Path
from types import SimpleNamespace

import pytest

import backend.launch.inventory as inventory_module

from backend.launch.inventory import (
    GPUInventoryError,
    load_gpu_inventory,
)


GPU_A = "GPU-R6B1-A"
GPU_B = "GPU-R6B1-B"


def fake_gpu(
    *,
    device_id: str,
    name: str,
    total_mb: int,
    used_mb: int,
    free_mb: int,
    provider_index: int,
):
    return SimpleNamespace(
        id=device_id,
        uuid=device_id,
        vendor="nvidia",
        name=name,
        vram_total_mb=total_mb,
        vram_used_mb=used_mb,
        vram_free_mb=free_mb,
        provider_index=provider_index,
        cuda_compute_capability="9.9",
        pcie_bus_id=(
            f"00000000:0{provider_index}:00.0"
        ),
        pcie_generation_max=4,
        pcie_width_max=16,
    )


def fake_snapshot():
    return SimpleNamespace(
        generated_at=datetime.now(
            timezone.utc
        ),
        gpus=[
            fake_gpu(
                device_id=GPU_A,
                name="Fresh GPU A",
                total_mb=8192,
                used_mb=1024,
                free_mb=7168,
                provider_index=0,
            ),
            fake_gpu(
                device_id=GPU_B,
                name="Fresh GPU B",
                total_mb=6144,
                used_mb=512,
                free_mb=5632,
                provider_index=1,
            ),
        ],
    )


def test_missing_inventory_bootstraps_from_live_hardware(
    tmp_path: Path,
    monkeypatch,
) -> None:
    target = (
        tmp_path
        / "fresh"
        / "gpu_inventory.json"
    )

    assert not target.exists()

    monkeypatch.setattr(
        inventory_module,
        "detect_hardware",
        fake_snapshot,
    )

    value = load_gpu_inventory(
        target
    )

    assert target.exists()

    assert [
        item.device_id
        for item in value.devices
    ] == [
        GPU_A,
        GPU_B,
    ]

    assert all(
        item.performance_score == 1.0
        for item in value.devices
    )

    assert (
        value.devices[0].free_vram_mb
        == 7168
    )

    payload = json.loads(
        target.read_text(
            encoding="utf-8"
        )
    )

    assert [
        item["device_id"]
        for item in payload["devices"]
    ] == [
        GPU_A,
        GPU_B,
    ]

    assert [
        item["performance_score"]
        for item in payload["devices"]
    ] == [
        1.0,
        1.0,
    ]


def test_bootstrap_is_persistent_not_recreated(
    tmp_path: Path,
    monkeypatch,
) -> None:
    target = (
        tmp_path
        / "gpu_inventory.json"
    )

    monkeypatch.setattr(
        inventory_module,
        "detect_hardware",
        fake_snapshot,
    )

    first = load_gpu_inventory(
        target
    )

    payload = json.loads(
        target.read_text(
            encoding="utf-8"
        )
    )

    payload["devices"][0][
        "performance_score"
    ] = 3.25

    target.write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    second = load_gpu_inventory(
        target
    )

    assert (
        first.devices[0].
        performance_score
        == 1.0
    )

    # Existing persisted planner metadata wins.
    assert (
        second.devices[0].
        performance_score
        == 3.25
    )

    # Live telemetry is still overlaid.
    assert (
        second.devices[0].
        free_vram_mb
        == 7168
    )


def test_missing_inventory_detection_failure_is_actionable(
    tmp_path: Path,
    monkeypatch,
) -> None:
    target = (
        tmp_path
        / "gpu_inventory.json"
    )

    def fail_detection():
        raise RuntimeError(
            "synthetic detection failure"
        )

    monkeypatch.setattr(
        inventory_module,
        "detect_hardware",
        fail_detection,
    )

    with pytest.raises(
        GPUInventoryError,
        match=(
            "live hardware detection failed"
        ),
    ):
        load_gpu_inventory(
            target
        )

    assert not target.exists()


def test_missing_inventory_with_no_gpus_persists_empty_inventory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    target = (
        tmp_path
        / "gpu_inventory.json"
    )

    monkeypatch.setattr(
        inventory_module,
        "detect_hardware",
        lambda: SimpleNamespace(
            generated_at=datetime.now(
                timezone.utc
            ),
            gpus=[],
        ),
    )

    first = load_gpu_inventory(
        target
    )

    assert target.exists()
    assert first.devices == []

    payload = json.loads(
        target.read_text(
            encoding="utf-8"
        )
    )

    assert payload["devices"] == []

    # A persisted empty inventory remains valid on subsequent
    # loads. It is hardware truth, not an inventory failure.
    second = load_gpu_inventory(
        target
    )

    assert second.devices == []
