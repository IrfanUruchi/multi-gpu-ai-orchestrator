from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import backend.launch.inventory as inventory_module


def test_static_inventory_is_enriched_with_live_vram(
    tmp_path,
    monkeypatch,
) -> None:
    target = tmp_path / "gpu_inventory.json"

    target.write_text(
        json.dumps(
            {
                "version": 1,
                "devices": [
                    {
                        "device_id": "GPU-test",
                        "name": "Old name",
                        "total_vram_mb": 8192,
                        "performance_score": 1.9,
                        "vendor": "nvidia",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    gpu = SimpleNamespace(
        id="GPU-test",
        uuid="GPU-test",
        name="Live GPU",
        vendor="nvidia",
        vram_total_mb=8192,
        vram_used_mb=7000,
        vram_free_mb=1192,
    )

    snapshot = SimpleNamespace(
        generated_at=datetime.now(
            timezone.utc
        ),
        gpus=[gpu],
    )

    monkeypatch.setattr(
        inventory_module,
        "detect_hardware",
        lambda: snapshot,
    )

    result = (
        inventory_module.load_gpu_inventory(
            target
        )
    )

    device = result.devices[0]

    assert device.name == "Live GPU"
    assert device.total_vram_mb == 8192
    assert device.used_vram_mb == 7000
    assert device.free_vram_mb == 1192

    # Persisted planner score remains authoritative.
    assert device.performance_score == 1.9


def test_missing_live_telemetry_keeps_static_inventory(
    tmp_path,
    monkeypatch,
) -> None:
    target = tmp_path / "gpu_inventory.json"

    target.write_text(
        json.dumps(
            {
                "version": 1,
                "devices": [
                    {
                        "device_id": "GPU-test",
                        "name": "Static GPU",
                        "total_vram_mb": 8192,
                        "performance_score": 1.5,
                        "vendor": "nvidia",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    snapshot = SimpleNamespace(
        generated_at=datetime.now(
            timezone.utc
        ),
        gpus=[],
    )

    monkeypatch.setattr(
        inventory_module,
        "detect_hardware",
        lambda: snapshot,
    )

    result = (
        inventory_module.load_gpu_inventory(
            target
        )
    )

    device = result.devices[0]

    assert device.total_vram_mb == 8192
    assert device.free_vram_mb is None
    assert device.used_vram_mb is None
    assert device.performance_score == 1.5
