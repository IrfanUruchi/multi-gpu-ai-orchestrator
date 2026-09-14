from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

from backend.launch.calibration_cache import (
    PlacementCalibrationCache,
    calibration_fingerprint,
)


def make_plan(
    *,
    context_length: int = 4096,
    gpu_devices: list[str] | None = None,
):
    return SimpleNamespace(
        model_id="mdl_qwen",
        model_path="/models/Qwen3-14B-Q6_K.gguf",
        model_file="Qwen3-14B-Q6_K.gguf",
        estimated_model_mb=11561,
        runtime_id="llamacpp-cuda",
        gpu_devices=(
            gpu_devices
            or [
                "gpu-5060",
                "gpu-3050",
            ]
        ),
        context_length=context_length,
    )


def test_cache_round_trip(
    tmp_path: Path,
) -> None:
    cache = PlacementCalibrationCache(
        root=tmp_path,
    )

    plan = make_plan()

    fingerprint = cache.save(
        plan,
        image_id="sha256:runtime-a",
        gpu_layers=36,
        tensor_split=[
            0.567808,
            0.432192,
        ],
        offload_units=41,
        free_vram_mb={
            "gpu-5060": 994,
            "gpu-3050": 880,
        },
        target_free_vram_mb={
            "gpu-5060": 780,
            "gpu-3050": 640,
        },
    )

    restored = cache.restore(
        plan,
        image_id="sha256:runtime-a",
    )

    assert restored is not None
    assert restored[
        "fingerprint"
    ] == fingerprint

    profile = restored[
        "profile"
    ]

    assert profile[
        "gpu_layers"
    ] == 36

    assert profile[
        "offload_units"
    ] == 41

    assert profile[
        "tensor_split"
    ] == [
        0.567808,
        0.432192,
    ]


def test_cache_invalidates_on_context_change(
    tmp_path: Path,
) -> None:
    cache = PlacementCalibrationCache(
        root=tmp_path,
    )

    original = make_plan(
        context_length=4096,
    )

    cache.save(
        original,
        image_id="sha256:runtime-a",
        gpu_layers=36,
        tensor_split=[0.56, 0.44],
        offload_units=41,
        free_vram_mb={},
        target_free_vram_mb={},
    )

    changed = make_plan(
        context_length=8192,
    )

    assert cache.restore(
        changed,
        image_id="sha256:runtime-a",
    ) is None


def test_cache_invalidates_on_runtime_image_change(
    tmp_path: Path,
) -> None:
    cache = PlacementCalibrationCache(
        root=tmp_path,
    )

    plan = make_plan()

    cache.save(
        plan,
        image_id="sha256:runtime-a",
        gpu_layers=36,
        tensor_split=[0.56, 0.44],
        offload_units=41,
        free_vram_mb={},
        target_free_vram_mb={},
    )

    assert cache.restore(
        plan,
        image_id="sha256:runtime-b",
    ) is None


def test_cache_invalidates_on_gpu_order_change(
    tmp_path: Path,
) -> None:
    cache = PlacementCalibrationCache(
        root=tmp_path,
    )

    original = make_plan()

    cache.save(
        original,
        image_id="sha256:runtime-a",
        gpu_layers=36,
        tensor_split=[0.56, 0.44],
        offload_units=41,
        free_vram_mb={},
        target_free_vram_mb={},
    )

    reversed_plan = make_plan(
        gpu_devices=[
            "gpu-3050",
            "gpu-5060",
        ]
    )

    assert cache.restore(
        reversed_plan,
        image_id="sha256:runtime-a",
    ) is None


def test_fingerprint_is_stable() -> None:
    plan = make_plan()

    assert (
        calibration_fingerprint(
            plan,
            image_id="sha256:runtime-a",
        )
        == calibration_fingerprint(
            plan,
            image_id="sha256:runtime-a",
        )
    )
