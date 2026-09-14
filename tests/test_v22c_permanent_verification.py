from backend.launch.calibration import (
    classify_permanent_vram,
)
from backend.launch.models import (
    PlacementVerificationStatus,
)


HARD = {
    "gpu-5060": 652,
    "gpu-3050": 512,
}

OPERATIONAL = {
    "gpu-5060": 780,
    "gpu-3050": 640,
}


def test_operational_safe_when_full_cushion_met() -> None:
    result = classify_permanent_vram(
        free_vram_mb={
            "gpu-5060": 900,
            "gpu-3050": 800,
        },
        hard_targets_mb=HARD,
        operational_targets_mb=
            OPERATIONAL,
    )

    assert result == (
        PlacementVerificationStatus.
        OPERATIONAL_SAFE
    )


def test_eagle_fixture_is_hard_safe() -> None:
    result = classify_permanent_vram(
        free_vram_mb={
            "gpu-5060": 762,
            "gpu-3050": 627,
        },
        hard_targets_mb=HARD,
        operational_targets_mb=
            OPERATIONAL,
    )

    assert result == (
        PlacementVerificationStatus.
        HARD_SAFE
    )


def test_below_any_hard_reserve_is_unsafe() -> None:
    result = classify_permanent_vram(
        free_vram_mb={
            "gpu-5060": 651,
            "gpu-3050": 900,
        },
        hard_targets_mb=HARD,
        operational_targets_mb=
            OPERATIONAL,
    )

    assert result == (
        PlacementVerificationStatus.
        UNSAFE
    )
