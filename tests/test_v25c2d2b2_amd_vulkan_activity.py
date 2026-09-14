from __future__ import annotations

import pytest

from backend.runtime_binding.amd_vulkan_activity import (
    AMD_ACTIVITY_METHOD,
    AMD_ACTIVITY_METRIC,
    derive_amd_vulkan_physical_activity_evidence,
)
from backend.runtime_binding.drm_fdinfo_activity import (
    DrmPhysicalDeviceActivityDelta,
    DrmProcessActivityWindow,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)


WINDOW = "amd-inference-window"


def _access(
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id="amd-pci-0000:03:00.0",
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="resolved",
        candidate_device_paths=[
            "/dev/dri/renderD128",
        ],
        container_device_paths=[
            "/dev/dri/renderD128",
        ],
    )


def _device(
    *,
    driver: str = "amdgpu",
    pci_bus_id: str = "0000:03:00.0",
    delta: int = 50,
    errors: tuple[str, ...] = (),
) -> DrmPhysicalDeviceActivityDelta:
    return DrmPhysicalDeviceActivityDelta(
        driver=driver,
        pci_bus_id=pci_bus_id,
        matched_client_ids=(
            17,
        ),
        engine_busy_delta_ns=(
            (
                "gfx",
                delta,
            ),
        ) if delta > 0 else (),
        errors=errors,
    )


def _window(
    *,
    devices: tuple[
        DrmPhysicalDeviceActivityDelta,
        ...,
    ] = (),
    errors: tuple[str, ...] = (),
) -> DrmProcessActivityWindow:
    return DrmProcessActivityWindow(
        pid=1234,
        devices=devices,
        errors=errors,
    )


def test_positive_amdgpu_process_delta_proves_physical_activity(
) -> None:
    evidence = (
        derive_amd_vulkan_physical_activity_evidence(
            access=_access(),
            window=_window(
                devices=(
                    _device(
                        delta=75,
                    ),
                ),
            ),
            window_id=WINDOW,
        )
    )

    assert evidence.status == "proven"
    assert evidence.vendor == "amd"
    assert evidence.pci_bus_id == "0000:03:00.0"
    assert (
        evidence.container_device_path
        == "/dev/dri/renderD128"
    )
    assert evidence.window_id == WINDOW
    assert evidence.method == AMD_ACTIVITY_METHOD
    assert evidence.metric_name == AMD_ACTIVITY_METRIC
    assert evidence.sample_count == 2
    assert "total_busy_delta_ns=75" in (
        evidence.raw_summary
    )


def test_zero_delta_is_not_proven(
) -> None:
    evidence = (
        derive_amd_vulkan_physical_activity_evidence(
            access=_access(),
            window=_window(
                devices=(
                    _device(
                        delta=0,
                    ),
                ),
            ),
            window_id=WINDOW,
        )
    )

    assert evidence.status == "not_proven"
    assert evidence.reason is not None


def test_counter_regression_is_not_proven(
) -> None:
    evidence = (
        derive_amd_vulkan_physical_activity_evidence(
            access=_access(),
            window=_window(
                devices=(
                    _device(
                        delta=0,
                        errors=(
                            "counter regressed",
                        ),
                    ),
                ),
            ),
            window_id=WINDOW,
        )
    )

    assert evidence.status == "not_proven"
    assert "counter regressed" in (
        evidence.raw_summary
    )


def test_missing_matching_amdgpu_device_is_not_proven(
) -> None:
    evidence = (
        derive_amd_vulkan_physical_activity_evidence(
            access=_access(),
            window=_window(),
            window_id=WINDOW,
        )
    )

    assert evidence.status == "not_proven"


def test_other_driver_on_same_pci_is_not_accepted(
) -> None:
    evidence = (
        derive_amd_vulkan_physical_activity_evidence(
            access=_access(),
            window=_window(
                devices=(
                    _device(
                        driver="i915",
                        delta=1000,
                    ),
                ),
            ),
            window_id=WINDOW,
        )
    )

    assert evidence.status == "not_proven"


def test_other_pci_device_activity_is_not_accepted(
) -> None:
    evidence = (
        derive_amd_vulkan_physical_activity_evidence(
            access=_access(),
            window=_window(
                devices=(
                    _device(
                        pci_bus_id="0000:04:00.0",
                        delta=1000,
                    ),
                ),
            ),
            window_id=WINDOW,
        )
    )

    assert evidence.status == "not_proven"


def test_invalid_fdinfo_window_fails_closed(
) -> None:
    evidence = (
        derive_amd_vulkan_physical_activity_evidence(
            access=_access(),
            window=_window(
                errors=(
                    "before: fd 7 unreadable",
                ),
            ),
            window_id=WINDOW,
        )
    )

    assert evidence.status == "not_proven"
    assert evidence.sample_count == 0
    assert "fd 7 unreadable" in (
        evidence.raw_summary
    )


def test_non_amd_physical_access_is_rejected(
) -> None:
    access = _access().model_copy(
        update={
            "vendor": "intel",
        }
    )

    with pytest.raises(
        ValueError,
        match="physical AMD",
    ):
        derive_amd_vulkan_physical_activity_evidence(
            access=access,
            window=_window(),
            window_id=WINDOW,
        )


def test_unresolved_physical_access_is_rejected(
) -> None:
    access = PhysicalDeviceAccessEvidence(
        physical_device_id="amd-pci-0000:03:00.0",
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="unavailable",
        reason="No render node.",
    )

    with pytest.raises(
        ValueError,
        match="resolved physical device access",
    ):
        derive_amd_vulkan_physical_activity_evidence(
            access=access,
            window=_window(),
            window_id=WINDOW,
        )


def test_empty_window_id_is_rejected(
) -> None:
    with pytest.raises(
        ValueError,
        match="non-empty inference window ID",
    ):
        derive_amd_vulkan_physical_activity_evidence(
            access=_access(),
            window=_window(),
            window_id=" ",
        )
