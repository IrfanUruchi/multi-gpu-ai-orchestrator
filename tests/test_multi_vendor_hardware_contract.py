from __future__ import annotations

from datetime import datetime, timezone


import pytest
from pydantic import ValidationError


from backend.hardware.detector import (
    _aggregate_provider_results,
)
from backend.hardware.providers.base import (
    GpuProviderDetection,
)
from backend.schemas.hardware import (
    GpuDevice,
    HardwareSnapshot,
    SystemInfo,
)


# MULTI_VENDOR_HARDWARE_V2_4D3A_TESTS


def system() -> SystemInfo:
    return SystemInfo(
        hostname="test-host",
        operating_system="Linux",
        kernel="test-kernel",
        architecture="x86_64",
        cpu_model="Test CPU",
        physical_cpu_cores=4,
        logical_cpu_cores=8,
        ram_total_mb=32768,
        ram_available_mb=24000,
        is_wsl=False,
        wsl_distribution=None,
    )


def gpu(
    device_id: str,
    *,
    vendor: str,
    index: int = 0,
) -> GpuDevice:
    return GpuDevice(
        id=device_id,
        provider_index=index,
        vendor=vendor,
        name=(
            f"{vendor} test GPU"
        ),
    )


def test_hardware_schema_accepts_supported_physical_vendors(
) -> None:
    values = [
        GpuDevice(
            id=f"{vendor}-gpu",
            provider_index=0,
            vendor=vendor,
            name=f"{vendor} GPU",
        )
        for vendor
        in (
            "nvidia",
            "amd",
            "intel",
            "apple",
        )
    ]

    assert [
        value.vendor
        for value
        in values
    ] == [
        "nvidia",
        "amd",
        "intel",
        "apple",
    ]


def test_hardware_schema_rejects_unknown_vendor(
) -> None:
    with pytest.raises(
        ValidationError,
    ):
        GpuDevice(
            id="unknown-gpu",
            provider_index=0,
            vendor="warp-drive",
            name="Unknown GPU",
        )


def test_non_nvidia_device_does_not_require_cuda_metrics(
) -> None:
    amd = GpuDevice(
        id="amd-gpu",
        provider_index=0,
        vendor="amd",
        name="AMD GPU",
    )

    intel = GpuDevice(
        id="intel-gpu",
        provider_index=0,
        vendor="intel",
        name="Intel GPU",
    )

    assert (
        amd.cuda_compute_capability
        is None
    )

    assert (
        intel.cuda_compute_capability
        is None
    )

    assert amd.vram_total_mb is None
    assert intel.temperature_c is None


def test_aggregator_preserves_multi_vendor_provider_order(
) -> None:
    snapshot = (
        _aggregate_provider_results(
            system=system(),
            results=(
                GpuProviderDetection(
                    vendor="nvidia",
                    devices=(
                        gpu(
                            "GPU-NVIDIA",
                            vendor="nvidia",
                            index=0,
                        ),
                    ),
                    driver_version="610.88",
                ),
                GpuProviderDetection(
                    vendor="amd",
                    devices=(
                        gpu(
                            "GPU-AMD",
                            vendor="amd",
                            index=0,
                        ),
                    ),
                ),
                GpuProviderDetection(
                    vendor="intel",
                    devices=(
                        gpu(
                            "GPU-INTEL",
                            vendor="intel",
                            index=0,
                        ),
                    ),
                ),
            ),
        )
    )

    assert isinstance(
        snapshot,
        HardwareSnapshot,
    )

    assert [
        item.id
        for item
        in snapshot.gpus
    ] == [
        "GPU-NVIDIA",
        "GPU-AMD",
        "GPU-INTEL",
    ]

    assert [
        item.vendor
        for item
        in snapshot.gpus
    ] == [
        "nvidia",
        "amd",
        "intel",
    ]

    assert (
        snapshot.
        nvidia_driver_version
        == "610.88"
    )


def test_aggregator_rejects_provider_vendor_mismatch(
) -> None:
    snapshot = (
        _aggregate_provider_results(
            system=system(),
            results=(
                GpuProviderDetection(
                    vendor="amd",
                    devices=(
                        gpu(
                            "BAD",
                            vendor="intel",
                        ),
                    ),
                ),
            ),
        )
    )

    assert snapshot.gpus == []

    assert any(
        "emitted device 'BAD'"
        in warning
        for warning
        in snapshot.warnings
    )


def test_aggregator_drops_ambiguous_duplicate_physical_id(
) -> None:
    snapshot = (
        _aggregate_provider_results(
            system=system(),
            results=(
                GpuProviderDetection(
                    vendor="amd",
                    devices=(
                        gpu(
                            "SAME-ID",
                            vendor="amd",
                        ),
                    ),
                ),
                GpuProviderDetection(
                    vendor="intel",
                    devices=(
                        gpu(
                            "SAME-ID",
                            vendor="intel",
                        ),
                    ),
                ),
            ),
        )
    )

    assert len(
        snapshot.gpus
    ) == 1

    assert (
        snapshot.gpus[0].vendor
        == "amd"
    )

    assert any(
        "Duplicate physical GPU ID"
        in warning
        for warning
        in snapshot.warnings
    )
