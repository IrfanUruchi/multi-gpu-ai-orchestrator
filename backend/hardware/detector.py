from __future__ import annotations

from collections.abc import Callable
from datetime import datetime, timezone


from backend.hardware.providers.base import (
    GpuProviderDetection,
)
from backend.hardware.providers.nvidia import (
    detect_nvidia_gpus,
)
from backend.hardware.providers.linux_drm import (
    detect_amd_linux_gpus,
    detect_intel_linux_gpus,
)
from backend.hardware.providers.wsl_windows import (
    detect_amd_wsl_gpus,
    detect_intel_wsl_gpus,
)
from backend.hardware.providers.system import (
    detect_system,
)
from backend.schemas.hardware import (
    GpuDevice,
    HardwareSnapshot,
    SystemInfo,
)


# MULTI_VENDOR_HARDWARE_V2_4D3A_AGGREGATOR


ProviderDetector = Callable[
    [],
    GpuProviderDetection,
]


def _detect_nvidia_provider(
) -> GpuProviderDetection:
    devices, driver_version, warnings = (
        detect_nvidia_gpus()
    )

    return GpuProviderDetection(
        vendor="nvidia",
        devices=tuple(
            devices
        ),
        warnings=tuple(
            warnings
        ),
        driver_version=(
            driver_version
        ),
    )


def _provider_detectors(
    system: SystemInfo,
) -> tuple[
    ProviderDetector,
    ...,
]:
    """
    Return physical provider detectors appropriate for the
    current host.

    NVIDIA remains NVML-backed on Linux/WSL.

    D3B adds generic DRM/sysfs physical discovery for AMD and
    Intel on native Linux only.

    WSL deliberately does NOT use this path because WSL GPU
    virtualization may expose /dev/dxg without native
    /dev/dri hardware identity.

    D3C owns WSL AMD/Intel discovery.
    """
    detectors: list[
        ProviderDetector
    ] = [
        _detect_nvidia_provider,
    ]

    if (
        system.operating_system
        .strip()
        .lower()
        == "linux"
    ):
        if system.is_wsl:
            # WSL_WINDOWS_GPU_IDENTITY_V2_4D3C
            #
            # Do not execute Windows processes from the
            # control-plane container. A host-side helper
            # writes physical PNP identity into the shared
            # data directory instead.
            detectors.extend(
                [
                    detect_amd_wsl_gpus,
                    detect_intel_wsl_gpus,
                ]
            )

        else:
            detectors.extend(
                [
                    detect_amd_linux_gpus,
                    detect_intel_linux_gpus,
                ]
            )

    return tuple(
        detectors
    )


def _aggregate_provider_results(
    *,
    system: SystemInfo,
    results: tuple[
        GpuProviderDetection,
        ...,
    ],
) -> HardwareSnapshot:
    devices: list[
        GpuDevice
    ] = []

    warnings: list[
        str
    ] = []

    seen_ids: set[
        str
    ] = set()

    nvidia_driver_version: (
        str | None
    ) = None


    for result in results:
        warnings.extend(
            result.warnings
        )

        if (
            result.vendor
            == "nvidia"
            and result.driver_version
        ):
            nvidia_driver_version = (
                result.driver_version
            )


        for device in (
            result.devices
        ):
            # Fail closed at the aggregation boundary if a
            # provider accidentally emits another vendor's
            # physical device.
            if (
                device.vendor
                != result.vendor
            ):
                warnings.append(
                    "Hardware provider "
                    f"'{result.vendor}' emitted "
                    f"device '{device.id}' with "
                    f"vendor '{device.vendor}'; "
                    "the device was ignored."
                )

                continue


            # Device IDs are the physical ownership key used
            # by admission, launch inventory, RuntimeInstance
            # geometry, and execution-domain evidence.
            #
            # Ambiguous duplicates therefore must never enter
            # the normalized inventory.
            if (
                device.id
                in seen_ids
            ):
                warnings.append(
                    "Duplicate physical GPU ID "
                    f"'{device.id}' was detected; "
                    "the later duplicate was ignored."
                )

                continue


            seen_ids.add(
                device.id
            )

            devices.append(
                device
            )


    return HardwareSnapshot(
        generated_at=datetime.now(
            timezone.utc
        ),
        nvidia_driver_version=(
            nvidia_driver_version
        ),
        system=system,
        gpus=devices,
        warnings=warnings,
    )


def detect_hardware(
) -> HardwareSnapshot:
    system = detect_system()

    results = tuple(
        detector()
        for detector
        in _provider_detectors(
            system
        )
    )

    return (
        _aggregate_provider_results(
            system=system,
            results=results,
        )
    )
