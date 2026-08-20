from __future__ import annotations

from dataclasses import dataclass


from backend.schemas.hardware import (
    GpuDevice,
    GpuVendor,
)


# MULTI_VENDOR_HARDWARE_V2_4D3A_PROVIDER_RESULT


@dataclass(
    frozen=True,
)
class GpuProviderDetection:
    """
    Physical GPU facts returned by one vendor/provider
    detector.

    This contract deliberately contains no runtime/backend
    policy.

    Provider-local device ordering is preserved.

    driver_version is optional because not every discovery
    source can expose a trustworthy provider driver version.
    """

    vendor: GpuVendor

    devices: tuple[
        GpuDevice,
        ...,
    ] = ()

    warnings: tuple[
        str,
        ...,
    ] = ()

    driver_version: (
        str | None
    ) = None
