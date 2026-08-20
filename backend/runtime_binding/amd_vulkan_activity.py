from __future__ import annotations

from backend.runtime_binding.drm_fdinfo_activity import (
    DrmProcessActivityWindow,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.vulkan_activity_evidence import (
    VulkanPhysicalDeviceActivityEvidence,
)


# AMD_VULKAN_ACTIVITY_EVIDENCE_V2_5C2D2B2
#
# Translate process-attributable Linux DRM fdinfo activity into
# the provider-neutral C2D2B1 physical activity contract.
#
# This module does NOT:
#
# - read global gpu_busy_percent
# - infer Vulkan runtime-local ordinals
# - map a physical AMD GPU to VulkanN
# - execute Docker
# - execute inference
#
# Required proof chain:
#
# resolved physical AMD PCI/render binding
# + valid same-PID DRM activity window
# + matching amdgpu drm-pdev
# + positive drm-engine-* busy-time delta
# = physical AMD activity proven


AMD_ACTIVITY_METHOD = (
    "linux-drm-fdinfo-amdgpu"
)

AMD_ACTIVITY_METRIC = (
    "drm-engine-busy-delta-ns"
)


def _validate_resolved_amd_access(
    access: PhysicalDeviceAccessEvidence,
) -> tuple[
    str,
    str,
]:
    if access.vendor != "amd":
        raise ValueError(
            "AMD activity evidence requires "
            "physical AMD access evidence"
        )

    if access.status != "resolved":
        raise ValueError(
            "AMD activity evidence requires "
            "resolved physical device access"
        )

    if access.pci_bus_id is None:
        raise ValueError(
            "AMD activity evidence requires "
            "authoritative PCI bus identity"
        )

    if len(
        access.container_device_paths
    ) != 1:
        raise ValueError(
            "AMD activity evidence requires exactly "
            "one resolved DRM render path"
        )

    return (
        access.pci_bus_id,
        access.container_device_paths[
            0
        ],
    )


def derive_amd_vulkan_physical_activity_evidence(
    *,
    access: PhysicalDeviceAccessEvidence,
    window: DrmProcessActivityWindow,
    window_id: str,
) -> VulkanPhysicalDeviceActivityEvidence:
    pci_bus_id, device_path = (
        _validate_resolved_amd_access(
            access
        )
    )

    window_id = window_id.strip()

    if not window_id:
        raise ValueError(
            "AMD activity evidence requires "
            "a non-empty inference window ID"
        )

    if not window.valid:
        return VulkanPhysicalDeviceActivityEvidence(
            physical_device_id=(
                access.physical_device_id
            ),
            vendor="amd",
            pci_bus_id=pci_bus_id,
            container_device_path=device_path,
            window_id=window_id,
            method=AMD_ACTIVITY_METHOD,
            metric_name=AMD_ACTIVITY_METRIC,
            sample_count=0,
            status="not_proven",
            raw_summary=(
                "DRM fdinfo activity window invalid: "
                + "; ".join(
                    window.errors
                )
            ),
            reason=(
                "The process DRM activity window "
                "contains fdinfo read errors."
            ),
        )

    device = window.device(
        driver="amdgpu",
        pci_bus_id=pci_bus_id,
    )

    if device is None:
        return VulkanPhysicalDeviceActivityEvidence(
            physical_device_id=(
                access.physical_device_id
            ),
            vendor="amd",
            pci_bus_id=pci_bus_id,
            container_device_path=device_path,
            window_id=window_id,
            method=AMD_ACTIVITY_METHOD,
            metric_name=AMD_ACTIVITY_METRIC,
            sample_count=2,
            status="not_proven",
            raw_summary=(
                "No comparable amdgpu DRM client "
                f"was observed for {pci_bus_id}."
            ),
            reason=(
                "No matching process-attributable "
                "amdgpu activity was observed."
            ),
        )

    if device.errors:
        return VulkanPhysicalDeviceActivityEvidence(
            physical_device_id=(
                access.physical_device_id
            ),
            vendor="amd",
            pci_bus_id=pci_bus_id,
            container_device_path=device_path,
            window_id=window_id,
            method=AMD_ACTIVITY_METHOD,
            metric_name=AMD_ACTIVITY_METRIC,
            sample_count=2,
            status="not_proven",
            raw_summary=(
                "DRM activity comparison errors: "
                + "; ".join(
                    device.errors
                )
            ),
            reason=(
                "AMD DRM engine counters could not "
                "produce trustworthy monotonic activity."
            ),
        )

    delta_summary = ",".join(
        f"{engine}={delta}"
        for engine, delta
        in device.engine_busy_delta_ns
    )

    client_summary = ",".join(
        str(client_id)
        for client_id
        in device.matched_client_ids
    )

    if not device.active:
        return VulkanPhysicalDeviceActivityEvidence(
            physical_device_id=(
                access.physical_device_id
            ),
            vendor="amd",
            pci_bus_id=pci_bus_id,
            container_device_path=device_path,
            window_id=window_id,
            method=AMD_ACTIVITY_METHOD,
            metric_name=AMD_ACTIVITY_METRIC,
            sample_count=2,
            status="not_proven",
            raw_summary=(
                f"pid={window.pid}; "
                f"clients={client_summary or 'none'}; "
                f"deltas={delta_summary or 'none'}; "
                "total_busy_delta_ns=0"
            ),
            reason=(
                "No positive process-attributable AMD "
                "DRM engine busy-time delta was observed."
            ),
        )

    return VulkanPhysicalDeviceActivityEvidence(
        physical_device_id=(
            access.physical_device_id
        ),
        vendor="amd",
        pci_bus_id=pci_bus_id,
        container_device_path=device_path,
        window_id=window_id,
        method=AMD_ACTIVITY_METHOD,
        metric_name=AMD_ACTIVITY_METRIC,
        sample_count=2,
        status="proven",
        raw_summary=(
            f"pid={window.pid}; "
            f"clients={client_summary}; "
            f"deltas={delta_summary}; "
            "total_busy_delta_ns="
            f"{device.total_busy_delta_ns}"
        ),
    )
