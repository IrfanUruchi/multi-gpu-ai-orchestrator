from __future__ import annotations

# CAPABILITY_INTELLIGENCE_V2_4A1

from backend.launch.models import (
    DeviceRuntimeCapability,
    GPUInventory,
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)
from backend.runtime_packs.models import (
    RuntimePackListResponse,
    RuntimePackView,
)


_READY_STATUSES = {
    "ready",
    "running",
}


def _normalized(
    values: list[str],
) -> set[str]:
    return {
        str(value).strip().lower()
        for value in values
        if str(value).strip()
    }


def _device_matches_pack(
    *,
    vendor: str,
    pack: RuntimePackView,
) -> bool:
    """
    Associate an already-evaluated Runtime Pack with a GPU.

    IMPORTANT:
    This function does NOT decide whether the runtime is
    compatible with the host.

    RuntimePackService owns platform, architecture, required
    device, Docker, and host compatibility truth. This bridge
    trusts pack.compatible and only associates that trusted
    result with devices whose vendor appears in the pack's
    declared supported_vendors.
    """
    if not pack.compatible:
        return False

    return (
        vendor.strip().lower()
        in _normalized(
            pack.supported_vendors
        )
    )


def _candidate(
    pack: RuntimePackView,
) -> RuntimeCapabilityCandidate:
    return RuntimeCapabilityCandidate(
        runtime_id=pack.pack_id,
        engine=pack.engine,
        backend=pack.backend,
        install_mode=pack.install_mode,
        release_stage=pack.release_stage,
        supported_model_formats=list(
            pack.supported_model_formats
        ),
        supported_vendors=list(
            pack.supported_vendors
        ),
        compatible=pack.compatible,
        compatibility_reason=(
            pack.compatibility_reason
        ),
        recommended=pack.recommended,
        recommendation_reason=(
            pack.recommendation_reason
        ),
        installable=pack.installable,
        installed=pack.installed,
        status=pack.status,
        auto_install=pack.auto_install,
    )


def build_planner_capability_context(
    *,
    inventory: GPUInventory,
    runtime_packs: RuntimePackListResponse,
) -> PlannerCapabilityContext:
    """
    Build typed planner-facing capability evidence.

    V2.4A1 is observational only:
    - no planner ranking changes
    - no runtime selection changes
    - no image installation
    - no model-format decision

    Runtime Packs remain the compatibility authority.
    """
    packs = sorted(
        runtime_packs.packs,
        key=lambda item: item.pack_id,
    )

    runtime_candidates = [
        _candidate(pack)
        for pack in packs
    ]

    device_capabilities: list[
        DeviceRuntimeCapability
    ] = []

    for device in inventory.devices:
        matching = [
            pack
            for pack in packs
            if _device_matches_pack(
                vendor=device.vendor,
                pack=pack,
            )
        ]

        compatible_ids = [
            pack.pack_id
            for pack in matching
        ]

        ready_ids = [
            pack.pack_id
            for pack in matching
            if (
                str(pack.status)
                .strip()
                .lower()
                in _READY_STATUSES
            )
        ]

        installable_ids = [
            pack.pack_id
            for pack in matching
            if (
                pack.installable
                and not pack.installed
                and (
                    str(pack.status)
                    .strip()
                    .lower()
                    not in _READY_STATUSES
                )
            )
        ]

        device_capabilities.append(
            DeviceRuntimeCapability(
                device_id=device.device_id,
                vendor=device.vendor,
                compatible_runtime_ids=(
                    compatible_ids
                ),
                ready_runtime_ids=(
                    ready_ids
                ),
                installable_runtime_ids=(
                    installable_ids
                ),
            )
        )

    host = runtime_packs.host

    return PlannerCapabilityContext(
        host_platform=host.host_platform,
        operating_system=(
            host.operating_system
        ),
        architecture=host.architecture,
        vendors=list(host.vendors),
        docker_available=(
            host.docker_available
        ),
        runtimes=runtime_candidates,
        devices=device_capabilities,
    )
