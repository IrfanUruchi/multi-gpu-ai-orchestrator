from __future__ import annotations

import json
import os
from pathlib import Path

from backend.hardware.detector import (
    detect_hardware,
)
from backend.launch.models import GPUInventory


class GPUInventoryError(Exception):
    pass


# LIVE_VRAM_V2_0C2
def _with_live_telemetry(
    inventory: GPUInventory,
) -> GPUInventory:
    """
    Preserve persisted planner metadata such as performance
    scores while overlaying current NVML memory telemetry.

    If live hardware telemetry is unavailable, the persisted
    inventory remains a valid fallback.
    """
    try:
        snapshot = detect_hardware()
    except Exception:
        return inventory

    if not snapshot.gpus:
        return inventory

    live_by_id = {}

    for gpu in snapshot.gpus:
        for key in (
            gpu.id,
            gpu.uuid,
        ):
            if key:
                live_by_id[str(key)] = gpu

    merged = []
    seen = set()

    for device in inventory.devices:
        live = live_by_id.get(
            device.device_id
        )

        if live is None:
            merged.append(device)
            continue

        seen.add(device.device_id)

        merged.append(
            device.model_copy(
                update={
                    "name": (
                        live.name
                        or device.name
                    ),
                    "total_vram_mb": (
                        live.vram_total_mb
                        or device.total_vram_mb
                    ),
                    "used_vram_mb": (
                        live.vram_used_mb
                    ),
                    "free_vram_mb": (
                        live.vram_free_mb
                    ),
                    # CAPABILITY_INTELLIGENCE_V2_4A1
                    "vendor": live.vendor,
                    "provider_index": getattr(
                        live,
                        "provider_index",
                        None,
                    ),
                    "uuid": getattr(
                        live,
                        "uuid",
                        None,
                    ),
                    "cuda_compute_capability": getattr(
                        live,
                        "cuda_compute_capability",
                        None,
                    ),
                    "pcie_bus_id": getattr(
                        live,
                        "pcie_bus_id",
                        None,
                    ),
                    "pcie_generation_max": getattr(
                        live,
                        "pcie_generation_max",
                        None,
                    ),
                    "pcie_width_max": getattr(
                        live,
                        "pcie_width_max",
                        None,
                    ),
                }
            )
        )

    # A newly installed NVIDIA GPU should not disappear merely
    # because the persisted benchmark inventory predates it.
    for live in snapshot.gpus:
        live_id = str(
            live.uuid
            or live.id
        )

        if (
            not live_id
            or live_id in seen
            or live.vram_total_mb is None
        ):
            continue

        from backend.launch.models import (
            GPUDevice,
        )

        merged.append(
            GPUDevice(
                device_id=live_id,
                name=live.name,
                total_vram_mb=(
                    live.vram_total_mb
                ),
                used_vram_mb=(
                    live.vram_used_mb
                ),
                free_vram_mb=(
                    live.vram_free_mb
                ),
                performance_score=1.0,
                vendor=live.vendor,
                # CAPABILITY_INTELLIGENCE_V2_4A1
                provider_index=getattr(
                    live,
                    "provider_index",
                    None,
                ),
                uuid=getattr(
                    live,
                    "uuid",
                    None,
                ),
                cuda_compute_capability=getattr(
                    live,
                    "cuda_compute_capability",
                    None,
                ),
                pcie_bus_id=getattr(
                    live,
                    "pcie_bus_id",
                    None,
                ),
                pcie_generation_max=getattr(
                    live,
                    "pcie_generation_max",
                    None,
                ),
                pcie_width_max=getattr(
                    live,
                    "pcie_width_max",
                    None,
                ),
            )
        )

    return inventory.model_copy(
        update={
            "generated_at": (
                snapshot.generated_at
            ),
            "devices": merged,
        }
    )


# FIRST_RUN_INVENTORY_BOOTSTRAP_V2_7R6B1
def _bootstrap_gpu_inventory(
    target: Path,
) -> GPUInventory:
    """
    Seed the planner inventory from live hardware when a
    brand-new MGAI data volume has no persisted inventory yet.

    This is intentionally conservative:

    - hardware detection only
    - no benchmark execution
    - no Runtime Pack installation
    - no runtime/container creation
    - no inference
    - neutral performance_score=1.0

    Persisted/calibrated planner metadata remains authoritative
    on subsequent loads.
    """
    try:
        snapshot = detect_hardware()

    except Exception as error:
        raise GPUInventoryError(
            "GPU inventory does not exist and live "
            "hardware detection failed: "
            f"{error}"
        ) from error

    from backend.launch.models import (
        GPUDevice,
    )

    devices = []

    for live in snapshot.gpus:
        device_id = str(
            live.uuid
            or live.id
            or ""
        ).strip()

        if (
            not device_id
            or live.vram_total_mb is None
            or live.vram_total_mb <= 0
        ):
            continue

        devices.append(
            GPUDevice(
                device_id=device_id,
                name=live.name,
                total_vram_mb=(
                    live.vram_total_mb
                ),
                used_vram_mb=(
                    live.vram_used_mb
                ),
                free_vram_mb=(
                    live.vram_free_mb
                ),
                performance_score=1.0,
                vendor=live.vendor,
                provider_index=getattr(
                    live,
                    "provider_index",
                    None,
                ),
                uuid=getattr(
                    live,
                    "uuid",
                    None,
                ),
                cuda_compute_capability=getattr(
                    live,
                    "cuda_compute_capability",
                    None,
                ),
                pcie_bus_id=getattr(
                    live,
                    "pcie_bus_id",
                    None,
                ),
                pcie_generation_max=getattr(
                    live,
                    "pcie_generation_max",
                    None,
                ),
                pcie_width_max=getattr(
                    live,
                    "pcie_width_max",
                    None,
                ),
            )
        )

    # GPU_LESS_CPU_HOST_V2_7R6B2
    #
    # A successful hardware scan with zero GPUs is a valid
    # hardware state. Persist an empty accelerator inventory
    # so CPU-only planning can proceed.
    #
    # Detection ERRORS remain fail-closed above. GPU-required
    # requests remain fail-closed in the planner itself.
    inventory = GPUInventory(
        generated_at=snapshot.generated_at,
        devices=devices,
    )

    target.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = target.with_name(
        target.name + ".tmp"
    )

    payload = inventory.model_dump(
        mode="json"
    )

    temporary.write_text(
        json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(
        target
    )

    return inventory


def inventory_path() -> Path:
    return Path(
        os.getenv(
            "MGAI_GPU_INVENTORY_PATH",
            "/app/data/gpu_inventory.json",
        )
    )


def load_gpu_inventory(
    path: str | Path | None = None,
) -> GPUInventory:
    target = (
        Path(path)
        if path is not None
        else inventory_path()
    )

    if not target.exists():
        inventory = (
            _bootstrap_gpu_inventory(
                target
            )
        )

        return _with_live_telemetry(
            inventory
        )

    try:
        payload = json.loads(
            target.read_text(
                encoding="utf-8"
            )
        )

        inventory = GPUInventory.model_validate(
            payload
        )

    except Exception as error:
        raise GPUInventoryError(
            f"Invalid GPU inventory: {error}"
        ) from error

    # GPU_LESS_CPU_HOST_V2_7R6B2
    #
    # devices=[] is valid persistent hardware truth for a
    # CPU-only host. Placement policy, not inventory parsing,
    # decides whether a request requires an accelerator.
    return _with_live_telemetry(
        inventory
    )
