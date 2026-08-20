from __future__ import annotations

from typing import Any

from backend.launch.models import (
    AdmissionEvidence,
    AdmissionGPUState,
    AdmissionResident,
    ConflictPolicy,
    ExecutionTarget,
    GPUInventory,
    LaunchRequest,
    LiveResourceSnapshot,
)


class TransitionalResourceBusyError(
    RuntimeError
):
    """
    A new placement cannot safely be admitted while one or
    more selected/required GPUs are changing residency.
    """

    def __init__(
        self,
        *,
        gpu_ids: list[str],
        instance_ids: list[str],
    ) -> None:
        self.gpu_ids = list(
            dict.fromkeys(gpu_ids)
        )

        self.instance_ids = list(
            dict.fromkeys(instance_ids)
        )

        super().__init__(
            "GPU resources are temporarily busy while "
            "managed runtimes are starting, restarting, "
            "or stopping."
        )

    def as_detail(
        self,
    ) -> dict[str, object]:
        return {
            "code":
                "transitional_resource_busy",
            "message":
                str(self),
            "gpu_ids":
                self.gpu_ids,
            "instance_ids":
                self.instance_ids,
            "retryable":
                True,
        }


# LIVE_ADMISSION_SNAPSHOT_V2_3A1
#
# These statuses describe managed workloads which still own
# or may be in the process of acquiring/releasing GPU
# resources.
GPU_HOLDING_STATUSES = frozenset(
    {
        "running",
        "starting",
        "restarting",
        "stopping",
        "healthy",
    }
)


# A live telemetry reading is not sufficient by itself while
# one of these states is changing. A STARTING workload may
# not have allocated its final VRAM yet, while STOPPING may
# not have returned its VRAM yet.
TRANSITIONAL_STATUSES = frozenset(
    {
        "starting",
        "restarting",
        "stopping",
    }
)


def _text(
    value: Any,
) -> str | None:
    if value is None:
        return None

    if hasattr(value, "value"):
        value = value.value

    text = str(value).strip()

    return text or None


def _normalized_status(
    instance: dict[str, Any],
) -> str:
    value = _text(
        instance.get("status")
    )

    return (
        value.lower()
        if value is not None
        else "unknown"
    )


def _normalized_health(
    instance: dict[str, Any],
) -> str | None:
    value = _text(
        instance.get("health")
    )

    return (
        value.lower()
        if value is not None
        else None
    )


def _gpu_devices(
    instance: dict[str, Any],
) -> list[str]:
    raw = instance.get(
        "gpu_devices",
        [],
    )

    if not isinstance(raw, list):
        return []

    result: list[str] = []

    for value in raw:
        text = _text(value)

        if (
            text is not None
            and text not in result
        ):
            result.append(text)

    return result


def _model_id(
    instance: dict[str, Any],
) -> str | None:
    direct = _text(
        instance.get("model_id")
    )

    if direct is not None:
        return direct

    metadata = instance.get(
        "metadata"
    )

    if isinstance(metadata, dict):
        return _text(
            metadata.get(
                "registry_model_id"
            )
        )

    return None


def _resident(
    instance: dict[str, Any],
) -> AdmissionResident:
    status = _normalized_status(
        instance
    )

    health = _normalized_health(
        instance
    )

    host_port = instance.get(
        "host_port"
    )

    if (
        not isinstance(host_port, int)
        or isinstance(host_port, bool)
    ):
        host_port = None

    return AdmissionResident(
        instance_id=_text(
            instance.get(
                "instance_id"
            )
        ),
        runtime_id=_text(
            instance.get(
                "runtime_id"
            )
        ),
        model_id=_model_id(
            instance
        ),
        status=status,
        health=health,
        host_port=host_port,
        gpu_devices=_gpu_devices(
            instance
        ),
        gpu_holding=(
            status
            in GPU_HOLDING_STATUSES
        ),
        transitional=(
            status
            in TRANSITIONAL_STATUSES
            or health == "starting"
        ),
    )


def build_live_resource_snapshot(
    *,
    inventory: GPUInventory,
    runtime_instances: list[
        dict[str, Any]
    ],
    ram_available_mb: int | None,
) -> LiveResourceSnapshot:
    """
    Build the V2.3 admission authority without performing
    admission decisions.

    Live free VRAM is physical truth and already includes
    memory consumed by running workloads.

    Runtime records therefore annotate ownership and
    transitional states only. Their estimated memory is not
    subtracted from live telemetry.
    """
    residents = [
        _resident(instance)
        for instance in runtime_instances
        if isinstance(
            instance,
            dict,
        )
    ]

    resident_ids_by_gpu: dict[
        str,
        list[str],
    ] = {}

    transitional_ids_by_gpu: dict[
        str,
        list[str],
    ] = {}

    transitional_gpu_ids: list[
        str
    ] = []

    for resident in residents:
        if not resident.gpu_holding:
            continue

        for device_id in (
            resident.gpu_devices
        ):
            if (
                resident.instance_id
                is not None
            ):
                resident_ids_by_gpu.setdefault(
                    device_id,
                    [],
                ).append(
                    resident.instance_id
                )

            if not resident.transitional:
                continue

            if (
                device_id
                not in transitional_gpu_ids
            ):
                transitional_gpu_ids.append(
                    device_id
                )

            if (
                resident.instance_id
                is not None
            ):
                transitional_ids_by_gpu.setdefault(
                    device_id,
                    [],
                ).append(
                    resident.instance_id
                )

    gpus = [
        AdmissionGPUState(
            device_id=device.device_id,
            name=device.name,
            total_vram_mb=(
                device.total_vram_mb
            ),
            used_vram_mb=(
                device.used_vram_mb
            ),
            free_vram_mb=(
                device.free_vram_mb
            ),
            telemetry_available=(
                device.free_vram_mb
                is not None
            ),
            resident_instance_ids=(
                resident_ids_by_gpu.get(
                    device.device_id,
                    [],
                )
            ),
            transitional_instance_ids=(
                transitional_ids_by_gpu.get(
                    device.device_id,
                    [],
                )
            ),
        )
        for device in inventory.devices
    ]

    return LiveResourceSnapshot(
        inventory=inventory,
        runtime_instances=[
            dict(instance)
            for instance
            in runtime_instances
            if isinstance(
                instance,
                dict,
            )
        ],
        ram_available_mb=(
            ram_available_mb
        ),
        gpus=gpus,
        residents=residents,
        transitional_gpu_ids=(
            transitional_gpu_ids
        ),
    )



# TRANSITIONAL_ADMISSION_V2_3A2


def build_admission_inventory(
    *,
    snapshot: LiveResourceSnapshot,
    request: LaunchRequest,
) -> GPUInventory:
    """
    Return the inventory visible to NEW automatic placement.

    For COEXIST + automatic GPU selection, transitional GPUs
    are temporarily presented with zero free capacity.

    This is a planning projection only. The original snapshot
    retains untouched physical telemetry.

    Explicit GPU requests remain untouched here so the caller
    can produce a clear admission error after active-reuse
    authority has had a chance to win.
    """
    if (
        request.conflict_policy
        != ConflictPolicy.COEXIST
        or request.execution_target
        == ExecutionTarget.CPU_ONLY
        or request.gpu_device_ids
        or not snapshot.transitional_gpu_ids
    ):
        return snapshot.inventory

    blocked = set(
        snapshot.transitional_gpu_ids
    )

    devices = []

    for device in snapshot.inventory.devices:
        if device.device_id not in blocked:
            devices.append(device)
            continue

        devices.append(
            device.model_copy(
                update={
                    "free_vram_mb": 0,
                }
            )
        )

    return snapshot.inventory.model_copy(
        update={
            "devices": devices,
        }
    )


def _transitional_instance_ids(
    *,
    snapshot: LiveResourceSnapshot,
    gpu_ids: set[str],
) -> list[str]:
    result: list[str] = []

    for gpu in snapshot.gpus:
        if gpu.device_id not in gpu_ids:
            continue

        for instance_id in (
            gpu.transitional_instance_ids
        ):
            if instance_id not in result:
                result.append(
                    instance_id
                )

    return result


def enforce_transitional_admission(
    *,
    snapshot: LiveResourceSnapshot,
    request: LaunchRequest,
    selected_gpu_ids: list[str],
    reusable_instance_id: str | None,
    execution_mode: str,
    auto_cpu_fallback_caused_by_transition: bool = False,
) -> None:
    """
    Enforce V2.3A2 after normal active-reuse authority.

    Active reuse is intentionally allowed because the request
    is not creating a second residency claim.

    For a new COEXIST placement:
    - explicit selection of a transitional GPU is deferred;
    - defensive overlap from an automatic plan is deferred;
    - transient state must not silently force AUTO to CPU.
    """
    if (
        request.conflict_policy
        != ConflictPolicy.COEXIST
        or request.execution_target
        == ExecutionTarget.CPU_ONLY
        or not snapshot.transitional_gpu_ids
    ):
        return

    if reusable_instance_id is not None:
        return

    transitional = set(
        snapshot.transitional_gpu_ids
    )

    explicit = set(
        request.gpu_device_ids or []
    )

    selected = set(
        selected_gpu_ids
    )

    blocked = (
        explicit & transitional
    ) | (
        selected & transitional
    )

    if blocked:
        blocked_ids = sorted(
            blocked
        )

        raise TransitionalResourceBusyError(
            gpu_ids=blocked_ids,
            instance_ids=(
                _transitional_instance_ids(
                    snapshot=snapshot,
                    gpu_ids=set(
                        blocked_ids
                    ),
                )
            ),
        )

    # AUTO must not permanently change execution class merely
    # because planning happened in the middle of a managed
    # GPU residency transition.
    if (
        auto_cpu_fallback_caused_by_transition
        and not request.gpu_device_ids
        and request.execution_target
        == ExecutionTarget.AUTO
        and execution_mode == "cpu_only"
    ):
        blocked_ids = list(
            snapshot.transitional_gpu_ids
        )

        raise TransitionalResourceBusyError(
            gpu_ids=blocked_ids,
            instance_ids=(
                _transitional_instance_ids(
                    snapshot=snapshot,
                    gpu_ids=set(
                        blocked_ids
                    ),
                )
            ),
        )



# ADMISSION_EVIDENCE_V2_3A4


def build_admission_evidence(
    *,
    snapshot: LiveResourceSnapshot,
    request: LaunchRequest,
    selected_gpu_ids: list[str],
    reusable_instance_id: str | None,
) -> AdmissionEvidence:
    """
    Produce API-visible evidence from the authoritative
    point-in-time admission snapshot.

    Important:
    live free VRAM is reported exactly as observed. Managed
    resident records are attribution only and are not
    subtracted from physical telemetry.
    """
    resident_by_gpu: dict[
        str,
        list[str],
    ] = {}

    transitional_by_gpu: dict[
        str,
        list[str],
    ] = {}

    for gpu in snapshot.gpus:
        resident_by_gpu[
            gpu.device_id
        ] = list(
            gpu.resident_instance_ids
        )

        transitional_by_gpu[
            gpu.device_id
        ] = list(
            gpu.transitional_instance_ids
        )

    return AdmissionEvidence(
        snapshot_generated_at=(
            snapshot.inventory.generated_at
        ),
        ram_available_mb=(
            snapshot.ram_available_mb
        ),
        live_free_vram_mb={
            gpu.device_id:
                gpu.free_vram_mb
            for gpu in snapshot.gpus
        },
        live_used_vram_mb={
            gpu.device_id:
                gpu.used_vram_mb
            for gpu in snapshot.gpus
        },
        resident_instance_ids_by_gpu=(
            resident_by_gpu
        ),
        transitional_instance_ids_by_gpu=(
            transitional_by_gpu
        ),
        transitional_gpu_ids=list(
            snapshot.transitional_gpu_ids
        ),
        selected_gpu_ids=list(
            selected_gpu_ids
        ),
        reusable_instance_id=(
            reusable_instance_id
        ),
        conflict_policy=(
            request.conflict_policy
        ),
    )
