from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


# RUNTIME_INSTANCE_PROJECTION_CONTRACT_V2_5B4A2A
#
# Pure translation contract between scheduler execution intent
# and RuntimeInstance persistence/execution geometry.
#
# This module deliberately distinguishes:
#
#   scheduler_reserve_mb
#
# from:
#
#   fit_target_mb
#
# Scheduler reserve is backend-neutral safety intent.
#
# fit_target_mb is the CURRENT llama.cpp CUDA transport for
# that intent.
#
# They must never be treated as universally equivalent.


ProjectionCode = Literal[
    "ready",
    "generic_reserve_persistence_required",
    "unsupported_runtime",
    "invalid_cpu_geometry",
    "invalid_accelerator_geometry",
    "vulkan_multi_gpu_unsupported",
    "vulkan_explicit_placement_unsupported",
]


@dataclass(
    frozen=True,
    slots=True,
)
class RuntimeInstanceProjection:
    runtime_id: str

    code: ProjectionCode

    # True only if the CURRENT RuntimeInstanceCreate schema
    # can persist the complete scheduler safety contract.
    current_schema_ready: bool

    gpu_devices: tuple[str, ...]

    # Backend-neutral scheduler safety intent.
    scheduler_reserve_mb: tuple[int, ...]

    tensor_split: tuple[float, ...]

    placement_authority: str

    gpu_layers: int | None

    offload_units: int | None

    # Backend-specific CURRENT execution field.
    #
    # CUDA maps scheduler reserve here.
    # Vulkan intentionally does not.
    fit_target_mb: tuple[int, ...]

    reasons: tuple[str, ...]

    @property
    def projectable_now(
        self,
    ) -> bool:
        return (
            self.code == "ready"
            and self.current_schema_ready
        )


def _decision(
    *,
    runtime_id: str,
    code: ProjectionCode,
    current_schema_ready: bool,
    gpu_devices: tuple[str, ...],
    scheduler_reserve_mb: tuple[int, ...],
    tensor_split: tuple[float, ...],
    placement_authority: str,
    gpu_layers: int | None,
    offload_units: int | None,
    fit_target_mb: tuple[int, ...],
    reasons: tuple[str, ...],
) -> RuntimeInstanceProjection:
    return RuntimeInstanceProjection(
        runtime_id=runtime_id,
        code=code,
        current_schema_ready=(
            current_schema_ready
        ),
        gpu_devices=gpu_devices,
        scheduler_reserve_mb=(
            scheduler_reserve_mb
        ),
        tensor_split=tensor_split,
        placement_authority=(
            placement_authority
        ),
        gpu_layers=gpu_layers,
        offload_units=offload_units,
        fit_target_mb=fit_target_mb,
        reasons=reasons,
    )


def derive_runtime_instance_projection(
    *,
    runtime_id: str,
    gpu_devices: list[str],
    scheduler_reserve_mb: list[int],
    tensor_split: list[float],
    placement_authority: str,
    gpu_layers: int | None,
    offload_units: int | None,
    scheduler_reserve_persistence_available: bool = False,
) -> RuntimeInstanceProjection:
    runtime = str(
        runtime_id
        or ""
    ).strip()

    devices = tuple(
        str(device).strip()
        for device
        in gpu_devices
        if str(device).strip()
    )

    reserves = tuple(
        int(value)
        for value
        in scheduler_reserve_mb
    )

    split = tuple(
        float(value)
        for value
        in tensor_split
    )

    authority = str(
        placement_authority
        or ""
    ).strip().lower()

    if any(
        value < 0
        for value
        in reserves
    ):
        return _decision(
            runtime_id=runtime,
            code="invalid_accelerator_geometry",
            current_schema_ready=False,
            gpu_devices=devices,
            scheduler_reserve_mb=reserves,
            tensor_split=split,
            placement_authority=authority,
            gpu_layers=gpu_layers,
            offload_units=offload_units,
            fit_target_mb=(),
            reasons=(
                "Scheduler reserve values must be "
                "non-negative.",
            ),
        )

    if len(
        set(
            devices
        )
    ) != len(
        devices
    ):
        return _decision(
            runtime_id=runtime,
            code="invalid_accelerator_geometry",
            current_schema_ready=False,
            gpu_devices=devices,
            scheduler_reserve_mb=reserves,
            tensor_split=split,
            placement_authority=authority,
            gpu_layers=gpu_layers,
            offload_units=offload_units,
            fit_target_mb=(),
            reasons=(
                "Physical accelerator identities "
                "must be unique.",
            ),
        )

    if runtime == "llamacpp-cpu":
        if (
            devices
            or reserves
            or split
            or gpu_layers is not None
            or authority
            not in {
                "",
                "runtime_fit",
            }
        ):
            return _decision(
                runtime_id=runtime,
                code="invalid_cpu_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "CPU projection cannot carry "
                    "accelerator geometry.",
                ),
            )

        return _decision(
            runtime_id=runtime,
            code="ready",
            current_schema_ready=True,
            gpu_devices=(),
            scheduler_reserve_mb=(),
            tensor_split=(),
            placement_authority=(
                authority
                or "runtime_fit"
            ),
            gpu_layers=None,
            offload_units=offload_units,
            fit_target_mb=(),
            reasons=(
                "CPU projection contains no "
                "accelerator reserve transport.",
            ),
        )

    if runtime == "llamacpp-cuda":
        if not devices:
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "CUDA projection requires at "
                    "least one physical GPU.",
                ),
            )

        if len(
            reserves
        ) != len(
            devices
        ):
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "CUDA requires one persisted "
                    "scheduler reserve per GPU.",
                ),
            )

        if (
            split
            and len(
                split
            ) != len(
                devices
            )
        ):
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "CUDA tensor geometry must match "
                    "ordered physical GPU geometry.",
                ),
            )

        if authority not in {
            "runtime_fit",
            "mgai_explicit",
        }:
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "Unknown CUDA placement authority.",
                ),
            )

        if (
            authority == "mgai_explicit"
            and gpu_layers is None
        ):
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "MGAI explicit CUDA projection "
                    "requires gpu_layers.",
                ),
            )

        if (
            authority == "runtime_fit"
            and gpu_layers is not None
        ):
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "Runtime-fit CUDA projection "
                    "cannot carry explicit gpu_layers.",
                ),
            )

        return _decision(
            runtime_id=runtime,
            code="ready",
            current_schema_ready=True,
            gpu_devices=devices,
            scheduler_reserve_mb=reserves,
            tensor_split=split,
            placement_authority=authority,
            gpu_layers=gpu_layers,
            offload_units=offload_units,

            # CUDA CURRENTLY transports the scheduler
            # reserve through persisted fit_target_mb.
            fit_target_mb=reserves,

            reasons=(
                "CUDA current persistence and "
                "execution transport already preserve "
                "the scheduler reserve exactly.",
            ),
        )

    if runtime == "llamacpp-vulkan":
        if len(
            devices
        ) != 1:
            return _decision(
                runtime_id=runtime,
                code="vulkan_multi_gpu_unsupported",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "Initial managed Vulkan supports "
                    "exactly one physical GPU.",
                ),
            )

        if len(
            reserves
        ) != 1:
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "Vulkan scheduler intent still "
                    "requires one reserve for its "
                    "selected physical GPU.",
                ),
            )

        if (
            split
            and len(
                split
            ) != 1
        ):
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "Initial Vulkan tensor geometry "
                    "must describe exactly one GPU.",
                ),
            )

        if authority not in {
            "runtime_fit",
            "mgai_explicit",
        }:
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "Unknown Vulkan placement authority.",
                ),
            )

        if gpu_layers is not None:
            return _decision(
                runtime_id=runtime,
                code="invalid_accelerator_geometry",
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=gpu_layers,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "Vulkan placement authority selects the "
                    "physical device only; CUDA-style "
                    "gpu_layers are unsupported.",
                ),
            )

        # SCHEDULER_RESERVE_PERSISTENCE_AVAILABLE_V2_5B4A2C
        #
        # B4A2B added typed neutral persistence. The pure
        # projection contract still requires the caller to
        # prove that the create-schema surface actually
        # exposes that field before Vulkan becomes projectable.
        if not scheduler_reserve_persistence_available:
            return _decision(
                runtime_id=runtime,
                code=(
                    "generic_reserve_persistence_required"
                ),
                current_schema_ready=False,
                gpu_devices=devices,
                scheduler_reserve_mb=reserves,
                tensor_split=split,
                placement_authority=authority,
                gpu_layers=None,
                offload_units=offload_units,
                fit_target_mb=(),
                reasons=(
                    "Vulkan executable geometry is "
                    "single-GPU runtime-fit.",

                    "The scheduler reserve remains "
                    "authoritative safety intent.",

                    "The caller has not proven that the "
                    "RuntimeInstance create schema can "
                    "persist scheduler_reserve_mb.",

                    "Projection remains closed until "
                    "neutral reserve persistence is "
                    "available on the actual API surface.",
                ),
            )

        return _decision(
            runtime_id=runtime,
            code="ready",
            current_schema_ready=True,
            gpu_devices=devices,
            scheduler_reserve_mb=reserves,
            tensor_split=split,
            placement_authority=authority,
            gpu_layers=None,
            offload_units=offload_units,

            # Vulkan does not consume the CUDA-specific
            # fit-target transport.
            fit_target_mb=(),

            reasons=(
                "Initial managed Vulkan geometry is "
                "single-GPU runtime-fit.",

                "Runtime-neutral scheduler reserve "
                "persistence is available.",

                "The CUDA-specific fit_target_mb "
                "transport remains empty.",
            ),
        )

    return _decision(
        runtime_id=runtime,
        code="unsupported_runtime",
        current_schema_ready=False,
        gpu_devices=devices,
        scheduler_reserve_mb=reserves,
        tensor_split=split,
        placement_authority=authority,
        gpu_layers=gpu_layers,
        offload_units=offload_units,
        fit_target_mb=(),
        reasons=(
            "No current RuntimeInstance projection "
            "contract exists for this runtime.",
        ),
    )
