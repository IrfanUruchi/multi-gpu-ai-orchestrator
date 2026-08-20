from __future__ import annotations

import math
import re
import time

from collections.abc import Callable
from uuid import uuid4

from backend.launch.calibration_cache import (
    PlacementCalibrationCache,
)
from backend.launch.inventory import (
    load_gpu_inventory,
)
from backend.launch.models import (
    ExecutionMode,
    GPUInventory,
    LaunchPlan,
    PlacementAuthority,
    PlacementVerificationStatus,
)
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)
from backend.runtime_instances.llamacpp import (
    LLAMACPP_RUNTIME_IMAGES,
)


class PlacementCalibrationError(
    RuntimeError
):
    pass


InventoryLoader = Callable[
    [],
    GPUInventory,
]


def capacity_weighted_split(
    capacities_mb: list[int],
) -> list[float]:
    if not capacities_mb:
        raise ValueError(
            "At least one GPU capacity is required."
        )

    if any(
        value <= 0
        for value in capacities_mb
    ):
        raise ValueError(
            "GPU capacities must be positive."
        )

    total = float(sum(capacities_mb))

    result = [
        round(
            value / total,
            6,
        )
        for value in capacities_mb
    ]

    if len(result) > 1:
        result[-1] = round(
            1.0 - sum(
                result[:-1]
            ),
            6,
        )

    return result


def normalize_split(
    values: list[float],
) -> list[float]:
    if not values:
        raise ValueError(
            "Tensor split must not be empty."
        )

    if any(
        value <= 0
        for value in values
    ):
        raise ValueError(
            "Tensor split values must be positive."
        )

    total = float(sum(values))

    result = [
        round(
            value / total,
            6,
        )
        for value in values
    ]

    if len(result) > 1:
        result[-1] = round(
            1.0 - sum(
                result[:-1]
            ),
            6,
        )

    return result


def estimate_initial_gpu_layers(
    *,
    offload_units: int,
    estimated_model_mb: int,
    total_allocatable_mb: int,
    estimated_context_mb: int,
    estimated_runtime_overhead_mb: int,
) -> int:
    if offload_units <= 0:
        raise ValueError(
            "offload_units must be positive."
        )

    if estimated_model_mb <= 0:
        raise ValueError(
            "estimated_model_mb must be positive."
        )

    model_budget_mb = max(
        0,
        total_allocatable_mb
        - estimated_context_mb
        - estimated_runtime_overhead_mb,
    )

    fraction = min(
        1.0,
        model_budget_mb
        / float(
            estimated_model_mb
        ),
    )

    return max(
        0,
        min(
            offload_units,
            round(
                offload_units
                * fraction
            ),
        ),
    )


def reduce_gpu_layers_for_deficit(
    *,
    current_gpu_layers: int,
    offload_units: int,
    estimated_model_mb: int,
    total_deficit_mb: int,
) -> int:
    if current_gpu_layers <= 0:
        return 0

    if (
        offload_units <= 0
        or estimated_model_mb <= 0
    ):
        return max(
            0,
            current_gpu_layers - 1,
        )

    approximate_layer_mb = (
        estimated_model_mb
        / float(offload_units)
    )

    layers_to_remove = max(
        1,
        math.ceil(
            max(
                0,
                total_deficit_mb,
            )
            / max(
                1.0,
                approximate_layer_mb,
            )
        ),
    )

    return max(
        0,
        current_gpu_layers
        - layers_to_remove,
    )


def compute_permanent_rebalance_split(
    *,
    gpu_devices: list[str],
    current_tensor_split: list[float],
    current_gpu_layers: int,
    offload_units: int,
    estimated_model_mb: int,
    free_vram_mb: dict[str, int],
    hard_targets_mb: dict[str, int],
) -> list[float] | None:
    """
    V2.2D2:
    Move whole-layer-equivalent tensor share away from
    hard-deficit GPUs toward GPUs with real hard-reserve
    spare capacity.

    This does NOT reduce gpu_layers. If redistribution
    cannot safely move at least one approximate layer,
    return None and let D1 reduce total GPU offload.
    """
    if (
        len(gpu_devices) < 2
        or current_gpu_layers <= 1
        or offload_units <= 0
        or estimated_model_mb <= 0
        or len(current_tensor_split)
        != len(gpu_devices)
    ):
        return None

    if (
        set(gpu_devices)
        - set(free_vram_mb)
        or set(gpu_devices)
        - set(hard_targets_mb)
    ):
        raise ValueError(
            "Permanent rebalance is missing live "
            "VRAM or hard targets for selected GPUs."
        )

    split = normalize_split(
        current_tensor_split
    )

    approximate_layer_mb = (
        estimated_model_mb
        / float(offload_units)
    )

    if approximate_layer_mb <= 0:
        return None

    deficits = {
        device_id: max(
            0,
            hard_targets_mb[device_id]
            - free_vram_mb[device_id],
        )
        for device_id
        in gpu_devices
    }

    spare = {
        device_id: max(
            0,
            free_vram_mb[device_id]
            - hard_targets_mb[device_id],
        )
        for device_id
        in gpu_devices
    }

    deficit_indexes = [
        index
        for index, device_id
        in enumerate(gpu_devices)
        if deficits[device_id] > 0
    ]

    receiver_indexes = [
        index
        for index, device_id
        in enumerate(gpu_devices)
        if spare[device_id]
        >= approximate_layer_mb
    ]

    if (
        not deficit_indexes
        or not receiver_indexes
    ):
        return None

    # Prioritize the worst hard-reserve violation.
    deficit_indexes.sort(
        key=lambda index: deficits[
            gpu_devices[index]
        ],
        reverse=True,
    )

    # Prioritize the GPU with the most real spare headroom.
    receiver_indexes.sort(
        key=lambda index: spare[
            gpu_devices[index]
        ],
        reverse=True,
    )

    adjusted = list(split)

    receiver_layer_capacity = {
        index: int(
            math.floor(
                spare[
                    gpu_devices[index]
                ]
                / approximate_layer_mb
            )
        )
        for index
        in receiver_indexes
    }

    moved_layers = 0

    # Keep at least roughly one offloaded layer worth of
    # positive weight on every selected GPU.
    minimum_share = (
        1.0
        / float(current_gpu_layers)
    )

    for donor_index in deficit_indexes:
        donor_id = gpu_devices[
            donor_index
        ]

        layers_needed = max(
            1,
            int(
                math.ceil(
                    deficits[donor_id]
                    / approximate_layer_mb
                )
            ),
        )

        donor_move_capacity = max(
            0,
            int(
                math.floor(
                    max(
                        0.0,
                        adjusted[donor_index]
                        - minimum_share,
                    )
                    * current_gpu_layers
                    + 1e-9
                )
            ),
        )

        layers_needed = min(
            layers_needed,
            donor_move_capacity,
        )

        if layers_needed <= 0:
            continue

        for receiver_index in receiver_indexes:
            if receiver_index == donor_index:
                continue

            capacity = (
                receiver_layer_capacity.get(
                    receiver_index,
                    0,
                )
            )

            if capacity <= 0:
                continue

            move = min(
                layers_needed,
                capacity,
            )

            if move <= 0:
                continue

            share_delta = (
                move
                / float(
                    current_gpu_layers
                )
            )

            adjusted[donor_index] -= (
                share_delta
            )

            adjusted[receiver_index] += (
                share_delta
            )

            receiver_layer_capacity[
                receiver_index
            ] -= move

            layers_needed -= move
            moved_layers += move

            if layers_needed <= 0:
                break

    if moved_layers <= 0:
        return None

    result = normalize_split(
        adjusted
    )

    if result == split:
        return None

    return result


def permanent_hard_deficit_mb(
    *,
    free_vram_mb: dict[str, int],
    hard_targets_mb: dict[str, int],
) -> int:
    if not hard_targets_mb:
        raise ValueError(
            "Permanent recovery requires at "
            "least one hard VRAM target."
        )

    if not set(
        hard_targets_mb
    ).issubset(
        free_vram_mb
    ):
        raise ValueError(
            "Permanent recovery is missing "
            "live VRAM for one or more GPUs."
        )

    return sum(
        max(
            0,
            hard_targets_mb[device_id]
            - free_vram_mb[device_id],
        )
        for device_id
        in hard_targets_mb
    )


def compute_permanent_recovery_layers(
    *,
    current_gpu_layers: int,
    offload_units: int,
    estimated_model_mb: int,
    free_vram_mb: dict[str, int],
    hard_targets_mb: dict[str, int],
) -> int:
    deficit_mb = permanent_hard_deficit_mb(
        free_vram_mb=free_vram_mb,
        hard_targets_mb=hard_targets_mb,
    )

    if deficit_mb <= 0:
        raise ValueError(
            "Permanent recovery was requested "
            "without a hard-reserve deficit."
        )

    next_layers = (
        reduce_gpu_layers_for_deficit(
            current_gpu_layers=
                current_gpu_layers,
            offload_units=
                offload_units,
            estimated_model_mb=
                estimated_model_mb,
            total_deficit_mb=
                deficit_mb,
        )
    )

    if (
        next_layers
        == current_gpu_layers
        and current_gpu_layers > 0
    ):
        next_layers = (
            current_gpu_layers - 1
        )

    if next_layers >= current_gpu_layers:
        raise ValueError(
            "Permanent recovery could not "
            "reduce GPU layer placement."
        )

    return max(
        0,
        next_layers,
    )


def classify_permanent_vram(
    *,
    free_vram_mb: dict[str, int],
    hard_targets_mb: dict[str, int],
    operational_targets_mb: dict[str, int],
) -> PlacementVerificationStatus:
    device_ids = set(
        hard_targets_mb
    )

    if (
        device_ids
        != set(
            operational_targets_mb
        )
        or not device_ids
    ):
        raise ValueError(
            "Permanent verification targets "
            "must contain the same non-empty "
            "GPU device set."
        )

    if not device_ids.issubset(
        free_vram_mb
    ):
        raise ValueError(
            "Permanent verification is missing "
            "live VRAM for one or more GPUs."
        )

    if any(
        free_vram_mb[device_id]
        < hard_targets_mb[device_id]
        for device_id
        in device_ids
    ):
        return (
            PlacementVerificationStatus.
            UNSAFE
        )

    if all(
        free_vram_mb[device_id]
        >= operational_targets_mb[
            device_id
        ]
        for device_id
        in device_ids
    ):
        return (
            PlacementVerificationStatus.
            OPERATIONAL_SAFE
        )

    return (
        PlacementVerificationStatus.
        HARD_SAFE
    )


class LlamaCppPlacementCalibrator:
    def __init__(
        self,
        *,
        docker_manager: (
            RuntimeInstanceDockerManager
            | None
        ) = None,
        inventory_loader: (
            InventoryLoader | None
        ) = None,
        cache: (
            PlacementCalibrationCache | None
        ) = None,
        max_attempts: int = 3,
        safety_cushion_mb: int = 128,
        startup_timeout_seconds: float = 180,
        settle_seconds: float = 1.0,
        sleep: Callable[
            [float],
            None,
        ] = time.sleep,
    ) -> None:
        self.docker = (
            docker_manager
            or RuntimeInstanceDockerManager()
        )

        self.inventory_loader = (
            inventory_loader
            or load_gpu_inventory
        )

        self.cache = (
            cache
            or PlacementCalibrationCache()
        )

        self.max_attempts = max(
            1,
            min(
                int(max_attempts),
                10,
            ),
        )

        self.safety_cushion_mb = max(
            0,
            int(safety_cushion_mb),
        )

        self.startup_timeout_seconds = max(
            5.0,
            float(
                startup_timeout_seconds
            ),
        )

        self.settle_seconds = max(
            0.0,
            float(settle_seconds),
        )

        self.sleep = sleep

    def requires_calibration(
        self,
        plan: LaunchPlan,
    ) -> bool:
        return (
            plan.runtime_id
            == "llamacpp-cuda"
            and len(plan.gpu_devices) > 1
            and plan.execution_mode
            in {
                ExecutionMode.
                HETEROGENEOUS_SHARDING,
                ExecutionMode.
                HYBRID_CPU_OFFLOAD,
            }
        )

    def restore_cached_plan(
        self,
        plan: LaunchPlan,
    ) -> LaunchPlan | None:
        """
        Restore learned placement without launching a
        temporary verification container.

        V2.2C verifies the permanent container itself.
        """
        if (
            not self.requires_calibration(
                plan
            )
            or plan.custom_tensor_split
        ):
            return None

        image = LLAMACPP_RUNTIME_IMAGES[
            plan.runtime_id
        ]

        if not self.docker.image_exists(
            image
        ):
            raise PlacementCalibrationError(
                "The selected llama.cpp image is not "
                "installed. Install it through Runtime "
                "Packs before launch."
            )

        image_id = self.docker.image_id(
            image
        )

        if image_id is None:
            return None

        cached = self.cache.restore(
            plan,
            image_id=image_id,
        )

        if cached is None:
            return None

        profile = cached.get(
            "profile"
        )

        if not isinstance(
            profile,
            dict,
        ):
            return None

        offload_units = int(
            profile[
                "offload_units"
            ]
        )

        gpu_layers = min(
            int(
                profile[
                    "gpu_layers"
                ]
            ),
            offload_units,
        )

        tensor_split = normalize_split(
            [
                float(value)
                for value
                in profile[
                    "tensor_split"
                ]
            ]
        )

        selected = [
            allocation.model_copy(
                update={
                    "tensor_share":
                        tensor_split[index],
                }
            )
            for (
                index,
                allocation,
            ) in enumerate(
                plan.selected_gpus
            )
        ]

        runtime_args = [
            "--ctx-size",
            str(plan.context_length),
            "--gpu-layers",
            str(gpu_layers),
            "--fit",
            "off",
            "--split-mode",
            "layer",
            "--tensor-split",
            ",".join(
                f"{value:.6f}"
                for value
                in tensor_split
            ),
        ]

        return plan.model_copy(
            update={
                "placement_authority":
                    PlacementAuthority.
                    MGAI_EXPLICIT,

                "gpu_layers":
                    gpu_layers,

                "offload_units":
                    offload_units,

                # Zero temporary calibration attempts.
                "calibration_attempts":
                    0,

                "calibration_source":
                    "restored_cache_fast_path",

                "calibration_profile_fingerprint":
                    str(
                        cached[
                            "fingerprint"
                        ]
                    ),

                "tensor_split":
                    tensor_split,

                "selected_gpus":
                    selected,

                "runtime_args":
                    runtime_args,

                "reason": (
                    plan.reason
                    + " MGAI restored cached "
                    f"{gpu_layers}/"
                    f"{offload_units} llama.cpp "
                    "placement and will verify the "
                    "permanent runtime directly."
                ),
            }
        )

    def verify_permanent(
        self,
        plan: LaunchPlan,
        *,
        container_name: str,
    ) -> dict[str, object]:
        """
        Wait for and verify the exact permanent Docker
        container which will serve user traffic.
        """
        deadline = (
            time.monotonic()
            + self.startup_timeout_seconds
        )

        latest_logs = ""

        while (
            time.monotonic()
            < deadline
        ):
            inspection = (
                self.docker.
                inspect_container(
                    container_name
                )
            )

            if inspection.error:
                raise PlacementCalibrationError(
                    inspection.error
                )

            if not inspection.exists:
                raise PlacementCalibrationError(
                    "Permanent inference container "
                    "disappeared during verification."
                )

            logs = (
                self.docker.container_logs(
                    container_name,
                    tail=300,
                )
            )

            if logs.success:
                latest_logs = logs.output

            if (
                inspection.health
                == "unhealthy"
            ):
                raise PlacementCalibrationError(
                    "Permanent inference container "
                    "reported unhealthy. "
                    + latest_logs[-2000:]
                )

            if (
                not inspection.running
                and inspection.state
                in {
                    "exited",
                    "dead",
                }
            ):
                raise PlacementCalibrationError(
                    "Permanent inference container "
                    "stopped before verification. "
                    + latest_logs[-2000:]
                )

            if (
                inspection.health
                == "healthy"
            ):
                break

            # Fallback for images without Docker health.
            if (
                inspection.running
                and inspection.health is None
                and "listening on"
                in latest_logs.lower()
            ):
                break

            self.sleep(0.5)

        else:
            raise PlacementCalibrationError(
                "Permanent inference container did "
                "not become ready before timeout. "
                + latest_logs[-2000:]
            )

        if self.settle_seconds:
            self.sleep(
                max(
                    2.0,
                    self.settle_seconds,
                )
            )

        free_vram = (
            self._current_free_vram(
                plan
            )
        )

        hard_targets = {
            allocation.device_id:
                allocation.reserved_vram_mb
            for allocation
            in plan.selected_gpus
        }

        operational_targets = {
            allocation.device_id: (
                allocation.reserved_vram_mb
                + self.safety_cushion_mb
            )
            for allocation
            in plan.selected_gpus
        }

        status = classify_permanent_vram(
            free_vram_mb=
                free_vram,
            hard_targets_mb=
                hard_targets,
            operational_targets_mb=
                operational_targets,
        )

        return {
            "status":
                status.value,

            "free_vram_mb":
                free_vram,

            "hard_targets_mb":
                hard_targets,

            "operational_targets_mb":
                operational_targets,
        }

    def apply_permanent_verification(
        self,
        plan: LaunchPlan,
        verification: dict[str, object],
    ) -> LaunchPlan:
        status = (
            PlacementVerificationStatus(
                str(
                    verification[
                        "status"
                    ]
                )
            )
        )

        free_vram = dict(
            verification[
                "free_vram_mb"
            ]
        )

        hard_targets = dict(
            verification[
                "hard_targets_mb"
            ]
        )

        operational_targets = dict(
            verification[
                "operational_targets_mb"
            ]
        )

        if (
            status
            == PlacementVerificationStatus.
            OPERATIONAL_SAFE
        ):
            message = (
                " Permanent placement verified "
                "with full operational cushion."
            )

        elif (
            status
            == PlacementVerificationStatus.
            HARD_SAFE
        ):
            message = (
                " Permanent placement satisfies "
                "all hard scheduler reserves, "
                "but current VRAM is below the "
                "preferred operational cushion."
            )

        else:
            message = (
                " Permanent placement violated "
                "one or more hard scheduler "
                "VRAM reserves."
            )

        return plan.model_copy(
            update={
                "placement_verification_status":
                    status,

                "verified_free_vram_mb":
                    free_vram,

                "hard_reserve_vram_mb":
                    hard_targets,

                "operational_target_vram_mb":
                    operational_targets,

                "reason":
                    plan.reason
                    + message,
            }
        )

    def invalidate_cached_plan(
        self,
        plan: LaunchPlan,
    ) -> bool:
        fingerprint = (
            plan.
            calibration_profile_fingerprint
        )

        if not fingerprint:
            return False

        return self.cache.invalidate(
            fingerprint
        )

    def can_recover_permanent(
        self,
        plan: LaunchPlan,
    ) -> bool:
        """
        D1 deliberately recovers only MGAI-owned HYBRID
        placement.

        Reducing gpu_layers in GPU-only heterogeneous mode
        would silently introduce CPU offload, violating the
        requested execution semantics. Custom tensor splits
        are also user authority and are not rewritten here.
        """
        return (
            self.requires_calibration(
                plan
            )
            and plan.execution_mode
            == ExecutionMode.HYBRID_CPU_OFFLOAD
            and not plan.custom_tensor_split
            and plan.gpu_layers is not None
            and plan.gpu_layers > 0
            and plan.offload_units is not None
            and plan.offload_units > 0
        )

    def can_rebalance_permanent(
        self,
        plan: LaunchPlan,
        verification: dict[str, object],
    ) -> bool:
        """
        D2 inherits D1's semantic authority boundaries:
        MGAI-owned HYBRID only, no custom tensor split.

        A rebalance is useful only if at least one other GPU
        has enough hard-reserve spare capacity to absorb an
        approximate whole offload layer.
        """
        if (
            not self.can_recover_permanent(
                plan
            )
            or len(plan.gpu_devices) < 2
            or verification.get(
                "status"
            )
            != "unsafe"
        ):
            return False

        assert plan.gpu_layers is not None
        assert plan.offload_units is not None

        try:
            free_vram = {
                str(key): int(value)
                for key, value
                in dict(
                    verification[
                        "free_vram_mb"
                    ]
                ).items()
            }

            hard_targets = {
                str(key): int(value)
                for key, value
                in dict(
                    verification[
                        "hard_targets_mb"
                    ]
                ).items()
            }

            candidate = (
                compute_permanent_rebalance_split(
                    gpu_devices=
                        plan.gpu_devices,
                    current_tensor_split=
                        plan.tensor_split,
                    current_gpu_layers=
                        plan.gpu_layers,
                    offload_units=
                        plan.offload_units,
                    estimated_model_mb=
                        plan.estimated_model_mb,
                    free_vram_mb=
                        free_vram,
                    hard_targets_mb=
                        hard_targets,
                )
            )

        except (
            KeyError,
            TypeError,
            ValueError,
        ):
            return False

        return candidate is not None

    def build_permanent_rebalance_plan(
        self,
        plan: LaunchPlan,
        verification: dict[str, object],
    ) -> LaunchPlan:
        if not self.can_rebalance_permanent(
            plan,
            verification,
        ):
            raise PlacementCalibrationError(
                "Permanent placement has no useful "
                "D2 per-GPU rebalance available."
            )

        assert plan.gpu_layers is not None
        assert plan.offload_units is not None

        free_vram = {
            str(key): int(value)
            for key, value
            in dict(
                verification[
                    "free_vram_mb"
                ]
            ).items()
        }

        hard_targets = {
            str(key): int(value)
            for key, value
            in dict(
                verification[
                    "hard_targets_mb"
                ]
            ).items()
        }

        next_split = (
            compute_permanent_rebalance_split(
                gpu_devices=
                    plan.gpu_devices,
                current_tensor_split=
                    plan.tensor_split,
                current_gpu_layers=
                    plan.gpu_layers,
                offload_units=
                    plan.offload_units,
                estimated_model_mb=
                    plan.estimated_model_mb,
                free_vram_mb=
                    free_vram,
                hard_targets_mb=
                    hard_targets,
            )
        )

        if next_split is None:
            raise PlacementCalibrationError(
                "D2 could not produce a useful "
                "per-GPU tensor rebalance."
            )

        hard_deficit = (
            permanent_hard_deficit_mb(
                free_vram_mb=
                    free_vram,
                hard_targets_mb=
                    hard_targets,
            )
        )

        selected = [
            allocation.model_copy(
                update={
                    "tensor_share":
                        next_split[index],
                }
            )
            for index, allocation
            in enumerate(
                plan.selected_gpus
            )
        ]

        runtime_args = [
            "--ctx-size",
            str(plan.context_length),
            "--gpu-layers",
            str(plan.gpu_layers),
            "--fit",
            "off",
            "--split-mode",
            "layer",
            "--tensor-split",
            ",".join(
                f"{value:.6f}"
                for value
                in next_split
            ),
        ]

        old_split_text = ",".join(
            f"{value:.6f}"
            for value
            in plan.tensor_split
        )

        new_split_text = ",".join(
            f"{value:.6f}"
            for value
            in next_split
        )

        return plan.model_copy(
            update={
                # D2 preserves total GPU offload.
                "gpu_layers":
                    plan.gpu_layers,

                "tensor_split":
                    next_split,

                "selected_gpus":
                    selected,

                "recovery_attempts": (
                    plan.recovery_attempts
                    + 1
                ),

                "calibration_source":
                    "permanent_rebalance",

                # Previous cached placement was physically
                # proven unsafe. Persist only after the new
                # exact permanent runtime passes C.
                "calibration_profile_fingerprint":
                    None,

                "placement_verification_status":
                    PlacementVerificationStatus.
                    NOT_RUN,

                "verified_free_vram_mb":
                    {},

                "hard_reserve_vram_mb":
                    {},

                "operational_target_vram_mb":
                    {},

                "runtime_args":
                    runtime_args,

                "reason": (
                    plan.reason
                    + " MGAI D2 permanent recovery "
                    "kept GPU offload at "
                    f"{plan.gpu_layers}/"
                    f"{plan.offload_units} and "
                    "rebalanced tensor placement from "
                    f"{old_split_text} to "
                    f"{new_split_text} after a "
                    f"{hard_deficit} MiB combined "
                    "hard-reserve deficit."
                ),
            }
        )

    def build_next_permanent_recovery_plan(
        self,
        plan: LaunchPlan,
        verification: dict[str, object],
    ) -> LaunchPlan:
        """
        Bounded recovery strategy:

        attempt 1:
            prefer per-GPU D2 rebalance if useful.

        later attempts, or no useful receiver:
            fall back to proven D1 layer reduction.
        """
        if (
            plan.recovery_attempts == 0
            and self.can_rebalance_permanent(
                plan,
                verification,
            )
        ):
            return (
                self.
                build_permanent_rebalance_plan(
                    plan,
                    verification,
                )
            )

        return self.build_permanent_recovery_plan(
            plan,
            verification,
        )

    def build_permanent_recovery_plan(
        self,
        plan: LaunchPlan,
        verification: dict[str, object],
    ) -> LaunchPlan:
        if not self.can_recover_permanent(
            plan
        ):
            raise PlacementCalibrationError(
                "Permanent placement is not eligible "
                "for automatic D1 layer recovery."
            )

        if (
            verification.get(
                "status"
            )
            != "unsafe"
        ):
            raise PlacementCalibrationError(
                "Permanent recovery may only run "
                "after an unsafe verification."
            )

        assert plan.gpu_layers is not None
        assert plan.offload_units is not None

        free_vram = {
            str(key): int(value)
            for (
                key,
                value,
            ) in dict(
                verification[
                    "free_vram_mb"
                ]
            ).items()
        }

        hard_targets = {
            str(key): int(value)
            for (
                key,
                value,
            ) in dict(
                verification[
                    "hard_targets_mb"
                ]
            ).items()
        }

        hard_deficit = (
            permanent_hard_deficit_mb(
                free_vram_mb=
                    free_vram,
                hard_targets_mb=
                    hard_targets,
            )
        )

        next_layers = (
            compute_permanent_recovery_layers(
                current_gpu_layers=
                    plan.gpu_layers,
                offload_units=
                    plan.offload_units,
                estimated_model_mb=
                    plan.estimated_model_mb,
                free_vram_mb=
                    free_vram,
                hard_targets_mb=
                    hard_targets,
            )
        )

        runtime_args = [
            "--ctx-size",
            str(plan.context_length),
            "--gpu-layers",
            str(next_layers),
            "--fit",
            "off",
            "--split-mode",
            "layer",
            "--tensor-split",
            ",".join(
                f"{value:.6f}"
                for value
                in plan.tensor_split
            ),
        ]

        return plan.model_copy(
            update={
                "gpu_layers":
                    next_layers,

                "recovery_attempts": (
                    plan.recovery_attempts
                    + 1
                ),

                "calibration_source":
                    "permanent_recovery",

                # Old cached winner was just proven unsafe.
                # A new fingerprint/profile is persisted only
                # after the repaired permanent runtime passes.
                "calibration_profile_fingerprint":
                    None,

                "placement_verification_status":
                    PlacementVerificationStatus.
                    NOT_RUN,

                "verified_free_vram_mb":
                    {},

                "hard_reserve_vram_mb":
                    {},

                "operational_target_vram_mb":
                    {},

                "runtime_args":
                    runtime_args,

                "reason": (
                    plan.reason
                    + " MGAI permanent recovery "
                    f"reduced GPU offload from "
                    f"{plan.gpu_layers}/"
                    f"{plan.offload_units} to "
                    f"{next_layers}/"
                    f"{plan.offload_units} after "
                    f"a {hard_deficit} MiB combined "
                    "hard-reserve deficit."
                ),
            }
        )

    def persist_recovered_profile(
        self,
        plan: LaunchPlan,
        verification: dict[str, object],
    ) -> LaunchPlan:
        """
        A repaired profile is learned only from the exact
        permanent process which successfully passed C.
        """
        if (
            plan.custom_tensor_split
            or plan.gpu_layers is None
            or plan.offload_units is None
            or plan.recovery_attempts <= 0
        ):
            return plan

        image = LLAMACPP_RUNTIME_IMAGES[
            plan.runtime_id
        ]

        image_id = self.docker.image_id(
            image
        )

        if image_id is None:
            return plan

        free_vram = {
            str(key): int(value)
            for (
                key,
                value,
            ) in dict(
                verification[
                    "free_vram_mb"
                ]
            ).items()
        }

        operational_targets = {
            str(key): int(value)
            for (
                key,
                value,
            ) in dict(
                verification[
                    "operational_targets_mb"
                ]
            ).items()
        }

        fingerprint = self.cache.save(
            plan,
            image_id=image_id,
            gpu_layers=plan.gpu_layers,
            tensor_split=plan.tensor_split,
            offload_units=plan.offload_units,
            free_vram_mb=free_vram,
            target_free_vram_mb=
                operational_targets,
        )

        return plan.model_copy(
            update={
                "calibration_profile_fingerprint":
                    fingerprint,

                "reason": (
                    plan.reason
                    + " Repaired permanent placement "
                    "was persisted as the new learned "
                    "V2 calibration profile."
                ),
            }
        )

    def calibrate(
        self,
        plan: LaunchPlan,
    ) -> LaunchPlan:
        if not self.requires_calibration(
            plan
        ):
            return plan

        image = LLAMACPP_RUNTIME_IMAGES[
            plan.runtime_id
        ]

        # Runtime Packs remain the sole install/pull authority.
        # docker create may otherwise implicitly pull a missing
        # image, so reject before any calibration container is
        # created.
        if not self.docker.image_exists(
            image
        ):
            raise PlacementCalibrationError(
                "The selected llama.cpp image is not "
                "installed. Install it through Runtime "
                "Packs before calibration."
            )

        # AUTOCALIBRATION_CACHE_V2_2B2
        #
        # Cache identity includes the immutable runtime image
        # ID, model identity, ordered GPU UUIDs, and context.
        # Current free VRAM is intentionally excluded because
        # every cached placement is physically reverified.
        image_id = self.docker.image_id(
            image
        )

        cached: dict[str, object] | None = None

        if (
            image_id is not None
            and not plan.custom_tensor_split
        ):
            cached = self.cache.restore(
                plan,
                image_id=image_id,
            )

        calibration_source = "fresh"
        profile_fingerprint: str | None = None

        if cached is not None:
            profile = cached[
                "profile"
            ]

            assert isinstance(
                profile,
                dict,
            )

            offload_units = int(
                profile[
                    "offload_units"
                ]
            )

            gpu_layers = min(
                int(
                    profile[
                        "gpu_layers"
                    ]
                ),
                offload_units,
            )

            tensor_split = (
                normalize_split(
                    [
                        float(value)
                        for value
                        in profile[
                            "tensor_split"
                        ]
                    ]
                )
            )

            calibration_source = (
                "restored_cache"
            )

            profile_fingerprint = str(
                cached[
                    "fingerprint"
                ]
            )

        else:
            offload_units = (
                self._probe_offload_units(
                    plan,
                    image=image,
                )
            )

            if plan.custom_tensor_split:
                tensor_split = (
                    normalize_split(
                        plan.tensor_split
                    )
                )
            else:
                tensor_split = (
                    capacity_weighted_split(
                        [
                            allocation.
                            allocatable_vram_mb
                            for allocation
                            in plan.selected_gpus
                        ]
                    )
                )

            gpu_layers = (
                estimate_initial_gpu_layers(
                    offload_units=
                        offload_units,
                    estimated_model_mb=
                        plan.estimated_model_mb,
                    total_allocatable_mb=sum(
                        allocation.
                        allocatable_vram_mb
                        for allocation
                        in plan.selected_gpus
                    ),
                    estimated_context_mb=
                        plan.estimated_context_mb,
                    estimated_runtime_overhead_mb=
                        plan.
                        estimated_runtime_overhead_mb,
                )
            )

        targets = {
            allocation.device_id: (
                allocation.reserved_vram_mb
                + self.safety_cushion_mb
            )
            for allocation
            in plan.selected_gpus
        }

        failures: list[str] = []

        for attempt in range(
            1,
            self.max_attempts + 1,
        ):
            try:
                free_vram = (
                    self._run_candidate(
                        plan,
                        image=image,
                        gpu_layers=
                            gpu_layers,
                        tensor_split=
                            tensor_split,
                    )
                )

            except PlacementCalibrationError as error:
                failures.append(
                    f"attempt {attempt}: {error}"
                )

                if gpu_layers <= 0:
                    break

                gpu_layers = max(
                    0,
                    gpu_layers - 1,
                )
                continue

            deficits = {
                device_id: max(
                    0,
                    target
                    - free_vram[
                        device_id
                    ],
                )
                for (
                    device_id,
                    target,
                ) in targets.items()
            }

            total_deficit = sum(
                deficits.values()
            )

            if total_deficit == 0:
                if (
                    image_id is not None
                    and not plan.custom_tensor_split
                ):
                    profile_fingerprint = (
                        self.cache.save(
                            plan,
                            image_id=
                                image_id,
                            gpu_layers=
                                gpu_layers,
                            tensor_split=
                                tensor_split,
                            offload_units=
                                offload_units,
                            free_vram_mb=
                                free_vram,
                            target_free_vram_mb=
                                targets,
                        )
                    )

                return self._apply_result(
                    plan,
                    gpu_layers=
                        gpu_layers,
                    tensor_split=
                        tensor_split,
                    attempts=attempt,
                    offload_units=
                        offload_units,
                    free_vram=
                        free_vram,
                    targets=targets,
                    calibration_source=
                        calibration_source,
                    profile_fingerprint=
                        profile_fingerprint,
                )

            failures.append(
                "attempt "
                f"{attempt}: "
                + ", ".join(
                    (
                        f"{device_id} "
                        f"free={free_vram[device_id]} "
                        f"target={targets[device_id]} "
                        f"deficit={deficits[device_id]}"
                    )
                    for device_id
                    in plan.gpu_devices
                )
            )

            next_layers = (
                reduce_gpu_layers_for_deficit(
                    current_gpu_layers=
                        gpu_layers,
                    offload_units=
                        offload_units,
                    estimated_model_mb=
                        plan.estimated_model_mb,
                    total_deficit_mb=
                        total_deficit,
                )
            )

            if (
                next_layers
                == gpu_layers
                and gpu_layers > 0
            ):
                next_layers = (
                    gpu_layers - 1
                )

            gpu_layers = next_layers

        raise PlacementCalibrationError(
            "MGAI could not find a safe explicit "
            "GPU placement within the bounded "
            f"{self.max_attempts}-attempt calibration. "
            + " | ".join(failures)
        )

    def _probe_offload_units(
        self,
        plan: LaunchPlan,
        *,
        image: str,
    ) -> int:
        name = (
            "mgai-cal-meta-"
            + uuid4().hex[:10]
        )

        spec = ManagedContainerSpec(
            image=image,
            container_name=name,
            host_port=plan.host_port,
            container_port=8080,
            gpu_devices=(),
            volumes=(
                (
                    f"{plan.host_models_directory}"
                    ":/models:ro"
                ),
            ),
            labels=(
                "mgai.calibration=true",
                (
                    "mgai.calibration_kind="
                    "metadata"
                ),
            ),
            command=(
                "--host",
                "0.0.0.0",
                "--port",
                "8080",
                "--model",
                plan.runtime_model_path,
                "--alias",
                plan.model_file,
                "--ctx-size",
                "128",
                "--parallel",
                "1",
                "--device",
                "none",
                "--gpu-layers",
                "0",
                "--fit",
                "off",
                "--no-warmup",
                "--log-verbose",
            ),
        )

        try:
            logs = self._launch_and_wait(
                spec
            )

            assigned = [
                int(value)
                for value in re.findall(
                    (
                        r"layer\s+(\d+)\s+"
                        r"assigned to device"
                    ),
                    logs,
                    flags=re.IGNORECASE,
                )
            ]

            if assigned:
                return max(
                    assigned
                ) + 1

            match = re.search(
                r"\bn_layer\s*=\s*(\d+)",
                logs,
                flags=re.IGNORECASE,
            )

            if match is not None:
                # llama.cpp has one additional output
                # offload unit beyond repeating blocks.
                return (
                    int(match.group(1))
                    + 1
                )

            raise PlacementCalibrationError(
                "Could not determine llama.cpp "
                "offload-unit count from metadata "
                "probe logs."
            )

        finally:
            self._cleanup(
                name
            )

    def _run_candidate(
        self,
        plan: LaunchPlan,
        *,
        image: str,
        gpu_layers: int,
        tensor_split: list[float],
    ) -> dict[str, int]:
        name = (
            "mgai-cal-placement-"
            + uuid4().hex[:10]
        )

        command: list[str] = [
            "--host",
            "0.0.0.0",
            "--port",
            "8080",
            "--model",
            plan.runtime_model_path,
            "--alias",
            plan.model_file,
            "--ctx-size",
            str(plan.context_length),
            "--parallel",
            "1",
            "--gpu-layers",
            str(gpu_layers),
            "--fit",
            "off",
            "--device",
            ",".join(
                f"CUDA{index}"
                for index, _
                in enumerate(
                    plan.gpu_devices
                )
            ),
            "--split-mode",
            "layer",
            "--tensor-split",
            ",".join(
                f"{value:.6f}"
                for value
                in tensor_split
            ),
            "--no-warmup",
            "--log-verbose",
        ]

        spec = ManagedContainerSpec(
            image=image,
            container_name=name,
            host_port=plan.host_port,
            container_port=8080,
            gpu_devices=tuple(
                plan.gpu_devices
            ),
            volumes=(
                (
                    f"{plan.host_models_directory}"
                    ":/models:ro"
                ),
            ),
            labels=(
                "mgai.calibration=true",
                (
                    "mgai.calibration_kind="
                    "placement"
                ),
            ),
            command=tuple(command),
        )

        try:
            self._launch_and_wait(
                spec
            )

            if self.settle_seconds:
                self.sleep(
                    self.settle_seconds
                )

            return self._current_free_vram(
                plan
            )

        finally:
            self._cleanup(
                name
            )

    def _launch_and_wait(
        self,
        spec: ManagedContainerSpec,
    ) -> str:
        created = (
            self.docker.create_container(
                spec
            )
        )

        if not created.success:
            raise PlacementCalibrationError(
                created.error
                or (
                    "Calibration container "
                    "creation failed."
                )
            )

        started = (
            self.docker.start_container(
                spec.container_name
            )
        )

        if not started.success:
            raise PlacementCalibrationError(
                started.error
                or (
                    "Calibration container "
                    "start failed."
                )
            )

        deadline = (
            time.monotonic()
            + self.startup_timeout_seconds
        )

        latest_logs = ""

        while (
            time.monotonic()
            < deadline
        ):
            inspection = (
                self.docker.
                inspect_container(
                    spec.container_name
                )
            )

            if inspection.error:
                raise (
                    PlacementCalibrationError(
                        inspection.error
                    )
                )

            logs = self.docker.container_logs(
                spec.container_name,
                tail=5000,
            )

            if logs.success:
                latest_logs = logs.output

                if (
                    "listening on"
                    in latest_logs.lower()
                ):
                    return latest_logs

            if (
                inspection.exists
                and not inspection.running
                and inspection.state
                in {
                    "exited",
                    "dead",
                }
            ):
                raise PlacementCalibrationError(
                    "Calibration container exited "
                    "before becoming ready. "
                    + latest_logs[-3000:]
                )

            self.sleep(0.5)

        raise PlacementCalibrationError(
            "Calibration container did not "
            "become ready before timeout. "
            + latest_logs[-3000:]
        )

    def _current_free_vram(
        self,
        plan: LaunchPlan,
    ) -> dict[str, int]:
        inventory = (
            self.inventory_loader()
        )

        by_id = {
            device.device_id:
                device
            for device
            in inventory.devices
        }

        result: dict[
            str,
            int,
        ] = {}

        for device_id in plan.gpu_devices:
            device = by_id.get(
                device_id
            )

            if (
                device is None
                or device.free_vram_mb
                is None
            ):
                raise PlacementCalibrationError(
                    "Live VRAM telemetry is "
                    "unavailable for selected GPU "
                    f"{device_id}."
                )

            result[device_id] = int(
                device.free_vram_mb
            )

        return result

    def _apply_result(
        self,
        plan: LaunchPlan,
        *,
        gpu_layers: int,
        tensor_split: list[float],
        attempts: int,
        offload_units: int,
        free_vram: dict[str, int],
        targets: dict[str, int],
        calibration_source: str,
        profile_fingerprint: str | None,
    ) -> LaunchPlan:
        selected = [
            allocation.model_copy(
                update={
                    "tensor_share":
                        tensor_split[index],
                }
            )
            for (
                index,
                allocation,
            ) in enumerate(
                plan.selected_gpus
            )
        ]

        runtime_args = [
            "--ctx-size",
            str(plan.context_length),
            "--gpu-layers",
            str(gpu_layers),
            "--fit",
            "off",
            "--split-mode",
            "layer",
            "--tensor-split",
            ",".join(
                f"{value:.6f}"
                for value
                in tensor_split
            ),
        ]

        margin_text = ", ".join(
            (
                f"{device_id}: "
                f"{free_vram[device_id]} MiB "
                f"free / {targets[device_id]} "
                "MiB target"
            )
            for device_id
            in plan.gpu_devices
        )

        return plan.model_copy(
            update={
                "placement_authority":
                    PlacementAuthority.
                    MGAI_EXPLICIT,
                "gpu_layers":
                    gpu_layers,
                "offload_units":
                    offload_units,
                "calibration_attempts":
                    attempts,
                "calibration_source":
                    calibration_source,
                "calibration_profile_fingerprint":
                    profile_fingerprint,
                "tensor_split":
                    tensor_split,
                "selected_gpus":
                    selected,
                "runtime_args":
                    runtime_args,
                "reason": (
                    plan.reason
                    + (
                        " MGAI restored and physically "
                        "reverified cached placement "
                        if calibration_source
                        == "restored_cache"
                        else
                        " MGAI auto-calibrated "
                    )
                    + f"{gpu_layers}/"
                    f"{offload_units} llama.cpp "
                    "offload units with explicit "
                    "heterogeneous placement. "
                    + margin_text
                    + "."
                ),
            }
        )

    def _cleanup(
        self,
        container_name: str,
    ) -> None:
        inspection = (
            self.docker.inspect_container(
                container_name
            )
        )

        if not inspection.exists:
            return

        if inspection.running:
            self.docker.stop_container(
                container_name,
                timeout_seconds=5,
            )

        inspection = (
            self.docker.inspect_container(
                container_name
            )
        )

        if inspection.exists:
            self.docker.remove_container(
                container_name
            )
