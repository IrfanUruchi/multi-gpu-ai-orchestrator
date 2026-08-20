from __future__ import annotations

import asyncio

from typing import Any

from backend.hardware.providers.system import (
    detect_system,
)
from backend.launch.capability_bridge import (
    build_planner_capability_context,
)
from backend.launch.calibration import (
    LlamaCppPlacementCalibrator,
    PlacementCalibrationError,
)
from backend.launch.admission import (
    build_admission_evidence,
    build_admission_inventory,
    build_live_resource_snapshot,
    enforce_transitional_admission,
)
from backend.launch.inventory import (
    load_gpu_inventory,
)
from backend.launch.models import (
    GPUInventoryResponse,
    LaunchGoalsResponse,
    LaunchPlan,
    LaunchRequest,
    LaunchResponse,
    PlannerCapabilityContext,
)
from backend.launch.planner import (
    RegistryLaunchPlanner,
)
from backend.launch.runtime_api import (
    RuntimeInstanceAPI,
)
from backend.model_registry.service import (
    ModelRegistryService,
)
from backend.runtime_packs.models import (
    RuntimePackView,
)
from backend.runtime_packs.service import (
    RuntimePackService,
)




# RUNTIME_REQUIREMENT_V2_1A1


class RuntimePackRequiredError(
    RuntimeError
):
    def __init__(
        self,
        pack: RuntimePackView,
    ) -> None:
        self.pack = pack

        super().__init__(
            f"Runtime pack '{pack.pack_id}' "
            "must be installed before launch."
        )

    def as_detail(
        self,
    ) -> dict[str, Any]:
        return {
            "code": "runtime_pack_required",
            "message": str(self),
            "runtime_id": self.pack.pack_id,
            "pack_id": self.pack.pack_id,
            "display_name": (
                self.pack.display_name
            ),
            "status": self.pack.status,
            "installed": self.pack.installed,
            "installable": self.pack.installable,
            "compatible": self.pack.compatible,
            "auto_install": False,
            "install_endpoint": (
                "/api/v1/runtime-packs/"
                f"{self.pack.pack_id}/install"
            ),
        }


class PlannerLaunchService:
    def __init__(
        self,
        *,
        registry: (
            ModelRegistryService | None
        ) = None,
        planner: (
            RegistryLaunchPlanner | None
        ) = None,
        runtime_api: (
            RuntimeInstanceAPI | None
        ) = None,
        runtime_packs: (
            RuntimePackService | None
        ) = None,
        calibrator: (
            LlamaCppPlacementCalibrator | None
        ) = None,
    ) -> None:
        self.registry = (
            registry
            or ModelRegistryService()
        )

        self.planner = (
            planner
            or RegistryLaunchPlanner()
        )

        self.runtime_api = (
            runtime_api
            or RuntimeInstanceAPI()
        )

        self.runtime_packs = (
            runtime_packs
            or RuntimePackService()
        )

        self.calibrator = (
            calibrator
            or LlamaCppPlacementCalibrator()
        )

        # ATOMIC_ADMISSION_V2_3A3
        #
        # Serialize snapshot -> plan -> initial reservation
        # inside this control-plane process.
        #
        # Runtime lifecycle operations outside planner-driven
        # launch are intentionally NOT protected by this lock.
        self._admission_lock = asyncio.Lock()

    def inventory(
        self,
    ) -> GPUInventoryResponse:
        return GPUInventoryResponse(
            inventory=load_gpu_inventory()
        )

    def goals(
        self,
    ) -> LaunchGoalsResponse:
        return LaunchGoalsResponse(
            goals={
                "balanced": (
                    "Balanced context, latency, "
                    "and memory usage."
                ),
                "capacity": (
                    "Prefer larger context and "
                    "maximum model capacity."
                ),
                "throughput": (
                    "Prefer smaller context and "
                    "higher token throughput."
                ),
            }
        )

    # CAPABILITY_EVIDENCE_V2_4A2
    def _build_capability_context(
        self,
        inventory: GPUInventory,
    ) -> PlannerCapabilityContext | None:
        """
        Build observational capability evidence.

        V2.4A2 MUST NOT introduce a new launch failure mode.
        Runtime Pack / bridge failure therefore produces no
        evidence and leaves the frozen planning path intact.

        Capability truth becomes admission-authoritative only
        in a later milestone.
        """
        list_packs = getattr(
            self.runtime_packs,
            "list_packs",
            None,
        )

        if not callable(
            list_packs
        ):
            return None

        try:
            runtime_packs = (
                list_packs()
            )

            return (
                build_planner_capability_context(
                    inventory=inventory,
                    runtime_packs=runtime_packs,
                )
            )

        except Exception:
            return None

    def _planner_plan(
        self,
        *,
        model: Any,
        request: LaunchRequest,
        inventory: GPUInventory,
        runtime_instances: list[
            dict[str, Any]
        ],
        ram_available_mb: int | None,
        capability_context: (
            PlannerCapabilityContext | None
        ),
    ) -> LaunchPlan:
        kwargs: dict[str, Any] = {
            "model": model,
            "request": request,
            "inventory": inventory,
            "runtime_instances":
                runtime_instances,
            "ram_available_mb":
                ram_available_mb,
        }

        if capability_context is not None:
            kwargs[
                "capability_context"
            ] = capability_context

        return self.planner.plan(
            **kwargs
        )

    async def plan(
        self,
        request: LaunchRequest,
    ) -> LaunchPlan:
        model = self.registry.require_model(
            request.model_id
        )

        inventory = load_gpu_inventory()

        instances = (
            await self.runtime_api.
            list_instances()
        )

        system = detect_system()

        # LIVE_ADMISSION_SNAPSHOT_V2_3A1
        #
        # Build one authoritative point-in-time resource
        # view before planning. A1 intentionally preserves
        # existing planner behavior: the planner receives the
        # same inventory, instance records, and available RAM,
        # now carried through a typed snapshot boundary.
        snapshot = build_live_resource_snapshot(
            inventory=inventory,
            runtime_instances=instances,
            ram_available_mb=(
                system.ram_available_mb
            ),
        )

        # CAPABILITY_EVIDENCE_V2_4A2
        #
        # Build exactly once from the untouched physical
        # inventory + one Runtime Pack snapshot.
        #
        # Transitional admission masking may alter free VRAM
        # visibility for placement, but it MUST NOT alter
        # hardware/runtime capability truth.
        capability_context = (
            self._build_capability_context(
                snapshot.inventory
            )
        )

        planning_inventory = (
            build_admission_inventory(
                snapshot=snapshot,
                request=request,
            )
        )

        plan = self._planner_plan(
            model=model,
            request=request,
            inventory=planning_inventory,
            runtime_instances=(
                snapshot.runtime_instances
            ),
            ram_available_mb=(
                snapshot.ram_available_mb
            ),
            capability_context=(
                capability_context
            ),
        )

        transition_forced_cpu_fallback = False

        if (
            request.conflict_policy.value
            == "coexist"
            and request.execution_target.value
            == "auto"
            and not request.gpu_device_ids
            and snapshot.transitional_gpu_ids
            and plan.execution_mode.value
            == "cpu_only"
        ):
            # A masked transitional GPU may have caused AUTO
            # to fall back to CPU. Re-plan once against the
            # untouched physical snapshot purely to determine
            # whether CPU_ONLY would have been chosen anyway.
            raw_plan = self._planner_plan(
                model=model,
                request=request,
                inventory=snapshot.inventory,
                runtime_instances=(
                    snapshot.runtime_instances
                ),
                ram_available_mb=(
                    snapshot.ram_available_mb
                ),
                capability_context=(
                    capability_context
                ),
            )

            transition_forced_cpu_fallback = (
                raw_plan.execution_mode.value
                != "cpu_only"
            )

            if not transition_forced_cpu_fallback:
                # Preserve the reason/evidence from the real
                # unmasked placement when the transition had
                # no effect on the execution class.
                plan = raw_plan

        enforce_transitional_admission(
            snapshot=snapshot,
            request=request,
            selected_gpu_ids=(
                plan.gpu_devices
            ),
            reusable_instance_id=(
                plan.reusable_instance_id
            ),
            execution_mode=(
                plan.execution_mode.value
            ),
            auto_cpu_fallback_caused_by_transition=(
                transition_forced_cpu_fallback
            ),
        )

        plan = plan.model_copy(
            update={
                "admission_evidence":
                    build_admission_evidence(
                        snapshot=snapshot,
                        request=request,
                        selected_gpu_ids=(
                            plan.gpu_devices
                        ),
                        reusable_instance_id=(
                            plan.
                            reusable_instance_id
                        ),
                    ),
            }
        )

        return plan

    def _require_runtime_ready(
        self,
        plan: LaunchPlan,
    ) -> None:
        """
        Runtime Packs own installation.

        Planner-driven launch must never pull a runtime
        image implicitly.

        A reusable managed instance already owns its
        container, so it does not require provisioning
        a new image at this boundary.
        """
        if (
            plan.reusable_instance_id
            is not None
        ):
            return

        pack = self.runtime_packs.get_pack(
            plan.runtime_id
        )

        if (
            pack.installed
            and pack.status == "ready"
        ):
            return

        raise RuntimePackRequiredError(
            pack
        )

    async def _cleanup_unverified_instance(
        self,
        instance_id: str,
    ) -> None:
        """
        Preserve container ownership until Docker cleanup
        succeeds.

        Order is important:
        stop -> remove container -> delete record.
        """
        await self.runtime_api.stop_instance(
            instance_id
        )

        await (
            self.runtime_api.
            remove_instance_container(
                instance_id
            )
        )

        await self.runtime_api.delete_instance(
            instance_id
        )

    async def _admit_and_execute_initial(
        self,
        request: LaunchRequest,
    ) -> tuple[
        LaunchPlan,
        dict[str, Any],
        bool,
        bool,
    ]:
        plan = await self.plan(
            request
        )

        self._require_runtime_ready(
            plan
        )

        # PERMANENT_PLACEMENT_VERIFICATION_V2_2C
        #
        # Active matching instances retain the zero-load
        # reuse path. Inactive instances are not restarted
        # because the immutable Docker command may predate
        # the current typed placement contract.
        requires_calibration = (
            self.calibrator.
            requires_calibration(
                plan
            )
        )

        if requires_calibration:
            if plan.reusable_instance_id is not None:
                reusable = (
                    await self.runtime_api.get_instance(
                        plan.reusable_instance_id
                    )
                )

                reusable_status = reusable.get(
                    "status"
                )

                if hasattr(
                    reusable_status,
                    "value",
                ):
                    reusable_status = (
                        reusable_status.value
                    )

                if str(
                    reusable_status
                ).lower() not in {
                    "running",
                    "starting",
                    "healthy",
                }:
                    plan = plan.model_copy(
                        update={
                            "reusable_instance_id":
                                None,
                        }
                    )

            if plan.reusable_instance_id is None:
                # V2.2C cache-hit fast path:
                # restore learned placement but DO NOT
                # load a temporary candidate.
                cached_plan = (
                    await asyncio.to_thread(
                        self.calibrator.
                        restore_cached_plan,
                        plan,
                    )
                )

                if cached_plan is not None:
                    plan = cached_plan

                else:
                    # First learning run keeps the B1/B2
                    # bounded temporary calibration path.
                    plan = (
                        await asyncio.to_thread(
                            self.calibrator.
                            calibrate,
                            plan,
                        )
                    )

        instance, reused = (
            await self.runtime_api.
            execute_plan(plan)
        )

        return (
            plan,
            instance,
            reused,
            requires_calibration,
        )

    async def launch(
        self,
        request: LaunchRequest,
    ) -> LaunchResponse:
        # ATOMIC_ADMISSION_V2_3A3
        #
        # Another planner-driven launch cannot obtain a
        # second pre-reservation snapshot while this request
        # is calibrating and establishing its first managed
        # runtime record.
        #
        # The lock is released as soon as execute_plan()
        # returns. From that point onward A2 transitional
        # ownership / live telemetry protects later launches.
        async with self._admission_lock:
            (
                plan,
                instance,
                reused,
                requires_calibration,
            ) = (
                await self.
                _admit_and_execute_initial(
                    request
                )
            )

        # PERMANENT_RECOVERY_V2_2D1_D2
        #
        # Only a measured hard-reserve violation triggers
        # automatic placement correction. D2 first attempts
        # useful per-GPU redistribution while preserving total
        # GPU layers; D1 remains the bounded fallback.
        # Docker failures,
        # telemetry failures, disappearing containers, and
        # readiness timeouts remain explicit errors instead
        # of blindly changing placement.
        if (
            requires_calibration
            and not reused
            and plan.reusable_instance_id
            is None
        ):
            max_recovery_attempts = 2

            while True:
                instance_id = (
                    instance.get(
                        "instance_id"
                    )
                )

                container_name = (
                    instance.get(
                        "container_name"
                    )
                )

                if (
                    not isinstance(
                        instance_id,
                        str,
                    )
                    or not instance_id
                    or not isinstance(
                        container_name,
                        str,
                    )
                    or not container_name
                ):
                    raise PlacementCalibrationError(
                        "Permanent runtime creation did "
                        "not return the instance/container "
                        "identity required for placement "
                        "verification."
                    )

                try:
                    verification = (
                        await asyncio.to_thread(
                            self.calibrator.
                            verify_permanent,
                            plan,
                            container_name=
                                container_name,
                        )
                    )

                except Exception:
                    # Unknown infrastructure/runtime failure:
                    # preserve D1 semantics and do NOT guess
                    # that fewer GPU layers would repair it.
                    self.calibrator.invalidate_cached_plan(
                        plan
                    )

                    await (
                        self.
                        _cleanup_unverified_instance(
                            instance_id
                        )
                    )

                    raise

                plan = (
                    self.calibrator.
                    apply_permanent_verification(
                        plan,
                        verification,
                    )
                )

                if (
                    verification.get(
                        "status"
                    )
                    != "unsafe"
                ):
                    if (
                        plan.recovery_attempts
                        > 0
                    ):
                        plan = (
                            self.calibrator.
                            persist_recovered_profile(
                                plan,
                                verification,
                            )
                        )

                    # Return the newest persisted runtime
                    # state after the exact permanent
                    # container has become healthy.
                    instance = (
                        await self.runtime_api.
                        get_instance(
                            instance_id
                        )
                    )

                    break

                # The exact permanent process violated a
                # HARD reserve. The cached winner is no longer
                # trustworthy under present conditions.
                self.calibrator.invalidate_cached_plan(
                    plan
                )

                eligible = (
                    self.calibrator.
                    can_recover_permanent(
                        plan
                    )
                )

                exhausted = (
                    plan.recovery_attempts
                    >= max_recovery_attempts
                )

                if (
                    not eligible
                    or exhausted
                ):
                    await (
                        self.
                        _cleanup_unverified_instance(
                            instance_id
                        )
                    )

                    raise PlacementCalibrationError(
                        "Permanent heterogeneous "
                        "placement violated a hard "
                        "scheduler VRAM reserve and "
                        "automatic recovery was "
                        + (
                            "not eligible for this "
                            "execution contract."
                            if not eligible
                            else
                            "exhausted after "
                            f"{max_recovery_attempts} "
                            "bounded attempts."
                        )
                    )

                recovery_plan = (
                    self.calibrator.
                    build_next_permanent_recovery_plan(
                        plan,
                        verification,
                    )
                )

                # Preserve ownership until Docker cleanup
                # succeeds:
                # stop -> remove container -> delete record.
                await (
                    self.
                    _cleanup_unverified_instance(
                        instance_id
                    )
                )

                plan = recovery_plan

                instance, retry_reused = (
                    await self.runtime_api.
                    execute_plan(
                        plan
                    )
                )

                if retry_reused:
                    raise PlacementCalibrationError(
                        "Permanent recovery unexpectedly "
                        "reused an existing runtime "
                        "instead of provisioning the "
                        "corrected typed placement."
                    )

                reused = False

        return LaunchResponse(
            plan=plan,
            instance=instance,
            reused=reused,
        )
