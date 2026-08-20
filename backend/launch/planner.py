from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

from backend.launch.models import (
    ConflictPolicy,
    ExecutionMode,
    ExecutionTarget,
    GPUAllocation,
    GPUDevice,
    GPUInventory,
    GPUMode,
    LaunchGoal,
    LaunchPlan,
    LaunchRequest,
    PlacementAuthority,
    PoolPressureEvidence,
    PoolPressureGPUState,
    PlannerCapabilityContext,
)
from backend.model_registry.models import (
    ModelStatus,
    RegisteredModel,
)

from backend.runtime_selection.authority import (
    RuntimeAuthorityError,
    provider_for_runtime,
    select_production_launch_runtime,
)

from backend.runtime_selection.reuse_authority import (
    evaluate_active_reuse_semantics,
)
from backend.runtime_selection.reuse_reserve import (
    derive_active_reuse_reserve,
)


from backend.launch.execution_domain_eligibility import (
    derive_execution_domain_eligibility,
)
from backend.runtime_selection.domain_authority import (
    ProductionDomainAuthorityError,
    ProductionDomainSelection,
    select_production_execution_domain,
)


class LaunchPlannerError(Exception):
    pass


class RegistryLaunchPlanner:
    PLANNER_ID = "registry-auto-v2"

    # SMART_AUTO_V2_1B
    #
    # Automatic hybrid placement should use a GPU only when
    # its safe VRAM contribution is meaningful enough to
    # justify occupying the accelerator.
    #
    # Explicit HYBRID / GPU selections are not affected.
    AUTO_MIN_GPU_CONTRIBUTION_MB = 1024
    AUTO_MIN_GPU_CONTRIBUTION_FRACTION = 0.15

    # MULTI_RESIDENT_V1
    #
    # These states still reserve their assigned GPU resources.
    # A stopped/error/containerless record does not.
    GPU_HOLDING_STATUSES = frozenset(
        {
            "running",
            "starting",
            "restarting",
            "stopping",
            "healthy",
        }
    )

    # FRESH_RUNTIME_AUTHORITY_V2_4B2
    #
    # Fresh execution contracts come from the centralized
    # runtime-selection authority.
    #
    # Active managed reuse deliberately does NOT call this:
    # persisted execution contracts remain authoritative
    # under frozen V2.2E1 reuse semantics.
    @classmethod
    def _fresh_runtime_contract(
        cls,
        *,
        model: RegisteredModel,
        execution_class: str,
    ) -> str:
        try:
            selection = (
                select_production_launch_runtime(
                    model_format=(
                        cls._model_format(
                            model
                        )
                    ),
                    execution_class=(
                        execution_class
                    ),
                )
            )

        except RuntimeAuthorityError as error:
            raise LaunchPlannerError(
                str(error)
            ) from error

        return selection.runtime_id


    # FRESH_PROVIDER_BOUNDARY_V2_4C3
    #
    # Fresh execution devices must belong to the provider
    # domain owned by the selected production runtime.
    #
    # This is independent of optional capability evidence:
    # capability truth remains an additional eligibility gate,
    # not the mechanism preventing cross-provider sharding.
    #
    # Active managed reuse returns before this path and remains
    # authoritative under the frozen reuse contract.
    @staticmethod
    def _fresh_gpu_provider(
        *,
        runtime_id: str,
    ) -> str:
        provider = (
            provider_for_runtime(
                runtime_id
            )
        )

        if (
            provider is None
            or provider == "cpu"
        ):
            raise LaunchPlannerError(
                "Fresh GPU runtime "
                f"'{runtime_id}' has no valid "
                "accelerator provider domain."
            )

        return provider

    @staticmethod
    def _device_matches_provider(
        *,
        device: GPUDevice,
        provider: str,
    ) -> bool:
        return (
            str(
                device.vendor or ""
            )
            .strip()
            .lower()
            == provider
        )



    @classmethod
    def _fresh_execution_domain_contract(
        cls,
        *,
        model: RegisteredModel,
        request: LaunchRequest,
        capability_context: PlannerCapabilityContext,
    ) -> ProductionDomainSelection:
        """
        V2.5B3A capability-backed fresh-domain authority.

        A2 owns eligibility.

        B1 owns current production-domain choice.

        Planner remains authoritative for explicit physical-ID
        validation and placement.

        Runtime Packs remain readiness/lifecycle authority.

        Final runtime assignment remains frozen after
        placement so Smart AUTO CPU fallback is unchanged.
        """

        eligibility = (
            derive_execution_domain_eligibility(
                capability_context=(
                    capability_context
                ),
                model_format=(
                    cls._model_format(
                        model
                    )
                ),
                execution_target=(
                    request.execution_target
                ),
                requested_device_ids=(
                    request.gpu_device_ids
                ),
            )
        )

        try:
            return (
                select_production_execution_domain(
                    execution_target=(
                        request.execution_target
                    ),
                    eligibility=eligibility,
                )
            )

        except (
            ProductionDomainAuthorityError
        ) as error:
            # EXPLICIT_CAPABILITY_ERROR_COMPAT_V2_5B3A
            #
            # Preserve the frozen planner-facing diagnostic
            # for a KNOWN explicit physical GPU that A2 says
            # cannot participate in any eligible execution
            # domain.
            #
            # Unknown IDs have already been rejected against
            # full physical inventory before this helper is
            # called.
            #
            # Do NOT translate
            # accelerator_not_production_selectable:
            # staged AMD/Intel/Vulkan execution must remain
            # visibly blocked by B1 production policy.
            if (
                request.gpu_device_ids
                and error.code
                == "no_eligible_domain"
            ):
                raise LaunchPlannerError(
                    "Selected GPU device(s) are not "
                    "capability-compatible with any "
                    "currently production-authorized "
                    "execution domain: "
                    + ", ".join(
                        request.gpu_device_ids
                    )
                    + "."
                ) from error

            raise LaunchPlannerError(
                str(error)
            ) from error


    def plan(
        self,
        *,
        model: RegisteredModel,
        request: LaunchRequest,
        inventory: GPUInventory,
        runtime_instances: list[dict[str, Any]],
        ram_available_mb: int | None = None,
        # CAPABILITY_EVIDENCE_V2_4A2
        capability_context: (
            PlannerCapabilityContext | None
        ) = None,
    ) -> LaunchPlan:
        if model.status != ModelStatus.AVAILABLE:
            raise LaunchPlannerError(
                f"Model '{model.model_id}' is "
                f"'{model.status.value}', not available."
            )

        all_devices = sorted(
            inventory.devices,
            key=lambda device: (
                device.performance_score,
                device.total_vram_mb,
            ),
            reverse=True,
        )

        # ACTIVE_REUSE_AUTHORITY_V2_2E1
        #
        # Immutable request/model estimates are resolved before
        # new-placement capacity math so an already-serving model
        # cannot consume its own GPU VRAM and convince AUTO that
        # the same request should instead be CPU-only.
        context_length = self._context_length(
            model=model,
            request=request,
        )

        model_mb = math.ceil(
            model.size_bytes / 1024 / 1024
        )

        context_mb = self._estimate_context_mb(
            model=model,
            context_length=context_length,
        )

        runtime_overhead_mb = 384

        working_set_mb = math.ceil(
            model_mb * 1.05
            + context_mb
            + runtime_overhead_mb
        )

        active_reusable = (
            self._find_reusable_instance(
                model=model,
                runtime_instances=
                    runtime_instances,
            )
        )

        if (
            active_reusable is not None
            and self._status(
                active_reusable
            )
            in self.GPU_HOLDING_STATUSES
            and self._active_reuse_compatible(
                active_reusable,
                model=model,
                request=request,
                context_length=
                    context_length,
            )
        ):
            reuse_plan = self._plan_from_active_reuse(
                model=model,
                request=request,
                inventory=inventory,
                instance=active_reusable,
                context_length=context_length,
                model_mb=model_mb,
                context_mb=context_mb,
                runtime_overhead_mb=
                    runtime_overhead_mb,
                working_set_mb=working_set_mb,
                ram_available_mb=
                    ram_available_mb,
            )
            # CAPABILITY_EVIDENCE_V2_4A2
            # Attach evidence only after the frozen reuse decision is complete.
            return reuse_plan.model_copy(
                update={
                    "capability_evidence": (
                        capability_context
                    ),
                }
            )

        # FRESH_GPU_RUNTIME_AUTHORITY_V2_4B2
        # FRESH_EXECUTION_DOMAIN_BOUNDARY_V2_5B3A
        #
        # Transitional compatibility contract:
        #
        # capability_context is None:
        #     preserve exact legacy CUDA/provider authority
        #
        # capability_context exists:
        #     frozen A2 + B1 own the early execution-domain
        #     boundary.
        #
        # Final runtime assignment stays frozen after
        # placement, preserving Smart AUTO CPU fallback.
        gpu_runtime_id: str | None = None
        gpu_provider: str | None = None

        if (
            request.execution_target
            != ExecutionTarget.CPU_ONLY
            and capability_context is None
        ):
            gpu_runtime_id = (
                self._fresh_runtime_contract(
                    model=model,
                    execution_class="gpu",
                )
            )

            gpu_provider = (
                self._fresh_gpu_provider(
                    runtime_id=(
                        gpu_runtime_id
                    ),
                )
            )

        # CAPABILITY_ELIGIBILITY_V2_4B1
        #
        # V2.4A1/A2 established Runtime Packs as capability
        # truth and threaded that truth into the planner.
        #
        # B1 is the first authoritative consumer.
        #
        # IMPORTANT:
        # Runtime SELECTION is intentionally unchanged here.
        #
        # The production launch adapters that this planner
        # already emits remain:
        #
        #   GPU path -> llamacpp-cuda
        #   CPU path -> llamacpp-cpu
        #
        # Capability truth may now say that one of those
        # existing execution contracts is impossible for
        # the model/device. It may NOT choose a new runtime
        # family in this milestone.
        #
        # Compatibility controls PLAN eligibility.
        #
        # Installed/ready state does NOT control planning:
        # PlannerLaunchService._require_runtime_ready remains
        # the explicit launch-time installation gate.
        #
        # Active managed reuse already returned above this
        # block and remains authoritative.
        # GPULESS_AUTO_CPU_FALLBACK_V2_7R6B3
        #
        # A successful zero-accelerator inventory is valid
        # hardware truth.
        #
        # Default AUTO may continue with an empty candidate
        # set so the existing Smart AUTO placement policy can
        # transition HYBRID_CPU_OFFLOAD -> CPU_ONLY.
        #
        # Any explicit accelerator intent remains fail-closed.
        gpu_less_auto = (
            not all_devices
            and request.execution_target
            == ExecutionTarget.AUTO
            and request.gpu_mode
            == GPUMode.AUTO
            and not request.gpu_device_ids
            and request.tensor_split is None
        )

        if (
            not all_devices
            and request.execution_target
            != ExecutionTarget.CPU_ONLY
            and not gpu_less_auto
        ):
            raise LaunchPlannerError(
                "No GPUs are available."
            )

        if (
            request.execution_target
            == ExecutionTarget.CPU_ONLY
            or gpu_less_auto
        ):
            selected_candidates = []

        else:
            # EXPLICIT_DEVICE_VALIDATION_V2_5B3A
            #
            # Unknown and duplicate physical IDs remain planner
            # authority.
            #
            # Validate against the COMPLETE physical inventory
            # before A2/B1 may narrow the execution domain.
            explicitly_requested = None

            if request.gpu_device_ids:
                explicitly_requested = (
                    self._resolve_requested_devices(
                        request=request,
                        devices=all_devices,
                    )
                )

            if capability_context is None:
                # LEGACY_NO_CAPABILITY_CONTEXT_V2_5B3A
                #
                # Direct/legacy planner callers without trusted
                # Runtime Pack capability evidence retain the
                # exact shipped provider-boundary behavior.
                assert (
                    gpu_runtime_id
                    is not None
                )

                assert (
                    gpu_provider
                    is not None
                )

                if (
                    explicitly_requested
                    is not None
                ):
                    provider_blocked = [
                        device
                        for device
                        in explicitly_requested
                        if not self.
                        _device_matches_provider(
                            device=device,
                            provider=(
                                gpu_provider
                            ),
                        )
                    ]

                    if provider_blocked:
                        blocked_text = ", ".join(
                            (
                                f"{device.name} "
                                f"({device.device_id}; "
                                f"vendor={device.vendor})"
                            )
                            for device
                            in provider_blocked
                        )

                        raise LaunchPlannerError(
                            "Selected GPU device(s) are "
                            "outside provider domain "
                            f"'{gpu_provider}' required by "
                            f"runtime '{gpu_runtime_id}': "
                            f"{blocked_text}."
                        )

                    selected_candidates = (
                        explicitly_requested
                    )

                else:
                    candidate_devices = [
                        device
                        for device
                        in all_devices
                        if self.
                        _device_matches_provider(
                            device=device,
                            provider=(
                                gpu_provider
                            ),
                        )
                    ]

                    if not candidate_devices:
                        raise LaunchPlannerError(
                            "No detected GPU belongs to "
                            f"provider domain "
                            f"'{gpu_provider}' required by "
                            f"runtime "
                            f"'{gpu_runtime_id}'."
                        )

                    selected_candidates = (
                        self._resolve_requested_devices(
                            request=request,
                            devices=(
                                candidate_devices
                            ),
                        )
                    )

            else:
                # CAPABILITY_BACKED_DOMAIN_BOUNDARY_V2_5B3A
                #
                # A2 classifies complete execution-domain
                # alternatives.
                #
                # B1 authorizes exactly ONE current production
                # execution domain.
                #
                # Its exact physical device IDs become the
                # placement boundary.
                #
                # Physical vendor is no longer treated as
                # execution ownership when trusted capability
                # evidence exists.
                domain_selection = (
                    self.
                    _fresh_execution_domain_contract(
                        model=model,
                        request=request,
                        capability_context=(
                            capability_context
                        ),
                    )
                )

                gpu_runtime_id = (
                    domain_selection.runtime_id
                )

                if (
                    domain_selection.backend
                    == "cpu"
                ):
                    # AUTO may select the CPU domain only when
                    # no capability-eligible accelerator domain
                    # exists.
                    #
                    # Do NOT assign final runtime_id here.
                    #
                    # Frozen placement must still choose
                    # CPU_ONLY first, then frozen final-runtime
                    # authority assigns llamacpp-cpu.
                    if (
                        request.execution_target
                        != ExecutionTarget.AUTO
                    ):
                        raise LaunchPlannerError(
                            "Production domain authority "
                            "returned a CPU domain for a "
                            "GPU-required execution target."
                        )

                    if explicitly_requested:
                        raise LaunchPlannerError(
                            "Production domain authority "
                            "returned CPU while explicit "
                            "GPU devices were requested."
                        )

                    selected_candidates = []

                else:
                    domain_device_ids = set(
                        domain_selection.device_ids
                    )

                    if not domain_device_ids:
                        raise LaunchPlannerError(
                            "Production accelerator domain "
                            f"'{domain_selection.runtime_id}' "
                            "contains no physical devices."
                        )

                    if (
                        explicitly_requested
                        is not None
                    ):
                        blocked = [
                            device
                            for device
                            in explicitly_requested
                            if (
                                device.device_id
                                not in
                                domain_device_ids
                            )
                        ]

                        if blocked:
                            blocked_text = ", ".join(
                                (
                                    f"{device.name} "
                                    f"({device.device_id})"
                                )
                                for device
                                in blocked
                            )

                            raise LaunchPlannerError(
                                "Selected GPU device(s) are "
                                "not capability-compatible "
                                "with selected production "
                                "execution domain "
                                f"'{domain_selection.runtime_id}': "
                                f"{blocked_text}."
                            )

                        # Explicit caller order remains
                        # authoritative.
                        selected_candidates = (
                            explicitly_requested
                        )

                    else:
                        # Domain identity, NOT vendor identity,
                        # is the capability-backed placement
                        # boundary.
                        selected_candidates = [
                            device
                            for device
                            in all_devices
                            if (
                                device.device_id
                                in
                                domain_device_ids
                            )
                        ]

                        if not selected_candidates:
                            raise LaunchPlannerError(
                                "Selected production "
                                "execution domain "
                                f"'{domain_selection.runtime_id}' "
                                "contains no device present "
                                "in planner inventory."
                            )

        # FRAGMENTATION_AWARE_BEST_FIT_V2_3C1
        #
        # Do not establish residency preference before live
        # capacity is known. Automatic candidate ranking is
        # performed below using the same authoritative
        # allocatable VRAM consumed by placement math.

        available = {
            device.device_id: self._allocatable(
                device
            )
            for device in all_devices
        }

        # LIVE_VRAM_V2_0C2:
        #
        # Automatic placement must be based on current safe
        # free VRAM. A resident-filled GPU with no capacity
        # must not receive a token tensor share merely because
        # the physical GPU exists.
        if (
            not request.gpu_device_ids
            and request.execution_target
            != ExecutionTarget.CPU_ONLY
        ):
            selected_candidates = [
                device
                for device in selected_candidates
                if available[
                    device.device_id
                ][1] > 0
            ]

            # FRAGMENTATION_AWARE_BEST_FIT_V2_3C1
            #
            # Live physical free_vram_mb remains the
            # placement capacity authority. Resident memory
            # is already reflected in that telemetry and is
            # NEVER subtracted a second time.
            #
            # For automatic COEXIST placement with at least
            # one live managed resident:
            #
            # 1. GPUs that can fit the complete working set
            #    are considered before GPUs that cannot.
            # 2. Among complete fits, choose the tightest
            #    sufficient safe block. This preserves larger
            #    contiguous capacity elsewhere in the pool.
            # 3. If residual capacity ties under COEXIST,
            #    prefer an idle GPU.
            # 4. Performance is the final tie-breaker.
            #
            # If no single GPU fits, insufficient candidates
            # remain ordered by descending live capacity so
            # heterogeneous accumulation/sharding keeps the
            # V2.3B behavior.
            #
            # Explicit MULTI keeps capacity-first ordering
            # because positional GPU order is part of the
            # runtime/tensor-split execution contract.
            busy_gpu_ids = (
                self._active_gpu_ids(
                    runtime_instances
                )
                if request.conflict_policy
                == ConflictPolicy.COEXIST
                else set()
            )

            if (
                request.gpu_mode
                == GPUMode.AUTO
                and request.conflict_policy
                == ConflictPolicy.COEXIST
                and busy_gpu_ids
            ):
                # GOAL_AWARE_RESIDENT_PRESSURE_V2_3D2
                #
                # V2.3C remains the BALANCED/CAPACITY
                # fragmentation policy.
                #
                # THROUGHPUT changes only the ordering of
                # complete single-GPU fits:
                #
                #   idle accelerator first
                #   -> tighter sufficient residual
                #   -> higher performance
                #
                # This avoids stacking independent inference
                # workloads on an already-resident GPU when an
                # idle accelerator can serve the complete
                # working set.
                #
                # If no device fits alone, all goals retain
                # V2.3C/V2.3B capacity-descending accumulation
                # for heterogeneous sharding/hybrid fallback.
                def automatic_candidate_key(
                    device: GPUDevice,
                ) -> tuple[
                    int,
                    int,
                    int,
                    float,
                ]:
                    allocatable_mb = available[
                        device.device_id
                    ][1]

                    busy_rank = (
                        1
                        if device.device_id
                        in busy_gpu_ids
                        else 0
                    )

                    if (
                        allocatable_mb
                        >= working_set_mb
                    ):
                        residual_mb = (
                            allocatable_mb
                            - working_set_mb
                        )

                        if (
                            request.goal
                            == LaunchGoal.THROUGHPUT
                        ):
                            return (
                                0,
                                busy_rank,
                                residual_mb,
                                -device.performance_score,
                            )

                        return (
                            0,
                            residual_mb,
                            busy_rank,
                            -device.performance_score,
                        )

                    return (
                        1,
                        -allocatable_mb,
                        busy_rank,
                        -device.performance_score,
                    )

                selected_candidates = sorted(
                    selected_candidates,
                    key=automatic_candidate_key,
                )

            else:
                # Preserve V2.3B capacity-first ordering when
                # there is no live multi-resident packing
                # problem to solve. This includes:
                #
                # - ordinary AUTO with no active residents
                # - FAIL policy
                # - REPLACE policy
                # - explicit SINGLE/MULTI modes
                #
                # In particular, REPLACE must continue to
                # select the normal preferred GPU so conflict
                # detection can produce the eviction plan.
                selected_candidates = sorted(
                    selected_candidates,
                    key=lambda device: (
                        available[
                            device.device_id
                        ][1],
                        device.device_id
                        not in busy_gpu_ids,
                        device.performance_score,
                    ),
                    reverse=True,
                )


        selected: list[GPUDevice]
        mode: ExecutionMode
        cpu_offload_mb = 0

        # SMART_AUTO_V2_1B
        auto_cpu_fallback_reason: str | None = None

        # CPU_EXECUTION_V2_0B

        if (
            request.execution_target
            == ExecutionTarget.CPU_ONLY
        ):
            if request.gpu_device_ids:
                raise LaunchPlannerError(
                    "CPU-only execution cannot "
                    "select GPU devices."
                )

            if request.tensor_split is not None:
                raise LaunchPlannerError(
                    "CPU-only execution cannot "
                    "use a tensor split."
                )

            selected = []
            mode = ExecutionMode.CPU_ONLY
            cpu_offload_mb = working_set_mb

        else:
            if request.gpu_mode == GPUMode.SINGLE:
                if len(selected_candidates) != 1:
                    raise LaunchPlannerError(
                        "Single-GPU mode requires exactly "
                        "one selected GPU."
                    )

                selected = selected_candidates

                allocatable = available[
                    selected[0].device_id
                ][1]

                if allocatable >= working_set_mb:
                    mode = ExecutionMode.SINGLE_GPU
                else:
                    mode = (
                        ExecutionMode.
                        HYBRID_CPU_OFFLOAD
                    )

                    cpu_offload_mb = max(
                        0,
                        working_set_mb - allocatable,
                    )

            elif request.gpu_mode == GPUMode.MULTI:
                if len(selected_candidates) < 2:
                    raise LaunchPlannerError(
                        "Multi-GPU mode requires at least "
                        "two selected GPUs."
                    )

                selected = selected_candidates

                combined_mb = sum(
                    available[
                        device.device_id
                    ][1]
                    for device in selected
                )

                if combined_mb >= working_set_mb:
                    mode = (
                        ExecutionMode.
                        HETEROGENEOUS_SHARDING
                    )
                else:
                    mode = (
                        ExecutionMode.
                        HYBRID_CPU_OFFLOAD
                    )

                    cpu_offload_mb = max(
                        0,
                        working_set_mb - combined_mb,
                    )

            else:
                single = next(
                    (
                        device
                        for device in selected_candidates
                        if available[
                            device.device_id
                        ][1] >= working_set_mb
                    ),
                    None,
                )

                if single is not None:
                    selected = [single]
                    mode = ExecutionMode.SINGLE_GPU
                else:
                    selected = []
                    combined_mb = 0

                    for device in selected_candidates:
                        selected.append(device)

                        combined_mb += available[
                            device.device_id
                        ][1]

                        if combined_mb >= working_set_mb:
                            break

                    if combined_mb >= working_set_mb:
                        mode = (
                            ExecutionMode.
                            HETEROGENEOUS_SHARDING
                        )
                    else:
                        selected = selected_candidates

                        mode = (
                            ExecutionMode.
                            HYBRID_CPU_OFFLOAD
                        )

                        cpu_offload_mb = max(
                            0,
                            working_set_mb
                            - sum(
                                available[
                                    device.device_id
                                ][1]
                                for device in selected
                            ),
                        )

        # SMART_AUTO_V2_1B
        #
        # A fully automatic plan should not occupy a GPU for
        # a negligible slice of a model. That creates extra
        # contention for resident workloads while leaving
        # nearly the entire working set on CPU anyway.
        #
        # This policy deliberately does NOT override:
        # - explicit HYBRID execution
        # - explicit GPU modes
        # - explicit GPU device selection
        # - custom tensor splits
        if (
            request.execution_target
            == ExecutionTarget.AUTO
            and mode
            == ExecutionMode.HYBRID_CPU_OFFLOAD
        ):
            if not selected:
                mode = ExecutionMode.CPU_ONLY
                cpu_offload_mb = working_set_mb
                auto_cpu_fallback_reason = (
                    "Automatic placement chose CPU-only "
                    "because no GPU had safe free VRAM "
                    "available for this launch."
                )

            elif (
                request.gpu_mode == GPUMode.AUTO
                and not request.gpu_device_ids
                and request.tensor_split is None
            ):
                gpu_contribution_mb = min(
                    working_set_mb,
                    sum(
                        available[
                            device.device_id
                        ][1]
                        for device in selected
                    ),
                )

                useful_threshold_mb = max(
                    self.AUTO_MIN_GPU_CONTRIBUTION_MB,
                    math.ceil(
                        working_set_mb
                        * self.
                        AUTO_MIN_GPU_CONTRIBUTION_FRACTION
                    ),
                )

                if (
                    gpu_contribution_mb
                    < useful_threshold_mb
                ):
                    selected = []
                    mode = ExecutionMode.CPU_ONLY
                    cpu_offload_mb = working_set_mb

                    auto_cpu_fallback_reason = (
                        "Automatic placement chose CPU-only "
                        "because the available GPU contribution "
                        f"was only {gpu_contribution_mb} MiB "
                        f"of the estimated {working_set_mb} MiB "
                        "working set. Automatic hybrid placement "
                        "requires at least "
                        f"{useful_threshold_mb} MiB of useful "
                        "GPU capacity."
                    )

        if (
            request.execution_target
            == ExecutionTarget.HYBRID
            and not selected
        ):
            raise LaunchPlannerError(
                "Hybrid execution was requested, but "
                "no selected GPU has safe free VRAM. "
                "Use CPU-only execution instead."
            )

        if (
            request.execution_target
            == ExecutionTarget.GPU_ONLY
            and mode
            == ExecutionMode.HYBRID_CPU_OFFLOAD
        ):
            raise LaunchPlannerError(
                "GPU-only execution was requested, "
                "but the estimated working set does "
                "not fit in selected GPU VRAM."
            )

        ram_reserved_mb = 0
        ram_usable_mb = None

        if ram_available_mb is not None:
            ram_reserved_mb = max(
                2048,
                min(
                    8192,
                    math.ceil(
                        ram_available_mb * 0.10
                    ),
                ),
            )

            ram_usable_mb = max(
                0,
                ram_available_mb
                - ram_reserved_mb,
            )

            if (
                cpu_offload_mb > 0
                and cpu_offload_mb
                > ram_usable_mb
            ):
                raise LaunchPlannerError(
                    "The estimated CPU/RAM portion "
                    f"requires {cpu_offload_mb} MiB, "
                    "but only "
                    f"{ram_usable_mb} MiB is available "
                    "after the system RAM reserve."
                )

        tensor_split = self._tensor_split(
            selected,
            available,
            custom=request.tensor_split,
        )

        # FRESH_FINAL_RUNTIME_AUTHORITY_V2_4B2
        # FINAL_RUNTIME_DOMAIN_COHERENCE_V2_5B3B
        #
        # Frozen placement and Smart AUTO remain the final
        # execution-mode authority.
        #
        # CPU_ONLY is an intentional final transition to the
        # CPU runtime, including Smart AUTO fallback from an
        # earlier accelerator-domain choice.
        #
        # Capability-backed accelerator execution must retain
        # the production runtime identity already selected by
        # frozen B1 during B3A.
        #
        # No-context callers retain the exact legacy GPU
        # runtime authority.
        if (
            mode
            == ExecutionMode.CPU_ONLY
        ):
            runtime_id = (
                self._fresh_runtime_contract(
                    model=model,
                    execution_class="cpu",
                )
            )

        elif (
            capability_context
            is not None
        ):
            if not gpu_runtime_id:
                raise LaunchPlannerError(
                    "Capability-backed accelerator "
                    "execution lost its selected "
                    "production runtime identity."
                )

            runtime_id = (
                gpu_runtime_id
            )

        else:
            runtime_id = (
                self._fresh_runtime_contract(
                    model=model,
                    execution_class="gpu",
                )
            )

        # CAPABILITY_FINAL_RUNTIME_V2_4B1
        #
        # Frozen placement/CPU-fallback logic chooses the
        # execution mode first.
        #
        # B1 then validates the execution runtime that was
        # actually chosen. This makes explicit CPU_ONLY and
        # Smart AUTO -> CPU_ONLY obey the same capability
        # contract without changing fallback policy.
        if capability_context is not None:
            self._require_capable_runtime(
                model=model,
                runtime_id=runtime_id,
                capability_context=(
                    capability_context
                ),
            )

        selected_ids = [
            device.device_id
            for device in selected
        ]

        # CONTRACT_AWARE_REUSE_V2_2A1
        #
        # Docker container configuration is immutable after
        # creation. A stopped instance may therefore point at
        # a container created under an older scheduler
        # contract. Only reuse inactive instances when every
        # persisted execution field matches this plan.
        expected_fit_target_mb = [
            available[device_id][0]
            for device_id in selected_ids
        ]

        reusable = self._find_reusable_instance(
            model=model,
            runtime_instances=runtime_instances,
        )

        # ACTIVE_REUSE_AUTHORITY_V2_2E1
        #
        # A compatible active instance would already have
        # returned from the early authority path. If an active
        # same-model instance reaches this point, it is
        # incompatible with the request and MUST NOT be reused
        # after unrelated fresh-placement math.
        if (
            reusable is not None
            and self._status(reusable)
            in self.GPU_HOLDING_STATUSES
        ):
            reusable = None

        if (
            reusable is not None
            and request.execution_target
            != ExecutionTarget.AUTO
            and self._runtime_id(reusable)
            != runtime_id
        ):
            reusable = None

        # Stopped/error instances continue through the complete
        # V2.2A1 typed execution-contract check.
        # instances, however, the complete typed execution
        # contract must match before Docker may restart the
        # old container.
        if (
            reusable is not None
            and self._status(reusable)
            not in self.GPU_HOLDING_STATUSES
            and not self._execution_contract_matches(
                reusable,
                runtime_id=runtime_id,
                gpu_devices=selected_ids,
                tensor_split=tensor_split,
                context_size=context_length,
                fit_target_mb=(
                    expected_fit_target_mb
                ),
            )
        ):
            reusable = None

        reusable_id = (
            self._instance_id(reusable)
            if reusable is not None
            else None
        )

        conflicts = self._conflicting_instances(
            selected_gpu_ids=set(selected_ids),
            runtime_instances=runtime_instances,
            reusable_instance_id=reusable_id,
        )

        occupied_ports = {
            port
            for instance in runtime_instances
            if (
                port := self._host_port(
                    instance
                )
            )
            is not None
        }

        reusable_port = (
            self._host_port(reusable)
            if reusable is not None
            else None
        )

        host_port = self._host_port_for_plan(
            requested=request.host_port,
            reusable_port=reusable_port,
            occupied_ports=occupied_ports,
        )

        allocations = [
            GPUAllocation(
                device_id=device.device_id,
                name=device.name,
                total_vram_mb=(
                    device.total_vram_mb
                ),
                reserved_vram_mb=available[
                    device.device_id
                ][0],
                allocatable_vram_mb=available[
                    device.device_id
                ][1],
                performance_score=(
                    device.performance_score
                ),
                tensor_share=tensor_split[index],
            )
            for index, device in enumerate(
                selected
            )
        ]

        # POOL_PRESSURE_EVIDENCE_V2_3D1
        #
        # Observe the whole-pool consequence of V2.3C's
        # fresh single-GPU coexist placement.
        #
        # D1 is evidence-only. It MUST NOT feed back into
        # candidate ordering or alter placement.
        pool_pressure_evidence = (
            self._pool_pressure_evidence(
                request=request,
                mode=mode,
                selected=selected,
                available=available,
                runtime_instances=(
                    runtime_instances
                ),
                working_set_mb=(
                    working_set_mb
                ),
            )
        )

        runtime_args = [
            "--ctx-size",
            str(context_length),
            "--fit",
            "on",
        ]

        if len(selected) > 1:
            runtime_args.extend(
                [
                    "--split-mode",
                    "layer",
                    "--tensor-split",
                    ",".join(
                        f"{share:.6f}"
                        for share in tensor_split
                    ),
                ]
            )

        reason = self._reason(
            request=request,
            mode=mode,
            selected=selected,
            working_set_mb=working_set_mb,
            cpu_offload_mb=cpu_offload_mb,
            auto_cpu_fallback_reason=(
                auto_cpu_fallback_reason
            ),
        )

        return LaunchPlan(
            planner_id=self.PLANNER_ID,
            model_id=model.model_id,
            model_name=model.name,
            model_file=model.file_name,
            model_path=model.path,
            host_models_directory=(
                model.directory
            ),
            runtime_model_path=(
                model.runtime_model_path
            ),
            runtime_id=runtime_id,
            goal=request.goal,
            requested_gpu_mode=request.gpu_mode,
            requested_execution_target=(
                request.execution_target
            ),
            requested_gpu_device_ids=(
                request.gpu_device_ids or []
            ),
            execution_mode=mode,
            context_length=context_length,
            native_context_length=(
                model.context_length
            ),
            estimated_model_mb=model_mb,
            estimated_context_mb=context_mb,
            estimated_runtime_overhead_mb=(
                runtime_overhead_mb
            ),
            estimated_working_set_mb=(
                working_set_mb
            ),
            estimated_cpu_offload_mb=(
                cpu_offload_mb
            ),
            ram_available_mb=ram_available_mb,
            ram_reserved_mb=ram_reserved_mb,
            ram_usable_mb=ram_usable_mb,
            selected_gpus=allocations,
            gpu_devices=selected_ids,
            tensor_split=tensor_split,
            custom_tensor_split=(
                request.tensor_split is not None
            ),
            host_port=host_port,
            runtime_args=runtime_args,
            reusable_instance_id=reusable_id,
            conflicting_instance_ids=[
                instance_id
                for instance in conflicts
                if (
                    instance_id
                    := self._instance_id(instance)
                )
                is not None
            ],
            conflict_policy=(
                request.conflict_policy
            ),
            pool_pressure_evidence=(
                pool_pressure_evidence
            ),
            reason=reason,
            # CAPABILITY_EVIDENCE_V2_4A2
            capability_evidence=(
                capability_context
            ),
        )

    @classmethod
    def _pool_pressure_evidence(
        cls,
        *,
        request: LaunchRequest,
        mode: ExecutionMode,
        selected: list[GPUDevice],
        available: dict[
            str,
            tuple[int, int],
        ],
        runtime_instances: list[
            dict[str, Any]
        ],
        working_set_mb: int,
    ) -> PoolPressureEvidence | None:
        """
        Return V2.3D1 explanatory pool-pressure evidence.

        Scope matches the V2.3C multi-resident best-fit case:
        automatic COEXIST placement, one complete single-GPU
        placement, and at least one live managed GPU resident.

        Existing resident memory is NEVER estimated or
        subtracted here. Physical free_vram_mb already includes
        that consumption before safe allocatable capacity is
        calculated.

        D1 projects only the NEW planner working set onto the
        selected GPU exactly once.

        This method is observational. Its result MUST NOT
        influence D1 placement.
        """
        if (
            request.gpu_mode
            != GPUMode.AUTO
            or request.conflict_policy
            != ConflictPolicy.COEXIST
            or request.gpu_device_ids
            or mode
            != ExecutionMode.SINGLE_GPU
            or len(selected) != 1
        ):
            return None

        resident_counts: dict[
            str,
            int,
        ] = {}

        for instance in runtime_instances:
            if (
                cls._status(instance)
                not in cls.GPU_HOLDING_STATUSES
            ):
                continue

            for device_id in cls._gpu_devices(
                instance
            ):
                resident_counts[
                    device_id
                ] = (
                    resident_counts.get(
                        device_id,
                        0,
                    )
                    + 1
                )

        if not resident_counts:
            return None

        before = {
            device_id: max(
                0,
                values[1],
            )
            for device_id, values
            in available.items()
        }

        selected_id = (
            selected[0].device_id
        )

        if selected_id not in before:
            return None

        after = dict(before)

        after[selected_id] = max(
            0,
            before[selected_id]
            - working_set_mb,
        )

        before_values = list(
            before.values()
        )

        after_values = list(
            after.values()
        )

        largest_before = max(
            before_values,
            default=0,
        )

        largest_after = max(
            after_values,
            default=0,
        )

        states = [
            PoolPressureGPUState(
                device_id=device_id,
                safe_allocatable_before_mb=(
                    capacity_mb
                ),
                projected_residual_mb=(
                    after[device_id]
                ),
                resident_count=(
                    resident_counts.get(
                        device_id,
                        0,
                    )
                ),
                selected=(
                    device_id
                    == selected_id
                ),
                fits_working_set_before=(
                    capacity_mb
                    >= working_set_mb
                ),
                fits_same_working_set_after=(
                    after[device_id]
                    >= working_set_mb
                ),
            )
            for device_id, capacity_mb
            in before.items()
        ]

        policy = (
            "throughput_idle_first"
            if request.goal
            == LaunchGoal.THROUGHPUT
            else "fragmentation_aware_best_fit"
        )

        return PoolPressureEvidence(
            policy=policy,
            working_set_mb=working_set_mb,
            selected_gpu_ids=[
                selected_id
            ],
            largest_block_before_mb=(
                largest_before
            ),
            largest_block_after_mb=(
                largest_after
            ),
            total_safe_allocatable_before_mb=(
                sum(before_values)
            ),
            total_safe_allocatable_after_mb=(
                sum(after_values)
            ),
            fitting_gpu_count_before=sum(
                1
                for value in before_values
                if value >= working_set_mb
            ),
            fitting_gpu_count_after=sum(
                1
                for value in after_values
                if value >= working_set_mb
            ),
            selected_residual_mb=(
                after[selected_id]
            ),
            largest_block_preserved=(
                largest_after
                == largest_before
            ),
            gpu_states=states,
        )

    # CAPABILITY_ELIGIBILITY_V2_4B1

    @staticmethod
    def _model_format(
        model: RegisteredModel,
    ) -> str:
        """
        Return the registry-owned model format.

        B1 intentionally does not import the older
        RuntimeSelection provider matrix into the planner.
        The model registry already owns the canonical format
        carried by RegisteredModel.
        """
        raw = (
            getattr(
                model,
                "format",
                None,
            )
            or getattr(
                model,
                "model_format",
                None,
            )
            or "unknown"
        )

        normalized = (
            str(raw)
            .strip()
            .lower()
        )

        if normalized.startswith("."):
            normalized = normalized[1:]

        return (
            normalized
            or "unknown"
        )

    @staticmethod
    def _capability_runtime(
        *,
        runtime_id: str,
        capability_context: (
            PlannerCapabilityContext
        ),
    ):
        for runtime in (
            capability_context.runtimes
        ):
            if (
                runtime.runtime_id
                == runtime_id
            ):
                return runtime

        return None

    @classmethod
    def _require_capable_runtime(
        cls,
        *,
        model: RegisteredModel,
        runtime_id: str,
        capability_context: (
            PlannerCapabilityContext
        ),
    ) -> None:
        """
        Require host/model compatibility for an already-chosen
        production runtime contract.

        READY is deliberately not required here.
        A compatible installable runtime remains plan-valid;
        launch-time Runtime Pack gating owns installation.
        """
        runtime = (
            cls._capability_runtime(
                runtime_id=runtime_id,
                capability_context=(
                    capability_context
                ),
            )
        )

        model_format = (
            cls._model_format(
                model
            )
        )

        if runtime is None:
            raise LaunchPlannerError(
                "Capability truth does not contain "
                f"runtime '{runtime_id}'."
            )

        if not runtime.compatible:
            raise LaunchPlannerError(
                f"Runtime '{runtime_id}' is "
                "incompatible with the detected host: "
                f"{runtime.compatibility_reason}"
            )

        supported_formats = {
            str(value)
            .strip()
            .lower()
            .lstrip(".")
            for value
            in runtime.supported_model_formats
        }

        if (
            model_format
            not in supported_formats
        ):
            raise LaunchPlannerError(
                f"Runtime '{runtime_id}' does not "
                f"support model format "
                f"'{model_format}'."
            )

    @staticmethod
    def _device_supports_runtime(
        *,
        device_id: str,
        runtime_id: str,
        capability_context: (
            PlannerCapabilityContext
        ),
    ) -> bool:
        """
        Device association is taken directly from the trusted
        V2.4A1 Runtime-Pack capability bridge.

        No vendor inference occurs here.
        """
        for device in (
            capability_context.devices
        ):
            if (
                device.device_id
                != device_id
            ):
                continue

            return (
                runtime_id
                in device.
                compatible_runtime_ids
            )

        return False

    @staticmethod
    def _resolve_requested_devices(
        *,
        request: LaunchRequest,
        devices: list[GPUDevice],
    ) -> list[GPUDevice]:
        if not request.gpu_device_ids:
            if request.gpu_mode == GPUMode.SINGLE:
                return [devices[0]]

            return devices

        requested_ids = request.gpu_device_ids

        if len(set(requested_ids)) != len(
            requested_ids
        ):
            raise LaunchPlannerError(
                "GPU selections contain duplicate "
                "device IDs."
            )

        by_id = {
            device.device_id: device
            for device in devices
        }

        missing = [
            device_id
            for device_id in requested_ids
            if device_id not in by_id
        ]

        if missing:
            raise LaunchPlannerError(
                "Unknown GPU device IDs: "
                + ", ".join(missing)
            )

        return [
            by_id[device_id]
            for device_id in requested_ids
        ]

    @staticmethod
    def _reason(
        *,
        request: LaunchRequest,
        mode: ExecutionMode,
        selected: list[GPUDevice],
        working_set_mb: int,
        cpu_offload_mb: int,
        auto_cpu_fallback_reason: str | None = None,
    ) -> str:
        names = ", ".join(
            device.name
            for device in selected
        )

        if mode == ExecutionMode.CPU_ONLY:
            if auto_cpu_fallback_reason is not None:
                return auto_cpu_fallback_reason

            if (
                request.execution_target
                == ExecutionTarget.CPU_ONLY
            ):
                return (
                    "CPU-only execution was requested. "
                    f"The estimated {working_set_mb} MiB "
                    "working set will use system memory "
                    "without GPU acceleration."
                )

            return (
                "Automatic placement selected CPU-only "
                f"execution for the estimated "
                f"{working_set_mb} MiB working set."
            )

        if (
            request.gpu_mode == GPUMode.SINGLE
            and mode
            == ExecutionMode.HYBRID_CPU_OFFLOAD
        ):
            return (
                "Single-GPU mode was explicitly "
                f"selected for {names}. The estimated "
                f"{working_set_mb} MiB working set "
                "exceeds that GPU's allocatable VRAM, "
                f"so approximately {cpu_offload_mb} MiB "
                "will remain on CPU memory."
            )

        if (
            request.gpu_mode == GPUMode.MULTI
            and mode
            == ExecutionMode.HETEROGENEOUS_SHARDING
        ):
            return (
                "Multi-GPU mode was explicitly selected. "
                f"The model will be sharded across {names}."
            )

        if mode == ExecutionMode.SINGLE_GPU:
            return (
                f"{selected[0].name} has enough "
                "allocatable VRAM for the estimated "
                f"{working_set_mb} MiB working set."
            )

        if (
            mode
            == ExecutionMode.
            HETEROGENEOUS_SHARDING
        ):
            return (
                "The model exceeds every individual "
                "GPU but fits across the selected GPUs "
                "using weighted layer sharding."
            )

        return (
            "The estimated working set exceeds "
            "combined allocatable VRAM, so the plan "
            f"allows approximately {cpu_offload_mb} MiB "
            "of CPU offload."
        )

    @staticmethod
    def _normalized_split_values(
        values: list[float],
    ) -> list[float] | None:
        if not values:
            return []

        try:
            numeric = [
                float(value)
                for value in values
            ]
        except (
            TypeError,
            ValueError,
        ):
            return None

        if any(
            value <= 0
            for value in numeric
        ):
            return None

        total = sum(numeric)

        if total <= 0:
            return None

        normalized = [
            round(
                value / total,
                6,
            )
            for value in numeric
        ]

        if len(normalized) > 1:
            normalized[-1] = round(
                1.0
                - sum(
                    normalized[:-1]
                ),
                6,
            )

        return normalized

    @classmethod
    def _instance_execution_mode(
        cls,
        instance: dict[str, Any],
        *,
        model: RegisteredModel,
    ) -> ExecutionMode | None:
        raw = instance.get(
            "execution_mode"
        )

        metadata = instance.get(
            "metadata"
        )

        if (
            not isinstance(raw, str)
            and isinstance(
                metadata,
                dict,
            )
        ):
            candidate = metadata.get(
                "execution_mode"
            )

            if isinstance(
                candidate,
                str,
            ):
                raw = candidate

        if isinstance(raw, str):
            try:
                return ExecutionMode(
                    raw.strip().lower()
                )
            except ValueError:
                pass

        runtime_id = cls._runtime_id(
            instance
        )

        gpu_devices = cls._gpu_devices(
            instance
        )

        if runtime_id == "llamacpp-cpu":
            return ExecutionMode.CPU_ONLY

        if runtime_id != "llamacpp-cuda":
            return None

        gpu_layers = instance.get(
            "gpu_layers"
        )

        if (
            isinstance(gpu_layers, int)
            and not isinstance(
                gpu_layers,
                bool,
            )
            and model.block_count is not None
            and gpu_layers
            < model.block_count + 1
        ):
            return (
                ExecutionMode.
                HYBRID_CPU_OFFLOAD
            )

        if len(gpu_devices) == 1:
            return ExecutionMode.SINGLE_GPU

        if len(gpu_devices) >= 2:
            return (
                ExecutionMode.
                HETEROGENEOUS_SHARDING
            )

        return None

    @classmethod
    def _active_reuse_compatible(
        cls,
        instance: dict[str, Any],
        *,
        model: RegisteredModel,
        request: LaunchRequest,
        context_length: int,
    ) -> bool:
        runtime_id = cls._runtime_id(
            instance
        )

        if runtime_id is None:
            return False

        stored_context = instance.get(
            "context_size",
            4096,
        )

        if (
            not isinstance(
                stored_context,
                int,
            )
            or isinstance(
                stored_context,
                bool,
            )
            or stored_context
            != context_length
        ):
            return False

        host_port = cls._host_port(
            instance
        )

        if host_port is None:
            return False

        if (
            request.host_port is not None
            and request.host_port
            != host_port
        ):
            return False

        gpu_devices = cls._gpu_devices(
            instance
        )

        persisted_execution_mode = (
            instance.get(
                "execution_mode"
            )
        )

        metadata = instance.get(
            "metadata"
        )

        if (
            not isinstance(
                persisted_execution_mode,
                str,
            )
            and isinstance(
                metadata,
                dict,
            )
        ):
            candidate_mode = (
                metadata.get(
                    "execution_mode"
                )
            )

            if isinstance(
                candidate_mode,
                str,
            ):
                persisted_execution_mode = (
                    candidate_mode
                )

        # ACTIVE_REUSE_SEMANTIC_WIRING_V2_5B2B
        #
        # Context and host-port compatibility remain local
        # planner concerns above.
        #
        # Runtime authorization, execution-target semantics,
        # GPU-mode semantics, ordered physical identity and
        # tensor geometry are delegated to the frozen B2A
        # semantic authority.
        #
        # This does NOT select a fresh runtime and does NOT
        # reconstruct runtime-specific launch arguments.
        decision = evaluate_active_reuse_semantics(
            runtime_id=runtime_id,
            persisted_execution_mode=(
                persisted_execution_mode
            ),
            gpu_devices=gpu_devices,
            stored_tensor_split=(
                instance.get(
                    "tensor_split",
                    [],
                )
            ),
            request_execution_target=(
                request.execution_target
            ),
            request_gpu_mode=(
                request.gpu_mode
            ),
            request_gpu_device_ids=(
                request.gpu_device_ids
            ),
            request_tensor_split=(
                request.tensor_split
            ),
            gpu_layers=instance.get(
                "gpu_layers"
            ),
            model_block_count=(
                model.block_count
            ),
        )

        return decision.compatible

    @classmethod
    def _plan_from_active_reuse(
        cls,
        *,
        model: RegisteredModel,
        request: LaunchRequest,
        inventory: GPUInventory,
        instance: dict[str, Any],
        context_length: int,
        model_mb: int,
        context_mb: int,
        runtime_overhead_mb: int,
        working_set_mb: int,
        ram_available_mb: int | None,
    ) -> LaunchPlan:
        runtime_id = cls._runtime_id(
            instance
        )

        mode = cls._instance_execution_mode(
            instance,
            model=model,
        )

        instance_id = cls._instance_id(
            instance
        )

        host_port = cls._host_port(
            instance
        )

        if (
            runtime_id is None
            or mode is None
            or instance_id is None
            or host_port is None
        ):
            raise LaunchPlannerError(
                "Active reusable instance lacks "
                "required persisted execution fields."
            )

        gpu_devices = cls._gpu_devices(
            instance
        )

        raw_split = instance.get(
            "tensor_split",
            [],
        )

        tensor_split = (
            cls._normalized_split_values(
                raw_split
                if isinstance(
                    raw_split,
                    list,
                )
                else []
            )
        )

        if tensor_split is None:
            raise LaunchPlannerError(
                "Active reusable instance has an "
                "invalid persisted tensor split."
            )

        by_id = {
            device.device_id: device
            for device in inventory.devices
        }

        # ACTIVE_REUSE_RESERVE_WIRING_V2_5B4A3B
        #
        # Persisted scheduler reserve interpretation now
        # belongs to the frozen B4A3A runtime-neutral
        # authority.
        #
        # Do not derive this value from CURRENT free VRAM:
        # the already-running runtime itself contributes to
        # current device usage.
        reserve_decision = (
            derive_active_reuse_reserve(
                runtime_id=runtime_id,
                gpu_devices=gpu_devices,
                scheduler_reserve_mb=(
                    instance.get(
                        "scheduler_reserve_mb",
                        [],
                    )
                ),
                fit_target_mb=(
                    instance.get(
                        "fit_target_mb",
                        [],
                    )
                ),
            )
        )

        if not reserve_decision.ready:
            reserve_reason = "; ".join(
                reserve_decision.reasons
            )

            raise LaunchPlannerError(
                "Active reusable instance has an "
                "invalid persisted scheduler reserve "
                f"contract [{reserve_decision.code}]"
                + (
                    f": {reserve_reason}"
                    if reserve_reason
                    else ""
                )
            )

        persisted_reserves = (
            reserve_decision.reserves
        )

        allocations: list[
            GPUAllocation
        ] = []

        for index, device_id in enumerate(
            gpu_devices
        ):
            device = by_id.get(
                device_id
            )

            if device is None:
                raise LaunchPlannerError(
                    "Active reusable instance references "
                    "a GPU missing from current hardware "
                    f"inventory: {device_id}"
                )

            reserve = persisted_reserves[
                index
            ]

            allocations.append(
                GPUAllocation(
                    device_id=device_id,
                    name=device.name,
                    total_vram_mb=(
                        device.total_vram_mb
                    ),
                    reserved_vram_mb=
                        reserve,
                    # This describes the persisted serving
                    # contract, not the CURRENT post-load free
                    # VRAM which already includes this runtime.
                    allocatable_vram_mb=max(
                        0,
                        device.total_vram_mb
                        - reserve,
                    ),
                    performance_score=(
                        device.performance_score
                    ),
                    tensor_share=(
                        tensor_split[index]
                    ),
                )
            )

        gpu_layers_raw = instance.get(
            "gpu_layers"
        )

        gpu_layers = (
            gpu_layers_raw
            if (
                isinstance(
                    gpu_layers_raw,
                    int,
                )
                and not isinstance(
                    gpu_layers_raw,
                    bool,
                )
                and gpu_layers_raw >= 0
            )
            else None
        )

        offload_units_raw = (
            instance.get(
                "offload_units"
            )
        )

        if (
            isinstance(
                offload_units_raw,
                int,
            )
            and not isinstance(
                offload_units_raw,
                bool,
            )
            and offload_units_raw > 0
        ):
            # OFFLOAD_GEOMETRY_V2_2E2
            #
            # New records use the empirical denominator
            # discovered by llama.cpp calibration. Model
            # metadata must not override runtime evidence.
            offload_units = (
                offload_units_raw
            )

        elif (
            gpu_layers is not None
            and model.block_count is not None
        ):
            # Backward compatibility for pre-E2 persisted
            # instances only. Newly-created calibrated
            # instances always persist offload_units.
            offload_units = (
                model.block_count + 1
            )

        else:
            offload_units = None

        if mode == ExecutionMode.CPU_ONLY:
            cpu_offload_mb = (
                working_set_mb
            )

        elif (
            mode
            == ExecutionMode.HYBRID_CPU_OFFLOAD
            and gpu_layers is not None
            and offload_units is not None
            and offload_units > 0
        ):
            cpu_fraction = max(
                0.0,
                min(
                    1.0,
                    1.0
                    - (
                        gpu_layers
                        / float(
                            offload_units
                        )
                    ),
                ),
            )

            cpu_offload_mb = math.ceil(
                model_mb
                * cpu_fraction
            )

        else:
            cpu_offload_mb = 0

        ram_reserved_mb = 0
        ram_usable_mb = None

        if ram_available_mb is not None:
            ram_reserved_mb = max(
                2048,
                min(
                    8192,
                    math.ceil(
                        ram_available_mb
                        * 0.10
                    ),
                ),
            )

            ram_usable_mb = max(
                0,
                ram_available_mb
                - ram_reserved_mb,
            )

        placement_authority_raw = (
            instance.get(
                "placement_authority"
            )
        )

        try:
            placement_authority = (
                PlacementAuthority(
                    str(
                        getattr(
                            placement_authority_raw,
                            "value",
                            placement_authority_raw,
                        )
                    )
                )
            )
        except ValueError:
            placement_authority = (
                PlacementAuthority.
                RUNTIME_FIT
            )

        runtime_args = [
            "--ctx-size",
            str(context_length),
        ]

        if runtime_id == "llamacpp-cuda":
            if (
                placement_authority
                == PlacementAuthority.
                    MGAI_EXPLICIT
                and gpu_layers is not None
            ):
                runtime_args.extend(
                    [
                        "--gpu-layers",
                        str(gpu_layers),
                        "--fit",
                        "off",
                    ]
                )
            else:
                runtime_args.extend(
                    [
                        "--fit",
                        "on",
                    ]
                )

            if len(gpu_devices) > 1:
                runtime_args.extend(
                    [
                        "--split-mode",
                        "layer",
                        "--tensor-split",
                        ",".join(
                            f"{value:.6f}"
                            for value
                            in tensor_split
                        ),
                    ]
                )

        reason = (
            "Reusing active managed instance "
            f"'{instance_id}'. Its persisted "
            f"{runtime_id} execution contract is "
            "authoritative for this request; the "
            "runtime's own current VRAM usage is not "
            "treated as capacity for a second placement."
        )

        return LaunchPlan(
            planner_id=cls.PLANNER_ID,
            model_id=model.model_id,
            model_name=model.name,
            model_file=model.file_name,
            model_path=model.path,
            host_models_directory=(
                model.directory
            ),
            runtime_model_path=(
                model.runtime_model_path
            ),
            runtime_id=runtime_id,
            goal=request.goal,
            requested_gpu_mode=(
                request.gpu_mode
            ),
            requested_execution_target=(
                request.execution_target
            ),
            requested_gpu_device_ids=(
                request.gpu_device_ids
                or []
            ),
            execution_mode=mode,
            context_length=context_length,
            native_context_length=(
                model.context_length
            ),
            estimated_model_mb=model_mb,
            estimated_context_mb=
                context_mb,
            estimated_runtime_overhead_mb=
                runtime_overhead_mb,
            estimated_working_set_mb=
                working_set_mb,
            estimated_cpu_offload_mb=
                cpu_offload_mb,
            ram_available_mb=
                ram_available_mb,
            ram_reserved_mb=
                ram_reserved_mb,
            ram_usable_mb=
                ram_usable_mb,
            selected_gpus=allocations,
            gpu_devices=gpu_devices,
            tensor_split=tensor_split,
            custom_tensor_split=(
                request.tensor_split
                is not None
            ),
            placement_authority=
                placement_authority,
            gpu_layers=gpu_layers,
            offload_units=
                offload_units,
            calibration_source=
                "active_reuse",
            host_port=host_port,
            runtime_args=runtime_args,
            reusable_instance_id=
                instance_id,
            conflicting_instance_ids=[],
            conflict_policy=(
                request.conflict_policy
            ),
            reason=reason,
        )

    @staticmethod
    def _context_length(
        *,
        model: RegisteredModel,
        request: LaunchRequest,
    ) -> int:
        native = model.context_length

        if request.context_length is not None:
            requested = request.context_length
        elif request.goal == LaunchGoal.CAPACITY:
            requested = 8192
        elif (
            request.goal
            == LaunchGoal.THROUGHPUT
        ):
            requested = 2048
        else:
            requested = 4096

        if native is not None:
            requested = min(
                requested,
                native,
            )

        return max(
            128,
            requested,
        )

    @staticmethod
    def _estimate_context_mb(
        *,
        model: RegisteredModel,
        context_length: int,
    ) -> int:
        embedding = (
            model.embedding_length
            or 4096
        )

        blocks = (
            model.block_count
            or 32
        )

        scale = (
            context_length / 4096
        )

        architecture_scale = (
            math.sqrt(
                max(
                    embedding,
                    256,
                )
                / 4096
            )
            * (
                max(blocks, 1)
                / 32
            )
            ** 0.25
        )

        estimate = (
            512
            * scale
            * architecture_scale
        )

        return max(
            192,
            min(
                4096,
                math.ceil(estimate),
            ),
        )

    @staticmethod
    def _allocatable(
        device: GPUDevice,
    ) -> tuple[int, int]:
        reserve = round(
            device.total_vram_mb * 0.08
        )

        reserve = max(
            512,
            min(
                reserve,
                1024,
            ),
        )

        capacity_mb = (
            device.free_vram_mb
            if device.free_vram_mb is not None
            else device.total_vram_mb
        )

        return (
            reserve,
            max(
                0,
                capacity_mb - reserve,
            ),
        )

    @staticmethod
    def _tensor_split(
        devices: list[GPUDevice],
        available: dict[
            str,
            tuple[int, int],
        ],
        *,
        custom: list[float] | None,
    ) -> list[float]:
        if len(devices) == 1:
            if (
                custom is not None
                and len(custom) != 1
            ):
                raise LaunchPlannerError(
                    "A single-GPU plan accepts one "
                    "tensor share only."
                )

            return [1.0]

        if custom is not None:
            if len(custom) != len(devices):
                raise LaunchPlannerError(
                    "Custom tensor split length must "
                    "match the selected GPU count."
                )

            if any(
                value <= 0
                for value in custom
            ):
                raise LaunchPlannerError(
                    "Every custom tensor share must "
                    "be greater than zero."
                )

            total = sum(custom)

            if total <= 0:
                raise LaunchPlannerError(
                    "Custom tensor split total must "
                    "be greater than zero."
                )

            normalized = [
                value / total
                for value in custom
            ]

            rounded = [
                round(value, 6)
                for value in normalized
            ]

            rounded[-1] = round(
                1 - sum(rounded[:-1]),
                6,
            )

            return rounded

        weights = [
            (
                available[
                    device.device_id
                ][1]
                * (
                    device.performance_score
                    ** 0.25
                )
            )
            for device in devices
        ]

        total = sum(weights)

        if total <= 0:
            return [
                round(
                    1 / len(devices),
                    6,
                )
                for _ in devices
            ]

        raw = [
            weight / total
            for weight in weights
        ]

        if len(raw) == 2:
            first = round(
                raw[0] * 20
            ) / 20

            first = min(
                0.95,
                max(
                    0.05,
                    first,
                ),
            )

            return [
                round(first, 6),
                round(1 - first, 6),
            ]

        rounded = [
            round(value, 4)
            for value in raw
        ]

        rounded[-1] = round(
            1 - sum(rounded[:-1]),
            4,
        )

        return rounded

    @classmethod
    def _execution_contract_matches(
        cls,
        instance: dict[str, Any],
        *,
        runtime_id: str,
        gpu_devices: list[str],
        tensor_split: list[float],
        context_size: int,
        fit_target_mb: list[int],
    ) -> bool:
        # CONTRACT_AWARE_REUSE_V2_2A1
        #
        # Order matters for GPU UUIDs because CUDA0/CUDA1,
        # tensor_split, and fit_target_mb are positional.
        if cls._runtime_id(instance) != runtime_id:
            return False

        if cls._gpu_devices(instance) != gpu_devices:
            return False

        stored_context = instance.get(
            "context_size",
            4096,
        )

        if (
            not isinstance(stored_context, int)
            or stored_context != context_size
        ):
            return False

        stored_split = instance.get(
            "tensor_split",
            [],
        )

        if not isinstance(stored_split, list):
            return False

        try:
            normalized_stored_split = [
                round(float(value), 6)
                for value in stored_split
            ]
        except (
            TypeError,
            ValueError,
        ):
            return False

        normalized_expected_split = [
            round(float(value), 6)
            for value in tensor_split
        ]

        if (
            normalized_stored_split
            != normalized_expected_split
        ):
            return False

        stored_fit_target = instance.get(
            "fit_target_mb",
            [],
        )

        if not isinstance(
            stored_fit_target,
            list,
        ):
            return False

        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            for value in stored_fit_target
        ):
            return False

        if (
            stored_fit_target
            != fit_target_mb
        ):
            return False

        return True

    @classmethod
    def _find_reusable_instance(
        cls,
        *,
        model: RegisteredModel,
        runtime_instances: list[
            dict[str, Any]
        ],
    ) -> dict[str, Any] | None:
        candidates = [
            model.model_id.lower(),
            model.path.lower(),
            model.file_name.lower(),
            model.runtime_model_path.lower(),
        ]

        matches: list[
            dict[str, Any]
        ] = []

        for instance in runtime_instances:
            values = [
                value.lower()
                for value in cls._string_values(
                    instance
                )
            ]

            matched = any(
                candidate == value
                or (
                    candidate.endswith(".gguf")
                    and value.endswith(candidate)
                )
                for candidate in candidates
                for value in values
            )

            if matched:
                matches.append(
                    instance
                )

        if not matches:
            return None

        # ACTIVE_REUSE_AUTHORITY_V2_2E1
        #
        # A currently-serving match must win over stale stopped
        # ancestors regardless of registry ordering.
        matches.sort(
            key=lambda instance: (
                cls._status(instance)
                not in cls.GPU_HOLDING_STATUSES,
                cls._status(instance)
                != "healthy",
                cls._status(instance)
                != "running",
            )
        )

        return matches[0]

    @classmethod
    def _active_gpu_ids(
        cls,
        runtime_instances: list[
            dict[str, Any]
        ],
    ) -> set[str]:
        gpu_ids: set[str] = set()

        for instance in runtime_instances:
            if (
                cls._status(instance)
                not in cls.GPU_HOLDING_STATUSES
            ):
                continue

            gpu_ids.update(
                cls._gpu_devices(instance)
            )

        return gpu_ids

    @classmethod
    def _conflicting_instances(
        cls,
        *,
        selected_gpu_ids: set[str],
        runtime_instances: list[
            dict[str, Any]
        ],
        reusable_instance_id: str | None,
    ) -> list[dict[str, Any]]:
        conflicts: list[dict[str, Any]] = []

        for instance in runtime_instances:
            instance_id = cls._instance_id(
                instance
            )

            if (
                instance_id is not None
                and instance_id
                == reusable_instance_id
            ):
                continue

            status = cls._status(instance)

            if (
                status
                not in cls.GPU_HOLDING_STATUSES
            ):
                continue

            gpu_ids = set(
                cls._gpu_devices(instance)
            )

            if selected_gpu_ids & gpu_ids:
                conflicts.append(instance)

        return conflicts

    @staticmethod
    def _host_port_for_plan(
        *,
        requested: int | None,
        reusable_port: int | None,
        occupied_ports: set[int],
    ) -> int:
        if reusable_port is not None:
            return reusable_port

        if requested is not None:
            if requested in occupied_ports:
                raise LaunchPlannerError(
                    f"Host port {requested} is "
                    "already occupied by a managed "
                    "runtime instance."
                )

            return requested

        port = 8091

        while port in occupied_ports:
            port += 1

            if port > 65535:
                raise LaunchPlannerError(
                    "No free managed runtime port "
                    "is available."
                )

        return port

    @staticmethod
    def _runtime_id(
        instance: dict[str, Any] | None,
    ) -> str | None:
        if instance is None:
            return None

        for key in (
            "runtime_id",
            "backend_id",
            "runtime",
        ):
            value = instance.get(key)

            if isinstance(value, str):
                value = value.strip()

                if value:
                    return value

        return None

    @staticmethod
    def _instance_id(
        instance: dict[str, Any] | None,
    ) -> str | None:
        if instance is None:
            return None

        for key in (
            "instance_id",
            "id",
            "runtime_instance_id",
        ):
            value = instance.get(key)

            if isinstance(value, str):
                return value

        return None

    @staticmethod
    def _status(
        instance: dict[str, Any],
    ) -> str:
        for key in (
            "status",
            "state",
            "health",
        ):
            value = instance.get(key)

            if isinstance(value, str):
                return value.lower()

        return "unknown"

    @staticmethod
    def _host_port(
        instance: dict[str, Any] | None,
    ) -> int | None:
        if instance is None:
            return None

        for key in (
            "host_port",
            "port",
        ):
            value = instance.get(key)

            if isinstance(value, int):
                return value

        return None

    @staticmethod
    def _gpu_devices(
        instance: dict[str, Any],
    ) -> list[str]:
        for key in (
            "gpu_devices",
            "device_ids",
            "gpus",
        ):
            value = instance.get(key)

            if (
                isinstance(value, list)
                and all(
                    isinstance(item, str)
                    for item in value
                )
            ):
                return value

        plan = instance.get("plan")

        if isinstance(plan, dict):
            return (
                RegistryLaunchPlanner.
                _gpu_devices(plan)
            )

        return []

    @staticmethod
    def _string_values(
        value: Any,
    ) -> Iterable[str]:
        if isinstance(value, str):
            yield value
            return

        if isinstance(value, dict):
            for child in value.values():
                yield from (
                    RegistryLaunchPlanner.
                    _string_values(child)
                )

            return

        if isinstance(value, list):
            for child in value:
                yield from (
                    RegistryLaunchPlanner.
                    _string_values(child)
                )
