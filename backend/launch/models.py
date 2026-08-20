from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class LaunchGoal(str, Enum):
    BALANCED = "balanced"
    CAPACITY = "capacity"
    THROUGHPUT = "throughput"


class ConflictPolicy(str, Enum):
    REPLACE = "replace"
    FAIL = "fail"
    COEXIST = "coexist"


class GPUMode(str, Enum):
    AUTO = "auto"
    SINGLE = "single"
    MULTI = "multi"


class ExecutionTarget(str, Enum):
    AUTO = "auto"
    GPU_ONLY = "gpu_only"
    HYBRID = "hybrid"
    CPU_ONLY = "cpu_only"


class ExecutionMode(str, Enum):
    SINGLE_GPU = "single_gpu"
    HETEROGENEOUS_SHARDING = (
        "heterogeneous_sharding"
    )
    HYBRID_CPU_OFFLOAD = "hybrid_cpu_offload"
    CPU_ONLY = "cpu_only"


class PlacementAuthority(str, Enum):
    RUNTIME_FIT = "runtime_fit"
    MGAI_EXPLICIT = "mgai_explicit"


class PlacementVerificationStatus(str, Enum):
    NOT_RUN = "not_run"
    OPERATIONAL_SAFE = "operational_safe"
    HARD_SAFE = "hard_safe"
    UNSAFE = "unsafe"


class GPUDevice(BaseModel):
    device_id: str
    name: str
    total_vram_mb: int = Field(gt=0)

    # LIVE_VRAM_V2_0C2
    #
    # Optional because persisted inventories created before
    # live telemetry support contain total VRAM only.
    used_vram_mb: int | None = Field(
        default=None,
        ge=0,
    )
    free_vram_mb: int | None = Field(
        default=None,
        ge=0,
    )

    performance_score: float = Field(
        default=1.0,
        gt=0,
    )

    vendor: str = "nvidia"

    # CAPABILITY_INTELLIGENCE_V2_4A1
    #
    # Stable/identity hardware facts exposed to the launch
    # layer without turning live thermal/utilization telemetry
    # into placement policy.
    provider_index: int | None = Field(
        default=None,
        ge=0,
    )
    uuid: str | None = None
    cuda_compute_capability: str | None = None
    pcie_bus_id: str | None = None
    pcie_generation_max: int | None = Field(
        default=None,
        ge=1,
    )
    pcie_width_max: int | None = Field(
        default=None,
        ge=1,
    )


class GPUInventory(BaseModel):
    version: int = 1
    generated_at: datetime | None = None
    devices: list[GPUDevice]


# CAPABILITY_INTELLIGENCE_V2_4A1


class RuntimeCapabilityCandidate(BaseModel):
    runtime_id: str
    engine: str
    backend: str
    install_mode: str
    release_stage: str

    supported_model_formats: list[str] = Field(
        default_factory=list
    )
    supported_vendors: list[str] = Field(
        default_factory=list
    )

    compatible: bool
    compatibility_reason: str

    recommended: bool = False
    recommendation_reason: str | None = None

    installable: bool
    installed: bool
    status: str

    auto_install: bool = False


class DeviceRuntimeCapability(BaseModel):
    device_id: str
    vendor: str

    compatible_runtime_ids: list[str] = Field(
        default_factory=list
    )

    ready_runtime_ids: list[str] = Field(
        default_factory=list
    )

    installable_runtime_ids: list[str] = Field(
        default_factory=list
    )


class PlannerCapabilityContext(BaseModel):
    source: str = (
        "runtime_packs_v2_4a1"
    )

    host_platform: str
    operating_system: str
    architecture: str

    vendors: list[str] = Field(
        default_factory=list
    )

    docker_available: bool = False

    runtimes: list[
        RuntimeCapabilityCandidate
    ] = Field(
        default_factory=list
    )

    devices: list[
        DeviceRuntimeCapability
    ] = Field(
        default_factory=list
    )


class GPUAllocation(BaseModel):
    device_id: str
    name: str
    total_vram_mb: int
    reserved_vram_mb: int
    allocatable_vram_mb: int
    performance_score: float
    tensor_share: float


class LaunchRequest(BaseModel):
    model_id: str

    goal: LaunchGoal = (
        LaunchGoal.BALANCED
    )

    gpu_mode: GPUMode = GPUMode.AUTO

    execution_target: ExecutionTarget = (
        ExecutionTarget.AUTO
    )

    gpu_device_ids: list[str] | None = None

    tensor_split: list[float] | None = None

    context_length: int | None = Field(
        default=None,
        ge=128,
        le=1_048_576,
    )

    host_port: int | None = Field(
        default=None,
        ge=1024,
        le=65535,
    )

    conflict_policy: ConflictPolicy = (
        ConflictPolicy.COEXIST
    )


class AdmissionEvidence(BaseModel):
    # ADMISSION_EVIDENCE_V2_3A4
    #
    # Observable scheduler evidence only.
    #
    # This does not own placement decisions. It records the
    # resource truth that admission observed when this plan
    # was produced.
    source: str = (
        "live_resource_snapshot_v2_3"
    )

    snapshot_generated_at: (
        datetime | None
    ) = None

    ram_available_mb: int | None = None

    live_free_vram_mb: dict[
        str,
        int | None,
    ] = Field(
        default_factory=dict,
    )

    live_used_vram_mb: dict[
        str,
        int | None,
    ] = Field(
        default_factory=dict,
    )

    resident_instance_ids_by_gpu: dict[
        str,
        list[str],
    ] = Field(
        default_factory=dict,
    )

    transitional_instance_ids_by_gpu: dict[
        str,
        list[str],
    ] = Field(
        default_factory=dict,
    )

    transitional_gpu_ids: list[str] = Field(
        default_factory=list,
    )

    selected_gpu_ids: list[str] = Field(
        default_factory=list,
    )

    reusable_instance_id: str | None = None

    conflict_policy: ConflictPolicy


class PoolPressureGPUState(BaseModel):
    # POOL_PRESSURE_EVIDENCE_V2_3D1
    device_id: str

    safe_allocatable_before_mb: int = Field(
        ge=0,
    )

    projected_residual_mb: int = Field(
        ge=0,
    )

    resident_count: int = Field(
        default=0,
        ge=0,
    )

    selected: bool = False

    fits_working_set_before: bool = False

    fits_same_working_set_after: bool = False


class PoolPressureEvidence(BaseModel):
    # POOL_PRESSURE_EVIDENCE_V2_3D1
    #
    # This is explanatory scheduler evidence.
    #
    # D1 does NOT change placement policy. It records the
    # whole-pool consequence of the V2.3C best-fit decision
    # so later policy can reason about pressure explicitly.
    source: str = "planner_pool_pressure_v2_3d1"

    policy: str = "fragmentation_aware_best_fit"

    working_set_mb: int = Field(
        ge=0,
    )

    selected_gpu_ids: list[str] = Field(
        default_factory=list,
    )

    largest_block_before_mb: int = Field(
        ge=0,
    )

    largest_block_after_mb: int = Field(
        ge=0,
    )

    total_safe_allocatable_before_mb: int = Field(
        ge=0,
    )

    total_safe_allocatable_after_mb: int = Field(
        ge=0,
    )

    fitting_gpu_count_before: int = Field(
        ge=0,
    )

    fitting_gpu_count_after: int = Field(
        ge=0,
    )

    selected_residual_mb: int = Field(
        ge=0,
    )

    largest_block_preserved: bool = False

    gpu_states: list[
        PoolPressureGPUState
    ] = Field(
        default_factory=list,
    )


from pydantic import computed_field

from backend.execution.models import (
    ExecutionDomain,
    ExecutionTopology,
)
from backend.execution.observational import (
    derive_observational_topology,
)


class LaunchPlan(BaseModel):
    planner_id: str = "registry-auto-v2"

    model_id: str
    model_name: str
    model_file: str
    model_path: str
    host_models_directory: str
    runtime_model_path: str

    runtime_id: str = "llamacpp-cuda"

    goal: LaunchGoal
    requested_gpu_mode: GPUMode

    requested_execution_target: ExecutionTarget = (
        ExecutionTarget.AUTO
    )

    requested_gpu_device_ids: list[str] = (
        Field(default_factory=list)
    )

    execution_mode: ExecutionMode

    context_length: int
    native_context_length: int | None

    estimated_model_mb: int
    estimated_context_mb: int
    estimated_runtime_overhead_mb: int
    estimated_working_set_mb: int
    estimated_cpu_offload_mb: int

    ram_available_mb: int | None = None
    ram_reserved_mb: int = 0
    ram_usable_mb: int | None = None

    selected_gpus: list[GPUAllocation]
    gpu_devices: list[str]
    tensor_split: list[float]
    custom_tensor_split: bool = False

    # AUTOCALIBRATION_V2_2B1
    placement_authority: PlacementAuthority = (
        PlacementAuthority.RUNTIME_FIT
    )

    gpu_layers: int | None = Field(
        default=None,
        ge=0,
    )

    # PERMANENT_RECOVERY_V2_2D1
    #
    # llama.cpp's empirical offload denominator.
    # Example Qwen3-14B fixture: 41 total offload units.
    offload_units: int | None = Field(
        default=None,
        ge=1,
    )

    recovery_attempts: int = Field(
        default=0,
        ge=0,
    )

    calibration_attempts: int = Field(
        default=0,
        ge=0,
    )

    # AUTOCALIBRATION_CACHE_V2_2B2
    calibration_source: str | None = None
    calibration_profile_fingerprint: str | None = None

    # PERMANENT_PLACEMENT_VERIFICATION_V2_2C
    placement_verification_status: (
        PlacementVerificationStatus
    ) = PlacementVerificationStatus.NOT_RUN

    verified_free_vram_mb: dict[str, int] = Field(
        default_factory=dict,
    )

    hard_reserve_vram_mb: dict[str, int] = Field(
        default_factory=dict,
    )

    operational_target_vram_mb: dict[str, int] = Field(
        default_factory=dict,
    )

    host_port: int
    runtime_args: list[str]

    reusable_instance_id: str | None = None

    conflicting_instance_ids: list[str] = Field(
        default_factory=list
    )

    conflict_policy: ConflictPolicy

    # POOL_PRESSURE_EVIDENCE_V2_3D1
    pool_pressure_evidence: (
        PoolPressureEvidence | None
    ) = None

    # ADMISSION_EVIDENCE_V2_3A4
    admission_evidence: (
        AdmissionEvidence | None
    ) = None

    # CAPABILITY_EVIDENCE_V2_4A2
    #
    # Observational only.
    #
    # Runtime Pack compatibility/status truth is attached
    # to the plan, but V2.4A2 MUST NOT use it to alter
    # placement or runtime selection.
    capability_evidence: (
        PlannerCapabilityContext | None
    ) = None

    reason: str


    # EXECUTION_TOPOLOGY_OBSERVATIONAL_V2_4C2
    #
    # Read-only derived view of the frozen flat execution
    # contract. Because this is computed dynamically,
    # calibration/recovery model_copy() updates to tensor_split
    # can never leave stale topology metadata behind.
    @computed_field
    @property
    def execution_topology(
        self,
    ) -> ExecutionTopology | None:
        return derive_observational_topology(
            runtime_id=self.runtime_id,
            device_ids=self.gpu_devices,
            tensor_split=self.tensor_split,
        )


    # PLANNER_EXECUTION_DOMAIN_OBSERVATION_V2_5A1
    #
    # Capability evidence already contains Runtime-Pack
    # compatibility truth. V2.4D2 already knows how to derive
    # independent runtime/backend execution-domain alternatives
    # from that evidence.
    #
    # A1 exposes those existing alternatives on LaunchPlan.
    #
    # This is deliberately COMPUTED / OBSERVATIONAL:
    #
    # - no runtime is selected here
    # - no device is selected here
    # - no domain owns a device here
    # - no capacity is combined across domains
    # - no tensor geometry is invented
    # - readiness does not become placement authority
    #
    # The future selection milestone may consume this evidence,
    # but A1 itself cannot affect the frozen plan.
    @computed_field
    @property
    def execution_domain_candidates(
        self,
    ) -> dict[
        str,
        ExecutionDomain,
    ]:
        if self.capability_evidence is None:
            return {}

        # Local import deliberately avoids turning launch.models
        # <-> execution_domain_capability into a module import
        # cycle. The derivation module consumes the model types
        # defined in this file.
        from backend.launch.execution_domain_capability import (
            derive_compatible_execution_domains,
        )

        return derive_compatible_execution_domains(
            capability_context=(
                self.capability_evidence
            ),
        )


class LaunchResponse(BaseModel):
    plan: LaunchPlan
    instance: dict[str, Any]
    reused: bool


class LaunchGoalsResponse(BaseModel):
    goals: dict[str, str]


class AdmissionResident(BaseModel):
    instance_id: str | None = None
    runtime_id: str | None = None
    model_id: str | None = None

    status: str
    health: str | None = None

    host_port: int | None = None

    gpu_devices: list[str] = Field(
        default_factory=list,
    )

    gpu_holding: bool = False
    transitional: bool = False


class AdmissionGPUState(BaseModel):
    device_id: str
    name: str

    total_vram_mb: int
    used_vram_mb: int | None = None
    free_vram_mb: int | None = None

    telemetry_available: bool

    resident_instance_ids: list[str] = Field(
        default_factory=list,
    )

    transitional_instance_ids: list[str] = Field(
        default_factory=list,
    )


class LiveResourceSnapshot(BaseModel):
    # V2.3A1
    #
    # One authoritative view of resources at planning time.
    #
    # Live GPU telemetry already includes memory consumed by
    # running processes. Resident records provide ownership
    # and transitional-state attribution only; they must not
    # be subtracted from live free VRAM a second time.
    inventory: GPUInventory

    runtime_instances: list[
        dict[str, Any]
    ] = Field(
        default_factory=list,
    )

    ram_available_mb: int | None = None

    gpus: list[AdmissionGPUState] = Field(
        default_factory=list,
    )

    residents: list[AdmissionResident] = Field(
        default_factory=list,
    )

    transitional_gpu_ids: list[str] = Field(
        default_factory=list,
    )


class GPUInventoryResponse(BaseModel):
    inventory: GPUInventory
