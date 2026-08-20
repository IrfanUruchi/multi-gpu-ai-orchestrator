from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field, field_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class RuntimeInstanceStatus(str, Enum):
    CREATED = "created"
    STARTING = "starting"
    RUNNING = "running"
    STOPPING = "stopping"
    STOPPED = "stopped"
    RESTARTING = "restarting"
    REMOVING = "removing"
    ERROR = "error"


class RuntimeInstanceHealth(str, Enum):
    UNKNOWN = "unknown"
    STARTING = "starting"
    HEALTHY = "healthy"
    UNHEALTHY = "unhealthy"


class RuntimePlacementAuthority(str, Enum):
    RUNTIME_FIT = "runtime_fit"
    MGAI_EXPLICIT = "mgai_explicit"


class RuntimeInstanceCreate(BaseModel):
    runtime_id: str
    model_path: str
    model_name: str | None = None
    host_port: int = Field(
        default=8080,
        ge=1,
        le=65535,
    )
    gpu_devices: list[str] = Field(
        default_factory=list,
    )
    tensor_split: list[float] = Field(
        default_factory=list,
    )

    # RUNTIME_EXECUTION_CONTRACT_V2_2A
    #
    # Scheduler-derived execution intent must survive
    # instance persistence, stop/start, and control-plane
    # restarts.
    context_size: int = Field(
        default=4096,
        ge=128,
        le=1_048_576,
    )

    fit_target_mb: list[int] = Field(
        default_factory=list,
    )

    # SCHEDULER_RESERVE_PERSISTENCE_V2_5B4A2B
    #
    # Backend-neutral scheduler safety intent.
    #
    # This is deliberately independent from fit_target_mb,
    # which remains the current CUDA/llama.cpp execution
    # transport.
    #
    # Empty preserves records created before V2.5B4A2B.
    scheduler_reserve_mb: list[int] = Field(
        default_factory=list,
    )

    # AUTOCALIBRATION_V2_2B1
    placement_authority: RuntimePlacementAuthority = (
        RuntimePlacementAuthority.RUNTIME_FIT
    )

    gpu_layers: int | None = Field(
        default=None,
        ge=0,
    )

    # OFFLOAD_GEOMETRY_V2_2E2
    #
    # Empirical llama.cpp offload denominator discovered by
    # MGAI calibration. None preserves compatibility with
    # runtime records created before V2.2E2.
    offload_units: int | None = Field(
        default=None,
        ge=1,
    )

    planner_id: str | None = None
    metadata: dict[str, str] = Field(
        default_factory=dict,
    )

    @field_validator("runtime_id")
    @classmethod
    def validate_runtime_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "runtime_id must not be empty"
            )

        return value

    @field_validator("model_path")
    @classmethod
    def validate_model_path(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "model_path must not be empty"
            )

        return str(
            Path(value).expanduser()
        )

    @field_validator("model_name")
    @classmethod
    def normalize_model_name(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = value.strip()

        return value or None

    @field_validator("gpu_devices")
    @classmethod
    def normalize_gpu_devices(
        cls,
        value: list[str],
    ) -> list[str]:
        normalized: list[str] = []

        for device in value:
            device = device.strip()

            if device and device not in normalized:
                normalized.append(device)

        return normalized

    @field_validator("tensor_split")
    @classmethod
    def validate_tensor_split(
        cls,
        value: list[float],
    ) -> list[float]:
        if any(item <= 0 for item in value):
            raise ValueError(
                "tensor_split values must be positive"
            )

        return value

    @field_validator("fit_target_mb")
    @classmethod
    def validate_fit_target_mb(
        cls,
        value: list[int],
    ) -> list[int]:
        if any(item < 0 for item in value):
            raise ValueError(
                "fit_target_mb values must be "
                "non-negative"
            )

        return value

    @field_validator("scheduler_reserve_mb")
    @classmethod
    def validate_scheduler_reserve_mb(
        cls,
        value: list[int],
    ) -> list[int]:
        if any(item < 0 for item in value):
            raise ValueError(
                "scheduler_reserve_mb values must be "
                "non-negative"
            )

        return value


class RuntimeInstanceUpdate(BaseModel):
    status: RuntimeInstanceStatus | None = None
    health: RuntimeInstanceHealth | None = None
    container_id: str | None = None
    container_name: str | None = None
    host_port: int | None = Field(
        default=None,
        ge=1,
        le=65535,
    )
    error: str | None = None
    started_at: datetime | None = None
    stopped_at: datetime | None = None
    image: str | None = None
    image_id: str | None = None
    metadata: dict[str, str] | None = None


from pydantic import computed_field

from backend.execution.models import (
    ExecutionTopology,
)
from backend.execution.observational import (
    derive_observational_topology,
)


class RuntimeInstance(BaseModel):
    instance_id: str
    runtime_id: str

    model_path: str
    model_name: str

    status: RuntimeInstanceStatus
    health: RuntimeInstanceHealth

    container_id: str | None = None
    container_name: str

    host_port: int

    gpu_devices: list[str] = Field(
        default_factory=list,
    )
    tensor_split: list[float] = Field(
        default_factory=list,
    )

    # RUNTIME_EXECUTION_CONTRACT_V2_2A
    context_size: int = Field(
        default=4096,
        ge=128,
        le=1_048_576,
    )

    fit_target_mb: list[int] = Field(
        default_factory=list,
    )

    # SCHEDULER_RESERVE_PERSISTENCE_V2_5B4A2B
    #
    # Backend-neutral scheduler safety intent.
    #
    # This is deliberately independent from fit_target_mb,
    # which remains the current CUDA/llama.cpp execution
    # transport.
    #
    # Empty preserves records created before V2.5B4A2B.
    scheduler_reserve_mb: list[int] = Field(
        default_factory=list,
    )

    # AUTOCALIBRATION_V2_2B1
    placement_authority: RuntimePlacementAuthority = (
        RuntimePlacementAuthority.RUNTIME_FIT
    )

    gpu_layers: int | None = Field(
        default=None,
        ge=0,
    )

    # OFFLOAD_GEOMETRY_V2_2E2
    offload_units: int | None = Field(
        default=None,
        ge=1,
    )

    image: str | None = None
    image_id: str | None = None
    planner_id: str | None = None

    created_at: datetime
    updated_at: datetime
    started_at: datetime | None = None
    stopped_at: datetime | None = None

    error: str | None = None
    metadata: dict[str, str] = Field(
        default_factory=dict,
    )

    @field_validator("scheduler_reserve_mb")
    @classmethod
    def validate_scheduler_reserve_mb(
        cls,
        value: list[int],
    ) -> list[int]:
        if any(item < 0 for item in value):
            raise ValueError(
                "scheduler_reserve_mb values must be "
                "non-negative"
            )

        return value


    # EXECUTION_TOPOLOGY_RUNTIME_INSTANCE_V2_4C2
    #
    # Runtime persistence continues to own the established
    # runtime_id/gpu_devices/tensor_split fields.
    #
    # This property exposes their provider-aware grouped view
    # without changing lifecycle or adapter behavior.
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


class RuntimeInstanceListResponse(BaseModel):
    instances: list[RuntimeInstance]
    count: int
