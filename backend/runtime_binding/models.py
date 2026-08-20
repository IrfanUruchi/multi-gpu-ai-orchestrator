from __future__ import annotations

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from backend.execution.models import (
    ExecutionBackend,
)


# RUNTIME_BINDING_CONTRACT_V2_4D4B
#
# This contract represents the boundary between:
#
#   physical placement
#         ↓
#   backend-specific runtime adapter binding
#
# It deliberately does NOT:
#
# - discover hardware
# - choose a runtime
# - decide compatibility/readiness
# - install a Runtime Pack
# - choose placement
# - execute Docker
#
# Runtime Packs own compatibility/readiness.
# The planner owns physical placement.
# Runtime adapters own how physical devices become visible
# and addressable inside the selected backend.


class RuntimeBindingPlan(BaseModel):
    """
    Backend-local binding evidence for one runtime process.

    physical_device_ids:
        Stable orchestrator physical IDs selected by
        placement.

    docker_gpu_device_ids:
        IDs exposed through Docker's GPU request mechanism.
        Current CUDA uses NVIDIA UUIDs here.

    container_device_paths:
        Explicit Linux device nodes exposed to a container.
        Future ROCm/SYCL/Vulkan adapters may use this.

    environment:
        Backend-local environment only.
        Example: CUDA_VISIBLE_DEVICES.

    runtime_device_names:
        Device names understood by the runtime after binding.
        Current CUDA remaps ordered physical UUIDs to
        CUDA0, CUDA1, ...

    No field here claims compatibility or placement.
    """

    runtime_id: str = Field(
        min_length=1,
    )

    backend: ExecutionBackend

    physical_device_ids: list[
        str
    ] = Field(
        default_factory=list,
    )

    docker_gpu_device_ids: list[
        str
    ] = Field(
        default_factory=list,
    )

    container_device_paths: list[
        str
    ] = Field(
        default_factory=list,
    )

    environment: dict[
        str,
        str,
    ] = Field(
        default_factory=dict,
    )

    runtime_device_names: list[
        str
    ] = Field(
        default_factory=list,
    )

    @field_validator(
        "runtime_id"
    )
    @classmethod
    def normalize_runtime_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "runtime_id must not be empty"
            )

        return value

    @field_validator(
        "physical_device_ids",
        "docker_gpu_device_ids",
        "runtime_device_names",
    )
    @classmethod
    def normalize_unique_strings(
        cls,
        values: list[str],
    ) -> list[str]:
        normalized: list[
            str
        ] = []

        for value in values:
            item = str(
                value
            ).strip()

            if not item:
                raise ValueError(
                    "binding identifiers must "
                    "not be empty"
                )

            if item in normalized:
                raise ValueError(
                    "binding identifiers must "
                    "be unique"
                )

            normalized.append(
                item
            )

        return normalized

    @field_validator(
        "container_device_paths"
    )
    @classmethod
    def normalize_device_paths(
        cls,
        values: list[str],
    ) -> list[str]:
        normalized: list[
            str
        ] = []

        for value in values:
            path = str(
                value
            ).strip()

            if not path.startswith(
                "/dev/"
            ):
                raise ValueError(
                    "container device paths must "
                    "be absolute /dev paths"
                )

            if path in normalized:
                raise ValueError(
                    "container device paths must "
                    "be unique"
                )

            normalized.append(
                path
            )

        return normalized

    @field_validator(
        "environment"
    )
    @classmethod
    def normalize_environment(
        cls,
        values: dict[
            str,
            str,
        ],
    ) -> dict[
        str,
        str,
    ]:
        normalized: dict[
            str,
            str,
        ] = {}

        for key, value in (
            values.items()
        ):
            env_key = str(
                key
            ).strip()

            env_value = str(
                value
            )

            if not env_key:
                raise ValueError(
                    "environment keys must "
                    "not be empty"
                )

            normalized[
                env_key
            ] = env_value

        return normalized

    @model_validator(
        mode="after"
    )
    def validate_shape(
        self,
    ) -> "RuntimeBindingPlan":
        if self.backend == "cpu":
            if (
                self.physical_device_ids
                or self.docker_gpu_device_ids
                or self.container_device_paths
                or self.runtime_device_names
            ):
                raise ValueError(
                    "CPU runtime bindings must not "
                    "contain accelerator bindings"
                )

            return self

        if not self.physical_device_ids:
            raise ValueError(
                "Accelerator runtime bindings require "
                "physical device IDs"
            )

        if (
            self.runtime_device_names
            and len(
                self.runtime_device_names
            )
            != len(
                self.physical_device_ids
            )
        ):
            raise ValueError(
                "runtime_device_names length must "
                "match physical_device_ids length"
            )

        return self
