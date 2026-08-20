from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)


# PROVIDER_EXECUTION_CONTRACT_V2_4C1
#
# This module represents execution topology only.
#
# It deliberately does NOT:
#
# - discover hardware
# - choose a runtime
# - choose devices
# - decide compatibility
# - install a runtime
# - bind devices inside an adapter
#
# Hardware discovery owns physical vendor identity.
# Runtime Selection owns runtime-family selection.
# Runtime Packs own compatibility/readiness.
# The planner owns placement.
# Runtime adapters own provider-specific device binding.


ExecutionProvider = Literal[
    "nvidia",
    "amd",
    "intel",
    "apple",
    "cpu",
]


class ExecutionGroup(BaseModel):
    """
    One runtime process operating within one provider domain.

    Examples:

        NVIDIA CUDA:
            provider=nvidia
            runtime_id=llamacpp-cuda
            device_ids=[RTX5060, RTX3050]

        Intel SYCL:
            provider=intel
            runtime_id=llamacpp-intel
            device_ids=[IntelGPU]

        CPU:
            provider=cpu
            runtime_id=llamacpp-cpu
            device_ids=[]

    A group must never claim devices from multiple providers.
    That association is enforced when groups are constructed
    from trusted hardware inventory in a later milestone.
    """

    provider: ExecutionProvider

    runtime_id: str = Field(
        min_length=1,
    )

    device_ids: list[str] = Field(
        default_factory=list,
    )

    # Split geometry is local to THIS execution group.
    #
    # This is intentionally not a system-wide tensor split.
    # Future mixed-provider execution may have independent
    # geometry per runtime/provider group.
    tensor_split: list[float] = Field(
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
        "device_ids"
    )
    @classmethod
    def normalize_device_ids(
        cls,
        values: list[str],
    ) -> list[str]:
        normalized: list[str] = []

        for value in values:
            device_id = (
                str(value)
                .strip()
            )

            if (
                device_id
                and device_id
                not in normalized
            ):
                normalized.append(
                    device_id
                )

        return normalized

    @field_validator(
        "tensor_split"
    )
    @classmethod
    def validate_tensor_split(
        cls,
        values: list[float],
    ) -> list[float]:
        if any(
            value <= 0
            for value in values
        ):
            raise ValueError(
                "tensor_split values must "
                "be positive"
            )

        return values

    @model_validator(
        mode="after"
    )
    def validate_provider_shape(
        self,
    ) -> "ExecutionGroup":
        if self.provider == "cpu":
            if self.device_ids:
                raise ValueError(
                    "CPU execution groups must not "
                    "contain accelerator device IDs"
                )

            if self.tensor_split:
                raise ValueError(
                    "CPU execution groups must not "
                    "contain accelerator tensor splits"
                )

            return self

        if not self.device_ids:
            raise ValueError(
                "Accelerator execution groups require "
                "at least one device ID"
            )

        if (
            self.tensor_split
            and len(
                self.tensor_split
            )
            != len(
                self.device_ids
            )
        ):
            raise ValueError(
                "tensor_split length must match "
                "device_ids length"
            )

        return self


class ExecutionTopology(BaseModel):
    """
    Provider-separated runtime topology.

    One model launch may eventually contain multiple
    execution groups, but a physical accelerator device may
    belong to only one group within a topology.
    """

    groups: list[
        ExecutionGroup
    ] = Field(
        min_length=1,
    )

    @model_validator(
        mode="after"
    )
    def validate_unique_devices(
        self,
    ) -> "ExecutionTopology":
        ownership: dict[
            str,
            ExecutionProvider,
        ] = {}

        for group in self.groups:
            for device_id in (
                group.device_ids
            ):
                if device_id in ownership:
                    raise ValueError(
                        "Accelerator device "
                        f"'{device_id}' appears in "
                        "multiple execution groups"
                    )

                ownership[
                    device_id
                ] = group.provider

        return self


# EXECUTION_DOMAIN_CONTRACT_V2_4D1
#
# Physical vendor identity and execution backend identity are
# deliberately separate concepts.
#
# Examples:
#
#   NVIDIA RTX 5060
#       vendor  = nvidia
#       backend = cuda OR vulkan
#
#   AMD Radeon
#       vendor  = amd
#       backend = rocm OR vulkan
#
#   Intel Arc
#       vendor  = intel
#       backend = sycl/xpu OR vulkan
#
# Runtime Packs remain compatibility authority. These models
# represent execution topology only and deliberately do not
# infer whether a backend/vendor combination is supported.


AcceleratorVendor = Literal[
    "nvidia",
    "amd",
    "intel",
    "apple",
]


ExecutionBackend = Literal[
    "cuda",
    "rocm",
    "sycl",
    "vulkan",
    "xpu",
    "metal",
    "cpu",
]


class ExecutionDomainDevice(BaseModel):
    """
    One physical accelerator participating in an execution
    domain.

    vendor is physical hardware identity.

    Backend-local names such as CUDA0, Vulkan1, SYCL0, etc.
    are intentionally NOT stored here. Runtime adapters own
    translation from physical device identity to their local
    device namespace.
    """

    device_id: str = Field(
        min_length=1,
    )

    vendor: AcceleratorVendor

    @field_validator(
        "device_id"
    )
    @classmethod
    def normalize_device_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "device_id must not be empty"
            )

        return value


class ExecutionDomain(BaseModel):
    """
    One native runtime/backend execution domain.

    Unlike the frozen C1 ExecutionGroup, a domain is NOT
    defined by one physical vendor.

    A backend may support devices from multiple vendors if
    Runtime Pack compatibility says that combination is valid.

    Example:

        runtime_id = llamacpp-vulkan
        backend    = vulkan

        devices:
            AMD Radeon
            Intel Arc

    may form ONE native execution domain.

    This model does not itself decide whether that combination
    is supported; Runtime Packs remain compatibility authority.
    """

    runtime_id: str = Field(
        min_length=1,
    )

    backend: ExecutionBackend

    devices: list[
        ExecutionDomainDevice
    ] = Field(
        default_factory=list,
    )

    # Geometry is local to this runtime/backend domain.
    tensor_split: list[float] = Field(
        default_factory=list,
    )

    @field_validator(
        "runtime_id"
    )
    @classmethod
    def normalize_domain_runtime_id(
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
        "tensor_split"
    )
    @classmethod
    def validate_domain_tensor_split(
        cls,
        values: list[float],
    ) -> list[float]:
        if any(
            value <= 0
            for value in values
        ):
            raise ValueError(
                "tensor_split values must "
                "be positive"
            )

        return values

    @model_validator(
        mode="after"
    )
    def validate_domain_shape(
        self,
    ) -> "ExecutionDomain":
        if self.backend == "cpu":
            if self.devices:
                raise ValueError(
                    "CPU execution domains must "
                    "not contain accelerator devices"
                )

            if self.tensor_split:
                raise ValueError(
                    "CPU execution domains must "
                    "not contain accelerator "
                    "tensor splits"
                )

            return self

        if not self.devices:
            raise ValueError(
                "Accelerator execution domains "
                "require at least one device"
            )

        ids = [
            device.device_id
            for device
            in self.devices
        ]

        if len(
            set(ids)
        ) != len(ids):
            raise ValueError(
                "Accelerator device IDs must be "
                "unique within an execution domain"
            )

        if (
            self.tensor_split
            and len(
                self.tensor_split
            )
            != len(
                self.devices
            )
        ):
            raise ValueError(
                "tensor_split length must match "
                "execution-domain device count"
            )

        return self


class ExecutionDomainTopology(BaseModel):
    """
    One logical launch represented as one or more native
    runtime/backend execution domains.

    D1 only defines the type.

    Current production execution still uses the frozen flat
    LaunchPlan / RuntimeInstance contract and therefore
    effectively has one native domain.

    Multiple-domain execution is NOT enabled by D1.
    """

    domains: list[
        ExecutionDomain
    ] = Field(
        min_length=1,
    )

    @model_validator(
        mode="after"
    )
    def validate_domain_device_ownership(
        self,
    ) -> "ExecutionDomainTopology":
        ownership: set[str] = set()

        for domain in self.domains:
            for device in domain.devices:
                if (
                    device.device_id
                    in ownership
                ):
                    raise ValueError(
                        "Accelerator device "
                        f"'{device.device_id}' appears "
                        "in multiple execution domains"
                    )

                ownership.add(
                    device.device_id
                )

        return self
