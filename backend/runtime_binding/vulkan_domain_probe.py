from __future__ import annotations

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from backend.runtime_binding.device_probe import (
    RuntimeDeviceProbeEvidence,
    parse_llamacpp_list_devices,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)


# VULKAN_MULTI_DEVICE_DOMAIN_OBSERVATION_V2_5C2A1
#
# This contract observes one combined Vulkan runtime namespace
# built from multiple independently resolved physical-access
# evidence objects.
#
# It deliberately does NOT correlate runtime-local ordinals
# back to individual physical accelerators.
#
# For example, observing:
#
#   physical A -> /dev/dri/renderD128
#   physical B -> /dev/dri/renderD129
#
# together with:
#
#   Vulkan0
#   Vulkan1
#
# proves only that the selected physical-access set produced
# that combined runtime namespace.
#
# It does NOT prove:
#
#   physical A == Vulkan0
#   physical B == Vulkan1
#
# Positional physical/runtime correlation requires a later
# milestone.


class VulkanDomainProbeRequest(
    BaseModel
):
    runtime_id: str = "llamacpp-vulkan"

    backend: str = "vulkan"

    image: str = Field(
        min_length=1,
    )

    physical_accesses: list[
        PhysicalDeviceAccessEvidence
    ] = Field(
        min_length=2,
    )

    probe_arguments: list[str] = Field(
        default_factory=lambda: [
            "--list-devices",
        ]
    )

    @field_validator(
        "runtime_id",
        "backend",
        "image",
    )
    @classmethod
    def normalize_strings(
        cls,
        value: str,
    ) -> str:
        value = str(
            value
        ).strip()

        if not value:
            raise ValueError(
                "domain probe strings must not be empty"
            )

        return value

    @model_validator(
        mode="after"
    )
    def validate_contract(
        self,
    ) -> "VulkanDomainProbeRequest":
        if (
            self.runtime_id
            != "llamacpp-vulkan"
        ):
            raise ValueError(
                "combined Vulkan domain probe requires "
                "runtime_id='llamacpp-vulkan'"
            )

        if self.backend != "vulkan":
            raise ValueError(
                "combined Vulkan domain probe requires "
                "backend='vulkan'"
            )

        if self.probe_arguments != [
            "--list-devices",
        ]:
            raise ValueError(
                "combined Vulkan domain probe may only "
                "execute --list-devices"
            )

        physical_ids = [
            access.physical_device_id
            for access
            in self.physical_accesses
        ]

        if len(
            physical_ids
        ) != len(
            set(
                physical_ids
            )
        ):
            raise ValueError(
                "combined Vulkan domain physical device "
                "IDs must be unique"
            )

        paths: list[str] = []

        for access in self.physical_accesses:
            if access.status != "resolved":
                raise ValueError(
                    "combined Vulkan domain probe requires "
                    "resolved physical-access evidence"
                )

            if (
                len(
                    access.container_device_paths
                )
                != 1
            ):
                raise ValueError(
                    "each combined Vulkan domain member "
                    "must resolve exactly one device path"
                )

            paths.append(
                access.container_device_paths[
                    0
                ]
            )

        if len(
            paths
        ) != len(
            set(
                paths
            )
        ):
            raise ValueError(
                "combined Vulkan domain device paths "
                "must be unique"
            )

        return self

    @property
    def physical_device_ids(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            access.physical_device_id
            for access
            in self.physical_accesses
        )

    @property
    def container_device_paths(
        self,
    ) -> tuple[str, ...]:
        return tuple(
            access.container_device_paths[
                0
            ]
            for access
            in self.physical_accesses
        )


class VulkanDomainProbeObservation(
    BaseModel
):
    request: VulkanDomainProbeRequest

    runtime_probe: RuntimeDeviceProbeEvidence

    @model_validator(
        mode="after"
    )
    def validate_runtime_contract(
        self,
    ) -> "VulkanDomainProbeObservation":
        if (
            self.request.runtime_id
            != self.runtime_probe.runtime_id
        ):
            raise ValueError(
                "combined Vulkan domain probe runtime "
                "ID mismatch"
            )

        if (
            self.request.backend
            != self.runtime_probe.backend
        ):
            raise ValueError(
                "combined Vulkan domain probe backend "
                "mismatch"
            )

        if (
            self.request.probe_arguments
            != self.runtime_probe.probe_arguments
        ):
            raise ValueError(
                "combined Vulkan domain probe argument "
                "mismatch"
            )

        return self


def build_vulkan_domain_probe_request(
    *,
    physical_accesses: list[
        PhysicalDeviceAccessEvidence
    ],
    image: str,
) -> VulkanDomainProbeRequest:
    return VulkanDomainProbeRequest(
        image=image,
        physical_accesses=(
            physical_accesses
        ),
    )


def parse_vulkan_domain_probe_output(
    *,
    request: VulkanDomainProbeRequest,
    output: str,
) -> VulkanDomainProbeObservation:
    runtime_probe = (
        parse_llamacpp_list_devices(
            runtime_id=request.runtime_id,
            backend=request.backend,
            output=output,
        )
    )

    return VulkanDomainProbeObservation(
        request=request,
        runtime_probe=runtime_probe,
    )
