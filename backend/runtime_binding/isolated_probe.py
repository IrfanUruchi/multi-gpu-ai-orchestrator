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
from backend.runtime_binding.device_probe import (
    RuntimeDeviceProbeEvidence,
    parse_llamacpp_list_devices,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
)


# ISOLATED_RUNTIME_PROBE_EVIDENCE_V2_4D4D3B2
#
# D4D3B2 describes a runtime probe that is isolated to one
# independently resolved physical-access path.
#
# Critical boundary:
#
#   PhysicalDeviceAccessEvidence
#       -> isolated device path
#       -> runtime probe request
#       -> RuntimeDeviceProbeEvidence
#
# This module does NOT claim that a returned runtime-local
# name identifies the physical accelerator.
#
# That correlation remains a later milestone.


class IsolatedRuntimeProbeRequest(
    BaseModel
):
    runtime_id: str = Field(
        min_length=1,
    )

    backend: ExecutionBackend

    image: str = Field(
        min_length=1,
    )

    # Exactly one independently resolved physical access node.
    isolated_device_path: str = Field(
        min_length=1,
    )

    probe_arguments: list[str] = Field(
        default_factory=lambda: [
            "--list-devices",
        ]
    )

    @field_validator(
        "runtime_id",
        "image",
    )
    @classmethod
    def normalize_nonempty(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "probe string fields must not be empty"
            )

        return value

    @field_validator(
        "isolated_device_path"
    )
    @classmethod
    def normalize_device_path(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value.startswith(
            "/dev/"
        ):
            raise ValueError(
                "isolated device path must be "
                "an absolute /dev path"
            )

        return value

    @field_validator(
        "probe_arguments"
    )
    @classmethod
    def validate_probe_arguments(
        cls,
        value: list[str],
    ) -> list[str]:
        normalized = [
            str(item).strip()
            for item in value
            if str(item).strip()
        ]

        if normalized != [
            "--list-devices",
        ]:
            raise ValueError(
                "D4D3B2 probe request is restricted "
                "to --list-devices"
            )

        return normalized

    @model_validator(
        mode="after"
    )
    def reject_cpu_probe(
        self,
    ) -> "IsolatedRuntimeProbeRequest":
        if self.backend == "cpu":
            raise ValueError(
                "isolated accelerator probe cannot "
                "use the CPU backend"
            )

        return self


class IsolatedRuntimeProbeObservation(
    BaseModel
):
    request: IsolatedRuntimeProbeRequest

    runtime_probe: RuntimeDeviceProbeEvidence

    @model_validator(
        mode="after"
    )
    def validate_runtime_contract(
        self,
    ) -> "IsolatedRuntimeProbeObservation":
        if (
            self.request.runtime_id
            != self.runtime_probe.runtime_id
        ):
            raise ValueError(
                "isolated probe runtime ID mismatch"
            )

        if (
            self.request.backend
            != self.runtime_probe.backend
        ):
            raise ValueError(
                "isolated probe backend mismatch"
            )

        return self


def build_isolated_runtime_probe_request(
    *,
    access: PhysicalDeviceAccessEvidence,
    runtime_id: str,
    backend: ExecutionBackend,
    image: str,
) -> IsolatedRuntimeProbeRequest:
    """
    Convert resolved physical-access evidence into a runtime
    probe request.

    Physical identity is deliberately NOT copied into the
    request.

    D4D3B3 may later compare the resolved access evidence with
    the observation, but D4D3B2 itself does not correlate them.
    """

    if access.status != "resolved":
        raise ValueError(
            "isolated runtime probe requires "
            "resolved physical access evidence"
        )

    if (
        len(
            access.container_device_paths
        )
        != 1
    ):
        raise ValueError(
            "isolated runtime probe requires exactly "
            "one resolved device path"
        )

    return IsolatedRuntimeProbeRequest(
        runtime_id=runtime_id,
        backend=backend,
        image=image,
        isolated_device_path=(
            access.container_device_paths[
                0
            ]
        ),
    )


def build_isolated_probe_container_spec(
    *,
    request: IsolatedRuntimeProbeRequest,
    container_name: str,
    host_port: int,
) -> ManagedContainerSpec:
    """
    Build the Docker specification for an isolated runtime
    probe.

    This helper does NOT execute Docker.
    """

    return ManagedContainerSpec(
        image=request.image,
        container_name=container_name,
        host_port=host_port,
        gpu_devices=(),
        container_device_paths=(
            request.isolated_device_path,
        ),
        command=tuple(
            request.probe_arguments
        ),
    )


def parse_isolated_runtime_probe_output(
    *,
    request: IsolatedRuntimeProbeRequest,
    output: str,
) -> IsolatedRuntimeProbeObservation:
    """
    Parse the runtime output while retaining the exact probe
    isolation context.

    Zero or multiple runtime-local devices remain legitimate
    observations.

    They are NOT correlation evidence by themselves.
    """

    runtime_probe = (
        parse_llamacpp_list_devices(
            runtime_id=(
                request.runtime_id
            ),
            backend=(
                request.backend
            ),
            output=output,
        )
    )

    return IsolatedRuntimeProbeObservation(
        request=request,
        runtime_probe=runtime_probe,
    )
