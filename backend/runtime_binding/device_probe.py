from __future__ import annotations

import re

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from backend.execution.models import (
    ExecutionBackend,
)


# RUNTIME_LOCAL_DEVICE_PROBE_V2_4D4D3A
#
# This contract captures what a runtime reports about its own
# device namespace.
#
# It deliberately does NOT claim physical accelerator identity.
#
# Examples of runtime-local names:
#
#   CUDA0
#   Vulkan0
#   Vulkan1
#
# Future work may correlate runtime-local evidence with
# physical hardware evidence, but D4D3A does not perform or
# represent that correlation.


_RUNTIME_DEVICE_NAME = re.compile(
    r"^[A-Za-z][A-Za-z0-9_.-]*[0-9]+$"
)


class RuntimeDeviceProbeParseError(
    ValueError
):
    pass


class RuntimeLocalDeviceEvidence(
    BaseModel
):
    runtime_device_name: str = Field(
        min_length=1,
    )

    # Runtime enumeration order only.
    #
    # This is NOT a physical GPU index.
    ordinal: int = Field(
        ge=0,
    )

    # Opaque human-readable text emitted by the runtime.
    #
    # D4D3A does not attempt to derive physical identity from
    # this description.
    description: str = Field(
        min_length=1,
    )

    raw_line: str = Field(
        min_length=1,
    )

    @field_validator(
        "runtime_device_name"
    )
    @classmethod
    def normalize_runtime_device_name(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not _RUNTIME_DEVICE_NAME.fullmatch(
            value
        ):
            raise ValueError(
                "runtime device name must be an "
                "ordinal-qualified runtime-local name"
            )

        return value

    @field_validator(
        "description",
        "raw_line",
    )
    @classmethod
    def normalize_text(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "probe text must not be empty"
            )

        return value


class RuntimeDeviceProbeEvidence(
    BaseModel
):
    runtime_id: str = Field(
        min_length=1,
    )

    backend: ExecutionBackend

    source: str = (
        "llamacpp-list-devices"
    )

    probe_arguments: list[str] = Field(
        default_factory=lambda: [
            "--list-devices",
        ]
    )

    devices: list[
        RuntimeLocalDeviceEvidence
    ] = Field(
        default_factory=list,
    )

    raw_output: str

    warnings: list[str] = Field(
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
        "source"
    )
    @classmethod
    def validate_source(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if (
            value
            != "llamacpp-list-devices"
        ):
            raise ValueError(
                "unsupported runtime device "
                "probe source"
            )

        return value

    @model_validator(
        mode="after"
    )
    def validate_devices(
        self,
    ) -> "RuntimeDeviceProbeEvidence":
        names = [
            device.runtime_device_name
            for device
            in self.devices
        ]

        if len(
            names
        ) != len(
            set(names)
        ):
            raise ValueError(
                "runtime-local device names "
                "must be unique"
            )

        ordinals = [
            device.ordinal
            for device
            in self.devices
        ]

        if ordinals != list(
            range(
                len(
                    self.devices
                )
            )
        ):
            raise ValueError(
                "runtime-local device ordinals "
                "must preserve enumeration order"
            )

        return self


def parse_llamacpp_list_devices(
    *,
    runtime_id: str,
    backend: ExecutionBackend,
    output: str,
) -> RuntimeDeviceProbeEvidence:
    """
    Parse llama.cpp --list-devices output conservatively.

    The parser extracts runtime-local names and preserves
    runtime enumeration order.

    It does NOT:

    - identify physical GPUs
    - infer PCI addresses
    - infer DRM nodes
    - infer vendor identity
    - assume runtime ordinal == physical ordinal

    An explicit "Available devices:" header followed by zero
    device rows is valid evidence.
    """

    raw_output = str(
        output or ""
    )

    lines = (
        raw_output
        .replace(
            "\r\n",
            "\n",
        )
        .replace(
            "\r",
            "\n",
        )
        .splitlines()
    )

    header_index = None

    for index, line in enumerate(
        lines
    ):
        if (
            line.strip()
            == "Available devices:"
        ):
            header_index = index
            break

    if header_index is None:
        raise RuntimeDeviceProbeParseError(
            "llama.cpp device probe output "
            "has no 'Available devices:' header"
        )

    devices: list[
        RuntimeLocalDeviceEvidence
    ] = []

    warnings: list[str] = []

    seen_names: set[
        str
    ] = set()

    for raw_line in lines[
        header_index + 1:
    ]:
        stripped = raw_line.strip()

        if not stripped:
            continue

        if ":" not in stripped:
            warnings.append(
                "Unrecognized list-devices line: "
                f"{stripped}"
            )
            continue

        candidate_name, description = (
            stripped.split(
                ":",
                1,
            )
        )

        candidate_name = (
            candidate_name.strip()
        )

        description = (
            description.strip()
        )

        if (
            not _RUNTIME_DEVICE_NAME.fullmatch(
                candidate_name
            )
            or not description
        ):
            warnings.append(
                "Unrecognized list-devices line: "
                f"{stripped}"
            )
            continue

        if candidate_name in seen_names:
            raise RuntimeDeviceProbeParseError(
                "Duplicate runtime-local device "
                f"name: {candidate_name}"
            )

        seen_names.add(
            candidate_name
        )

        devices.append(
            RuntimeLocalDeviceEvidence(
                runtime_device_name=(
                    candidate_name
                ),
                ordinal=len(
                    devices
                ),
                description=description,
                raw_line=stripped,
            )
        )

    if not devices:
        warnings.append(
            "Runtime reported zero devices."
        )

    return RuntimeDeviceProbeEvidence(
        runtime_id=runtime_id,
        backend=backend,
        devices=devices,
        raw_output=raw_output,
        warnings=warnings,
    )
