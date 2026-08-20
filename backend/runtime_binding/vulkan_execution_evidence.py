from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    model_validator,
)

from backend.runtime_binding.vulkan_layer_semantics import (
    VulkanRuntimeManagedLayerSemantics,
)
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
)


# VULKAN_MULTI_DEVICE_EXECUTION_EVIDENCE_V2_5C2D1
#
# Pure evidence contract.
#
# C2D1 does NOT execute Docker or llama.cpp.
#
# It defines the exact request/observation boundary required
# before a later real executor may claim that a multi-device
# Vulkan inference actually succeeded.
#
# Critical distinction:
#
#   C2A/C2B/C2C
#       prove discovery/binding/semantics/command construction
#
#   C2D
#       must prove actual model execution
#
# Merely seeing devices in --list-devices is NOT execution proof.


ExecutionEvidenceStatus = Literal[
    "proven",
    "not_proven",
]


def _argument_value(
    command: list[str],
    flag: str,
) -> str:
    if command.count(flag) != 1:
        raise ValueError(
            f"execution command must contain exactly one {flag}"
        )

    index = command.index(flag)

    if index + 1 >= len(command):
        raise ValueError(
            f"execution command has no value after {flag}"
        )

    return command[
        index + 1
    ]


class VulkanMultiDeviceExecutionRequest(
    BaseModel
):
    runtime_id: Literal[
        "llamacpp-vulkan"
    ] = "llamacpp-vulkan"

    backend: Literal[
        "vulkan"
    ] = "vulkan"

    image: str = Field(
        min_length=1,
    )

    # Immutable Docker image identity is required for execution
    # evidence. A mutable image tag alone cannot anchor proof.
    image_id: str = Field(
        min_length=1,
    )

    model_path: str = Field(
        min_length=1,
    )

    physical_device_ids: list[
        str
    ] = Field(
        min_length=2,
    )

    container_device_paths: list[
        str
    ] = Field(
        min_length=2,
    )

    runtime_device_names: list[
        str
    ] = Field(
        min_length=2,
    )

    command: list[
        str
    ] = Field(
        min_length=1,
    )

    split_mode: Literal[
        "layer"
    ] = "layer"

    fit: Literal[
        "on"
    ] = "on"

    tensor_split: None = None

    @model_validator(
        mode="after"
    )
    def validate_execution_request(
        self,
    ) -> "VulkanMultiDeviceExecutionRequest":
        physical_ids = self.physical_device_ids
        paths = self.container_device_paths
        runtime_names = self.runtime_device_names

        if len(physical_ids) != len(
            set(physical_ids)
        ):
            raise ValueError(
                "execution physical device IDs must be unique"
            )

        if len(paths) != len(
            set(paths)
        ):
            raise ValueError(
                "execution device paths must be unique"
            )

        if len(runtime_names) != len(
            set(runtime_names)
        ):
            raise ValueError(
                "execution runtime device names must be unique"
            )

        if not (
            len(physical_ids)
            == len(paths)
            == len(runtime_names)
        ):
            raise ValueError(
                "execution domain cardinalities must agree"
            )

        command = self.command

        if _argument_value(
            command,
            "--fit",
        ) != "on":
            raise ValueError(
                "C2D1 execution requires --fit on"
            )

        if _argument_value(
            command,
            "--split-mode",
        ) != "layer":
            raise ValueError(
                "C2D1 execution requires --split-mode layer"
            )

        expected_runtime_devices = ",".join(
            runtime_names
        )

        if _argument_value(
            command,
            "--device",
        ) != expected_runtime_devices:
            raise ValueError(
                "execution --device selection must match "
                "the combined runtime namespace exactly"
            )

        if _argument_value(
            command,
            "--model",
        ) != self.model_path:
            raise ValueError(
                "execution model path does not match command"
            )

        for forbidden in (
            "--tensor-split",
            "--gpu-layers",
        ):
            if forbidden in command:
                raise ValueError(
                    f"C2D1 execution forbids {forbidden}"
                )

        return self


def build_vulkan_multi_device_execution_request(
    *,
    semantics: VulkanRuntimeManagedLayerSemantics,
    spec: ManagedContainerSpec,
    image_id: str,
) -> VulkanMultiDeviceExecutionRequest:
    """
    Bind frozen C2C1 semantics to one already-built C2C2 managed
    container specification.

    This does NOT execute the specification.
    """

    immutable_image_id = str(
        image_id
    ).strip()

    if not immutable_image_id:
        raise ValueError(
            "multi-device execution evidence requires "
            "an immutable Docker image ID"
        )

    if spec.gpu_devices:
        raise ValueError(
            "Vulkan execution must not use Docker NVIDIA "
            "--gpus authority"
        )

    expected_paths = tuple(
        semantics.container_device_paths
    )

    if (
        spec.container_device_paths
        != expected_paths
    ):
        raise ValueError(
            "execution spec changed Vulkan device-path authority"
        )

    command = list(
        spec.command
    )

    model_path = _argument_value(
        command,
        "--model",
    )

    return VulkanMultiDeviceExecutionRequest(
        image=spec.image,
        image_id=immutable_image_id,
        model_path=model_path,
        physical_device_ids=(
            semantics.physical_device_ids
        ),
        container_device_paths=(
            semantics.container_device_paths
        ),
        runtime_device_names=(
            semantics.runtime_device_names
        ),
        command=command,
    )


class VulkanMultiDeviceExecutionObservation(
    BaseModel
):
    request: VulkanMultiDeviceExecutionRequest

    process_started: bool = False
    model_loaded: bool = False
    server_ready: bool = False
    inference_succeeded: bool = False

    # Runtime-local devices for which the later real executor
    # observed actual model/inference activity.
    #
    # This is stronger than device enumeration.
    active_runtime_device_names: list[
        str
    ] = Field(
        default_factory=list,
    )

    raw_output: str = ""

    @model_validator(
        mode="after"
    )
    def validate_observation(
        self,
    ) -> "VulkanMultiDeviceExecutionObservation":
        active = self.active_runtime_device_names

        if len(active) != len(
            set(active)
        ):
            raise ValueError(
                "observed active runtime devices must be unique"
            )

        selected = set(
            self.request.runtime_device_names
        )

        if not set(active).issubset(
            selected
        ):
            raise ValueError(
                "execution observation reported activity from "
                "an unselected runtime device"
            )

        if (
            self.model_loaded
            and not self.process_started
        ):
            raise ValueError(
                "model_loaded requires process_started"
            )

        if (
            self.server_ready
            and not self.model_loaded
        ):
            raise ValueError(
                "server_ready requires model_loaded"
            )

        if (
            self.inference_succeeded
            and not self.server_ready
        ):
            raise ValueError(
                "inference_succeeded requires server_ready"
            )

        return self


class VulkanMultiDeviceExecutionEvidence(
    BaseModel
):
    status: ExecutionEvidenceStatus

    reason: str = Field(
        min_length=1,
    )

    observation: VulkanMultiDeviceExecutionObservation

    @model_validator(
        mode="after"
    )
    def validate_evidence(
        self,
    ) -> "VulkanMultiDeviceExecutionEvidence":
        if self.status != "proven":
            return self

        observation = self.observation

        if not (
            observation.process_started
            and observation.model_loaded
            and observation.server_ready
            and observation.inference_succeeded
        ):
            raise ValueError(
                "proven execution requires successful process, "
                "model load, readiness, and inference"
            )

        if set(
            observation.active_runtime_device_names
        ) != set(
            observation.request.runtime_device_names
        ):
            raise ValueError(
                "proven execution requires observed activity "
                "on every selected runtime device"
            )

        return self


def derive_vulkan_multi_device_execution_evidence(
    *,
    observation: VulkanMultiDeviceExecutionObservation,
) -> VulkanMultiDeviceExecutionEvidence:
    selected = set(
        observation.request.runtime_device_names
    )

    active = set(
        observation.active_runtime_device_names
    )

    lifecycle_proven = (
        observation.process_started
        and observation.model_loaded
        and observation.server_ready
        and observation.inference_succeeded
    )

    all_devices_active = (
        active == selected
    )

    if (
        lifecycle_proven
        and all_devices_active
    ):
        return VulkanMultiDeviceExecutionEvidence(
            status="proven",
            reason=(
                "Real inference lifecycle succeeded and every "
                "selected runtime-local Vulkan device showed "
                "execution activity."
            ),
            observation=observation,
        )

    return VulkanMultiDeviceExecutionEvidence(
        status="not_proven",
        reason=(
            "Multi-device Vulkan execution has not satisfied "
            "the complete inference and per-device activity "
            "proof contract."
        ),
        observation=observation,
    )
