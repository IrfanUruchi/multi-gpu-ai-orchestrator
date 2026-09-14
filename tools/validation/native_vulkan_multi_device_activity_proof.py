#!/usr/bin/env python3

from __future__ import annotations

from dataclasses import dataclass

from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.vulkan_domain_membership import (
    VulkanDomainMembershipEvidence,
)
from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionRequest,
    build_vulkan_multi_device_execution_request,
)
from backend.runtime_binding.vulkan_layer_semantics import (
    VulkanRuntimeManagedLayerSemantics,
    derive_vulkan_runtime_managed_layer_semantics,
)
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
)


# NATIVE_VULKAN_MULTI_DEVICE_ACTIVITY_PROOF_V2_5C2D2B4
#
# This validation-only module must remain a thin orchestrator over
# frozen execution authorities.
#
# It must NOT invent:
#
# - physical device selection or ordering
# - DRM render-node ordering
# - runtime-local Vulkan device names
# - tensor split geometry
# - llama.cpp Vulkan command geometry
# - Docker NVIDIA GPU authority
#
# Those authorities already belong to the frozen C2A/C2B/C2C/C2D
# evidence and builder chain.


@dataclass(frozen=True)
class NativeVulkanMultiDeviceProofInputs:
    membership: VulkanDomainMembershipEvidence
    semantics: VulkanRuntimeManagedLayerSemantics
    spec: ManagedContainerSpec
    request: VulkanMultiDeviceExecutionRequest
    physical_access: tuple[
        PhysicalDeviceAccessEvidence,
        ...,
    ]


def build_native_vulkan_multi_device_proof_inputs(
    *,
    instance: RuntimeInstance,
    membership: VulkanDomainMembershipEvidence,
    image_id: str,
    host_models_directory: str,
    container_model_path: str | None = None,
    context_size: int | None = None,
    parallel: int = 1,
) -> NativeVulkanMultiDeviceProofInputs:
    """
    Derive one exact native multi-device Vulkan proof input set.

    Authority chain:

        confirmed C2A2 membership
            -> C2C1 runtime-managed semantics
            -> frozen llama.cpp C2C2 builder
            -> C2D1 execution request

    No container is executed here.
    """

    semantics = (
        derive_vulkan_runtime_managed_layer_semantics(
            membership=membership,
        )
    )

    if semantics is None:
        raise ValueError(
            "native multi-device Vulkan proof requires "
            "confirmed runtime-managed layer semantics"
        )

    spec = build_llamacpp_container_spec(
        instance,
        host_models_directory=host_models_directory,
        container_model_path=container_model_path,
        context_size=context_size,
        parallel=parallel,
        vulkan_layer_semantics=semantics,
    )

    request = (
        build_vulkan_multi_device_execution_request(
            semantics=semantics,
            spec=spec,
            image_id=image_id,
        )
    )

    physical_access = tuple(
        membership
        .observation
        .request
        .physical_accesses
    )

    return NativeVulkanMultiDeviceProofInputs(
        membership=membership,
        semantics=semantics,
        spec=spec,
        request=request,
        physical_access=physical_access,
    )


# V2.5C2D2B4B
#
# Native-host execution orchestration.
#
# This layer does not duplicate C2D2A/B3 execution mechanics.
# It only qualifies the host, derives the frozen B4A inputs, and
# delegates execution to VulkanLiveActivityExecutor.

from collections.abc import Callable

from backend.runtime_binding.vulkan_live_activity_executor import (
    VulkanLiveActivityExecutionResult,
    VulkanLiveActivityExecutor,
)
from tools.validation.native_vulkan_proof_host_readiness import (
    HostFacts,
    local_host_facts,
)


HostFactsProvider = Callable[
    [],
    HostFacts,
]


@dataclass(frozen=True)
class NativeVulkanMultiDeviceActivityProofResult:
    host: HostFacts
    inputs: NativeVulkanMultiDeviceProofInputs
    execution: VulkanLiveActivityExecutionResult


def execute_native_vulkan_multi_device_activity_proof(
    *,
    instance: RuntimeInstance,
    membership: VulkanDomainMembershipEvidence,
    image_id: str,
    host_models_directory: str,
    window_id: str,
    container_model_path: str | None = None,
    context_size: int | None = None,
    parallel: int = 1,
    host_facts_provider: HostFactsProvider = local_host_facts,
    live_executor: VulkanLiveActivityExecutor | None = None,
) -> NativeVulkanMultiDeviceActivityProofResult:
    """
    Execute one controlled native-Linux AMD physical-activity proof.

    Strong boundary:

    - native Linux is mandatory
    - WSL is rejected
    - B4A owns proof-input derivation
    - B3 owns live inference-window execution and activity sampling
    - this layer does not infer physical GPU <-> VulkanN identity
    - a returned not_proven physical-activity result remains not_proven
    """

    host = host_facts_provider()

    if not host.linux:
        raise ValueError(
            "multi-device Vulkan activity proof requires Linux"
        )

    if host.is_wsl:
        raise ValueError(
            "multi-device Vulkan activity proof requires "
            "native Linux; WSL is rejected"
        )

    inputs = build_native_vulkan_multi_device_proof_inputs(
        instance=instance,
        membership=membership,
        image_id=image_id,
        host_models_directory=host_models_directory,
        container_model_path=container_model_path,
        context_size=context_size,
        parallel=parallel,
    )

    executor = (
        live_executor
        if live_executor is not None
        else VulkanLiveActivityExecutor()
    )

    execution = executor.execute(
        request=inputs.request,
        spec=inputs.spec,
        physical_access=list(
            inputs.physical_access
        ),
        window_id=window_id,
    )

    return NativeVulkanMultiDeviceActivityProofResult(
        host=host,
        inputs=inputs,
        execution=execution,
    )


# V2.5C2D2B4C
#
# Machine-readable proof report.
#
# Important:
#
# Physical AMD activity proof and runtime-local Vulkan activity proof
# remain separate evidence domains. This report must not collapse
# them into one stronger claim.


def build_native_vulkan_multi_device_activity_report(
    result: NativeVulkanMultiDeviceActivityProofResult,
) -> dict[str, object]:
    execution = result.execution
    lifecycle = execution.lifecycle_observation
    physical = execution.physical_activity

    return {
        "schema":
            "mgai-native-vulkan-multi-device-physical-activity-proof-v1",

        "milestone":
            "V2.5C2D2B4",

        "host": {
            "linux":
                result.host.linux,
            "is_wsl":
                result.host.is_wsl,
            "architecture":
                result.host.architecture,
            "kernel_release":
                result.host.kernel_release,
        },

        "execution_domain": {
            "runtime_id":
                result.inputs.request.runtime_id,
            "backend":
                result.inputs.request.backend,
            "image":
                result.inputs.request.image,
            "image_id":
                result.inputs.request.image_id,
            "model_path":
                result.inputs.request.model_path,
            "physical_device_ids":
                list(
                    result.inputs.request.physical_device_ids
                ),
            "container_device_paths":
                list(
                    result.inputs.request.container_device_paths
                ),
            "runtime_device_names":
                list(
                    result.inputs.request.runtime_device_names
                ),
            "split_mode":
                result.inputs.request.split_mode,
            "fit":
                result.inputs.request.fit,
            "tensor_split":
                result.inputs.request.tensor_split,
            "command":
                list(
                    result.inputs.request.command
                ),
        },

        "lifecycle": {
            "process_started":
                lifecycle.process_started,
            "model_loaded":
                lifecycle.model_loaded,
            "server_ready":
                lifecycle.server_ready,
            "inference_succeeded":
                lifecycle.inference_succeeded,
            "host_pid":
                execution.host_pid,
        },

        "physical_activity": {
            "status":
                physical.status,
            "window_id":
                physical.window_id,
            "devices": [
                evidence.model_dump(
                    mode="json"
                )
                for evidence
                in physical.device_evidence
            ],
        },

        # B3 deliberately leaves this empty. Physical DRM activity
        # does not establish a physical-device <-> VulkanN mapping.
        "runtime_activity": {
            "status":
                "not_proven",
            "active_runtime_device_names":
                list(
                    lifecycle.active_runtime_device_names
                ),
        },

        "proof_boundaries": {
            "physical_multi_device_activity":
                physical.status,
            "physical_to_runtime_mapping":
                "not_proven",
            "c2d1_final_execution":
                "not_proven",
            "production_multi_device_vulkan":
                "locked",
        },
    }
