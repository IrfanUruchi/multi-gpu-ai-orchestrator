from __future__ import annotations

from dataclasses import replace

import pytest
from pydantic import ValidationError

from backend.runtime_binding.isolated_probe import (
    build_isolated_runtime_probe_request,
    parse_isolated_runtime_probe_output,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.physical_runtime_correlation import (
    derive_physical_runtime_correlation,
)
from backend.runtime_binding.vulkan_domain_membership import (
    derive_vulkan_domain_membership,
)
from backend.runtime_binding.vulkan_domain_probe import (
    build_vulkan_domain_probe_request,
    parse_vulkan_domain_probe_output,
)
from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionEvidence,
    VulkanMultiDeviceExecutionObservation,
    build_vulkan_multi_device_execution_request,
    derive_vulkan_multi_device_execution_evidence,
)
from backend.runtime_binding.vulkan_layer_semantics import (
    derive_vulkan_runtime_managed_layer_semantics,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
)


IMAGE = "synthetic-vulkan-image"
IMAGE_ID = "sha256:synthetic-c2d1-image-id"


def _access(
    *,
    physical_id: str,
    pci_bus_id: str,
    path: str,
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id=physical_id,
        vendor="amd",
        pci_bus_id=pci_bus_id,
        status="resolved",
        candidate_device_paths=[path],
        container_device_paths=[path],
    )


def _members():
    gpu_a = _access(
        physical_id="gpu-a",
        pci_bus_id="0000:03:00.0",
        path="/dev/dri/renderD128",
    )

    gpu_b = _access(
        physical_id="gpu-b",
        pci_bus_id="0000:04:00.0",
        path="/dev/dri/renderD129",
    )

    return gpu_a, gpu_b


def _correlation(
    *,
    access: PhysicalDeviceAccessEvidence,
):
    request = build_isolated_runtime_probe_request(
        access=access,
        runtime_id="llamacpp-vulkan",
        backend="vulkan",
        image=IMAGE,
    )

    observation = parse_isolated_runtime_probe_output(
        request=request,
        output=(
            "Available devices:\n"
            "Vulkan0: Isolated GPU\n"
        ),
    )

    return derive_physical_runtime_correlation(
        access=access,
        observation=observation,
    )


def _membership():
    gpu_a, gpu_b = _members()

    request = build_vulkan_domain_probe_request(
        physical_accesses=[
            gpu_b,
            gpu_a,
        ],
        image=IMAGE,
    )

    observation = parse_vulkan_domain_probe_output(
        request=request,
        output=(
            "Available devices:\n"
            "Vulkan9: Combined GPU One\n"
            "Vulkan2: Combined GPU Two\n"
        ),
    )

    return derive_vulkan_domain_membership(
        correlations=[
            _correlation(access=gpu_a),
            _correlation(access=gpu_b),
        ],
        observation=observation,
    )


def _semantics():
    semantics = derive_vulkan_runtime_managed_layer_semantics(
        membership=_membership(),
    )

    assert semantics is not None
    return semantics


def _instance() -> RuntimeInstance:
    return RuntimeInstance.model_construct(
        instance_id="inst-c2d1-vulkan",
        runtime_id="llamacpp-vulkan",
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-c2d1-vulkan",
        host_port=8099,
        gpu_devices=[
            "gpu-b",
            "gpu-a",
        ],
        tensor_split=[],
        context_size=4096,
        fit_target_mb=[],
        placement_authority=(
            RuntimePlacementAuthority.RUNTIME_FIT
        ),
        gpu_layers=None,
        offload_units=None,
        image=IMAGE,
        planner_id="synthetic",
    )


def _spec(tmp_path):
    return build_llamacpp_container_spec(
        _instance(),
        host_models_directory=str(tmp_path),
        vulkan_layer_semantics=_semantics(),
    )


def _request(tmp_path):
    return build_vulkan_multi_device_execution_request(
        semantics=_semantics(),
        spec=_spec(tmp_path),
        image_id=IMAGE_ID,
    )


def test_c2c2_spec_derives_execution_request(
    tmp_path,
) -> None:
    request = _request(tmp_path)

    assert request.runtime_id == "llamacpp-vulkan"
    assert request.backend == "vulkan"

    assert request.image == IMAGE
    assert request.image_id == IMAGE_ID

    assert request.model_path == "/models/test.gguf"

    assert request.physical_device_ids == [
        "gpu-b",
        "gpu-a",
    ]

    assert request.container_device_paths == [
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    ]

    assert request.runtime_device_names == [
        "Vulkan9",
        "Vulkan2",
    ]

    assert request.split_mode == "layer"
    assert request.fit == "on"
    assert request.tensor_split is None


def test_execution_request_requires_immutable_image_id(
    tmp_path,
) -> None:
    with pytest.raises(
        ValueError,
        match="immutable Docker image ID",
    ):
        build_vulkan_multi_device_execution_request(
            semantics=_semantics(),
            spec=_spec(tmp_path),
            image_id="",
        )


def test_execution_request_rejects_changed_device_paths(
    tmp_path,
) -> None:
    spec = replace(
        _spec(tmp_path),
        container_device_paths=(
            "/dev/dri/renderD200",
            "/dev/dri/renderD201",
        ),
    )

    with pytest.raises(
        ValueError,
        match="device-path authority",
    ):
        build_vulkan_multi_device_execution_request(
            semantics=_semantics(),
            spec=spec,
            image_id=IMAGE_ID,
        )


def test_execution_request_rejects_nvidia_gpu_authority(
    tmp_path,
) -> None:
    spec = replace(
        _spec(tmp_path),
        gpu_devices=(
            "GPU-not-allowed",
        ),
    )

    with pytest.raises(
        ValueError,
        match="NVIDIA",
    ):
        build_vulkan_multi_device_execution_request(
            semantics=_semantics(),
            spec=spec,
            image_id=IMAGE_ID,
        )


def test_complete_execution_observation_is_proven(
    tmp_path,
) -> None:
    observation = VulkanMultiDeviceExecutionObservation(
        request=_request(tmp_path),
        process_started=True,
        model_loaded=True,
        server_ready=True,
        inference_succeeded=True,
        active_runtime_device_names=[
            "Vulkan9",
            "Vulkan2",
        ],
        raw_output="synthetic contract test only",
    )

    evidence = (
        derive_vulkan_multi_device_execution_evidence(
            observation=observation,
        )
    )

    assert evidence.status == "proven"


def test_successful_inference_on_only_one_device_is_not_proven(
    tmp_path,
) -> None:
    observation = VulkanMultiDeviceExecutionObservation(
        request=_request(tmp_path),
        process_started=True,
        model_loaded=True,
        server_ready=True,
        inference_succeeded=True,
        active_runtime_device_names=[
            "Vulkan9",
        ],
    )

    evidence = (
        derive_vulkan_multi_device_execution_evidence(
            observation=observation,
        )
    )

    assert evidence.status == "not_proven"


def test_server_ready_without_inference_is_not_proven(
    tmp_path,
) -> None:
    observation = VulkanMultiDeviceExecutionObservation(
        request=_request(tmp_path),
        process_started=True,
        model_loaded=True,
        server_ready=True,
        inference_succeeded=False,
        active_runtime_device_names=[
            "Vulkan9",
            "Vulkan2",
        ],
    )

    evidence = (
        derive_vulkan_multi_device_execution_evidence(
            observation=observation,
        )
    )

    assert evidence.status == "not_proven"


def test_observation_rejects_unselected_runtime_device(
    tmp_path,
) -> None:
    with pytest.raises(
        ValidationError,
        match="unselected runtime device",
    ):
        VulkanMultiDeviceExecutionObservation(
            request=_request(tmp_path),
            process_started=True,
            active_runtime_device_names=[
                "Vulkan999",
            ],
        )


def test_observation_rejects_impossible_lifecycle(
    tmp_path,
) -> None:
    with pytest.raises(
        ValidationError,
        match="model_loaded requires process_started",
    ):
        VulkanMultiDeviceExecutionObservation(
            request=_request(tmp_path),
            process_started=False,
            model_loaded=True,
        )


def test_manual_proven_evidence_cannot_bypass_proof_threshold(
    tmp_path,
) -> None:
    observation = VulkanMultiDeviceExecutionObservation(
        request=_request(tmp_path),
        process_started=True,
        model_loaded=True,
        server_ready=True,
        inference_succeeded=False,
        active_runtime_device_names=[
            "Vulkan9",
            "Vulkan2",
        ],
    )

    with pytest.raises(
        ValidationError,
        match="proven execution requires",
    ):
        VulkanMultiDeviceExecutionEvidence(
            status="proven",
            reason="attempted bypass",
            observation=observation,
        )
