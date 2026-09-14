from __future__ import annotations

import pytest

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
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
)
from tools.validation.native_vulkan_multi_device_activity_proof import (
    build_native_vulkan_multi_device_proof_inputs,
)


IMAGE = "synthetic-vulkan-image"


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


def _members() -> tuple[
    PhysicalDeviceAccessEvidence,
    PhysicalDeviceAccessEvidence,
]:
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

    membership = derive_vulkan_domain_membership(
        correlations=[
            _correlation(access=gpu_a),
            _correlation(access=gpu_b),
        ],
        observation=observation,
    )

    assert membership.status == "confirmed"

    return membership


def _not_confirmed_membership():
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

    membership = derive_vulkan_domain_membership(
        correlations=[
            _correlation(access=gpu_a),
        ],
        observation=observation,
    )

    assert membership.status == "not_confirmed"

    return membership


def _instance(
    *,
    physical_ids: list[str] | None = None,
) -> RuntimeInstance:
    return RuntimeInstance.model_construct(
        instance_id="inst-c2d2b4a-vulkan",
        runtime_id="llamacpp-vulkan",
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-c2d2b4a-vulkan",
        host_port=18110,
        gpu_devices=(
            physical_ids
            if physical_ids is not None
            else [
                "gpu-b",
                "gpu-a",
            ]
        ),
        tensor_split=[],
        context_size=4096,
        fit_target_mb=[],
        placement_authority=(
            RuntimePlacementAuthority.RUNTIME_FIT
        ),
        gpu_layers=None,
        offload_units=None,
        image=IMAGE,
        planner_id="synthetic-c2d2b4a",
    )


def test_proof_inputs_preserve_independent_namespaces(
    tmp_path,
) -> None:
    result = build_native_vulkan_multi_device_proof_inputs(
        instance=_instance(),
        membership=_membership(),
        image_id="sha256:c2d2b4a-test-image",
        host_models_directory=str(tmp_path),
    )

    assert result.membership.status == "confirmed"

    assert result.semantics.physical_device_ids == [
        "gpu-b",
        "gpu-a",
    ]

    assert result.semantics.container_device_paths == [
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    ]

    assert result.semantics.runtime_device_names == [
        "Vulkan9",
        "Vulkan2",
    ]

    assert result.spec.gpu_devices == ()

    assert result.spec.container_device_paths == (
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    )

    device_index = result.spec.command.index(
        "--device"
    )

    assert result.spec.command[
        device_index + 1
    ] == "Vulkan9,Vulkan2"

    fit_index = result.spec.command.index(
        "--fit"
    )

    assert result.spec.command[
        fit_index + 1
    ] == "on"

    split_index = result.spec.command.index(
        "--split-mode"
    )

    assert result.spec.command[
        split_index + 1
    ] == "layer"

    assert "--tensor-split" not in result.spec.command
    assert "--gpu-layers" not in result.spec.command

    assert result.request.image_id == (
        "sha256:c2d2b4a-test-image"
    )

    assert result.request.physical_device_ids == [
        "gpu-b",
        "gpu-a",
    ]

    assert result.request.container_device_paths == [
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    ]

    assert result.request.runtime_device_names == [
        "Vulkan9",
        "Vulkan2",
    ]

    assert result.request.command == list(
        result.spec.command
    )

    assert [
        access.physical_device_id
        for access in result.physical_access
    ] == [
        "gpu-b",
        "gpu-a",
    ]

    assert [
        access.container_device_paths[0]
        for access in result.physical_access
    ] == [
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    ]


def test_empty_immutable_image_id_rejected_by_c2d1(
    tmp_path,
) -> None:
    with pytest.raises(
        ValueError,
        match="immutable Docker image ID",
    ):
        build_native_vulkan_multi_device_proof_inputs(
            instance=_instance(),
            membership=_membership(),
            image_id=" ",
            host_models_directory=str(tmp_path),
        )


def test_instance_physical_order_mismatch_rejected(
    tmp_path,
) -> None:
    with pytest.raises(
        RuntimeError,
        match="changed physical device ordering",
    ):
        build_native_vulkan_multi_device_proof_inputs(
            instance=_instance(
                physical_ids=[
                    "gpu-a",
                    "gpu-b",
                ],
            ),
            membership=_membership(),
            image_id="sha256:c2d2b4a-test-image",
            host_models_directory=str(tmp_path),
        )


def test_unconfirmed_membership_rejected_before_spec(
    tmp_path,
) -> None:
    with pytest.raises(
        ValueError,
        match="confirmed runtime-managed layer semantics",
    ):
        build_native_vulkan_multi_device_proof_inputs(
            instance=_instance(),
            membership=_not_confirmed_membership(),
            image_id="sha256:c2d2b4a-test-image",
            host_models_directory=str(tmp_path),
        )


from tools.validation.native_vulkan_proof_host_readiness import (
    HostFacts,
)
from tools.validation.native_vulkan_multi_device_activity_proof import (
    execute_native_vulkan_multi_device_activity_proof,
)


def _host(
    *,
    linux: bool = True,
    is_wsl: bool = False,
) -> HostFacts:
    return HostFacts(
        linux=linux,
        is_wsl=is_wsl,
        architecture="amd64",
        kernel_release="synthetic-kernel",
    )


class FakeLiveExecutor:
    def __init__(
        self,
        *,
        result,
    ) -> None:
        self.result = result
        self.calls = []

    def execute(
        self,
        *,
        request,
        spec,
        physical_access,
        window_id,
    ):
        self.calls.append(
            {
                "request": request,
                "spec": spec,
                "physical_access": physical_access,
                "window_id": window_id,
            }
        )

        return self.result


def test_b4b_rejects_non_linux_before_execution(
    tmp_path,
) -> None:
    executor = FakeLiveExecutor(
        result=object(),
    )

    with pytest.raises(
        ValueError,
        match="requires Linux",
    ):
        execute_native_vulkan_multi_device_activity_proof(
            instance=_instance(),
            membership=_membership(),
            image_id="sha256:c2d2b4b-test-image",
            host_models_directory=str(tmp_path),
            window_id="native-window",
            host_facts_provider=lambda: _host(
                linux=False,
            ),
            live_executor=executor,
        )

    assert executor.calls == []


def test_b4b_rejects_wsl_before_execution(
    tmp_path,
) -> None:
    executor = FakeLiveExecutor(
        result=object(),
    )

    with pytest.raises(
        ValueError,
        match="native Linux; WSL is rejected",
    ):
        execute_native_vulkan_multi_device_activity_proof(
            instance=_instance(),
            membership=_membership(),
            image_id="sha256:c2d2b4b-test-image",
            host_models_directory=str(tmp_path),
            window_id="native-window",
            host_facts_provider=lambda: _host(
                is_wsl=True,
            ),
            live_executor=executor,
        )

    assert executor.calls == []


def test_b4b_delegates_exact_frozen_inputs_to_b3(
    tmp_path,
) -> None:
    sentinel = object()

    executor = FakeLiveExecutor(
        result=sentinel,
    )

    result = execute_native_vulkan_multi_device_activity_proof(
        instance=_instance(),
        membership=_membership(),
        image_id="sha256:c2d2b4b-test-image",
        host_models_directory=str(tmp_path),
        window_id="native-window",
        host_facts_provider=_host,
        live_executor=executor,
    )

    assert result.execution is sentinel
    assert result.host == _host()

    assert len(executor.calls) == 1

    call = executor.calls[0]

    assert call["request"] == result.inputs.request
    assert call["spec"] == result.inputs.spec

    assert [
        access.physical_device_id
        for access in call["physical_access"]
    ] == [
        "gpu-b",
        "gpu-a",
    ]

    assert call["window_id"] == "native-window"

    assert call["request"].runtime_device_names == [
        "Vulkan9",
        "Vulkan2",
    ]

    assert call["request"].container_device_paths == [
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    ]


def test_b4b_does_not_promote_executor_result(
    tmp_path,
) -> None:
    sentinel_not_proven = {
        "physical_activity":
            "not_proven",
    }

    executor = FakeLiveExecutor(
        result=sentinel_not_proven,
    )

    result = execute_native_vulkan_multi_device_activity_proof(
        instance=_instance(),
        membership=_membership(),
        image_id="sha256:c2d2b4b-test-image",
        host_models_directory=str(tmp_path),
        window_id="native-window",
        host_facts_provider=_host,
        live_executor=executor,
    )

    assert result.execution is sentinel_not_proven


from backend.runtime_binding.vulkan_activity_evidence import (
    VulkanPhysicalDeviceActivityEvidence,
    derive_vulkan_multi_device_physical_activity_evidence,
)
from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionObservation,
)
from backend.runtime_binding.vulkan_live_activity_executor import (
    VulkanLiveActivityExecutionResult,
)
from tools.validation.native_vulkan_multi_device_activity_proof import (
    NativeVulkanMultiDeviceActivityProofResult,
    build_native_vulkan_multi_device_activity_report,
)


def _report_proof_result(
    tmp_path,
    *,
    second_status: str = "proven",
):
    inputs = build_native_vulkan_multi_device_proof_inputs(
        instance=_instance(),
        membership=_membership(),
        image_id="sha256:c2d2b4c-test-image",
        host_models_directory=str(tmp_path),
    )

    first = VulkanPhysicalDeviceActivityEvidence(
        physical_device_id="gpu-b",
        vendor="amd",
        pci_bus_id="0000:04:00.0",
        container_device_path="/dev/dri/renderD129",
        window_id="native-window",
        method="linux-drm-fdinfo-amdgpu",
        metric_name="drm-engine-busy-delta-ns",
        sample_count=1,
        status="proven",
        raw_summary="positive synthetic engine delta",
    )

    second_kwargs = {
        "physical_device_id": "gpu-a",
        "vendor": "amd",
        "pci_bus_id": "0000:03:00.0",
        "container_device_path": "/dev/dri/renderD128",
        "window_id": "native-window",
        "method": "linux-drm-fdinfo-amdgpu",
        "metric_name": "drm-engine-busy-delta-ns",
        "sample_count": 1,
        "status": second_status,
        "raw_summary": "synthetic second-device observation",
    }

    if second_status == "not_proven":
        second_kwargs["reason"] = (
            "No positive activity delta observed."
        )

    second = VulkanPhysicalDeviceActivityEvidence(
        **second_kwargs
    )

    physical = (
        derive_vulkan_multi_device_physical_activity_evidence(
            request=inputs.request,
            window_id="native-window",
            device_evidence=[
                first,
                second,
            ],
        )
    )

    lifecycle = VulkanMultiDeviceExecutionObservation(
        request=inputs.request,
        process_started=True,
        model_loaded=True,
        server_ready=True,
        inference_succeeded=True,
        active_runtime_device_names=[],
        raw_output="synthetic B4C lifecycle",
    )

    execution = VulkanLiveActivityExecutionResult(
        lifecycle_observation=lifecycle,
        host_pid=4321,
        drm_activity_window=object(),
        physical_activity=physical,
    )

    return NativeVulkanMultiDeviceActivityProofResult(
        host=_host(),
        inputs=inputs,
        execution=execution,
    )


def test_b4c_reports_physical_proof_without_promoting_runtime_proof(
    tmp_path,
) -> None:
    result = _report_proof_result(
        tmp_path,
        second_status="proven",
    )

    report = build_native_vulkan_multi_device_activity_report(
        result
    )

    assert report["schema"] == (
        "mgai-native-vulkan-multi-device-"
        "physical-activity-proof-v1"
    )

    assert report["milestone"] == "V2.5C2D2B4"

    assert report["host"]["linux"] is True
    assert report["host"]["is_wsl"] is False

    domain = report["execution_domain"]

    assert domain["physical_device_ids"] == [
        "gpu-b",
        "gpu-a",
    ]

    assert domain["container_device_paths"] == [
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    ]

    assert domain["runtime_device_names"] == [
        "Vulkan9",
        "Vulkan2",
    ]

    assert domain["split_mode"] == "layer"
    assert domain["fit"] == "on"
    assert domain["tensor_split"] is None

    assert report["lifecycle"]["host_pid"] == 4321
    assert (
        report["lifecycle"]["inference_succeeded"]
        is True
    )

    assert (
        report["physical_activity"]["status"]
        == "proven"
    )

    assert (
        report["physical_activity"]["window_id"]
        == "native-window"
    )

    assert len(
        report["physical_activity"]["devices"]
    ) == 2

    assert report["runtime_activity"] == {
        "status": "not_proven",
        "active_runtime_device_names": [],
    }

    boundaries = report["proof_boundaries"]

    assert (
        boundaries["physical_multi_device_activity"]
        == "proven"
    )

    assert (
        boundaries["physical_to_runtime_mapping"]
        == "not_proven"
    )

    assert (
        boundaries["c2d1_final_execution"]
        == "not_proven"
    )

    assert (
        boundaries["production_multi_device_vulkan"]
        == "locked"
    )

    # There must be no misleading top-level overall proof status.
    assert "status" not in report


def test_b4c_preserves_not_proven_physical_activity(
    tmp_path,
) -> None:
    result = _report_proof_result(
        tmp_path,
        second_status="not_proven",
    )

    report = build_native_vulkan_multi_device_activity_report(
        result
    )

    assert (
        report["physical_activity"]["status"]
        == "not_proven"
    )

    device_statuses = {
        item["physical_device_id"]:
            item["status"]
        for item
        in report["physical_activity"]["devices"]
    }

    assert device_statuses == {
        "gpu-b": "proven",
        "gpu-a": "not_proven",
    }

    boundaries = report["proof_boundaries"]

    assert (
        boundaries["physical_multi_device_activity"]
        == "not_proven"
    )

    assert (
        boundaries["physical_to_runtime_mapping"]
        == "not_proven"
    )

    assert (
        boundaries["c2d1_final_execution"]
        == "not_proven"
    )

    assert (
        boundaries["production_multi_device_vulkan"]
        == "locked"
    )

    assert report["runtime_activity"]["status"] == (
        "not_proven"
    )
