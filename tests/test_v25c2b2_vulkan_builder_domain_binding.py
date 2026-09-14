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
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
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


def _membership(
    *,
    complete: bool = True,
):
    gpu_a, gpu_b = _members()

    request = build_vulkan_domain_probe_request(
        physical_accesses=[
            gpu_b,
            gpu_a,
        ],
        image=IMAGE,
    )

    output = (
        "Available devices:\n"
        "Vulkan9: Combined GPU One\n"
        "Vulkan2: Combined GPU Two\n"
        if complete
        else (
            "Available devices:\n"
            "Vulkan9: Only One Combined GPU\n"
        )
    )

    observation = parse_vulkan_domain_probe_output(
        request=request,
        output=output,
    )

    return derive_vulkan_domain_membership(
        correlations=[
            _correlation(access=gpu_a),
            _correlation(access=gpu_b),
        ],
        observation=observation,
    )


def _instance(
    *,
    physical_ids: list[str] | None = None,
    tensor_split: list[float] | None = None,
    authority=RuntimePlacementAuthority.RUNTIME_FIT,
) -> RuntimeInstance:
    return RuntimeInstance.model_construct(
        instance_id="inst-c2b2-vulkan",
        runtime_id="llamacpp-vulkan",
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-c2b2-vulkan",
        host_port=8099,
        gpu_devices=(
            physical_ids
            if physical_ids is not None
            else [
                "gpu-b",
                "gpu-a",
            ]
        ),
        tensor_split=(
            tensor_split
            if tensor_split is not None
            else []
        ),
        context_size=4096,
        fit_target_mb=[],
        placement_authority=authority,
        gpu_layers=None,
        offload_units=None,
        image=IMAGE,
        planner_id="synthetic",
    )


def test_confirmed_domain_membership_builds_safe_spec(
    tmp_path,
) -> None:
    membership = _membership()

    assert membership.status == "confirmed"

    spec = build_llamacpp_container_spec(
        _instance(),
        host_models_directory=str(tmp_path),
        vulkan_domain_membership=membership,
    )

    assert spec.gpu_devices == ()

    assert spec.container_device_paths == (
        "/dev/dri/renderD129",
        "/dev/dri/renderD128",
    )

    assert spec.environment == ()

    device_index = spec.command.index(
        "--device"
    )

    assert spec.command[
        device_index + 1
    ] == "Vulkan9,Vulkan2"

    fit_index = spec.command.index(
        "--fit"
    )

    assert spec.command[
        fit_index + 1
    ] == "on"

    # C2B2 consumes binding only.
    # Multi-device execution geometry remains deferred.
    assert "--split-mode" not in spec.command
    assert "--tensor-split" not in spec.command
    assert "--gpu-layers" not in spec.command


def test_domain_binding_preserves_physical_order_authority(
    tmp_path,
) -> None:
    membership = _membership()

    with pytest.raises(
        RuntimeError,
        match="physical device ordering",
    ):
        build_llamacpp_container_spec(
            _instance(
                physical_ids=[
                    "gpu-a",
                    "gpu-b",
                ],
            ),
            host_models_directory=str(tmp_path),
            vulkan_domain_membership=membership,
        )


def test_not_confirmed_domain_membership_fails_closed(
    tmp_path,
) -> None:
    membership = _membership(
        complete=False,
    )

    assert membership.status == "not_confirmed"

    with pytest.raises(
        ValueError,
        match="No managed runtime binding",
    ):
        build_llamacpp_container_spec(
            _instance(),
            host_models_directory=str(tmp_path),
            vulkan_domain_membership=membership,
        )


def test_correlation_and_domain_membership_are_mutually_exclusive(
    tmp_path,
) -> None:
    gpu_a, _ = _members()

    with pytest.raises(
        ValueError,
        match="not both",
    ):
        build_llamacpp_container_spec(
            _instance(),
            host_models_directory=str(tmp_path),
            vulkan_correlation=(
                _correlation(access=gpu_a)
            ),
            vulkan_domain_membership=(
                _membership()
            ),
        )


def test_multi_device_domain_binding_rejects_tensor_split(
    tmp_path,
) -> None:
    with pytest.raises(
        ValueError,
        match="tensor_split",
    ):
        build_llamacpp_container_spec(
            _instance(
                tensor_split=[
                    0.6,
                    0.4,
                ],
            ),
            host_models_directory=str(tmp_path),
            vulkan_domain_membership=(
                _membership()
            ),
        )


def test_multi_device_domain_binding_is_runtime_fit_only(
    tmp_path,
) -> None:
    with pytest.raises(
        ValueError,
        match="runtime_fit only",
    ):
        build_llamacpp_container_spec(
            _instance(
                authority=(
                    RuntimePlacementAuthority.MGAI_EXPLICIT
                ),
            ),
            host_models_directory=str(tmp_path),
            vulkan_domain_membership=(
                _membership()
            ),
        )
