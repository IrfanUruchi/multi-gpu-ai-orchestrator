from __future__ import annotations

import dataclasses
import inspect

import backend.runtime_selection.runtime_instance_projection as module

from backend.runtime_selection.runtime_instance_projection import (
    RuntimeInstanceProjection,
    derive_runtime_instance_projection,
)


def test_cuda_runtime_fit_maps_scheduler_reserve_to_fit_target(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-cuda",
        gpu_devices=[
            "gpu-a",
            "gpu-b",
        ],
        scheduler_reserve_mb=[
            653,
            512,
        ],
        tensor_split=[
            0.6,
            0.4,
        ],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=41,
    )

    assert result.code == "ready"
    assert result.current_schema_ready
    assert result.projectable_now

    assert result.scheduler_reserve_mb == (
        653,
        512,
    )

    assert result.fit_target_mb == (
        653,
        512,
    )


def test_cuda_explicit_keeps_persisted_reserve_contract(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-cuda",
        gpu_devices=[
            "gpu-a",
            "gpu-b",
        ],
        scheduler_reserve_mb=[
            653,
            512,
        ],
        tensor_split=[
            0.57,
            0.43,
        ],
        placement_authority="mgai_explicit",
        gpu_layers=36,
        offload_units=41,
    )

    assert result.projectable_now

    # Builder may ignore --fit-target under explicit placement,
    # but persistence still needs the reserve for scheduler
    # safety and active-reuse reconstruction.
    assert result.fit_target_mb == (
        653,
        512,
    )

    assert result.scheduler_reserve_mb == (
        653,
        512,
    )


def test_cpu_projection_has_no_accelerator_reserve(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-cpu",
        gpu_devices=[],
        scheduler_reserve_mb=[],
        tensor_split=[],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=None,
    )

    assert result.code == "ready"
    assert result.projectable_now

    assert result.gpu_devices == ()
    assert result.scheduler_reserve_mb == ()
    assert result.fit_target_mb == ()


def test_vulkan_preserves_scheduler_reserve_but_not_fit_target(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-amd-0",
        ],
        scheduler_reserve_mb=[
            640,
        ],
        tensor_split=[
            1.0,
        ],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=None,
    )

    assert result.code == (
        "generic_reserve_persistence_required"
    )

    assert not result.current_schema_ready
    assert not result.projectable_now

    # Scheduler intent is NOT thrown away.
    assert result.scheduler_reserve_mb == (
        640,
    )

    # Frozen Vulkan builder cannot consume the CUDA-specific
    # transport.
    assert result.fit_target_mb == ()


def test_vulkan_single_gpu_tensor_share_is_preserved(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-intel-0",
        ],
        scheduler_reserve_mb=[
            512,
        ],
        tensor_split=[
            1.0,
        ],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=None,
    )

    assert result.tensor_split == (
        1.0,
    )

    assert result.code == (
        "generic_reserve_persistence_required"
    )


def test_vulkan_multi_gpu_fails_closed(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-amd-0",
            "gpu-intel-0",
        ],
        scheduler_reserve_mb=[
            640,
            512,
        ],
        tensor_split=[
            0.6,
            0.4,
        ],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=None,
    )

    assert result.code == (
        "vulkan_multi_gpu_unsupported"
    )

    assert not result.projectable_now


def test_vulkan_explicit_single_gpu_projects_now(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-amd-0",
        ],
        scheduler_reserve_mb=[
            640,
        ],
        tensor_split=[
            1.0,
        ],
        placement_authority="mgai_explicit",
        gpu_layers=None,
        offload_units=41,
        scheduler_reserve_persistence_available=True,
    )

    assert result.code == "ready"
    assert result.current_schema_ready
    assert result.projectable_now

    assert result.gpu_devices == (
        "gpu-amd-0",
    )

    assert result.scheduler_reserve_mb == (
        640,
    )

    assert result.placement_authority == (
        "mgai_explicit"
    )

    assert result.gpu_layers is None
    assert result.fit_target_mb == ()


def test_vulkan_explicit_gpu_layers_fail_closed(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-amd-0",
        ],
        scheduler_reserve_mb=[
            640,
        ],
        tensor_split=[
            1.0,
        ],
        placement_authority="mgai_explicit",
        gpu_layers=20,
        offload_units=41,
        scheduler_reserve_persistence_available=True,
    )

    assert result.code == (
        "invalid_accelerator_geometry"
    )

    assert not result.projectable_now
    assert result.fit_target_mb == ()

def test_vulkan_missing_scheduler_reserve_is_not_silently_accepted(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-amd-0",
        ],
        scheduler_reserve_mb=[],
        tensor_split=[
            1.0,
        ],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=None,
    )

    assert result.code == (
        "invalid_accelerator_geometry"
    )

    assert not result.projectable_now


def test_cuda_reserve_count_must_match_devices(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-cuda",
        gpu_devices=[
            "gpu-a",
            "gpu-b",
        ],
        scheduler_reserve_mb=[
            512,
        ],
        tensor_split=[
            0.5,
            0.5,
        ],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=None,
    )

    assert result.code == (
        "invalid_accelerator_geometry"
    )


def test_unknown_runtime_fails_closed(
) -> None:
    result = derive_runtime_instance_projection(
        runtime_id="llamacpp-future",
        gpu_devices=[
            "gpu-a",
        ],
        scheduler_reserve_mb=[
            512,
        ],
        tensor_split=[
            1.0,
        ],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=None,
    )

    assert result.code == (
        "unsupported_runtime"
    )

    assert not result.projectable_now


def test_projection_contract_exposes_scheduler_reserve_separately(
) -> None:
    fields = {
        field.name
        for field
        in dataclasses.fields(
            RuntimeInstanceProjection
        )
    }

    assert "scheduler_reserve_mb" in fields
    assert "fit_target_mb" in fields

    assert (
        "scheduler_reserve_mb"
        != "fit_target_mb"
    )


def test_projection_contract_is_pure_and_unwired(
) -> None:
    source = inspect.getsource(
        module
    )

    forbidden = (
        "backend.launch",
        "backend.runtime_instances",
        "runtime_packs",
        "RuntimePackService",
        "docker",
        "subprocess",
        "httpx",
        "LaunchPlan",
        "select_production_execution_domain",
    )

    lowered = source.lower()

    for token in forbidden:
        assert token.lower() not in lowered

    # RuntimeInstanceCreate may be named in explanatory
    # comments because this contract describes the current
    # persistence limitation. Purity concerns executable
    # dependency, not prose.
    assert not hasattr(
        module,
        "RuntimeInstanceCreate",
    )
