from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import backend.launch.execution_domain_eligibility as a2

from backend.runtime_selection.activation_capability import (
    derive_runtime_activation_capability,
)

from backend.runtime_selection.authority import (
    _LAUNCH_ADAPTERS,
    launch_adapter_available,
    select_host_runtime,
    select_production_launch_runtime,
)

from backend.runtime_selection.domain_authority import (
    _ACCELERATOR_RUNTIME_PRIORITY,
    select_production_execution_domain,
)

from backend.runtime_selection.reuse_authority import (
    classify_production_runtime,
    evaluate_active_reuse_semantics,
)

from backend.runtime_selection.reuse_reserve import (
    derive_active_reuse_reserve,
)

from backend.runtime_selection.runtime_instance_projection import (
    derive_runtime_instance_projection,
)


@dataclass(
    frozen=True,
)
class Candidate:
    runtime_id: str
    backend: str
    device_ids: list[str]
    capability_eligible: bool = True
    production_selectable: bool = True


def test_two_key_policy_is_exact(
) -> None:
    assert _LAUNCH_ADAPTERS == frozenset(
        {
            "llamacpp-cuda",
            "llamacpp-vulkan",
            "llamacpp-cpu",
        }
    )

    assert _ACCELERATOR_RUNTIME_PRIORITY == (
        "llamacpp-cuda",
        "llamacpp-vulkan",
    )


def test_vulkan_adapter_is_now_truthful(
) -> None:
    assert launch_adapter_available(
        "llamacpp-vulkan"
    )

    assert not launch_adapter_available(
        "llamacpp-rocm"
    )

    assert not launch_adapter_available(
        "llamacpp-intel"
    )


def test_vulkan_activation_remains_fresh_evidence_gated(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    assert value.production_activation_ready
    assert value.fresh_evidence_required


def test_real_a2_to_b1_vulkan_flow_is_selectable(
) -> None:
    original_domains = (
        a2.derive_compatible_execution_domains
    )

    original_candidate = (
        a2._runtime_candidate
    )

    try:
        a2.derive_compatible_execution_domains = (
            lambda *,
            capability_context:
            {
                "llamacpp-vulkan":
                    SimpleNamespace(
                        backend="vulkan",
                        devices=[
                            SimpleNamespace(
                                device_id="GPU-AMD",
                                vendor="amd",
                            ),
                        ],
                    ),
            }
        )

        a2._runtime_candidate = (
            lambda *,
            capability_context,
            runtime_id:
            SimpleNamespace(
                runtime_id=runtime_id,
                supported_model_formats=[
                    "gguf",
                ],
            )
        )

        eligibility = (
            a2.derive_execution_domain_eligibility(
                capability_context=object(),
                model_format="gguf",
                execution_target="gpu_only",
            )
        )

    finally:
        a2.derive_compatible_execution_domains = (
            original_domains
        )

        a2._runtime_candidate = (
            original_candidate
        )

    value = eligibility[
        "llamacpp-vulkan"
    ]

    assert value.capability_eligible
    assert value.current_planner_launch_adapter
    assert value.production_selectable

    selected = (
        select_production_execution_domain(
            execution_target="gpu_only",
            eligibility=eligibility,
        )
    )

    assert selected.runtime_id == (
        "llamacpp-vulkan"
    )

    assert selected.backend == "vulkan"

    assert selected.device_ids == (
        "GPU-AMD",
    )


def test_cuda_remains_priority_one(
) -> None:
    selection = (
        select_production_execution_domain(
            execution_target="auto",
            eligibility={
                "llamacpp-cuda":
                    Candidate(
                        runtime_id="llamacpp-cuda",
                        backend="cuda",
                        device_ids=[
                            "GPU-NVIDIA",
                        ],
                    ),

                "llamacpp-vulkan":
                    Candidate(
                        runtime_id="llamacpp-vulkan",
                        backend="vulkan",
                        device_ids=[
                            "GPU-NVIDIA",
                        ],
                    ),
            },
        )
    )

    assert selection.runtime_id == (
        "llamacpp-cuda"
    )


def test_legacy_provider_matrix_stays_unchanged(
) -> None:
    nvidia = select_host_runtime(
        model_format="gguf",
        vendors=[
            "nvidia",
        ],
    )

    amd = select_host_runtime(
        model_format="gguf",
        vendors=[
            "amd",
        ],
    )

    intel = select_host_runtime(
        model_format="gguf",
        vendors=[
            "intel",
        ],
    )

    assert nvidia.runtime_id == (
        "llamacpp-cuda"
    )

    assert nvidia.launch_supported

    assert amd.runtime_id == (
        "llamacpp-rocm"
    )

    assert not amd.launch_supported

    assert intel.runtime_id == (
        "llamacpp-intel"
    )

    assert not intel.launch_supported

    legacy = (
        select_production_launch_runtime(
            model_format="gguf",
            execution_class="gpu",
        )
    )

    assert legacy.runtime_id == (
        "llamacpp-cuda"
    )


def test_only_vulkan_gains_accelerator_authorization(
) -> None:
    assert (
        classify_production_runtime(
            "llamacpp-cuda"
        )
        == "accelerator"
    )

    assert (
        classify_production_runtime(
            "llamacpp-vulkan"
        )
        == "accelerator"
    )

    for runtime_id in (
        "llamacpp-rocm",
        "llamacpp-intel",
        "llamacpp-sycl",
    ):
        assert (
            classify_production_runtime(
                runtime_id
            )
            is None
        )


def test_vulkan_active_reuse_is_now_authorized(
) -> None:
    decision = (
        evaluate_active_reuse_semantics(
            runtime_id="llamacpp-vulkan",
            persisted_execution_mode="single_gpu",
            gpu_devices=[
                "GPU-AMD",
            ],
            stored_tensor_split=[
                1.0,
            ],
            request_execution_target="auto",
            request_gpu_mode="auto",
            request_gpu_device_ids=None,
            request_tensor_split=None,
            gpu_layers=None,
            model_block_count=40,
        )
    )

    assert decision.compatible

    assert decision.runtime_class == (
        "accelerator"
    )


def test_vulkan_reserve_and_projection_stay_narrow(
) -> None:
    reserve = derive_active_reuse_reserve(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "GPU-AMD",
        ],
        scheduler_reserve_mb=[
            640,
        ],
        fit_target_mb=[],
    )

    assert reserve.ready
    assert reserve.reserves == (
        640,
    )

    single = derive_runtime_instance_projection(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "GPU-AMD",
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
        scheduler_reserve_persistence_available=True,
    )

    multi = derive_runtime_instance_projection(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "GPU-A",
            "GPU-B",
        ],
        scheduler_reserve_mb=[
            640,
            640,
        ],
        tensor_split=[
            0.5,
            0.5,
        ],
        placement_authority="runtime_fit",
        gpu_layers=None,
        offload_units=None,
        scheduler_reserve_persistence_available=True,
    )

    assert single.projectable_now
    assert not multi.projectable_now
