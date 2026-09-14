from __future__ import annotations

from backend.runtime_selection.activation_capability import (
    derive_runtime_activation_capability,
)

from backend.runtime_selection.reuse_authority import (
    classify_production_runtime,
)


def test_vulkan_static_activation_surface_is_ready(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    assert value.managed_start_supported
    assert value.planner_projection_supported
    assert value.production_activation_ready


def test_vulkan_static_readiness_keeps_fresh_evidence_required(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    assert value.activation_path == (
        "fresh_evidence_reprovision"
    )

    assert value.fresh_evidence_required


def test_vulkan_initial_geometry_remains_narrow(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    assert not (
        value.supports_multiple_accelerators
    )

    assert value.supports_runtime_fit
    assert value.supports_mgai_explicit

    assert not (
        value.supports_fit_target_mb
    )

def test_vulkan_reasons_describe_new_projection_truth(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    joined = " ".join(
        value.reasons
    )

    assert (
        "runtime-neutral scheduler reserve"
        in joined
    )

    assert (
        "fit_target_mb"
        in joined
    )

    assert (
        "B1 production authorization"
        in joined
    )

    assert (
        "remains NOT ready"
        not in joined
    )


def test_vulkan_b1_authorization_does_not_weaken_fresh_evidence_requirement(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    assert value.production_activation_ready
    assert value.fresh_evidence_required

    assert (
        classify_production_runtime(
            "llamacpp-vulkan"
        )
        == "accelerator"
    )


def test_cuda_static_readiness_is_unchanged(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-cuda"
        )
    )

    assert value.production_activation_ready
    assert value.planner_projection_supported

    assert not (
        value.fresh_evidence_required
    )


def test_cpu_static_readiness_is_unchanged(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-cpu"
        )
    )

    assert value.production_activation_ready
    assert value.planner_projection_supported

    assert not (
        value.fresh_evidence_required
    )


def test_rocm_and_intel_remain_static_closed(
) -> None:
    for runtime_id in (
        "llamacpp-rocm",
        "llamacpp-intel",
    ):
        value = (
            derive_runtime_activation_capability(
                runtime_id
            )
        )

        assert not (
            value.managed_start_supported
        )

        assert not (
            value.planner_projection_supported
        )

        assert not (
            value.production_activation_ready
        )
