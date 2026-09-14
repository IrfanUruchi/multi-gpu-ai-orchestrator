from __future__ import annotations

import dataclasses
import inspect

import backend.runtime_selection.activation_capability as module

from backend.runtime_selection.activation_capability import (
    RuntimeActivationCapability,
    derive_runtime_activation_capability,
)


# RUNTIME_ACTIVATION_CAPABILITY_V2_5B4A1_TESTS


def test_cuda_is_static_production_activation_ready(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-cuda"
        )
    )

    assert value.activation_path == (
        "legacy_provision"
    )

    assert value.managed_start_supported
    assert value.planner_projection_supported
    assert value.production_activation_ready

    assert not value.fresh_evidence_required

    assert value.supports_multiple_accelerators
    assert value.supports_runtime_fit
    assert value.supports_mgai_explicit
    assert value.supports_fit_target_mb


def test_cpu_is_static_production_activation_ready(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-cpu"
        )
    )

    assert value.activation_path == (
        "legacy_provision"
    )

    assert value.managed_start_supported
    assert value.planner_projection_supported
    assert value.production_activation_ready

    assert not value.fresh_evidence_required

    assert not value.supports_multiple_accelerators
    assert value.supports_runtime_fit
    assert not value.supports_mgai_explicit
    assert not value.supports_fit_target_mb


def test_vulkan_is_static_production_activation_ready(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    assert value.activation_path == (
        "fresh_evidence_reprovision"
    )

    assert value.managed_start_supported
    assert value.planner_projection_supported
    assert value.production_activation_ready

    # Static readiness does not weaken the dynamic evidence
    # requirement for every managed Vulkan activation.
    assert value.fresh_evidence_required


def test_vulkan_requires_fresh_evidence(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    assert value.fresh_evidence_required

    joined = " ".join(
        value.reasons
    ).lower()

    assert "physical access" in joined
    assert "isolated runtime probe" in joined
    assert "correlation" in joined
    assert "immutable image identity" in joined


def test_vulkan_current_geometry_limits_are_explicit(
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

    joined = " ".join(
        value.reasons
    )

    assert "fit_target_mb" in joined
    assert "MGAI_EXPLICIT" in joined


def test_rocm_and_intel_remain_unsupported(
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

        assert value.activation_path == (
            "unsupported"
        )

        assert not value.managed_start_supported
        assert not value.planner_projection_supported
        assert not value.production_activation_ready


def test_unknown_runtime_fails_closed(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "future-unknown-runtime"
        )
    )

    assert value.runtime_id == (
        "future-unknown-runtime"
    )

    assert value.activation_path == (
        "unsupported"
    )

    assert not value.production_activation_ready


def test_empty_runtime_fails_closed(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "   "
        )
    )

    assert value.runtime_id == ""

    assert value.activation_path == (
        "unsupported"
    )

    assert not value.production_activation_ready


def test_production_activation_ready_is_strict_conjunction(
) -> None:
    manual = RuntimeActivationCapability(
        runtime_id="synthetic",
        activation_path="legacy_provision",
        managed_start_supported=True,
        planner_projection_supported=False,
        fresh_evidence_required=False,
        supports_multiple_accelerators=False,
        supports_runtime_fit=False,
        supports_mgai_explicit=False,
        supports_fit_target_mb=False,
        reasons=(
            "synthetic",
        ),
    )

    assert not (
        manual.production_activation_ready
    )


def test_contract_has_no_live_or_execution_authority(
) -> None:
    source = inspect.getsource(
        module
    )

    forbidden = (
        "runtime_packs",
        "RuntimePackService",
        "docker",
        "subprocess",
        "httpx",
        "detect_hardware",
        "IsolatedVulkanProbeExecutor",
        "RuntimeInstanceExecutionBarrier",
        "RuntimeInstanceLaunchGate",
        "select_production_execution_domain",
    )

    lowered = source.lower()

    for token in forbidden:
        assert token.lower() not in lowered

    fields = {
        field.name
        for field
        in dataclasses.fields(
            RuntimeActivationCapability
        )
    }

    assert "installed" not in fields
    assert "compatible" not in fields
    assert "status" not in fields
    assert "image_id" not in fields
