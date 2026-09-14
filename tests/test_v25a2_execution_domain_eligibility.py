from __future__ import annotations

from backend.launch.execution_domain_eligibility import (
    derive_execution_domain_eligibility,
)
from backend.launch.models import (
    DeviceRuntimeCapability,
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)


def runtime(
    runtime_id: str,
    *,
    backend: str,
    vendors: list[str],
    formats: list[str] | None = None,
    compatible: bool = True,
) -> RuntimeCapabilityCandidate:
    return RuntimeCapabilityCandidate(
        runtime_id=runtime_id,
        engine="llama.cpp",
        backend=backend,
        install_mode="docker_image",
        release_stage="preview",
        supported_model_formats=(
            formats
            if formats is not None
            else ["gguf"]
        ),
        supported_vendors=vendors,
        compatible=compatible,
        compatibility_reason=(
            "Compatible."
            if compatible
            else "Incompatible."
        ),
        recommended=False,
        recommendation_reason=None,
        installable=True,
        installed=True,
        status="ready",
        auto_install=False,
    )


def device(
    device_id: str,
    vendor: str,
    *,
    compatible: list[str],
) -> DeviceRuntimeCapability:
    return DeviceRuntimeCapability(
        device_id=device_id,
        vendor=vendor,
        compatible_runtime_ids=compatible,
        ready_runtime_ids=compatible,
        installable_runtime_ids=[],
    )


def context(
) -> PlannerCapabilityContext:
    return PlannerCapabilityContext(
        host_platform="linux",
        operating_system="linux",
        architecture="amd64",
        vendors=[
            "nvidia",
            "amd",
            "intel",
        ],
        docker_available=True,
        runtimes=[
            runtime(
                "llamacpp-cuda",
                backend="cuda",
                vendors=[
                    "nvidia",
                ],
            ),
            runtime(
                "llamacpp-vulkan",
                backend="vulkan",
                vendors=[
                    "nvidia",
                    "amd",
                    "intel",
                ],
            ),
            runtime(
                "llamacpp-rocm",
                backend="rocm",
                vendors=[
                    "amd",
                ],
            ),
            runtime(
                "llamacpp-intel",
                backend="sycl",
                vendors=[
                    "intel",
                ],
            ),
            runtime(
                "llamacpp-cpu",
                backend="cpu",
                vendors=[
                    "cpu",
                ],
            ),
        ],
        devices=[
            device(
                "GPU-NVIDIA",
                "nvidia",
                compatible=[
                    "llamacpp-cuda",
                    "llamacpp-vulkan",
                ],
            ),
            device(
                "GPU-AMD",
                "amd",
                compatible=[
                    "llamacpp-rocm",
                    "llamacpp-vulkan",
                ],
            ),
            device(
                "GPU-INTEL",
                "intel",
                compatible=[
                    "llamacpp-intel",
                    "llamacpp-vulkan",
                ],
            ),
        ],
    )


def evaluate(
    *,
    target: str = "auto",
    requested: list[str] | None = None,
    model_format: str = "gguf",
):
    return derive_execution_domain_eligibility(
        capability_context=context(),
        model_format=model_format,
        execution_target=target,
        requested_device_ids=requested,
    )


def test_cuda_is_currently_production_selectable(
) -> None:
    value = evaluate()[
        "llamacpp-cuda"
    ]

    assert value.capability_eligible is True
    assert value.production_selectable is True
    assert (
        value.selection_state
        == "production_selectable"
    )
    assert (
        value.current_planner_launch_adapter
        is True
    )


def test_vulkan_is_now_production_selectable(
) -> None:
    value = evaluate()[
        "llamacpp-vulkan"
    ]

    assert value.capability_eligible is True
    assert value.production_selectable is True

    assert value.selection_state == (
        "production_selectable"
    )

    assert (
        value.current_planner_launch_adapter
        is True
    )


def test_rocm_can_be_eligible_without_being_production_selectable(
) -> None:
    value = evaluate()[
        "llamacpp-rocm"
    ]

    assert value.capability_eligible is True
    assert value.production_selectable is False


def test_intel_sycl_can_be_eligible_without_being_production_selectable(
) -> None:
    value = evaluate()[
        "llamacpp-intel"
    ]

    assert value.capability_eligible is True
    assert value.production_selectable is False


def test_cpu_is_currently_selectable_for_auto(
) -> None:
    value = evaluate()[
        "llamacpp-cpu"
    ]

    assert value.capability_eligible is True
    assert value.production_selectable is True


def test_cpu_only_blocks_accelerator_domains(
) -> None:
    values = evaluate(
        target="cpu_only"
    )

    assert (
        values[
            "llamacpp-cpu"
        ].production_selectable
        is True
    )

    assert all(
        not item.capability_eligible
        for runtime_id, item
        in values.items()
        if runtime_id
        != "llamacpp-cpu"
    )


def test_gpu_only_blocks_cpu_domain(
) -> None:
    values = evaluate(
        target="gpu_only"
    )

    assert (
        values[
            "llamacpp-cpu"
        ].capability_eligible
        is False
    )

    assert (
        values[
            "llamacpp-cuda"
        ].capability_eligible
        is True
    )


def test_hybrid_requires_accelerator_runtime_domain(
) -> None:
    values = evaluate(
        target="hybrid"
    )

    assert (
        values[
            "llamacpp-cpu"
        ].capability_eligible
        is False
    )

    assert (
        values[
            "llamacpp-vulkan"
        ].capability_eligible
        is True
    )


def test_explicit_nvidia_device_is_covered_by_cuda_and_vulkan(
) -> None:
    values = evaluate(
        requested=[
            "GPU-NVIDIA",
        ]
    )

    assert (
        values[
            "llamacpp-cuda"
        ].explicit_device_coverage
        is True
    )

    assert (
        values[
            "llamacpp-vulkan"
        ].explicit_device_coverage
        is True
    )

    assert (
        values[
            "llamacpp-rocm"
        ].explicit_device_coverage
        is False
    )


def test_explicit_amd_device_blocks_cuda_without_raising_unknown_validation(
) -> None:
    values = evaluate(
        requested=[
            "GPU-AMD",
        ]
    )

    assert (
        values[
            "llamacpp-cuda"
        ].capability_eligible
        is False
    )

    assert (
        values[
            "llamacpp-vulkan"
        ].capability_eligible
        is True
    )

    assert (
        values[
            "llamacpp-rocm"
        ].capability_eligible
        is True
    )


def test_unsupported_model_format_blocks_domains_without_selecting_fallback(
) -> None:
    values = evaluate(
        model_format="safetensors"
    )

    assert all(
        item.capability_eligible
        is False
        for item
        in values.values()
    )

    assert all(
        item.production_selectable
        is False
        for item
        in values.values()
    )


def test_results_are_deterministic_and_preserve_mixed_vendor_vulkan_domain(
) -> None:
    first = evaluate()
    second = evaluate()

    assert list(
        first
    ) == sorted(
        first
    )

    assert (
        first
        == second
    )

    vulkan = first[
        "llamacpp-vulkan"
    ]

    assert vulkan.device_ids == [
        "GPU-NVIDIA",
        "GPU-AMD",
        "GPU-INTEL",
    ]

    assert vulkan.vendors == [
        "nvidia",
        "amd",
        "intel",
    ]
