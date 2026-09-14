from __future__ import annotations

from backend.launch.models import (
    DeviceRuntimeCapability,
    LaunchPlan,
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)


def runtime(
    runtime_id: str,
    *,
    backend: str,
    vendors: list[str],
    compatible: bool = True,
    installed: bool = True,
    installable: bool = True,
    status: str = "ready",
) -> RuntimeCapabilityCandidate:
    return RuntimeCapabilityCandidate(
        runtime_id=runtime_id,
        engine="llama.cpp",
        backend=backend,
        install_mode="docker_image",
        release_stage="preview",
        supported_model_formats=[
            "gguf",
        ],
        supported_vendors=vendors,
        compatible=compatible,
        compatibility_reason=(
            "Compatible."
            if compatible
            else "Synthetic incompatible runtime."
        ),
        recommended=False,
        recommendation_reason=None,
        installable=installable,
        installed=installed,
        status=status,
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
        ready_runtime_ids=[],
        installable_runtime_ids=[],
    )


def mixed_context(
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
                installed=False,
                installable=True,
                status="not_installed",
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


def plan(
    *,
    capability_context=...,
) -> LaunchPlan:
    updates = {
        "runtime_id":
            "llamacpp-cuda",

        "gpu_devices": [
            "GPU-NVIDIA",
        ],

        "tensor_split": [
            1.0,
        ],
    }

    if capability_context is not ...:
        updates[
            "capability_evidence"
        ] = capability_context

    return LaunchPlan.model_construct(
        **updates
    )


def test_no_capability_evidence_means_no_domain_candidates(
) -> None:
    value = plan(
        capability_context=None
    )

    assert (
        value.execution_domain_candidates
        == {}
    )


def test_threading_reuses_all_compatible_runtime_domains(
) -> None:
    value = plan(
        capability_context=mixed_context()
    )

    assert set(
        value.execution_domain_candidates
    ) == {
        "llamacpp-cpu",
        "llamacpp-cuda",
        "llamacpp-intel",
        "llamacpp-rocm",
        "llamacpp-vulkan",
    }


def test_vulkan_candidate_preserves_cross_vendor_native_domain(
) -> None:
    value = plan(
        capability_context=mixed_context()
    )

    vulkan = (
        value.execution_domain_candidates[
            "llamacpp-vulkan"
        ]
    )

    assert vulkan.backend == "vulkan"

    assert [
        item.device_id
        for item in vulkan.devices
    ] == [
        "GPU-NVIDIA",
        "GPU-AMD",
        "GPU-INTEL",
    ]

    assert {
        item.vendor
        for item in vulkan.devices
    } == {
        "nvidia",
        "amd",
        "intel",
    }


def test_alternative_domains_may_observe_same_physical_device(
) -> None:
    value = plan(
        capability_context=mixed_context()
    )

    domains = (
        value.execution_domain_candidates
    )

    assert (
        domains[
            "llamacpp-cuda"
        ].devices[
            0
        ].device_id
        == "GPU-NVIDIA"
    )

    assert (
        domains[
            "llamacpp-vulkan"
        ].devices[
            0
        ].device_id
        == "GPU-NVIDIA"
    )


def test_not_installed_compatible_runtime_remains_observable(
) -> None:
    value = plan(
        capability_context=mixed_context()
    )

    assert (
        "llamacpp-vulkan"
        in value.
        execution_domain_candidates
    )

    # Runtime readiness is not placement authority in A1.
    candidate = next(
        runtime
        for runtime
        in value.
        capability_evidence.runtimes
        if runtime.runtime_id
        == "llamacpp-vulkan"
    )

    assert candidate.installed is False
    assert candidate.status == "not_installed"


def test_incompatible_runtime_is_not_resurrected(
) -> None:
    context = mixed_context()

    runtimes = [
        item.model_copy(
            update={
                "compatible": False,
                "compatibility_reason":
                    "blocked",
            }
        )
        if item.runtime_id
        == "llamacpp-rocm"
        else item
        for item in context.runtimes
    ]

    context = context.model_copy(
        update={
            "runtimes": runtimes,
        }
    )

    value = plan(
        capability_context=context
    )

    assert (
        "llamacpp-rocm"
        not in value.
        execution_domain_candidates
    )


def test_domain_candidates_do_not_invent_tensor_geometry(
) -> None:
    value = plan(
        capability_context=mixed_context()
    )

    assert all(
        domain.tensor_split == []
        for domain
        in value.
        execution_domain_candidates.
        values()
    )

    # Existing selected-plan geometry remains independent.
    assert value.tensor_split == [
        1.0,
    ]


def test_serialization_exposes_observation_without_changing_selected_runtime(
) -> None:
    value = plan(
        capability_context=mixed_context()
    )

    payload = value.model_dump(
        mode="json"
    )

    assert payload[
        "runtime_id"
    ] == "llamacpp-cuda"

    assert payload[
        "gpu_devices"
    ] == [
        "GPU-NVIDIA",
    ]

    assert payload[
        "execution_topology"
    ][
        "groups"
    ][0][
        "provider"
    ] == "nvidia"

    assert set(
        payload[
            "execution_domain_candidates"
        ]
    ) == {
        "llamacpp-cpu",
        "llamacpp-cuda",
        "llamacpp-intel",
        "llamacpp-rocm",
        "llamacpp-vulkan",
    }

    assert payload[
        "execution_domain_candidates"
    ][
        "llamacpp-vulkan"
    ][
        "backend"
    ] == "vulkan"

    assert payload[
        "execution_domain_candidates"
    ][
        "llamacpp-vulkan"
    ][
        "tensor_split"
    ] == []
