from __future__ import annotations

from backend.runtime_binding.isolated_probe import (
    build_isolated_runtime_probe_request,
    parse_isolated_runtime_probe_output,
)
from backend.runtime_binding.observational import (
    derive_current_runtime_binding,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.physical_runtime_correlation import (
    derive_physical_runtime_correlation,
)
from backend.runtime_binding.vulkan import (
    derive_vulkan_runtime_binding_from_correlation,
)


# VULKAN_RUNTIME_BINDING_FROM_CORRELATION_V2_4D4D4A1_TESTS


def _correlation(
    *,
    path: str = "/dev/dri/renderD128",
    runtime_name: str = "Vulkan0",
):
    access = PhysicalDeviceAccessEvidence(
        physical_device_id=(
            "amd-pci-0000:03:00.0"
        ),
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="resolved",
        candidate_device_paths=[
            path,
        ],
        container_device_paths=[
            path,
        ],
    )

    request = (
        build_isolated_runtime_probe_request(
            access=access,
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            image="synthetic-image",
        )
    )

    observation = (
        parse_isolated_runtime_probe_output(
            request=request,
            output=(
                "Available devices:\n"
                f"{runtime_name}: Synthetic GPU\n"
            ),
        )
    )

    return (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )


def test_correlated_vulkan_identity_builds_binding(
) -> None:
    correlation = _correlation()

    binding = (
        derive_vulkan_runtime_binding_from_correlation(
            correlation=correlation,
        )
    )

    assert binding is not None

    assert binding.runtime_id == (
        "llamacpp-vulkan"
    )

    assert binding.backend == "vulkan"

    assert binding.physical_device_ids == [
        "amd-pci-0000:03:00.0",
    ]

    assert binding.docker_gpu_device_ids == []

    assert binding.container_device_paths == [
        "/dev/dri/renderD128",
    ]

    assert binding.environment == {}

    assert binding.runtime_device_names == [
        "Vulkan0",
    ]


def test_vulkan_binding_preserves_unrelated_ordinals(
) -> None:
    correlation = _correlation(
        path="/dev/dri/renderD199",
        runtime_name="Vulkan7",
    )

    binding = (
        derive_vulkan_runtime_binding_from_correlation(
            correlation=correlation,
        )
    )

    assert binding is not None

    assert binding.container_device_paths == [
        "/dev/dri/renderD199",
    ]

    assert binding.runtime_device_names == [
        "Vulkan7",
    ]


def test_uncorrelated_evidence_cannot_build_binding(
) -> None:
    access = PhysicalDeviceAccessEvidence(
        physical_device_id="gpu-a",
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="resolved",
        candidate_device_paths=[
            "/dev/dri/renderD128",
        ],
        container_device_paths=[
            "/dev/dri/renderD128",
        ],
    )

    request = (
        build_isolated_runtime_probe_request(
            access=access,
            runtime_id="llamacpp-vulkan",
            backend="vulkan",
            image="synthetic-image",
        )
    )

    observation = (
        parse_isolated_runtime_probe_output(
            request=request,
            output=(
                "Available devices:\n"
            ),
        )
    )

    correlation = (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )

    assert correlation.status == (
        "uncorrelated"
    )

    assert (
        derive_vulkan_runtime_binding_from_correlation(
            correlation=correlation,
        )
        is None
    )


def test_plain_physical_id_still_cannot_enable_vulkan(
) -> None:
    binding = derive_current_runtime_binding(
        runtime_id="llamacpp-vulkan",
        backend="vulkan",
        physical_device_ids=[
            "amd-pci-0000:03:00.0",
        ],
    )

    assert binding is None


def test_vulkan_binding_never_creates_nvidia_gpu_request(
) -> None:
    binding = (
        derive_vulkan_runtime_binding_from_correlation(
            correlation=_correlation(),
        )
    )

    assert binding is not None

    assert binding.docker_gpu_device_ids == []


def test_vulkan_binding_does_not_invent_environment(
) -> None:
    binding = (
        derive_vulkan_runtime_binding_from_correlation(
            correlation=_correlation(),
        )
    )

    assert binding is not None

    assert binding.environment == {}

    assert (
        "CUDA_VISIBLE_DEVICES"
        not in binding.environment
    )


def test_binding_coordinates_come_directly_from_correlation(
) -> None:
    correlation = _correlation(
        path="/dev/dri/renderD155",
        runtime_name="Vulkan42",
    )

    binding = (
        derive_vulkan_runtime_binding_from_correlation(
            correlation=correlation,
        )
    )

    assert binding is not None

    assert (
        binding.physical_device_ids[0]
        == correlation.physical_device_id
    )

    assert (
        binding.container_device_paths[0]
        == correlation.isolated_device_path
    )

    assert (
        binding.runtime_device_names[0]
        == correlation.runtime_device_name
    )
