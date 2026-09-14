from __future__ import annotations


from backend.launch.execution_domain_capability import (
    derive_compatible_execution_domains,
    derive_execution_domain_for_runtime,
)
from backend.launch.models import (
    DeviceRuntimeCapability,
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)


# RUNTIME_DOMAIN_CAPABILITY_DERIVATION_V2_4D2_TESTS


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
            "gguf"
        ],
        supported_vendors=vendors,
        compatible=compatible,
        compatibility_reason=(
            "Compatible."
            if compatible
            else "Incompatible."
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
    ready: list[str] | None = None,
    installable: list[str] | None = None,
) -> DeviceRuntimeCapability:
    return DeviceRuntimeCapability(
        device_id=device_id,
        vendor=vendor,
        compatible_runtime_ids=(
            compatible
        ),
        ready_runtime_ids=(
            ready
            if ready is not None
            else []
        ),
        installable_runtime_ids=(
            installable
            if installable
            is not None
            else []
        ),
    )


def context(
    *,
    runtimes: list[
        RuntimeCapabilityCandidate
    ],
    devices: list[
        DeviceRuntimeCapability
    ],
) -> PlannerCapabilityContext:
    return PlannerCapabilityContext(
        host_platform="linux",
        operating_system="linux",
        architecture="amd64",
        vendors=sorted(
            {
                item.vendor
                for item
                in devices
            }
        ),
        docker_available=True,
        runtimes=runtimes,
        devices=devices,
    )


def test_cuda_domain_preserves_ordered_nvidia_capability_devices(
) -> None:
    evidence = context(
        runtimes=[
            runtime(
                "llamacpp-cuda",
                backend="cuda",
                vendors=[
                    "nvidia"
                ],
            )
        ],
        devices=[
            device(
                "GPU-5060",
                "nvidia",
                compatible=[
                    "llamacpp-cuda"
                ],
            ),
            device(
                "GPU-3050",
                "nvidia",
                compatible=[
                    "llamacpp-cuda"
                ],
            ),
        ],
    )

    domain = (
        derive_execution_domain_for_runtime(
            capability_context=evidence,
            runtime_id="llamacpp-cuda",
        )
    )

    assert domain is not None
    assert domain.backend == "cuda"

    assert [
        item.device_id
        for item
        in domain.devices
    ] == [
        "GPU-5060",
        "GPU-3050",
    ]

    assert {
        item.vendor
        for item
        in domain.devices
    } == {
        "nvidia"
    }

    # Capability derivation does not invent placement.
    assert domain.tensor_split == []


def test_vulkan_domain_derives_amd_and_intel_together(
) -> None:
    evidence = context(
        runtimes=[
            runtime(
                "llamacpp-vulkan",
                backend="vulkan",
                vendors=[
                    "nvidia",
                    "amd",
                    "intel",
                ],
            )
        ],
        devices=[
            device(
                "GPU-AMD",
                "amd",
                compatible=[
                    "llamacpp-vulkan"
                ],
            ),
            device(
                "GPU-INTEL",
                "intel",
                compatible=[
                    "llamacpp-vulkan"
                ],
            ),
        ],
    )

    domain = (
        derive_execution_domain_for_runtime(
            capability_context=evidence,
            runtime_id=(
                "llamacpp-vulkan"
            ),
        )
    )

    assert domain is not None

    assert (
        domain.backend
        == "vulkan"
    )

    assert [
        item.vendor
        for item
        in domain.devices
    ] == [
        "amd",
        "intel",
    ]


def test_runtime_supported_vendors_remain_a_hard_domain_boundary(
) -> None:
    evidence = context(
        runtimes=[
            runtime(
                "llamacpp-cuda",
                backend="cuda",
                vendors=[
                    "nvidia"
                ],
            )
        ],
        devices=[
            device(
                "GPU-NVIDIA",
                "nvidia",
                compatible=[
                    "llamacpp-cuda"
                ],
            ),
            # Deliberately inconsistent manually-created
            # evidence. Candidate vendor truth must prevent
            # Intel from entering a CUDA domain.
            device(
                "GPU-INTEL",
                "intel",
                compatible=[
                    "llamacpp-cuda"
                ],
            ),
        ],
    )

    domain = (
        derive_execution_domain_for_runtime(
            capability_context=evidence,
            runtime_id="llamacpp-cuda",
        )
    )

    assert domain is not None

    assert [
        item.device_id
        for item
        in domain.devices
    ] == [
        "GPU-NVIDIA"
    ]


def test_incompatible_runtime_does_not_produce_domain(
) -> None:
    evidence = context(
        runtimes=[
            runtime(
                "llamacpp-vulkan",
                backend="vulkan",
                vendors=[
                    "amd",
                    "intel",
                ],
                compatible=False,
                installed=False,
                installable=False,
                status="incompatible",
            )
        ],
        devices=[
            device(
                "GPU-AMD",
                "amd",
                compatible=[
                    "llamacpp-vulkan"
                ],
            )
        ],
    )

    assert (
        derive_execution_domain_for_runtime(
            capability_context=evidence,
            runtime_id=(
                "llamacpp-vulkan"
            ),
        )
        is None
    )


def test_compatible_but_not_ready_runtime_still_produces_capability_domain(
) -> None:
    evidence = context(
        runtimes=[
            runtime(
                "llamacpp-vulkan",
                backend="vulkan",
                vendors=[
                    "amd"
                ],
                compatible=True,
                installed=False,
                installable=True,
                status="not_installed",
            )
        ],
        devices=[
            device(
                "GPU-AMD",
                "amd",
                compatible=[
                    "llamacpp-vulkan"
                ],
                ready=[],
                installable=[
                    "llamacpp-vulkan"
                ],
            )
        ],
    )

    domain = (
        derive_execution_domain_for_runtime(
            capability_context=evidence,
            runtime_id=(
                "llamacpp-vulkan"
            ),
        )
    )

    assert domain is not None

    assert (
        domain.runtime_id
        == "llamacpp-vulkan"
    )

    assert (
        domain.devices[0].
        device_id
        == "GPU-AMD"
    )


def test_cpu_runtime_produces_empty_cpu_domain(
) -> None:
    evidence = context(
        runtimes=[
            runtime(
                "llamacpp-cpu",
                backend="cpu",
                vendors=[
                    "cpu"
                ],
            )
        ],
        devices=[],
    )

    domain = (
        derive_execution_domain_for_runtime(
            capability_context=evidence,
            runtime_id="llamacpp-cpu",
        )
    )

    assert domain is not None
    assert domain.backend == "cpu"
    assert domain.devices == []
    assert domain.tensor_split == []


def test_unknown_backend_fails_closed_without_inventing_domain(
) -> None:
    evidence = context(
        runtimes=[
            runtime(
                "experimental-runtime",
                backend="warp-drive",
                vendors=[
                    "nvidia"
                ],
            )
        ],
        devices=[
            device(
                "GPU-X",
                "nvidia",
                compatible=[
                    "experimental-runtime"
                ],
            )
        ],
    )

    assert (
        derive_execution_domain_for_runtime(
            capability_context=evidence,
            runtime_id=(
                "experimental-runtime"
            ),
        )
        is None
    )


def test_alternative_runtime_domains_may_share_same_physical_device(
) -> None:
    evidence = context(
        runtimes=[
            runtime(
                "llamacpp-cuda",
                backend="cuda",
                vendors=[
                    "nvidia"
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
        ],
        devices=[
            device(
                "GPU-NVIDIA",
                "nvidia",
                compatible=[
                    "llamacpp-cuda",
                    "llamacpp-vulkan",
                ],
            )
        ],
    )

    domains = (
        derive_compatible_execution_domains(
            capability_context=evidence,
        )
    )

    assert set(
        domains
    ) == {
        "llamacpp-cuda",
        "llamacpp-vulkan",
    }

    assert (
        domains[
            "llamacpp-cuda"
        ].devices[0].device_id
        == "GPU-NVIDIA"
    )

    assert (
        domains[
            "llamacpp-vulkan"
        ].devices[0].device_id
        == "GPU-NVIDIA"
    )

    # These are alternatives, not one ownership topology.
    assert (
        domains[
            "llamacpp-cuda"
        ].backend
        == "cuda"
    )

    assert (
        domains[
            "llamacpp-vulkan"
        ].backend
        == "vulkan"
    )
