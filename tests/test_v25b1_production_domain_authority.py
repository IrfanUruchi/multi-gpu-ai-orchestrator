from __future__ import annotations

import pytest

from backend.launch.execution_domain_eligibility import (
    derive_execution_domain_eligibility,
)
from backend.launch.models import (
    DeviceRuntimeCapability,
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)
from backend.runtime_selection.domain_authority import (
    ProductionDomainAuthorityError,
    select_production_execution_domain,
)


def runtime(
    runtime_id: str,
    *,
    backend: str,
    vendors: list[str],
    compatible: bool = True,
    installed: bool = True,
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
            else "Incompatible."
        ),
        recommended=False,
        recommendation_reason=None,
        installable=True,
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


def context(
    *,
    cuda: bool = True,
    amd: bool = True,
    intel: bool = True,
    cpu: bool = True,
    cuda_installed: bool = True,
) -> PlannerCapabilityContext:
    runtimes = []
    devices = []
    vendors = []

    if cuda:
        vendors.append(
            "nvidia"
        )

        runtimes.append(
            runtime(
                "llamacpp-cuda",
                backend="cuda",
                vendors=[
                    "nvidia",
                ],
                installed=(
                    cuda_installed
                ),
                status=(
                    "ready"
                    if cuda_installed
                    else "not_installed"
                ),
            )
        )

        devices.append(
            device(
                "GPU-NVIDIA",
                "nvidia",
                compatible=[
                    "llamacpp-cuda",
                    "llamacpp-vulkan",
                ],
            )
        )

    vulkan_vendors = []

    if cuda:
        vulkan_vendors.append(
            "nvidia"
        )

    if amd:
        vendors.append(
            "amd"
        )

        vulkan_vendors.append(
            "amd"
        )

        runtimes.append(
            runtime(
                "llamacpp-rocm",
                backend="rocm",
                vendors=[
                    "amd",
                ],
            )
        )

        devices.append(
            device(
                "GPU-AMD",
                "amd",
                compatible=[
                    "llamacpp-rocm",
                    "llamacpp-vulkan",
                ],
            )
        )

    if intel:
        vendors.append(
            "intel"
        )

        vulkan_vendors.append(
            "intel"
        )

        runtimes.append(
            runtime(
                "llamacpp-intel",
                backend="sycl",
                vendors=[
                    "intel",
                ],
            )
        )

        devices.append(
            device(
                "GPU-INTEL",
                "intel",
                compatible=[
                    "llamacpp-intel",
                    "llamacpp-vulkan",
                ],
            )
        )

    if vulkan_vendors:
        runtimes.append(
            runtime(
                "llamacpp-vulkan",
                backend="vulkan",
                vendors=(
                    vulkan_vendors
                ),
            )
        )

    if cpu:
        runtimes.append(
            runtime(
                "llamacpp-cpu",
                backend="cpu",
                vendors=[
                    "cpu",
                ],
            )
        )

    return PlannerCapabilityContext(
        host_platform="linux",
        operating_system="linux",
        architecture="amd64",
        vendors=vendors,
        docker_available=True,
        runtimes=runtimes,
        devices=devices,
    )


def eligibility(
    *,
    ctx: PlannerCapabilityContext,
    target: str = "auto",
    requested: list[str] | None = None,
):
    return derive_execution_domain_eligibility(
        capability_context=ctx,
        model_format="gguf",
        execution_target=target,
        requested_device_ids=requested,
    )


def select(
    *,
    ctx: PlannerCapabilityContext,
    target: str = "auto",
    requested: list[str] | None = None,
):
    values = eligibility(
        ctx=ctx,
        target=target,
        requested=requested,
    )

    return select_production_execution_domain(
        execution_target=target,
        eligibility=values,
    )


def test_auto_preserves_cuda_on_nvidia_host(
) -> None:
    result = select(
        ctx=context(
            amd=False,
            intel=False,
        )
    )

    assert result.runtime_id == "llamacpp-cuda"
    assert result.backend == "cuda"
    assert result.device_ids == (
        "GPU-NVIDIA",
    )


def test_gpu_only_preserves_cuda(
) -> None:
    result = select(
        ctx=context(
            amd=False,
            intel=False,
        ),
        target="gpu_only",
    )

    assert result.runtime_id == "llamacpp-cuda"


def test_hybrid_preserves_cuda(
) -> None:
    result = select(
        ctx=context(
            amd=False,
            intel=False,
        ),
        target="hybrid",
    )

    assert result.runtime_id == "llamacpp-cuda"


def test_cpu_only_selects_cpu(
) -> None:
    result = select(
        ctx=context(
            cuda=False,
            amd=False,
            intel=False,
        ),
        target="cpu_only",
    )

    assert result.runtime_id == "llamacpp-cpu"
    assert result.backend == "cpu"
    assert result.device_ids == ()


def test_auto_selects_cpu_only_when_no_eligible_accelerator_exists(
) -> None:
    result = select(
        ctx=context(
            cuda=False,
            amd=False,
            intel=False,
        ),
        target="auto",
    )

    assert result.runtime_id == "llamacpp-cpu"


def test_auto_selects_authorized_vulkan_on_amd_before_cpu(
) -> None:
    values = eligibility(
        ctx=context(
            cuda=False,
            amd=True,
            intel=False,
        ),
        target="auto",
    )

    selected = (
        select_production_execution_domain(
            execution_target="auto",
            eligibility=values,
        )
    )

    assert selected.runtime_id == (
        "llamacpp-vulkan"
    )

    assert selected.backend == (
        "vulkan"
    )

    assert selected.device_ids == (
        "GPU-AMD",
    )


def test_gpu_only_amd_selects_vulkan_domain_not_cuda(
) -> None:
    values = eligibility(
        ctx=context(),
        target="gpu_only",
        requested=[
            "GPU-AMD",
        ],
    )

    selected = (
        select_production_execution_domain(
            execution_target="gpu_only",
            eligibility=values,
        )
    )

    assert selected.runtime_id == (
        "llamacpp-vulkan"
    )

    assert selected.backend == (
        "vulkan"
    )

    # B1 selects one execution DOMAIN.
    #
    # It deliberately does not perform physical-device
    # placement. The explicit GPU request is validated and
    # narrowed later by the planner inside this domain.
    assert selected.device_ids == tuple(
        values[
            "llamacpp-vulkan"
        ].device_ids
    )

    assert "GPU-AMD" in selected.device_ids


def test_gpu_only_intel_selects_vulkan_domain_not_cuda(
) -> None:
    values = eligibility(
        ctx=context(),
        target="gpu_only",
        requested=[
            "GPU-INTEL",
        ],
    )

    selected = (
        select_production_execution_domain(
            execution_target="gpu_only",
            eligibility=values,
        )
    )

    assert selected.runtime_id == (
        "llamacpp-vulkan"
    )

    assert selected.backend == (
        "vulkan"
    )

    # B1 preserves the complete selected execution domain.
    #
    # Physical-device selection remains planner authority.
    assert selected.device_ids == tuple(
        values[
            "llamacpp-vulkan"
        ].device_ids
    )

    assert "GPU-INTEL" in selected.device_ids


def test_mixed_amd_intel_selects_one_vulkan_domain_without_cross_backend_combining(
) -> None:
    values = eligibility(
        ctx=context(
            cuda=False,
        ),
        target="gpu_only",
        requested=[
            "GPU-AMD",
            "GPU-INTEL",
        ],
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
        is False
    )

    assert (
        values[
            "llamacpp-intel"
        ].capability_eligible
        is False
    )

    selected = (
        select_production_execution_domain(
            execution_target="gpu_only",
            eligibility=values,
        )
    )

    assert selected.runtime_id == (
        "llamacpp-vulkan"
    )

    assert selected.backend == (
        "vulkan"
    )

    assert selected.device_ids == (
        "GPU-AMD",
        "GPU-INTEL",
    )


def test_cuda_selection_does_not_depend_on_installed_state(
) -> None:
    result = select(
        ctx=context(
            amd=False,
            intel=False,
            cuda_installed=False,
        ),
        target="auto",
    )

    # Runtime Pack readiness remains a later launch gate.
    assert result.runtime_id == "llamacpp-cuda"


def test_mapping_order_does_not_change_selection(
) -> None:
    values = eligibility(
        ctx=context(),
        target="auto",
    )

    reverse = dict(
        reversed(
            list(
                values.items()
            )
        )
    )

    first = (
        select_production_execution_domain(
            execution_target="auto",
            eligibility=values,
        )
    )

    second = (
        select_production_execution_domain(
            execution_target="auto",
            eligibility=reverse,
        )
    )

    assert first == second


def test_unexpected_unauthorized_production_adapter_still_fails_closed(
) -> None:
    values = eligibility(
        ctx=context(),
        target="auto",
    )

    rocm = values[
        "llamacpp-rocm"
    ]

    values[
        "llamacpp-rocm"
    ] = rocm.model_copy(
        update={
            "capability_eligible": True,
            "production_selectable": True,
            "selection_state":
                "production_selectable",
            "current_planner_launch_adapter":
                True,
        }
    )

    with pytest.raises(
        ProductionDomainAuthorityError
    ) as caught:
        select_production_execution_domain(
            execution_target="auto",
            eligibility=values,
        )

    assert caught.value.code == (
        "unexpected_production_domain"
    )


def test_production_selectable_without_capability_is_rejected(
) -> None:
    values = eligibility(
        ctx=context(
            amd=False,
            intel=False,
        ),
        target="auto",
    )

    cuda = values[
        "llamacpp-cuda"
    ]

    values[
        "llamacpp-cuda"
    ] = cuda.model_copy(
        update={
            "capability_eligible": False,
            "production_selectable": True,
        }
    )

    with pytest.raises(
        ProductionDomainAuthorityError
    ) as caught:
        select_production_execution_domain(
            execution_target="auto",
            eligibility=values,
        )

    assert (
        caught.value.code
        == "invalid_eligibility_contract"
    )


def test_accelerator_domain_without_devices_is_rejected(
) -> None:
    values = eligibility(
        ctx=context(
            amd=False,
            intel=False,
        ),
        target="auto",
    )

    cuda = values[
        "llamacpp-cuda"
    ]

    values[
        "llamacpp-cuda"
    ] = cuda.model_copy(
        update={
            "device_ids": [],
        }
    )

    with pytest.raises(
        ProductionDomainAuthorityError
    ) as caught:
        select_production_execution_domain(
            execution_target="auto",
            eligibility=values,
        )

    assert (
        caught.value.code
        == "invalid_eligibility_contract"
    )


def test_mapping_runtime_identity_mismatch_is_rejected(
) -> None:
    values = eligibility(
        ctx=context(
            amd=False,
            intel=False,
        ),
        target="auto",
    )

    cuda = values.pop(
        "llamacpp-cuda"
    )

    values[
        "wrong-key"
    ] = cuda

    with pytest.raises(
        ProductionDomainAuthorityError
    ) as caught:
        select_production_execution_domain(
            execution_target="auto",
            eligibility=values,
        )

    assert (
        caught.value.code
        == "invalid_eligibility_contract"
    )


def test_no_domains_fails_deterministically(
) -> None:
    with pytest.raises(
        ProductionDomainAuthorityError
    ) as caught:
        select_production_execution_domain(
            execution_target="gpu_only",
            eligibility={},
        )

    assert (
        caught.value.code
        == "no_eligible_domain"
    )
