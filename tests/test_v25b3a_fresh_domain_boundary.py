from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

import backend.launch.planner as planner_module

from backend.launch.models import (
    DeviceRuntimeCapability,
    ExecutionMode,
    GPUInventory,
    LaunchRequest,
    PlannerCapabilityContext,
    RuntimeCapabilityCandidate,
)

from backend.launch.planner import (
    LaunchPlannerError,
    RegistryLaunchPlanner,
)

from backend.runtime_selection.domain_authority import (
    ProductionDomainAuthorityError,
)


# FRESH_EXECUTION_DOMAIN_BOUNDARY_V2_5B3A_TESTS


def _load_frozen_fixture_module():
    path = Path(
        "tests/test_launch_capability_eligibility.py"
    )

    spec = (
        importlib.util.spec_from_file_location(
            "v25b3a_frozen_capability_fixture",
            path,
        )
    )

    assert spec is not None
    assert spec.loader is not None

    module = (
        importlib.util.module_from_spec(
            spec
        )
    )

    spec.loader.exec_module(
        module
    )

    return module


FIXTURE = _load_frozen_fixture_module()

PRIMARY = FIXTURE.PRIMARY
SECONDARY = FIXTURE.SECONDARY

AMD_ID = "GPU-B3A-AMD"
INTEL_ID = "GPU-B3A-INTEL"


def _runtime(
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
            else "Synthetic incompatible host."
        ),
        recommended=False,
        recommendation_reason=None,
        installable=True,
        installed=installed,
        status=status,
        auto_install=False,
    )


def _device(
    device_id: str,
    *,
    vendor: str,
    compatible: list[str],
) -> DeviceRuntimeCapability:
    return DeviceRuntimeCapability(
        device_id=device_id,
        vendor=vendor,
        compatible_runtime_ids=(
            compatible
        ),
        ready_runtime_ids=[],
        installable_runtime_ids=[],
    )


def _context(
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


def _mixed_nvidia_intel_inventory(
) -> GPUInventory:
    base = FIXTURE.inventory()

    nvidia = base.devices[0]

    intel = (
        base.devices[1]
        .model_copy(
            update={
                "device_id":
                    INTEL_ID,
                "name":
                    "B3A Intel GPU",
                "vendor":
                    "intel",
                "performance_score":
                    9.0,
            }
        )
    )

    return GPUInventory(
        devices=[
            nvidia,
            intel,
        ]
    )


def _mixed_nvidia_intel_context(
) -> PlannerCapabilityContext:
    return _context(
        runtimes=[
            _runtime(
                "llamacpp-cuda",
                backend="cuda",
                vendors=[
                    "nvidia",
                ],
            ),
            _runtime(
                "llamacpp-intel",
                backend="sycl",
                vendors=[
                    "intel",
                ],
            ),
            _runtime(
                "llamacpp-cpu",
                backend="cpu",
                vendors=[
                    "cpu",
                ],
            ),
        ],
        devices=[
            _device(
                PRIMARY,
                vendor="nvidia",
                compatible=[
                    "llamacpp-cuda",
                ],
            ),
            _device(
                INTEL_ID,
                vendor="intel",
                compatible=[
                    "llamacpp-intel",
                ],
            ),
        ],
    )


def _amd_inventory(
) -> GPUInventory:
    base = FIXTURE.inventory()

    amd = (
        base.devices[0]
        .model_copy(
            update={
                "device_id":
                    AMD_ID,
                "name":
                    "B3A AMD GPU",
                "vendor":
                    "amd",
            }
        )
    )

    return GPUInventory(
        devices=[
            amd,
        ]
    )


def _amd_context(
) -> PlannerCapabilityContext:
    return _context(
        runtimes=[
            _runtime(
                "llamacpp-rocm",
                backend="rocm",
                vendors=[
                    "amd",
                ],
            ),
            _runtime(
                "llamacpp-cpu",
                backend="cpu",
                vendors=[
                    "cpu",
                ],
            ),
        ],
        devices=[
            _device(
                AMD_ID,
                vendor="amd",
                compatible=[
                    "llamacpp-rocm",
                ],
            ),
        ],
    )


def _intel_inventory(
) -> GPUInventory:
    base = FIXTURE.inventory()

    intel = (
        base.devices[0]
        .model_copy(
            update={
                "device_id":
                    INTEL_ID,
                "name":
                    "B3A Intel GPU",
                "vendor":
                    "intel",
            }
        )
    )

    return GPUInventory(
        devices=[
            intel,
        ]
    )


def _intel_context(
) -> PlannerCapabilityContext:
    return _context(
        runtimes=[
            _runtime(
                "llamacpp-intel",
                backend="sycl",
                vendors=[
                    "intel",
                ],
            ),
            _runtime(
                "llamacpp-cpu",
                backend="cpu",
                vendors=[
                    "cpu",
                ],
            ),
        ],
        devices=[
            _device(
                INTEL_ID,
                vendor="intel",
                compatible=[
                    "llamacpp-intel",
                ],
            ),
        ],
    )


def test_capability_backed_nvidia_auto_stays_cuda(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b1",
            execution_target="auto",
        ),
        inventory=FIXTURE.inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=(
            FIXTURE.context()
        ),
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )

    assert plan.gpu_devices


def test_explicit_multi_preserves_requested_order(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b1",
            execution_target="auto",
            gpu_mode="multi",
            gpu_device_ids=[
                SECONDARY,
                PRIMARY,
            ],
            tensor_split=[
                0.4,
                0.6,
            ],
        ),
        inventory=FIXTURE.inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=(
            FIXTURE.context()
        ),
    )

    assert plan.gpu_devices == [
        SECONDARY,
        PRIMARY,
    ]

    assert plan.tensor_split == [
        0.4,
        0.6,
    ]


def test_unknown_explicit_id_is_rejected_before_b1(
    monkeypatch,
) -> None:
    called = False

    def forbidden_b1(
        *,
        execution_target,
        eligibility,
    ):
        del execution_target
        del eligibility

        nonlocal called
        called = True

        raise AssertionError(
            "B1 must not see unknown physical IDs."
        )

    monkeypatch.setattr(
        planner_module,
        "select_production_execution_domain",
        forbidden_b1,
    )

    with pytest.raises(
        LaunchPlannerError,
        match="Unknown GPU device IDs",
    ):
        RegistryLaunchPlanner().plan(
            model=FIXTURE.model(),
            request=LaunchRequest(
                model_id="mdl_b1",
                gpu_mode="single",
                gpu_device_ids=[
                    "GPU-UNKNOWN-B3A",
                ],
            ),
            inventory=FIXTURE.inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=(
                FIXTURE.context()
            ),
        )

    assert called is False


def test_mixed_nvidia_intel_auto_uses_cuda_domain_only(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b1",
            execution_target="auto",
        ),
        inventory=(
            _mixed_nvidia_intel_inventory()
        ),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=(
            _mixed_nvidia_intel_context()
        ),
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )

    assert PRIMARY in plan.gpu_devices
    assert INTEL_ID not in plan.gpu_devices


def test_exact_domain_ids_not_vendor_define_boundary(
) -> None:
    # Both devices are NVIDIA.
    #
    # Capability truth places only SECONDARY inside the CUDA
    # domain. A vendor-only filter would incorrectly retain
    # PRIMARY because it is faster.
    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b1",
        ),
        inventory=FIXTURE.inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=(
            FIXTURE.context(
                primary_cuda=False,
                secondary_cuda=True,
            )
        ),
    )

    assert plan.gpu_devices == [
        SECONDARY,
    ]


def test_amd_auto_staged_accelerator_fails_closed(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match=(
            "none are explicitly enabled"
        ),
    ):
        RegistryLaunchPlanner().plan(
            model=FIXTURE.model(),
            request=LaunchRequest(
                model_id="mdl_b1",
                execution_target="auto",
            ),
            inventory=_amd_inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=(
                _amd_context()
            ),
        )


def test_intel_explicit_staged_accelerator_fails_closed(
) -> None:
    with pytest.raises(
        LaunchPlannerError,
        match=(
            "none are explicitly enabled"
        ),
    ):
        RegistryLaunchPlanner().plan(
            model=FIXTURE.model(),
            request=LaunchRequest(
                model_id="mdl_b1",
                execution_target="gpu_only",
                gpu_mode="single",
                gpu_device_ids=[
                    INTEL_ID,
                ],
            ),
            inventory=_intel_inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=(
                _intel_context()
            ),
        )


def test_cpu_only_path_remains_cpu(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b1",
            execution_target="cpu_only",
        ),
        inventory=FIXTURE.inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=(
            FIXTURE.context()
        ),
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert plan.gpu_devices == []


def test_starved_cuda_domain_still_smart_auto_falls_back_cpu(
) -> None:
    base = FIXTURE.inventory()

    starved = GPUInventory(
        devices=[
            device.model_copy(
                update={
                    "used_vram_mb":
                        device.total_vram_mb,
                    "free_vram_mb":
                        0,
                }
            )
            for device
            in base.devices
        ]
    )

    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b1",
            execution_target="auto",
        ),
        inventory=starved,
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=(
            FIXTURE.context()
        ),
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert plan.gpu_devices == []


def test_no_context_mixed_provider_preserves_legacy_cuda_boundary(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b1",
            execution_target="auto",
        ),
        inventory=(
            _mixed_nvidia_intel_inventory()
        ),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )

    assert PRIMARY in plan.gpu_devices
    assert INTEL_ID not in plan.gpu_devices


def test_b1_error_is_wrapped_as_planner_error_with_cause(
    monkeypatch,
) -> None:
    def deny(
        *,
        execution_target,
        eligibility,
    ):
        del execution_target
        del eligibility

        raise ProductionDomainAuthorityError(
            "no_eligible_domain",
            "synthetic B1 denial",
        )

    monkeypatch.setattr(
        planner_module,
        "select_production_execution_domain",
        deny,
    )

    with pytest.raises(
        LaunchPlannerError,
        match="synthetic B1 denial",
    ) as caught:
        RegistryLaunchPlanner().plan(
            model=FIXTURE.model(),
            request=LaunchRequest(
                model_id="mdl_b1",
            ),
            inventory=FIXTURE.inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=(
                FIXTURE.context()
            ),
        )

    assert isinstance(
        caught.value.__cause__,
        ProductionDomainAuthorityError,
    )


def test_auto_can_choose_cpu_domain_when_no_accelerator_is_eligible(
) -> None:
    context = _context(
        runtimes=[
            _runtime(
                "llamacpp-cpu",
                backend="cpu",
                vendors=[
                    "cpu",
                ],
            ),
        ],
        devices=[
            _device(
                PRIMARY,
                vendor="nvidia",
                compatible=[],
            ),
            _device(
                SECONDARY,
                vendor="nvidia",
                compatible=[],
            ),
        ],
    )

    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b1",
            execution_target="auto",
        ),
        inventory=FIXTURE.inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=context,
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert plan.gpu_devices == []
