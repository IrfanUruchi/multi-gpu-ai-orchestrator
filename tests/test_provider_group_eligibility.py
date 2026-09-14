from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from backend.launch.models import (
    LaunchRequest,
)
from backend.launch.planner import (
    LaunchPlannerError,
    RegistryLaunchPlanner,
)


# PROVIDER_GROUP_ELIGIBILITY_V2_4C3_TESTS


def _planner_fixture_module():
    path = Path(
        "tests/test_planner_launch.py"
    )

    spec = (
        importlib.util.spec_from_file_location(
            "v24c3_frozen_planner",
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


def _mixed_inventory():
    module = (
        _planner_fixture_module()
    )

    inventory = module.inventory()

    assert len(
        inventory.devices
    ) >= 2

    nvidia = inventory.devices[0]

    other = (
        inventory.devices[1]
    )

    intel = other.model_copy(
        update={
            "vendor": "intel",
            "name":
                "Synthetic Intel GPU",
        }
    )

    mixed = inventory.model_copy(
        update={
            "devices": [
                nvidia,
                intel,
            ]
        }
    )

    return (
        module,
        mixed,
        nvidia,
        intel,
    )


def test_explicit_cross_provider_multi_is_rejected_without_capability_context(
) -> None:
    (
        module,
        inventory,
        nvidia,
        intel,
    ) = _mixed_inventory()

    item = module.model(
        size_mb=8000,
    )

    request = LaunchRequest(
        model_id=item.model_id,
        gpu_mode="multi",
        gpu_device_ids=[
            nvidia.device_id,
            intel.device_id,
        ],
        execution_target="gpu_only",
        conflict_policy="coexist",
    )

    with pytest.raises(
        LaunchPlannerError,
        match=(
            "outside provider domain "
            "'nvidia'"
        ),
    ):
        (
            RegistryLaunchPlanner()
            .plan(
                model=item,
                request=request,
                inventory=inventory,
                runtime_instances=[],
                ram_available_mb=64000,
                capability_context=None,
            )
        )


def test_explicit_wrong_provider_single_is_rejected_without_capability_context(
) -> None:
    (
        module,
        inventory,
        _nvidia,
        intel,
    ) = _mixed_inventory()

    item = module.model(
        size_mb=4000,
    )

    request = LaunchRequest(
        model_id=item.model_id,
        gpu_mode="single",
        gpu_device_ids=[
            intel.device_id,
        ],
        execution_target="gpu_only",
        conflict_policy="coexist",
    )

    with pytest.raises(
        LaunchPlannerError,
        match="llamacpp-cuda",
    ):
        (
            RegistryLaunchPlanner()
            .plan(
                model=item,
                request=request,
                inventory=inventory,
                runtime_instances=[],
                ram_available_mb=64000,
                capability_context=None,
            )
        )


def test_unknown_explicit_id_validation_stays_before_provider_boundary(
) -> None:
    (
        module,
        inventory,
        nvidia,
        _intel,
    ) = _mixed_inventory()

    item = module.model(
        size_mb=4000,
    )

    unknown = (
        "GPU-does-not-exist"
    )

    request = LaunchRequest(
        model_id=item.model_id,
        gpu_mode="multi",
        gpu_device_ids=[
            nvidia.device_id,
            unknown,
        ],
        execution_target="gpu_only",
        conflict_policy="coexist",
    )

    with pytest.raises(
        LaunchPlannerError,
        match=(
            "Unknown GPU device IDs: "
            + unknown
        ),
    ):
        (
            RegistryLaunchPlanner()
            .plan(
                model=item,
                request=request,
                inventory=inventory,
                runtime_instances=[],
                ram_available_mb=64000,
                capability_context=None,
            )
        )


def test_auto_filters_cross_provider_device_before_placement(
) -> None:
    (
        module,
        inventory,
        nvidia,
        intel,
    ) = _mixed_inventory()

    item = module.model(
        size_mb=8000,
    )

    request = LaunchRequest(
        model_id=item.model_id,
        gpu_mode="auto",
        execution_target="auto",
        conflict_policy="coexist",
    )

    plan = (
        RegistryLaunchPlanner()
        .plan(
            model=item,
            request=request,
            inventory=inventory,
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=None,
        )
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )

    assert (
        nvidia.device_id
        in plan.gpu_devices
    )

    assert (
        intel.device_id
        not in plan.gpu_devices
    )

    topology = (
        plan.execution_topology
    )

    assert topology is not None

    assert {
        group.provider
        for group
        in topology.groups
    } == {
        "nvidia"
    }


def test_same_provider_nvidia_multi_gpu_remains_valid(
) -> None:
    module = (
        _planner_fixture_module()
    )

    inventory = module.inventory()

    assert {
        device.vendor
        for device
        in inventory.devices
    } == {
        "nvidia"
    }

    item = module.model(
        size_mb=8000,
    )

    requested = [
        device.device_id
        for device
        in inventory.devices
    ]

    request = LaunchRequest(
        model_id=item.model_id,
        gpu_mode="multi",
        gpu_device_ids=requested,
        execution_target="gpu_only",
        conflict_policy="coexist",
    )

    plan = (
        RegistryLaunchPlanner()
        .plan(
            model=item,
            request=request,
            inventory=inventory,
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=None,
        )
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )

    assert (
        plan.gpu_devices
        == requested
    )

    assert len(
        plan.gpu_devices
    ) >= 2

    assert (
        plan.execution_topology
        is not None
    )

    assert (
        plan.execution_topology.
        groups[0].
        provider
        == "nvidia"
    )
