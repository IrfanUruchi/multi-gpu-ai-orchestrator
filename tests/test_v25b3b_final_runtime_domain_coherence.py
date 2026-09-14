from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from backend.launch.models import (
    ExecutionMode,
    GPUInventory,
    LaunchRequest,
)

from backend.launch.planner import (
    LaunchPlannerError,
    RegistryLaunchPlanner,
)

from backend.runtime_selection.domain_authority import (
    ProductionDomainSelection,
)


def _load_fixture():
    path = Path(
        "tests/test_launch_capability_eligibility.py"
    )

    spec = (
        importlib.util.spec_from_file_location(
            "v25b3b_fixture",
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


FIXTURE = _load_fixture()

PRIMARY = FIXTURE.PRIMARY

FUTURE_RUNTIME = (
    "llamacpp-future-accelerator"
)


def _future_domain():
    return ProductionDomainSelection(
        execution_target="auto",
        runtime_id=FUTURE_RUNTIME,
        backend="vulkan",
        device_ids=(
            PRIMARY,
        ),
    )


def test_capability_accelerator_threads_selected_domain_runtime(
    monkeypatch,
) -> None:
    planner = RegistryLaunchPlanner()

    monkeypatch.setattr(
        planner,
        "_fresh_execution_domain_contract",
        lambda **kwargs:
            _future_domain(),
    )

    runtime_calls = []

    def runtime_contract(
        **kwargs,
    ):
        runtime_calls.append(
            kwargs[
                "execution_class"
            ]
        )

        if (
            kwargs[
                "execution_class"
            ]
            == "gpu"
        ):
            raise AssertionError(
                "Capability-backed accelerator must "
                "not independently reselect GPU runtime."
            )

        return "llamacpp-cpu"

    monkeypatch.setattr(
        planner,
        "_fresh_runtime_contract",
        runtime_contract,
    )

    validated = []

    monkeypatch.setattr(
        planner,
        "_require_capable_runtime",
        lambda **kwargs:
            validated.append(
                kwargs[
                    "runtime_id"
                ]
            ),
    )

    plan = planner.plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b3b",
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
        == FUTURE_RUNTIME
    )

    assert runtime_calls == []

    assert validated == [
        FUTURE_RUNTIME,
    ]


def test_current_capability_cuda_behavior_remains_cuda(
) -> None:
    plan = RegistryLaunchPlanner().plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b3b",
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

    assert (
        plan.execution_mode
        != ExecutionMode.CPU_ONLY
    )


def test_smart_auto_cpu_fallback_overrides_selected_accelerator_runtime(
    monkeypatch,
) -> None:
    planner = RegistryLaunchPlanner()

    monkeypatch.setattr(
        planner,
        "_fresh_execution_domain_contract",
        lambda **kwargs:
            _future_domain(),
    )

    runtime_calls = []

    def runtime_contract(
        **kwargs,
    ):
        execution_class = kwargs[
            "execution_class"
        ]

        runtime_calls.append(
            execution_class
        )

        if execution_class == "cpu":
            return "llamacpp-cpu"

        raise AssertionError(
            "GPU runtime must not be reselected."
        )

    monkeypatch.setattr(
        planner,
        "_fresh_runtime_contract",
        runtime_contract,
    )

    monkeypatch.setattr(
        planner,
        "_require_capable_runtime",
        lambda **kwargs: None,
    )

    base = FIXTURE.inventory()

    starved = GPUInventory(
        devices=[
            device.model_copy(
                update={
                    "free_vram_mb": 0,
                    "used_vram_mb":
                        device.total_vram_mb,
                }
            )
            for device
            in base.devices
        ]
    )

    plan = planner.plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b3b",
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

    assert runtime_calls == [
        "cpu",
    ]


def test_explicit_cpu_only_keeps_cpu_runtime_authority(
    monkeypatch,
) -> None:
    planner = RegistryLaunchPlanner()

    calls = []

    def runtime_contract(
        **kwargs,
    ):
        calls.append(
            kwargs[
                "execution_class"
            ]
        )

        assert (
            kwargs[
                "execution_class"
            ]
            == "cpu"
        )

        return "llamacpp-cpu"

    monkeypatch.setattr(
        planner,
        "_fresh_runtime_contract",
        runtime_contract,
    )

    plan = planner.plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b3b",
            execution_target="cpu_only",
        ),
        inventory=FIXTURE.inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.runtime_id
        == "llamacpp-cpu"
    )

    assert (
        plan.execution_mode
        == ExecutionMode.CPU_ONLY
    )

    assert calls == [
        "cpu",
    ]


def test_no_context_gpu_keeps_legacy_runtime_authority(
    monkeypatch,
) -> None:
    planner = RegistryLaunchPlanner()

    calls = []

    def runtime_contract(
        **kwargs,
    ):
        execution_class = kwargs[
            "execution_class"
        ]

        calls.append(
            execution_class
        )

        if execution_class == "gpu":
            return "llamacpp-cuda"

        return "llamacpp-cpu"

    monkeypatch.setattr(
        planner,
        "_fresh_runtime_contract",
        runtime_contract,
    )

    plan = planner.plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b3b",
            execution_target="auto",
        ),
        inventory=FIXTURE.inventory(),
        runtime_instances=[],
        ram_available_mb=64000,
    )

    assert (
        plan.runtime_id
        == "llamacpp-cuda"
    )

    # Legacy B3A no-context path resolves GPU runtime once
    # before provider filtering and once at final authority.
    assert calls == [
        "gpu",
        "gpu",
    ]


def test_capability_accelerator_lost_runtime_identity_fails_closed(
    monkeypatch,
) -> None:
    planner = RegistryLaunchPlanner()

    monkeypatch.setattr(
        planner,
        "_fresh_execution_domain_contract",
        lambda **kwargs:
            ProductionDomainSelection(
                execution_target="auto",
                runtime_id="",
                backend="vulkan",
                device_ids=(
                    PRIMARY,
                ),
            ),
    )

    monkeypatch.setattr(
        planner,
        "_require_capable_runtime",
        lambda **kwargs: None,
    )

    with pytest.raises(
        LaunchPlannerError,
        match=(
            "lost its selected production "
            "runtime identity"
        ),
    ):
        planner.plan(
            model=FIXTURE.model(),
            request=LaunchRequest(
                model_id="mdl_b3b",
                execution_target="auto",
            ),
            inventory=FIXTURE.inventory(),
            runtime_instances=[],
            ram_available_mb=64000,
            capability_context=(
                FIXTURE.context()
            ),
        )


def test_final_capability_validation_receives_threaded_runtime(
    monkeypatch,
) -> None:
    planner = RegistryLaunchPlanner()

    monkeypatch.setattr(
        planner,
        "_fresh_execution_domain_contract",
        lambda **kwargs:
            _future_domain(),
    )

    monkeypatch.setattr(
        planner,
        "_fresh_runtime_contract",
        lambda **kwargs:
            (
                (_ for _ in ())
                .throw(
                    AssertionError(
                        "GPU runtime reselected."
                    )
                )
            ),
    )

    validated = []

    def validate(
        **kwargs,
    ):
        validated.append(
            kwargs[
                "runtime_id"
            ]
        )

    monkeypatch.setattr(
        planner,
        "_require_capable_runtime",
        validate,
    )

    plan = planner.plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b3b",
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
        == FUTURE_RUNTIME
    )

    assert validated == [
        FUTURE_RUNTIME,
    ]


def test_hybrid_cpu_offload_remains_accelerator_domain(
    monkeypatch,
) -> None:
    planner = RegistryLaunchPlanner()

    monkeypatch.setattr(
        planner,
        "_fresh_execution_domain_contract",
        lambda **kwargs:
            ProductionDomainSelection(
                execution_target="hybrid",
                runtime_id=FUTURE_RUNTIME,
                backend="vulkan",
                device_ids=(
                    PRIMARY,
                ),
            ),
    )

    calls = []

    def runtime_contract(
        **kwargs,
    ):
        calls.append(
            kwargs[
                "execution_class"
            ]
        )

        raise AssertionError(
            "HYBRID_CPU_OFFLOAD is still "
            "accelerator-backed."
        )

    monkeypatch.setattr(
        planner,
        "_fresh_runtime_contract",
        runtime_contract,
    )

    monkeypatch.setattr(
        planner,
        "_require_capable_runtime",
        lambda **kwargs: None,
    )

    base = FIXTURE.inventory()

    primary = next(
        device
        for device
        in base.devices
        if device.device_id
        == PRIMARY
    )

    constrained = primary.model_copy(
        update={
            "free_vram_mb": 256,
            "used_vram_mb":
                primary.total_vram_mb
                - 256,
        }
    )

    inventory = GPUInventory(
        devices=[
            constrained,
        ]
    )

    plan = planner.plan(
        model=FIXTURE.model(),
        request=LaunchRequest(
            model_id="mdl_b3b",
            execution_target="hybrid",
            gpu_mode="single",
            gpu_device_ids=[
                PRIMARY,
            ],
        ),
        inventory=inventory,
        runtime_instances=[],
        ram_available_mb=64000,
        capability_context=(
            FIXTURE.context()
        ),
    )

    assert (
        plan.execution_mode
        == ExecutionMode.HYBRID_CPU_OFFLOAD
    )

    assert (
        plan.runtime_id
        == FUTURE_RUNTIME
    )

    assert calls == []
