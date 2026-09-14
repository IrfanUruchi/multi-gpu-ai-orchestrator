from __future__ import annotations

import ast
from pathlib import Path


from backend.runtime_selection.reuse_reserve import (
    derive_active_reuse_reserve,
)


def _derive(
    *,
    runtime_id: str = "llamacpp-cuda",
    gpu_devices=None,
    scheduler_reserve_mb=None,
    fit_target_mb=None,
):
    return derive_active_reuse_reserve(
        runtime_id=runtime_id,

        gpu_devices=(
            ["gpu-a", "gpu-b"]
            if gpu_devices is None
            else gpu_devices
        ),

        scheduler_reserve_mb=(
            [653, 512]
            if scheduler_reserve_mb is None
            else scheduler_reserve_mb
        ),

        fit_target_mb=(
            [653, 512]
            if fit_target_mb is None
            else fit_target_mb
        ),
    )


def test_new_cuda_uses_neutral_scheduler_reserve(
) -> None:
    result = _derive()

    assert result.ready
    assert result.code == "ready"

    assert result.source == (
        "scheduler_reserve_mb"
    )

    assert result.reserves == (
        653,
        512,
    )


def test_legacy_cuda_uses_fit_target_fallback(
) -> None:
    result = _derive(
        scheduler_reserve_mb=[],
    )

    assert result.ready

    assert result.source == (
        "legacy_cuda_fit_target_mb"
    )

    assert result.reserves == (
        653,
        512,
    )


def test_partial_neutral_reserve_never_falls_back(
) -> None:
    result = _derive(
        scheduler_reserve_mb=[
            653,
        ],

        fit_target_mb=[
            653,
            512,
        ],
    )

    assert not result.ready

    assert result.code == (
        "scheduler_reserve_incomplete"
    )


def test_new_cuda_requires_complete_fit_target_transport(
) -> None:
    result = _derive(
        fit_target_mb=[
            653,
        ],
    )

    assert not result.ready

    assert result.code == (
        "cuda_fit_target_incomplete"
    )


def test_new_cuda_rejects_neutral_transport_drift(
) -> None:
    result = _derive(
        scheduler_reserve_mb=[
            653,
            512,
        ],

        fit_target_mb=[
            640,
            512,
        ],
    )

    assert not result.ready

    assert result.code == (
        "cuda_reserve_transport_mismatch"
    )


def test_legacy_cuda_requires_complete_fit_target(
) -> None:
    result = _derive(
        scheduler_reserve_mb=[],
        fit_target_mb=[
            653,
        ],
    )

    assert not result.ready

    assert result.code == (
        "legacy_cuda_fit_target_incomplete"
    )


def test_future_vulkan_uses_neutral_reserve_without_fit_target(
) -> None:
    result = _derive(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-amd",
        ],
        scheduler_reserve_mb=[
            640,
        ],
        fit_target_mb=[],
    )

    assert result.ready

    assert result.source == (
        "scheduler_reserve_mb"
    )

    assert result.reserves == (
        640,
    )


def test_vulkan_cannot_use_legacy_cuda_fit_target_fallback(
) -> None:
    result = _derive(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-amd",
        ],
        scheduler_reserve_mb=[],
        fit_target_mb=[
            640,
        ],
    )

    assert not result.ready

    assert result.code == (
        "non_cuda_fit_target_invalid"
    )


def test_non_cuda_new_contract_rejects_cuda_transport(
) -> None:
    result = _derive(
        runtime_id="llamacpp-vulkan",
        gpu_devices=[
            "gpu-amd",
        ],
        scheduler_reserve_mb=[
            640,
        ],
        fit_target_mb=[
            640,
        ],
    )

    assert not result.ready

    assert result.code == (
        "non_cuda_fit_target_invalid"
    )


def test_cpu_has_empty_reserve_contract(
) -> None:
    result = _derive(
        runtime_id="llamacpp-cpu",
        gpu_devices=[],
        scheduler_reserve_mb=[],
        fit_target_mb=[],
    )

    assert result.ready
    assert result.source == "cpu"
    assert result.reserves == ()


def test_cpu_rejects_accelerator_reserve_geometry(
) -> None:
    result = _derive(
        runtime_id="llamacpp-cpu",
        gpu_devices=[],
        scheduler_reserve_mb=[
            512,
        ],
        fit_target_mb=[],
    )

    assert not result.ready

    assert result.code == (
        "cpu_reserve_contract_invalid"
    )


def test_invalid_reserve_values_are_not_filtered_silently(
) -> None:
    result = _derive(
        scheduler_reserve_mb=[
            653,
            True,
        ],
    )

    assert not result.ready

    assert result.code == (
        "invalid_scheduler_reserve"
    )


def test_unknown_accelerator_can_be_interpreted_without_authorizing_it(
) -> None:
    result = _derive(
        runtime_id="future-accelerator",
        gpu_devices=[
            "gpu-future",
        ],
        scheduler_reserve_mb=[
            700,
        ],
        fit_target_mb=[],
    )

    # Reserve interpretation and production authorization are
    # deliberately separate boundaries.
    assert result.ready

    assert result.source == (
        "scheduler_reserve_mb"
    )

    assert result.reserves == (
        700,
    )


def test_reserve_authority_is_pure_and_unwired(
) -> None:
    path = Path(
        "backend/runtime_selection/reuse_reserve.py"
    )

    source = path.read_text(
        encoding="utf-8"
    )

    tree = ast.parse(
        source
    )

    imports = []

    for node in tree.body:
        if isinstance(
            node,
            ast.ImportFrom,
        ):
            imports.append(
                node.module
                or ""
            )

        elif isinstance(
            node,
            ast.Import,
        ):
            imports.extend(
                alias.name
                for alias in node.names
            )

    assert imports == [
        "__future__",
        "dataclasses",
        "typing",
    ]

    forbidden = {
        "RegistryLaunchPlanner",
        "LaunchPlan",
        "GPUAllocation",
        "RuntimeInstance",
        "select_production_execution_domain",
        "evaluate_active_reuse_semantics",
    }

    names = {
        node.id
        for node in ast.walk(
            tree
        )
        if isinstance(
            node,
            ast.Name,
        )
    }

    assert not (
        forbidden
        & names
    )

    # Dependency purity is structural, not textual.
    #
    # Comments are intentionally allowed to explain which
    # architectural layers this authority does NOT import.
    forbidden_imports = {
        "backend.launch",
        "backend.runtime_selection.domain_authority",
        "backend.runtime_selection.reuse_authority",
    }

    assert not (
        forbidden_imports
        & set(
            imports
        )
    )
