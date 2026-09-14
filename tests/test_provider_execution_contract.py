from __future__ import annotations

import pytest
from pydantic import ValidationError

from backend.execution.models import (
    ExecutionGroup,
    ExecutionTopology,
)
from backend.runtime_selection.authority import (
    select_host_runtime,
    select_production_launch_runtime,
)


# PROVIDER_EXECUTION_CONTRACT_V2_4C1_TESTS


def test_same_provider_nvidia_sharding_is_one_group(
) -> None:
    group = ExecutionGroup(
        provider="nvidia",
        runtime_id="llamacpp-cuda",
        device_ids=[
            "GPU-5060",
            "GPU-3050",
        ],
        tensor_split=[
            0.6,
            0.4,
        ],
    )

    assert group.provider == "nvidia"

    assert group.device_ids == [
        "GPU-5060",
        "GPU-3050",
    ]

    assert group.tensor_split == [
        0.6,
        0.4,
    ]


def test_mixed_providers_are_represented_as_separate_groups(
) -> None:
    topology = ExecutionTopology(
        groups=[
            ExecutionGroup(
                provider="nvidia",
                runtime_id="llamacpp-cuda",
                device_ids=[
                    "GPU-NVIDIA",
                ],
            ),
            ExecutionGroup(
                provider="intel",
                runtime_id="llamacpp-intel",
                device_ids=[
                    "GPU-INTEL",
                ],
            ),
        ]
    )

    assert len(topology.groups) == 2

    assert {
        group.provider
        for group
        in topology.groups
    } == {
        "nvidia",
        "intel",
    }


def test_device_cannot_belong_to_multiple_execution_groups(
) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "appears in multiple "
            "execution groups"
        ),
    ):
        ExecutionTopology(
            groups=[
                ExecutionGroup(
                    provider="nvidia",
                    runtime_id=(
                        "llamacpp-cuda"
                    ),
                    device_ids=[
                        "GPU-SHARED",
                    ],
                ),
                ExecutionGroup(
                    provider="intel",
                    runtime_id=(
                        "llamacpp-intel"
                    ),
                    device_ids=[
                        "GPU-SHARED",
                    ],
                ),
            ]
        )


def test_accelerator_group_requires_device(
) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "require at least "
            "one device ID"
        ),
    ):
        ExecutionGroup(
            provider="amd",
            runtime_id="llamacpp-rocm",
        )


def test_cpu_group_has_no_accelerator_devices(
) -> None:
    group = ExecutionGroup(
        provider="cpu",
        runtime_id="llamacpp-cpu",
    )

    assert group.device_ids == []
    assert group.tensor_split == []


def test_cpu_group_rejects_accelerator_geometry(
) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "CPU execution groups "
            "must not contain"
        ),
    ):
        ExecutionGroup(
            provider="cpu",
            runtime_id="llamacpp-cpu",
            device_ids=[
                "GPU-NOT-CPU",
            ],
        )


def test_group_tensor_split_is_provider_local(
) -> None:
    with pytest.raises(
        ValidationError,
        match=(
            "tensor_split length "
            "must match"
        ),
    ):
        ExecutionGroup(
            provider="nvidia",
            runtime_id="llamacpp-cuda",
            device_ids=[
                "GPU-1",
                "GPU-2",
            ],
            tensor_split=[
                1.0,
            ],
        )


def test_b2_runtime_authority_preserves_provider_results(
) -> None:
    gpu = (
        select_production_launch_runtime(
            model_format="gguf",
            execution_class="gpu",
        )
    )

    cpu = (
        select_production_launch_runtime(
            model_format="gguf",
            execution_class="cpu",
        )
    )

    staged_amd = select_host_runtime(
        model_format="gguf",
        vendors=["amd"],
    )

    staged_intel = select_host_runtime(
        model_format="gguf",
        vendors=["intel"],
    )

    assert gpu.provider == "nvidia"
    assert gpu.runtime_id == "llamacpp-cuda"

    assert cpu.provider == "cpu"
    assert cpu.runtime_id == "llamacpp-cpu"

    assert staged_amd is not None
    assert staged_amd.provider == "amd"
    assert (
        staged_amd.runtime_id
        == "llamacpp-rocm"
    )
    assert (
        staged_amd.launch_supported
        is False
    )

    assert staged_intel is not None
    assert staged_intel.provider == "intel"
    assert (
        staged_intel.runtime_id
        == "llamacpp-intel"
    )
    assert (
        staged_intel.launch_supported
        is False
    )
