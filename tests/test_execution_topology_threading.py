import json

from backend.execution.observational import (
    derive_observational_topology,
)
from backend.launch.models import (
    LaunchPlan,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)
from backend.runtime_selection.authority import (
    provider_for_runtime,
)


# EXECUTION_TOPOLOGY_OBSERVATIONAL_V2_4C2_TESTS


def test_provider_reverse_lookup_uses_central_authority(
) -> None:
    assert (
        provider_for_runtime(
            "llamacpp-cuda"
        )
        == "nvidia"
    )

    assert (
        provider_for_runtime(
            "vllm-cuda"
        )
        == "nvidia"
    )

    assert (
        provider_for_runtime(
            "llamacpp-rocm"
        )
        == "amd"
    )

    assert (
        provider_for_runtime(
            "llamacpp-intel"
        )
        == "intel"
    )

    assert (
        provider_for_runtime(
            "llamacpp-cpu"
        )
        == "cpu"
    )

    assert (
        provider_for_runtime(
            "custom-unknown-runtime"
        )
        is None
    )


def test_observational_topology_preserves_nvidia_order_and_split(
) -> None:
    topology = (
        derive_observational_topology(
            runtime_id="llamacpp-cuda",
            device_ids=[
                "GPU-5060",
                "GPU-3050",
            ],
            tensor_split=[
                0.61,
                0.39,
            ],
        )
    )

    assert topology is not None
    assert len(topology.groups) == 1

    group = topology.groups[0]

    assert group.provider == "nvidia"

    assert group.runtime_id == (
        "llamacpp-cuda"
    )

    assert group.device_ids == [
        "GPU-5060",
        "GPU-3050",
    ]

    assert group.tensor_split == [
        0.61,
        0.39,
    ]


def test_observational_topology_represents_cpu_without_devices(
) -> None:
    topology = (
        derive_observational_topology(
            runtime_id="llamacpp-cpu",
            device_ids=[],
            tensor_split=[],
        )
    )

    assert topology is not None

    group = topology.groups[0]

    assert group.provider == "cpu"
    assert group.runtime_id == (
        "llamacpp-cpu"
    )
    assert group.device_ids == []
    assert group.tensor_split == []


def test_observational_topology_refuses_untruthful_legacy_shapes(
) -> None:
    assert (
        derive_observational_topology(
            runtime_id="custom-runtime",
            device_ids=[
                "GPU-X"
            ],
            tensor_split=[
                1.0
            ],
        )
        is None
    )

    assert (
        derive_observational_topology(
            runtime_id="llamacpp-cuda",
            device_ids=[
                "GPU-A",
                "GPU-B",
            ],
            tensor_split=[
                1.0
            ],
        )
        is None
    )

    assert (
        derive_observational_topology(
            runtime_id="llamacpp-cpu",
            device_ids=[
                "GPU-WRONG"
            ],
            tensor_split=[],
        )
        is None
    )


def test_launch_plan_topology_tracks_model_copy_geometry(
) -> None:
    # model_construct is deliberate here:
    # the computed property depends only on the three frozen
    # execution fields being tested.
    plan = LaunchPlan.model_construct(
        runtime_id="llamacpp-cuda",
        gpu_devices=[
            "GPU-5060",
            "GPU-3050",
        ],
        tensor_split=[
            0.60,
            0.40,
        ],
    )

    first = plan.execution_topology

    assert first is not None

    assert (
        first.groups[0].tensor_split
        == [
            0.60,
            0.40,
        ]
    )

    # This mirrors calibration/recovery's existing
    # model_copy(update={...}) behavior.
    repaired = plan.model_copy(
        update={
            "tensor_split": [
                0.57,
                0.43,
            ]
        }
    )

    second = (
        repaired.execution_topology
    )

    assert second is not None

    assert (
        second.groups[0].tensor_split
        == [
            0.57,
            0.43,
        ]
    )

    serialized = (
        repaired.model_dump(
            mode="json"
        )
    )

    assert (
        serialized[
            "execution_topology"
        ][
            "groups"
        ][0][
            "tensor_split"
        ]
        == [
            0.57,
            0.43,
        ]
    )


def test_runtime_instance_persistence_exposes_same_topology(
    tmp_path,
) -> None:
    path = (
        tmp_path
        / "instances.json"
    )

    service = (
        RuntimeInstanceService(
            store=RuntimeInstanceStore(
                path
            )
        )
    )

    created = (
        service.create_instance(
            RuntimeInstanceCreate(
                runtime_id=(
                    "llamacpp-cuda"
                ),
                model_path=(
                    "/models/test.gguf"
                ),
                model_name="test",
                host_port=8119,
                gpu_devices=[
                    "GPU-5060",
                    "GPU-3050",
                ],
                tensor_split=[
                    0.60,
                    0.40,
                ],
            )
        )
    )

    topology = (
        created.execution_topology
    )

    assert topology is not None

    assert (
        topology.groups[0].device_ids
        == [
            "GPU-5060",
            "GPU-3050",
        ]
    )

    # Normal model/API serialization exposes the
    # observational topology.
    api_payload = (
        created.model_dump(
            mode="json"
        )
    )

    assert (
        api_payload[
            "execution_topology"
        ][
            "groups"
        ][0][
            "provider"
        ]
        == "nvidia"
    )

    # Disk persistence contains ONLY the existing flat
    # execution authority.
    raw = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    assert len(raw) == 1

    persisted = raw[0]

    assert (
        "execution_topology"
        not in persisted
    )

    assert (
        persisted[
            "runtime_id"
        ]
        == "llamacpp-cuda"
    )

    assert (
        persisted[
            "gpu_devices"
        ]
        == [
            "GPU-5060",
            "GPU-3050",
        ]
    )

    assert (
        persisted[
            "tensor_split"
        ]
        == [
            0.60,
            0.40,
        ]
    )

    # Reopening reconstructs the topology from the flat
    # persisted execution contract.
    reopened = (
        RuntimeInstanceService(
            store=RuntimeInstanceStore(
                path
            )
        )
    )

    restored = (
        reopened.require_instance(
            created.instance_id
        )
    )

    restored_topology = (
        restored.execution_topology
    )

    assert restored_topology is not None

    assert (
        restored_topology.groups[0].
        provider
        == "nvidia"
    )

    assert (
        restored_topology.groups[0].
        runtime_id
        == "llamacpp-cuda"
    )

    assert (
        restored_topology.groups[0].
        device_ids
        == [
            "GPU-5060",
            "GPU-3050",
        ]
    )

    assert (
        restored_topology.groups[0].
        tensor_split
        == [
            0.60,
            0.40,
        ]
    )
