from __future__ import annotations

from backend.launch.admission import (
    build_live_resource_snapshot,
)
from backend.launch.models import (
    GPUDevice,
    GPUInventory,
)


# V2_3A1_TESTS


GPU_A = "GPU-A"
GPU_B = "GPU-B"


def inventory() -> GPUInventory:
    return GPUInventory(
        devices=[
            GPUDevice(
                device_id=GPU_A,
                name="Fast GPU",
                total_vram_mb=8192,
                used_vram_mb=4096,
                free_vram_mb=4096,
                performance_score=2.0,
            ),
            GPUDevice(
                device_id=GPU_B,
                name="Capacity GPU",
                total_vram_mb=6144,
                used_vram_mb=1024,
                free_vram_mb=5120,
                performance_score=1.0,
            ),
        ]
    )


def test_snapshot_preserves_live_resource_truth(
) -> None:
    value = inventory()

    snapshot = build_live_resource_snapshot(
        inventory=value,
        runtime_instances=[],
        ram_available_mb=32000,
    )

    assert (
        snapshot.ram_available_mb
        == 32000
    )

    assert (
        snapshot.inventory.devices[0].
        free_vram_mb
        == 4096
    )

    assert (
        snapshot.gpus[0].
        free_vram_mb
        == 4096
    )

    assert (
        snapshot.gpus[0].
        telemetry_available
        is True
    )


def test_running_resident_is_attributed_without_vram_subtraction(
) -> None:
    snapshot = build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[
            {
                "instance_id":
                    "inst_running",
                "runtime_id":
                    "llamacpp-cuda",
                "model_id":
                    "mdl_running",
                "status":
                    "running",
                "health":
                    "healthy",
                "gpu_devices": [
                    GPU_A
                ],
                "host_port":
                    8091,
            }
        ],
        ram_available_mb=32000,
    )

    gpu = snapshot.gpus[0]
    resident = snapshot.residents[0]

    assert (
        gpu.free_vram_mb
        == 4096
    )

    assert gpu.resident_instance_ids == [
        "inst_running"
    ]

    assert (
        gpu.transitional_instance_ids
        == []
    )

    assert resident.gpu_holding is True
    assert resident.transitional is False


def test_starting_resident_marks_gpu_transitional(
) -> None:
    snapshot = build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[
            {
                "instance_id":
                    "inst_starting",
                "runtime_id":
                    "llamacpp-cuda",
                "status":
                    "starting",
                "gpu_devices": [
                    GPU_B
                ],
            }
        ],
        ram_available_mb=32000,
    )

    assert snapshot.transitional_gpu_ids == [
        GPU_B
    ]

    gpu = snapshot.gpus[1]

    assert (
        gpu.resident_instance_ids
        == ["inst_starting"]
    )

    assert (
        gpu.transitional_instance_ids
        == ["inst_starting"]
    )


def test_restarting_and_stopping_hold_gpu_transitionally(
) -> None:
    snapshot = build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[
            {
                "instance_id":
                    "inst_restarting",
                "status":
                    "restarting",
                "gpu_devices": [
                    GPU_A
                ],
            },
            {
                "instance_id":
                    "inst_stopping",
                "status":
                    "stopping",
                "gpu_devices": [
                    GPU_B
                ],
            },
        ],
        ram_available_mb=None,
    )

    assert set(
        snapshot.transitional_gpu_ids
    ) == {
        GPU_A,
        GPU_B,
    }


def test_stopped_and_error_records_do_not_hold_gpu(
) -> None:
    snapshot = build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[
            {
                "instance_id":
                    "inst_stopped",
                "status":
                    "stopped",
                "gpu_devices": [
                    GPU_A
                ],
            },
            {
                "instance_id":
                    "inst_error",
                "status":
                    "error",
                "gpu_devices": [
                    GPU_B
                ],
            },
        ],
        ram_available_mb=32000,
    )

    assert (
        snapshot.transitional_gpu_ids
        == []
    )

    assert (
        snapshot.gpus[0].
        resident_instance_ids
        == []
    )

    assert (
        snapshot.gpus[1].
        resident_instance_ids
        == []
    )

    assert all(
        not resident.gpu_holding
        for resident
        in snapshot.residents
    )


def test_registry_model_id_is_read_from_metadata(
) -> None:
    snapshot = build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[
            {
                "instance_id":
                    "inst_metadata",
                "runtime_id":
                    "llamacpp-cuda",
                "status":
                    "running",
                "gpu_devices": [
                    GPU_A
                ],
                "metadata": {
                    "registry_model_id":
                        "mdl_metadata"
                },
            }
        ],
        ram_available_mb=32000,
    )

    assert (
        snapshot.residents[0].
        model_id
        == "mdl_metadata"
    )



# V2_3A2_TESTS


from types import SimpleNamespace

import pytest

from backend.launch.admission import (
    TransitionalResourceBusyError,
    build_admission_inventory,
    enforce_transitional_admission,
)
from backend.launch.models import (
    ConflictPolicy,
    ExecutionTarget,
    LaunchRequest,
)


def _starting_snapshot():
    return build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[
            {
                "instance_id":
                    "inst_starting",
                "runtime_id":
                    "llamacpp-cuda",
                "status":
                    "starting",
                "gpu_devices": [
                    GPU_A
                ],
            }
        ],
        ram_available_mb=32000,
    )


def test_auto_coexist_masks_transitional_gpu(
) -> None:
    snapshot = _starting_snapshot()

    projected = build_admission_inventory(
        snapshot=snapshot,
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
    )

    assert (
        snapshot.inventory.devices[0].
        free_vram_mb
        == 4096
    )

    assert (
        projected.devices[0].
        free_vram_mb
        == 0
    )

    assert (
        projected.devices[1].
        free_vram_mb
        == 5120
    )


def test_explicit_selection_keeps_raw_inventory_for_reuse_authority(
) -> None:
    snapshot = _starting_snapshot()

    projected = build_admission_inventory(
        snapshot=snapshot,
        request=LaunchRequest(
            model_id="mdl_test",
            gpu_device_ids=[
                GPU_A
            ],
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
    )

    assert (
        projected.devices[0].
        free_vram_mb
        == 4096
    )


def test_explicit_new_placement_on_transitional_gpu_is_deferred(
) -> None:
    snapshot = _starting_snapshot()

    request = LaunchRequest(
        model_id="mdl_test",
        gpu_device_ids=[
            GPU_A
        ],
        conflict_policy=(
            ConflictPolicy.COEXIST
        ),
    )

    with pytest.raises(
        TransitionalResourceBusyError
    ) as caught:
        enforce_transitional_admission(
            snapshot=snapshot,
            request=request,
            selected_gpu_ids=[
                GPU_A
            ],
            reusable_instance_id=None,
            execution_mode="single_gpu",
        )

    assert caught.value.gpu_ids == [
        GPU_A
    ]

    assert (
        caught.value.instance_ids
        == ["inst_starting"]
    )

    assert (
        caught.value.as_detail()["code"]
        == "transitional_resource_busy"
    )


def test_active_reuse_is_allowed_through_transition(
) -> None:
    snapshot = _starting_snapshot()

    enforce_transitional_admission(
        snapshot=snapshot,
        request=LaunchRequest(
            model_id="mdl_test",
            gpu_device_ids=[
                GPU_A
            ],
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        selected_gpu_ids=[
            GPU_A
        ],
        reusable_instance_id=(
            "inst_starting"
        ),
        execution_mode="single_gpu",
    )


def test_auto_cpu_fallback_during_transition_is_deferred(
) -> None:
    snapshot = _starting_snapshot()

    with pytest.raises(
        TransitionalResourceBusyError
    ):
        enforce_transitional_admission(
            snapshot=snapshot,
            request=LaunchRequest(
                model_id="mdl_test",
                execution_target=(
                    ExecutionTarget.AUTO
                ),
                conflict_policy=(
                    ConflictPolicy.COEXIST
                ),
            ),
            selected_gpu_ids=[],
            reusable_instance_id=None,
            execution_mode="cpu_only",
            auto_cpu_fallback_caused_by_transition=True,
        )


def test_explicit_cpu_only_ignores_gpu_transition(
) -> None:
    snapshot = _starting_snapshot()

    enforce_transitional_admission(
        snapshot=snapshot,
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.CPU_ONLY
            ),
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        selected_gpu_ids=[],
        reusable_instance_id=None,
        execution_mode="cpu_only",
    )



# V2_3A2_HARDENING_TESTS


def test_running_health_starting_is_transitional(
) -> None:
    snapshot = build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[
            {
                "instance_id":
                    "inst_loading",
                "status":
                    "running",
                "health":
                    "starting",
                "gpu_devices": [
                    GPU_A
                ],
            }
        ],
        ram_available_mb=32000,
    )

    assert snapshot.transitional_gpu_ids == [
        GPU_A
    ]

    assert (
        snapshot.gpus[0].
        transitional_instance_ids
        == ["inst_loading"]
    )


def test_cpu_fallback_not_caused_by_transition_is_allowed(
) -> None:
    snapshot = _starting_snapshot()

    enforce_transitional_admission(
        snapshot=snapshot,
        request=LaunchRequest(
            model_id="mdl_test",
            execution_target=(
                ExecutionTarget.AUTO
            ),
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        selected_gpu_ids=[],
        reusable_instance_id=None,
        execution_mode="cpu_only",
        auto_cpu_fallback_caused_by_transition=False,
    )



# V2_3A4_TESTS


from backend.launch.admission import (
    build_admission_evidence,
)


def test_admission_evidence_reports_physical_truth(
) -> None:
    snapshot = build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[
            {
                "instance_id":
                    "inst_running",
                "status":
                    "running",
                "health":
                    "healthy",
                "gpu_devices": [
                    GPU_A
                ],
            },
            {
                "instance_id":
                    "inst_loading",
                "status":
                    "starting",
                "health":
                    "starting",
                "gpu_devices": [
                    GPU_B
                ],
            },
        ],
        ram_available_mb=30000,
    )

    evidence = build_admission_evidence(
        snapshot=snapshot,
        request=LaunchRequest(
            model_id="mdl_test",
            conflict_policy=(
                ConflictPolicy.COEXIST
            ),
        ),
        selected_gpu_ids=[
            GPU_A
        ],
        reusable_instance_id=None,
    )

    # Physical telemetry remains untouched.
    assert (
        evidence.live_free_vram_mb[
            GPU_A
        ]
        == 4096
    )

    assert (
        evidence.live_free_vram_mb[
            GPU_B
        ]
        == 5120
    )

    assert (
        evidence.ram_available_mb
        == 30000
    )

    assert (
        evidence.resident_instance_ids_by_gpu[
            GPU_A
        ]
        == ["inst_running"]
    )

    assert (
        evidence.transitional_instance_ids_by_gpu[
            GPU_B
        ]
        == ["inst_loading"]
    )

    assert (
        evidence.transitional_gpu_ids
        == [GPU_B]
    )

    assert (
        evidence.selected_gpu_ids
        == [GPU_A]
    )


def test_admission_evidence_records_reuse(
) -> None:
    snapshot = build_live_resource_snapshot(
        inventory=inventory(),
        runtime_instances=[],
        ram_available_mb=32000,
    )

    evidence = build_admission_evidence(
        snapshot=snapshot,
        request=LaunchRequest(
            model_id="mdl_test"
        ),
        selected_gpu_ids=[
            GPU_A
        ],
        reusable_instance_id=(
            "inst_reused"
        ),
    )

    assert (
        evidence.reusable_instance_id
        == "inst_reused"
    )

    assert (
        evidence.conflict_policy
        == ConflictPolicy.COEXIST
    )
