from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceCreate,
    RuntimeInstanceStatus,
    RuntimeInstanceUpdate,
)

from backend.runtime_instances.service import (
    RuntimeInstanceService,
)

from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


# SCHEDULER_RESERVE_PERSISTENCE_V2_5B4A2B_TESTS


def _service(
    tmp_path,
) -> RuntimeInstanceService:
    return RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path
            / "runtime_instances.json"
        )
    )


def _legacy_record() -> dict:
    return {
        "instance_id":
            "inst_legacy000001",

        "runtime_id":
            "llamacpp-cuda",

        "model_path":
            "/models/example.gguf",

        "model_name":
            "example",

        "status":
            "stopped",

        "health":
            "unknown",

        "container_id":
            None,

        "container_name":
            "mgai-example-legacy",

        "host_port":
            8099,

        "gpu_devices": [
            "gpu-a",
        ],

        "tensor_split": [
            1.0,
        ],

        "context_size":
            8192,

        "fit_target_mb": [
            653,
        ],

        # Deliberately absent:
        # scheduler_reserve_mb

        "placement_authority":
            "runtime_fit",

        "gpu_layers":
            None,

        "offload_units":
            None,

        "image":
            None,

        "image_id":
            None,

        "planner_id":
            "smart-planner-v2",

        "created_at":
            "2026-08-15T10:00:00+00:00",

        "updated_at":
            "2026-08-15T10:00:00+00:00",

        "started_at":
            None,

        "stopped_at":
            None,

        "error":
            None,

        "metadata": {
            "execution_mode":
                "single_gpu",
        },
    }


def test_create_model_defaults_neutral_reserve_empty(
) -> None:
    value = RuntimeInstanceCreate(
        runtime_id="llamacpp-cuda",
        model_path="/models/test.gguf",
    )

    assert (
        value.scheduler_reserve_mb
        == []
    )


def test_create_model_rejects_negative_neutral_reserve(
) -> None:
    with pytest.raises(
        ValidationError,
        match="scheduler_reserve_mb",
    ):
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            scheduler_reserve_mb=[
                640,
                -1,
            ],
        )


def test_persisted_model_rejects_negative_neutral_reserve(
) -> None:
    payload = _legacy_record()

    payload[
        "scheduler_reserve_mb"
    ] = [
        -1,
    ]

    with pytest.raises(
        ValidationError,
        match="scheduler_reserve_mb",
    ):
        RuntimeInstance.model_validate(
            payload
        )


def test_service_copies_neutral_reserve_into_instance(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    created = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            gpu_devices=[
                "gpu-a",
            ],
            tensor_split=[
                1.0,
            ],
            fit_target_mb=[
                640,
            ],
            scheduler_reserve_mb=[
                640,
            ],
        )
    )

    assert (
        created.scheduler_reserve_mb
        == [
            640,
        ]
    )

    assert (
        created.fit_target_mb
        == [
            640,
        ]
    )


def test_store_round_trip_preserves_neutral_reserve(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    created = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            gpu_devices=[
                "gpu-a",
                "gpu-b",
            ],
            tensor_split=[
                0.6,
                0.4,
            ],
            fit_target_mb=[
                653,
                512,
            ],
            scheduler_reserve_mb=[
                653,
                512,
            ],
        )
    )

    reloaded = service.require_instance(
        created.instance_id
    )

    assert (
        reloaded.scheduler_reserve_mb
        == [
            653,
            512,
        ]
    )

    assert (
        reloaded.fit_target_mb
        == [
            653,
            512,
        ]
    )


def test_legacy_record_without_neutral_reserve_loads_empty(
    tmp_path,
) -> None:
    path = (
        tmp_path
        / "runtime_instances.json"
    )

    path.write_text(
        json.dumps(
            [
                _legacy_record(),
            ]
        ),
        encoding="utf-8",
    )

    loaded = RuntimeInstanceStore(
        path
    ).list_instances()

    assert len(
        loaded
    ) == 1

    instance = loaded[
        0
    ]

    assert (
        instance.scheduler_reserve_mb
        == []
    )

    assert (
        instance.fit_target_mb
        == [
            653,
        ]
    )


def test_legacy_record_save_adds_empty_neutral_field_without_migration(
    tmp_path,
) -> None:
    path = (
        tmp_path
        / "runtime_instances.json"
    )

    path.write_text(
        json.dumps(
            [
                _legacy_record(),
            ]
        ),
        encoding="utf-8",
    )

    store = RuntimeInstanceStore(
        path
    )

    instance = store.list_instances()[
        0
    ]

    store.save_instance(
        instance
    )

    payload = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    assert payload[
        0
    ][
        "scheduler_reserve_mb"
    ] == []

    assert payload[
        0
    ][
        "fit_target_mb"
    ] == [
        653,
    ]


def test_lifecycle_style_update_preserves_neutral_reserve(
    tmp_path,
) -> None:
    service = _service(
        tmp_path
    )

    created = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            gpu_devices=[
                "gpu-a",
            ],
            scheduler_reserve_mb=[
                640,
            ],
        )
    )

    updated = service.update_instance(
        created.instance_id,
        RuntimeInstanceUpdate(
            status=(
                RuntimeInstanceStatus.STOPPED
            ),
        ),
    )

    assert (
        updated.scheduler_reserve_mb
        == [
            640,
        ]
    )


def test_scheduler_reserve_is_not_runtime_instance_update_state(
) -> None:
    assert (
        "scheduler_reserve_mb"
        not in RuntimeInstanceUpdate.model_fields
    )


def test_cpu_empty_neutral_reserve_is_valid(
) -> None:
    value = RuntimeInstanceCreate(
        runtime_id="llamacpp-cpu",
        model_path="/models/test.gguf",
        scheduler_reserve_mb=[],
    )

    assert (
        value.scheduler_reserve_mb
        == []
    )


def test_schema_exposes_additive_optional_neutral_reserve(
) -> None:
    create_schema = (
        RuntimeInstanceCreate
        .model_json_schema()
    )

    instance_schema = (
        RuntimeInstance
        .model_json_schema()
    )

    create_properties = (
        create_schema[
            "properties"
        ]
    )

    instance_properties = (
        instance_schema[
            "properties"
        ]
    )

    assert (
        "scheduler_reserve_mb"
        in create_properties
    )

    assert (
        "scheduler_reserve_mb"
        in instance_properties
    )

    assert (
        "scheduler_reserve_mb"
        not in create_schema.get(
            "required",
            [],
        )
    )

    assert (
        create_properties[
            "scheduler_reserve_mb"
        ][
            "type"
        ]
        == "array"
    )


def test_execution_builder_remains_unwired_while_active_reuse_uses_reserve_authority(
) -> None:
    import ast

    root = Path(
        "."
    )

    builder_source = (
        root
        / "backend/runtime_instances/llamacpp.py"
    ).read_text(
        encoding="utf-8"
    )

    planner_source = (
        root
        / "backend/launch/planner.py"
    ).read_text(
        encoding="utf-8"
    )

    # Builder consumption remains unchanged. Verify executable
    # string literals rather than comment text.
    builder_tree = ast.parse(
        builder_source
    )

    builder_strings = {
        node.value
        for node in ast.walk(
            builder_tree
        )
        if (
            isinstance(
                node,
                ast.Constant,
            )
            and isinstance(
                node.value,
                str,
            )
        )
    }

    assert (
        "scheduler_reserve_mb"
        not in builder_strings
    )

    # B4A3B intentionally supersedes the old B4A2B boundary:
    # active-serving reserve reconstruction now delegates to
    # the frozen runtime-neutral B4A3A authority.
    planner_tree = ast.parse(
        planner_source
    )

    planner = next(
        node
        for node in planner_tree.body
        if (
            isinstance(
                node,
                ast.ClassDef,
            )
            and node.name
            == "RegistryLaunchPlanner"
        )
    )

    reuse = next(
        node
        for node in planner.body
        if (
            isinstance(
                node,
                ast.FunctionDef,
            )
            and node.name
            == "_plan_from_active_reuse"
        )
    )

    reserve_calls = [
        node
        for node in ast.walk(
            reuse
        )
        if (
            isinstance(
                node,
                ast.Call,
            )
            and isinstance(
                node.func,
                ast.Name,
            )
            and node.func.id
            == "derive_active_reuse_reserve"
        )
    ]

    assert len(
        reserve_calls
    ) == 1

    keyword_names = {
        keyword.arg
        for keyword
        in reserve_calls[0].keywords
        if keyword.arg is not None
    }

    assert (
        "scheduler_reserve_mb"
        in keyword_names
    )

    assert (
        "fit_target_mb"
        in keyword_names
    )

    reuse_names = {
        node.id
        for node in ast.walk(
            reuse
        )
        if isinstance(
            node,
            ast.Name,
        )
    }

    assert (
        "fit_target_raw"
        not in reuse_names
    )

    assert (
        "persisted_reserves"
        in reuse_names
    )
