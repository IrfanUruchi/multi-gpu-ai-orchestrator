from __future__ import annotations

import asyncio
from functools import wraps

from copy import deepcopy
from types import SimpleNamespace
from typing import Any

import pytest

from backend.launch.models import (
    ConflictPolicy,
)

from backend.launch.runtime_api import (
    RuntimeAPIError,
    RuntimeInstanceAPI,
)

from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
)

from backend.runtime_selection.activation_capability import (
    derive_runtime_activation_capability,
)

from backend.runtime_selection.runtime_instance_projection import (
    derive_runtime_instance_projection,
)


# B4A2C_STDLIB_ASYNC_TEST_WRAPPER
#
# This repository intentionally does not require an async
# pytest plugin. Keep async production calls testable using
# only the Python standard library.
def _run_async_test(
    function,
):
    @wraps(
        function
    )
    def wrapper(
        *args,
        **kwargs,
    ):
        return asyncio.run(
            function(
                *args,
                **kwargs,
            )
        )

    return wrapper


class RecordingRuntimeAPI(
    RuntimeInstanceAPI
):
    def __init__(
        self,
        *,
        create_schema: dict[
            str,
            Any,
        ] | None,
    ) -> None:
        super().__init__(
            base_url=(
                "http://example.invalid"
            )
        )

        self.create_schema = (
            create_schema
        )

        self.calls: list[
            tuple[
                str,
                str,
                dict[
                    str,
                    Any,
                ] | None,
            ]
        ] = []

        self.schema_calls: list[
            tuple[
                str,
                str,
            ]
        ] = []

    async def _request_schema(
        self,
        *,
        path: str,
        method: str,
    ) -> dict[str, Any] | None:
        self.schema_calls.append(
            (
                method.upper(),
                path,
            )
        )

        if (
            path
            == "/api/v1/runtime-instances"
            and method.lower()
            == "post"
        ):
            return deepcopy(
                self.create_schema
            )

        return {
            "type": "object",
            "properties": {
                "force": {
                    "type": "boolean",
                },
                "host_models_directory": {
                    "type": "string",
                },
                "wait_for_health": {
                    "type": "boolean",
                },
            },
        }

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
    ) -> Any:
        self.calls.append(
            (
                method.upper(),
                path,
                deepcopy(
                    json
                ),
            )
        )

        if (
            method.upper() == "POST"
            and path
            == "/api/v1/runtime-instances"
        ):
            return {
                "instance_id":
                    "inst_b4a2c",

                "status":
                    "running",
            }

        if (
            method.upper() == "GET"
            and path.startswith(
                "/api/v1/runtime-instances/"
            )
        ):
            instance_id = path.rsplit(
                "/",
                1,
            )[-1]

            return {
                "instance_id":
                    instance_id,

                "status":
                    "running",
            }

        return {}


def _schema(
    *,
    neutral_reserve: bool,
) -> dict[str, Any]:
    schema = (
        RuntimeInstanceCreate
        .model_json_schema()
    )

    if neutral_reserve:
        return schema

    schema = deepcopy(
        schema
    )

    schema[
        "properties"
    ].pop(
        "scheduler_reserve_mb",
        None,
    )

    return schema


def _enum(
    value: str,
) -> SimpleNamespace:
    return SimpleNamespace(
        value=value
    )


def _plan(
    *,
    runtime_id: str,
    gpu_devices: list[str],
    reserves: list[int],
    tensor_split: list[float],
    placement_authority: str = "runtime_fit",
    gpu_layers: int | None = None,
    offload_units: int | None = None,
    reusable_instance_id: str | None = None,
    conflicting_instance_ids: list[str] | None = None,
    conflict_policy: ConflictPolicy = (
        ConflictPolicy.COEXIST
    ),
) -> SimpleNamespace:
    selected_gpus = [
        SimpleNamespace(
            reserved_vram_mb=value,
        )
        for value
        in reserves
    ]

    return SimpleNamespace(
        conflicting_instance_ids=(
            list(
                conflicting_instance_ids
                or []
            )
        ),

        conflict_policy=(
            conflict_policy
        ),

        reusable_instance_id=(
            reusable_instance_id
        ),

        runtime_id=runtime_id,

        model_name="B4A2C Test",

        model_id="model-b4a2c",

        model_file="model.gguf",

        runtime_model_path=(
            "/models/model.gguf"
        ),

        model_path=(
            "/host/models/model.gguf"
        ),

        host_models_directory=(
            "/host/models"
        ),

        host_port=8099,

        gpu_devices=list(
            gpu_devices
        ),

        selected_gpus=(
            selected_gpus
        ),

        tensor_split=list(
            tensor_split
        ),

        placement_authority=(
            _enum(
                placement_authority
            )
        ),

        gpu_layers=gpu_layers,

        offload_units=(
            offload_units
        ),

        planner_id=(
            "registry-auto-v2"
        ),

        context_length=8192,

        execution_mode=(
            _enum(
                "single_gpu"
            )
        ),

        goal=_enum(
            "balanced"
        ),

        requested_gpu_mode=(
            _enum(
                "auto"
            )
        ),
    )


def _create_payload(
    api: RecordingRuntimeAPI,
) -> dict[str, Any]:
    matches = [
        payload
        for method, path, payload
        in api.calls
        if (
            method == "POST"
            and path
            == "/api/v1/runtime-instances"
        )
    ]

    assert len(
        matches
    ) == 1

    payload = matches[
        0
    ]

    assert isinstance(
        payload,
        dict,
    )

    return payload


@_run_async_test
async def test_cuda_projection_preserves_geometry_and_adds_neutral_reserve(
) -> None:
    api = RecordingRuntimeAPI(
        create_schema=_schema(
            neutral_reserve=True
        )
    )

    await api.execute_plan(
        _plan(
            runtime_id=(
                "llamacpp-cuda"
            ),
            gpu_devices=[
                "gpu-a",
                "gpu-b",
            ],
            reserves=[
                653,
                512,
            ],
            tensor_split=[
                0.6,
                0.4,
            ],
            placement_authority=(
                "mgai_explicit"
            ),
            gpu_layers=36,
            offload_units=41,
        )
    )

    payload = _create_payload(
        api
    )

    assert payload[
        "gpu_devices"
    ] == [
        "gpu-a",
        "gpu-b",
    ]

    assert payload[
        "tensor_split"
    ] == [
        0.6,
        0.4,
    ]

    assert payload[
        "scheduler_reserve_mb"
    ] == [
        653,
        512,
    ]

    assert payload[
        "fit_target_mb"
    ] == [
        653,
        512,
    ]

    assert payload[
        "placement_authority"
    ] == "mgai_explicit"

    assert payload[
        "gpu_layers"
    ] == 36

    assert payload[
        "offload_units"
    ] == 41


@_run_async_test
async def test_cpu_keeps_empty_geometry_and_does_not_require_new_schema(
) -> None:
    api = RecordingRuntimeAPI(
        create_schema=_schema(
            neutral_reserve=False
        )
    )

    await api.execute_plan(
        _plan(
            runtime_id=(
                "llamacpp-cpu"
            ),
            gpu_devices=[],
            reserves=[],
            tensor_split=[],
        )
    )

    payload = _create_payload(
        api
    )

    assert payload[
        "gpu_devices"
    ] == []

    assert payload[
        "tensor_split"
    ] == []

    assert payload[
        "fit_target_mb"
    ] == []

    assert (
        "scheduler_reserve_mb"
        not in payload
    )


@_run_async_test
async def test_vulkan_new_schema_preserves_neutral_reserve_without_cuda_target(
) -> None:
    api = RecordingRuntimeAPI(
        create_schema=_schema(
            neutral_reserve=True
        )
    )

    await api.execute_plan(
        _plan(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            gpu_devices=[
                "gpu-amd-0",
            ],
            reserves=[
                640,
            ],
            tensor_split=[
                1.0,
            ],
        )
    )

    payload = _create_payload(
        api
    )

    assert payload[
        "gpu_devices"
    ] == [
        "gpu-amd-0",
    ]

    assert payload[
        "scheduler_reserve_mb"
    ] == [
        640,
    ]

    # Empty means no CUDA fit-target safety transport is
    # requested. RuntimeInstance persistence remains [].
    assert payload[
        "fit_target_mb"
    ] == []

    assert payload[
        "placement_authority"
    ] == "runtime_fit"

    # _filtered_payload intentionally omits None-valued
    # optional fields. Runtime-fit therefore carries no
    # explicit gpu_layers key.
    assert (
        "gpu_layers"
        not in payload
    )


@_run_async_test
async def test_vulkan_stale_schema_fails_before_create(
) -> None:
    api = RecordingRuntimeAPI(
        create_schema=_schema(
            neutral_reserve=False
        )
    )

    with pytest.raises(
        RuntimeAPIError,
        match=(
            "generic_reserve_persistence_required"
        ),
    ):
        await api.execute_plan(
            _plan(
                runtime_id=(
                    "llamacpp-vulkan"
                ),
                gpu_devices=[
                    "gpu-amd-0",
                ],
                reserves=[
                    640,
                ],
                tensor_split=[
                    1.0,
                ],
            )
        )

    assert not any(
        method == "POST"
        for method, _, _
        in api.calls
    )


@_run_async_test
async def test_cuda_stale_schema_fails_before_create(
) -> None:
    api = RecordingRuntimeAPI(
        create_schema=_schema(
            neutral_reserve=False
        )
    )

    with pytest.raises(
        RuntimeAPIError,
        match="scheduler_reserve_mb",
    ):
        await api.execute_plan(
            _plan(
                runtime_id=(
                    "llamacpp-cuda"
                ),
                gpu_devices=[
                    "gpu-a",
                ],
                reserves=[
                    640,
                ],
                tensor_split=[
                    1.0,
                ],
            )
        )

    assert not any(
        method == "POST"
        for method, _, _
        in api.calls
    )


@_run_async_test
async def test_invalid_vulkan_geometry_fails_before_replace_side_effect(
) -> None:
    api = RecordingRuntimeAPI(
        create_schema=_schema(
            neutral_reserve=True
        )
    )

    with pytest.raises(
        RuntimeAPIError,
        match="vulkan_multi_gpu_unsupported",
    ):
        await api.execute_plan(
            _plan(
                runtime_id=(
                    "llamacpp-vulkan"
                ),
                gpu_devices=[
                    "gpu-a",
                    "gpu-b",
                ],
                reserves=[
                    640,
                    512,
                ],
                tensor_split=[
                    0.6,
                    0.4,
                ],
                conflicting_instance_ids=[
                    "inst-resident",
                ],
                conflict_policy=(
                    ConflictPolicy.REPLACE
                ),
            )
        )

    # Projection rejection occurs before stop/create.
    assert api.calls == []


@_run_async_test
async def test_unknown_runtime_fails_before_create(
) -> None:
    api = RecordingRuntimeAPI(
        create_schema=_schema(
            neutral_reserve=True
        )
    )

    with pytest.raises(
        RuntimeAPIError,
        match="unsupported_runtime",
    ):
        await api.execute_plan(
            _plan(
                runtime_id=(
                    "future-runtime"
                ),
                gpu_devices=[
                    "gpu-a",
                ],
                reserves=[
                    640,
                ],
                tensor_split=[
                    1.0,
                ],
            )
        )

    assert not any(
        method == "POST"
        for method, _, _
        in api.calls
    )


@_run_async_test
async def test_reusable_path_bypasses_fresh_projection_schema_gate(
) -> None:
    api = RecordingRuntimeAPI(
        create_schema=None
    )

    instance, reused = (
        await api.execute_plan(
            _plan(
                runtime_id=(
                    "llamacpp-cuda"
                ),
                gpu_devices=[
                    "gpu-a",
                ],
                reserves=[
                    640,
                ],
                tensor_split=[
                    1.0,
                ],
                reusable_instance_id=(
                    "inst-reuse"
                ),
            )
        )
    )

    assert reused is True

    assert instance[
        "instance_id"
    ] == "inst-reuse"

    assert api.schema_calls == []

    assert not any(
        method == "POST"
        for method, _, _
        in api.calls
    )


def test_vulkan_projection_requires_explicit_persistence_capability(
) -> None:
    closed = (
        derive_runtime_instance_projection(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            gpu_devices=[
                "gpu-amd-0",
            ],
            scheduler_reserve_mb=[
                640,
            ],
            tensor_split=[
                1.0,
            ],
            placement_authority=(
                "runtime_fit"
            ),
            gpu_layers=None,
            offload_units=None,
        )
    )

    ready = (
        derive_runtime_instance_projection(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            gpu_devices=[
                "gpu-amd-0",
            ],
            scheduler_reserve_mb=[
                640,
            ],
            tensor_split=[
                1.0,
            ],
            placement_authority=(
                "runtime_fit"
            ),
            gpu_layers=None,
            offload_units=None,
            scheduler_reserve_persistence_available=True,
        )
    )

    assert closed.code == (
        "generic_reserve_persistence_required"
    )

    assert not closed.projectable_now

    assert ready.code == "ready"
    assert ready.projectable_now

    assert ready.scheduler_reserve_mb == (
        640,
    )

    assert ready.fit_target_mb == ()


def test_activation_readiness_advances_after_runtime_neutral_projection(
) -> None:
    value = (
        derive_runtime_activation_capability(
            "llamacpp-vulkan"
        )
    )

    assert value.managed_start_supported

    # B4A2C originally froze this field false because the
    # generic projection still had a Vulkan-incompatible
    # reserve transport. B4A4 intentionally supersedes that
    # historical boundary after the runtime-neutral fresh and
    # active-reuse contracts were completed.
    assert value.planner_projection_supported
    assert value.production_activation_ready

    # Static execution-surface readiness must not weaken the
    # dynamic activation-time evidence requirement.
    assert value.fresh_evidence_required
