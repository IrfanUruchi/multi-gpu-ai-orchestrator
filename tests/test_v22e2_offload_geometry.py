from __future__ import annotations

import asyncio

from types import SimpleNamespace

from backend.launch.models import (
    ConflictPolicy,
    ExecutionMode,
    GPUMode,
    LaunchGoal,
    PlacementAuthority,
)
from backend.launch.runtime_api import (
    RuntimeInstanceAPI,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimeInstanceCreate,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


def test_offload_units_persist_through_runtime_store(
    tmp_path,
) -> None:
    path = (
        tmp_path
        / "runtime_instances.json"
    )

    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            path=path
        )
    )

    created = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/qwen.gguf",
            model_name="qwen.gguf",
            host_port=8123,
            gpu_devices=[
                "gpu-a",
                "gpu-b",
            ],
            tensor_split=[
                0.56,
                0.44,
            ],
            context_size=4096,
            fit_target_mb=[
                652,
                512,
            ],
            placement_authority=
                "mgai_explicit",
            gpu_layers=36,
            offload_units=41,
            planner_id=
                "registry-auto-v2",
        )
    )

    assert created.offload_units == 41

    reloaded = RuntimeInstanceStore(
        path=path
    ).get_instance(
        created.instance_id
    )

    assert reloaded is not None
    assert reloaded.offload_units == 41


def test_pre_e2_runtime_record_remains_loadable(
    tmp_path,
) -> None:
    path = (
        tmp_path
        / "runtime_instances.json"
    )

    service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            path=path
        )
    )

    created = service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/legacy.gguf",
            host_port=8124,
        )
    )

    payload = created.model_dump(
        mode="json"
    )

    payload.pop(
        "offload_units",
        None,
    )

    legacy = RuntimeInstance.model_validate(
        payload
    )

    assert legacy.offload_units is None


class CapturingRuntimeAPI(
    RuntimeInstanceAPI
):
    def __init__(self) -> None:
        super().__init__(
            base_url="http://unused"
        )

        self.create_payload = None

    async def _filtered_payload(
        self,
        *,
        path,
        method,
        candidates,
    ):
        return candidates

    async def _request_schema(
        self,
        *,
        path,
        method,
    ):
        # B4A2C_TEST_SCHEMA_COMPAT
        #
        # This historical capture double tests launch payload
        # translation, not OpenAPI transport. B4A2C now asks
        # for the create contract before fresh-launch side
        # effects, so expose the real local typed schema.
        if (
            path
            == "/api/v1/runtime-instances"
            and method.lower()
            == "post"
        ):
            from backend.runtime_instances.models import (
                RuntimeInstanceCreate,
            )

            return (
                RuntimeInstanceCreate
                .model_json_schema()
            )

        return None


    async def _request_json(
        self,
        method,
        path,
        *,
        json=None,
    ):
        if (
            method == "POST"
            and path
            == "/api/v1/runtime-instances"
        ):
            self.create_payload = json

            return {
                "instance_id":
                    "inst_e2",
                "status":
                    "starting",
            }

        raise AssertionError(
            f"Unexpected request: "
            f"{method} {path}"
        )


def test_runtime_api_forwards_offload_units(
) -> None:
    api = CapturingRuntimeAPI()

    plan = SimpleNamespace(
        conflicting_instance_ids=[],
        conflict_policy=(
            ConflictPolicy.COEXIST
        ),
        reusable_instance_id=None,

        runtime_id="llamacpp-cuda",

        model_name="Qwen",
        model_id="mdl_qwen",
        model_file="qwen.gguf",

        runtime_model_path=
            "/models/qwen.gguf",
        model_path=
            "/host/qwen.gguf",
        host_models_directory=
            "/host",

        host_port=8125,

        gpu_devices=[
            "gpu-a",
            "gpu-b",
        ],

        tensor_split=[
            0.56,
            0.44,
        ],

        selected_gpus=[
            SimpleNamespace(
                reserved_vram_mb=652
            ),
            SimpleNamespace(
                reserved_vram_mb=512
            ),
        ],

        placement_authority=(
            PlacementAuthority.
            MGAI_EXPLICIT
        ),

        gpu_layers=36,
        offload_units=41,

        planner_id=
            "registry-auto-v2",

        context_length=4096,

        execution_mode=(
            ExecutionMode.
            HYBRID_CPU_OFFLOAD
        ),

        goal=LaunchGoal.BALANCED,

        requested_gpu_mode=
            GPUMode.AUTO,
    )

    instance, reused = asyncio.run(
        api.execute_plan(
            plan
        )
    )

    assert reused is False

    assert (
        instance["instance_id"]
        == "inst_e2"
    )

    assert api.create_payload is not None

    assert (
        api.create_payload[
            "offload_units"
        ]
        == 41
    )
