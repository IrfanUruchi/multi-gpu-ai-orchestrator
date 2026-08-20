from __future__ import annotations

import os
from typing import Any

import httpx

from backend.launch.models import (
    ConflictPolicy,
    LaunchPlan,
)

from backend.runtime_selection.runtime_instance_projection import (
    derive_runtime_instance_projection,
)


class RuntimeAPIError(Exception):
    pass


class RuntimeInstanceAPI:
    def __init__(
        self,
        *,
        base_url: str | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv(
                "MGAI_INTERNAL_BASE_URL",
                "http://127.0.0.1:8000",
            )
        ).rstrip("/")

        self._openapi: dict[
            str,
            Any,
        ] | None = None

    async def list_instances(
        self,
    ) -> list[dict[str, Any]]:
        payload = await self._request_json(
            "GET",
            "/api/v1/runtime-instances",
        )

        if isinstance(payload, list):
            return [
                item
                for item in payload
                if isinstance(item, dict)
            ]

        if isinstance(payload, dict):
            for key in (
                "instances",
                "items",
                "data",
                "runtime_instances",
            ):
                value = payload.get(key)

                if isinstance(value, list):
                    return [
                        item
                        for item in value
                        if isinstance(
                            item,
                            dict,
                        )
                    ]

        return []

    async def execute_plan(
        self,
        plan: LaunchPlan,
    ) -> tuple[
        dict[str, Any],
        bool,
    ]:
        # FRESH_RUNTIME_INSTANCE_PROJECTION_V2_5B4A2C
        #
        # Reuse remains under the frozen B2A/B2B semantic
        # authority. Only a fresh execution contract is
        # projected here.
        #
        # Projection and schema safety run before conflict
        # replacement so invalid fresh geometry cannot stop a
        # healthy resident and fail only afterwards.
        projection = None

        if plan.reusable_instance_id is None:
            create_schema = await self._request_schema(
                path=(
                    "/api/v1/"
                    "runtime-instances"
                ),
                method="post",
            )

            create_properties: dict[
                str,
                Any,
            ] = {}

            if isinstance(
                create_schema,
                dict,
            ):
                observed_properties = (
                    create_schema.get(
                        "properties",
                        {},
                    )
                )

                if isinstance(
                    observed_properties,
                    dict,
                ):
                    create_properties = (
                        observed_properties
                    )

            reserve_persistence_available = (
                "scheduler_reserve_mb"
                in create_properties
            )

            scheduler_reserve_mb = [
                allocation.reserved_vram_mb
                for allocation
                in plan.selected_gpus
            ]

            projection = (
                derive_runtime_instance_projection(
                    runtime_id=plan.runtime_id,
                    gpu_devices=plan.gpu_devices,
                    scheduler_reserve_mb=(
                        scheduler_reserve_mb
                    ),
                    tensor_split=plan.tensor_split,
                    placement_authority=(
                        plan.
                        placement_authority.
                        value
                    ),
                    gpu_layers=plan.gpu_layers,
                    offload_units=(
                        plan.offload_units
                    ),
                    scheduler_reserve_persistence_available=(
                        reserve_persistence_available
                    ),
                )
            )

            if not projection.projectable_now:
                reason = "; ".join(
                    projection.reasons
                )

                raise RuntimeAPIError(
                    "Fresh runtime instance projection "
                    f"rejected [{projection.code}]: "
                    f"{reason}"
                )

            # A fresh accelerator contract must never lose its
            # runtime-neutral scheduler reserve merely because
            # an older/stale server schema filters the field.
            if (
                projection.scheduler_reserve_mb
                and not (
                    reserve_persistence_available
                )
            ):
                raise RuntimeAPIError(
                    "Runtime API create schema cannot "
                    "preserve scheduler_reserve_mb for "
                    "this accelerator launch."
                )

        if plan.conflicting_instance_ids:
            if (
                plan.conflict_policy
                == ConflictPolicy.FAIL
            ):
                raise RuntimeAPIError(
                    "Launch conflicts with active "
                    "instances: "
                    + ", ".join(
                        plan.conflicting_instance_ids
                    )
                )

            if (
                plan.conflict_policy
                == ConflictPolicy.REPLACE
            ):
                for instance_id in (
                    plan.
                    conflicting_instance_ids
                ):
                    await self.stop_instance(
                        instance_id
                    )

        if plan.reusable_instance_id:
            instance = await self.get_instance(
                plan.reusable_instance_id
            )

            status = self._status(instance)

            if status not in {
                "running",
                "starting",
                "healthy",
            }:
                instance = (
                    await self.start_instance(
                        plan.reusable_instance_id,
                        host_models_directory=(
                            plan.
                            host_models_directory
                        ),
                    )
                )

            return instance, True

        if projection is None:
            raise RuntimeAPIError(
                "Fresh runtime instance projection "
                "was not produced."
            )

        candidates: dict[str, Any] = {
            "runtime_id": plan.runtime_id,
            "backend_id": plan.runtime_id,
            "runtime": plan.runtime_id,

            "name": plan.model_name,
            "display_name": plan.model_name,
            "instance_name": plan.model_name,

            "model_id": plan.model_id,
            "registry_model_id": plan.model_id,

            "model_name": plan.model_file,
            "model_file": plan.model_file,
            "model_filename": plan.model_file,

            # model_path is consumed by llama.cpp
            # inside the managed container. The host
            # directory is separately mounted at /models.
            "model_path": plan.runtime_model_path,
            "host_model_path": plan.model_path,

            "host_models_directory": (
                plan.host_models_directory
            ),
            "model_directory": (
                plan.host_models_directory
            ),
            "models_directory": (
                plan.host_models_directory
            ),

            "runtime_model_path": (
                plan.runtime_model_path
            ),

            "host_port": plan.host_port,
            "port": plan.host_port,

            "gpu_devices": list(
                projection.gpu_devices
            ),
            "device_ids": list(
                projection.gpu_devices
            ),

            "tensor_split": list(
                projection.tensor_split
            ),

            # SCHEDULER_RESERVE_PERSISTENCE_V2_5B4A2C
            #
            # Runtime-neutral scheduler safety intent.
            #
            # CPU carries no accelerator reserve, so None
            # preserves its old request payload shape.
            "scheduler_reserve_mb": (
                list(
                    projection.
                    scheduler_reserve_mb
                )
                if (
                    projection.
                    scheduler_reserve_mb
                )
                else None
            ),

            # Backend-specific current execution transport.
            #
            # CUDA remains byte-equivalent to the old direct
            # selected_gpus reserve mapping.
            #
            # CPU and initial Vulkan carry an empty list.
            "fit_target_mb": list(
                projection.fit_target_mb
            ),

            # AUTOCALIBRATION_V2_2B1
            "placement_authority": (
                projection.
                placement_authority
            ),
            "gpu_layers": (
                projection.gpu_layers
            ),

            # OFFLOAD_GEOMETRY_V2_2E2
            "offload_units": (
                projection.offload_units
            ),

            "planner_id": plan.planner_id,

            "context_length": (
                plan.context_length
            ),
            "context_size": (
                plan.context_length
            ),

            "execution_mode": (
                plan.execution_mode.value
            ),
            "mode": (
                plan.execution_mode.value
            ),

            # Deliberately do not forward plan.runtime_args
            # as arbitrary executable arguments. Runtime execution
            # uses typed fields such as context_size, gpu_devices,
            # tensor_split, and fit_target_mb.

            "restart_policy": (
                "unless-stopped"
            ),

            "metadata": {
                "registry_model_id": (
                    plan.model_id
                ),
                "planner_id": (
                    plan.planner_id
                ),
                "goal": plan.goal.value,
                "gpu_mode": (
                    plan.requested_gpu_mode.value
                ),
                "execution_mode": (
                    plan.execution_mode.value
                ),
            },
        }

        create_payload = (
            await self._filtered_payload(
                path=(
                    "/api/v1/"
                    "runtime-instances"
                ),
                method="post",
                candidates=candidates,
            )
        )

        created = await self._request_json(
            "POST",
            "/api/v1/runtime-instances",
            json=create_payload,
        )

        instance = self._instance_object(
            created
        )

        instance_id = self._instance_id(
            instance
        )

        if instance_id is None:
            raise RuntimeAPIError(
                "Runtime instance creation did "
                "not return an instance ID."
            )

        status = self._status(instance)

        if status not in {
            "running",
            "starting",
            "healthy",
        }:
            instance = await self.start_instance(
                instance_id,
                host_models_directory=(
                    plan.host_models_directory
                ),
            )

        return instance, False

    async def get_instance(
        self,
        instance_id: str,
    ) -> dict[str, Any]:
        payload = await self._request_json(
            "GET",
            (
                "/api/v1/runtime-instances/"
                f"{instance_id}"
            ),
        )

        return self._instance_object(
            payload
        )

    async def start_instance(
        self,
        instance_id: str,
        *,
        host_models_directory: str,
    ) -> dict[str, Any]:
        path = (
            "/api/v1/runtime-instances/"
            f"{instance_id}/start"
        )

        candidates = {
            "host_models_directory": (
                host_models_directory
            ),
            "model_directory": (
                host_models_directory
            ),
            "models_directory": (
                host_models_directory
            ),
            "wait_for_health": False,
            "force": False,
        }

        payload = await self._filtered_payload(
            path=(
                "/api/v1/runtime-instances/"
                "{instance_id}/start"
            ),
            method="post",
            candidates=candidates,
        )

        result = await self._request_json(
            "POST",
            path,
            json=payload,
        )

        if result:
            return self._instance_object(
                result
            )

        return await self.get_instance(
            instance_id
        )

    async def stop_instance(
        self,
        instance_id: str,
    ) -> None:
        schema_path = (
            "/api/v1/runtime-instances/"
            "{instance_id}/stop"
        )

        payload = await self._filtered_payload(
            path=schema_path,
            method="post",
            candidates={
                "force": False,
            },
        )

        await self._request_json(
            "POST",
            (
                "/api/v1/runtime-instances/"
                f"{instance_id}/stop"
            ),
            json=payload,
        )

    async def remove_instance_container(
        self,
        instance_id: str,
    ) -> dict[str, Any]:
        payload = await self._request_json(
            "DELETE",
            (
                "/api/v1/runtime-instances/"
                f"{instance_id}/container"
            ),
        )

        return self._instance_object(
            payload
        )

    async def delete_instance(
        self,
        instance_id: str,
    ) -> dict[str, Any]:
        payload = await self._request_json(
            "DELETE",
            (
                "/api/v1/runtime-instances/"
                f"{instance_id}"
            ),
        )

        return self._instance_object(
            payload
        )

    async def _filtered_payload(
        self,
        *,
        path: str,
        method: str,
        candidates: dict[str, Any],
    ) -> dict[str, Any] | None:
        schema = await self._request_schema(
            path=path,
            method=method,
        )

        if schema is None:
            return None

        properties = schema.get(
            "properties",
            {},
        )

        required = set(
            schema.get(
                "required",
                [],
            )
        )

        if not isinstance(
            properties,
            dict,
        ):
            properties = {}

        if not properties:
            return {
                key: value
                for key, value
                in candidates.items()
                if value is not None
            }

        payload = {
            key: value
            for key, value
            in candidates.items()
            if (
                key in properties
                and value is not None
            )
        }

        missing = sorted(
            field
            for field in required
            if field not in payload
        )

        if missing:
            raise RuntimeAPIError(
                f"Runtime API schema for "
                f"{method.upper()} {path} "
                "requires unmapped fields: "
                + ", ".join(missing)
            )

        return payload

    async def _request_schema(
        self,
        *,
        path: str,
        method: str,
    ) -> dict[str, Any] | None:
        spec = await self._openapi_spec()

        operation = (
            spec.get("paths", {})
            .get(path, {})
            .get(method.lower())
        )

        if not isinstance(operation, dict):
            return None

        request_body = operation.get(
            "requestBody"
        )

        if not isinstance(
            request_body,
            dict,
        ):
            return None

        content = request_body.get(
            "content",
            {},
        )

        media = (
            content.get(
                "application/json"
            )
            or content.get(
                "application/*+json"
            )
        )

        if not isinstance(media, dict):
            return None

        schema = media.get("schema")

        if not isinstance(schema, dict):
            return None

        return self._resolve_schema(
            schema,
            spec,
        )

    async def _openapi_spec(
        self,
    ) -> dict[str, Any]:
        if self._openapi is None:
            payload = await self._request_json(
                "GET",
                "/openapi.json",
            )

            if not isinstance(
                payload,
                dict,
            ):
                raise RuntimeAPIError(
                    "OpenAPI response is invalid."
                )

            self._openapi = payload

        return self._openapi

    def _resolve_schema(
        self,
        schema: dict[str, Any],
        spec: dict[str, Any],
    ) -> dict[str, Any]:
        if "$ref" in schema:
            reference = schema["$ref"]

            if not isinstance(
                reference,
                str,
            ):
                return schema

            current: Any = spec

            for part in reference.lstrip(
                "#/"
            ).split("/"):
                if not isinstance(
                    current,
                    dict,
                ):
                    return schema

                current = current.get(part)

            if isinstance(current, dict):
                return self._resolve_schema(
                    current,
                    spec,
                )

            return schema

        all_of = schema.get("allOf")

        if isinstance(all_of, list):
            properties: dict[str, Any] = {}
            required: list[str] = []

            for part in all_of:
                if not isinstance(
                    part,
                    dict,
                ):
                    continue

                resolved = self._resolve_schema(
                    part,
                    spec,
                )

                child_properties = (
                    resolved.get(
                        "properties",
                        {},
                    )
                )

                if isinstance(
                    child_properties,
                    dict,
                ):
                    properties.update(
                        child_properties
                    )

                child_required = resolved.get(
                    "required",
                    [],
                )

                if isinstance(
                    child_required,
                    list,
                ):
                    required.extend(
                        str(item)
                        for item
                        in child_required
                    )

            return {
                "type": "object",
                "properties": properties,
                "required": sorted(
                    set(required)
                ),
            }

        return schema

    async def _request_json(
        self,
        method: str,
        path: str,
        *,
        json: dict[str, Any] | None = None,
    ) -> Any:
        timeout = httpx.Timeout(
            connect=10,
            read=180,
            write=30,
            pool=10,
        )

        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=timeout,
        ) as client:
            response = await client.request(
                method,
                path,
                json=json,
            )

        if response.status_code >= 400:
            raise RuntimeAPIError(
                f"{method} {path} returned "
                f"{response.status_code}: "
                f"{response.text[:2000]}"
            )

        if response.status_code == 204:
            return {}

        if not response.content:
            return {}

        try:
            return response.json()

        except ValueError as error:
            raise RuntimeAPIError(
                f"{method} {path} returned "
                "non-JSON content."
            ) from error

    @staticmethod
    def _instance_object(
        payload: Any,
    ) -> dict[str, Any]:
        if isinstance(payload, dict):
            for key in (
                "instance",
                "runtime_instance",
                "data",
            ):
                nested = payload.get(key)

                if isinstance(nested, dict):
                    return nested

            return payload

        raise RuntimeAPIError(
            "Runtime API did not return "
            "an instance object."
        )

    @staticmethod
    def _instance_id(
        instance: dict[str, Any],
    ) -> str | None:
        for key in (
            "instance_id",
            "id",
            "runtime_instance_id",
        ):
            value = instance.get(key)

            if isinstance(value, str):
                return value

        return None

    @staticmethod
    def _status(
        instance: dict[str, Any],
    ) -> str:
        for key in (
            "status",
            "state",
            "health",
        ):
            value = instance.get(key)

            if isinstance(value, str):
                return value.lower()

        return "unknown"
