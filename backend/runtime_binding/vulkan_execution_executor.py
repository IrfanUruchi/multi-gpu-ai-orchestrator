from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

from collections.abc import Callable
from typing import Any

from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionObservation,
    VulkanMultiDeviceExecutionRequest,
)
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)


# VULKAN_REAL_INFERENCE_LIFECYCLE_EXECUTOR_V2_5C2D2A
#
# C2D2A proves only the real inference lifecycle:
#
#   exact image -> exact container geometry -> process started
#   -> real /health -> real inference -> cleanup
#
# It deliberately DOES NOT claim per-device execution activity.
#
# Therefore every C2D2A observation leaves:
#
#   active_runtime_device_names = []
#
# A later C2D2B activity observer must supply trustworthy
# per-device runtime activity before C2D1 may derive "proven".


class VulkanExecutionLifecycleError(
    RuntimeError
):
    pass


JsonObject = dict[
    str,
    Any,
]


HealthProbe = Callable[
    ...,
    JsonObject,
]


InferenceProbe = Callable[
    ...,
    JsonObject,
]


READY_HEALTH_STATES = {
    "ok",
    "ready",
    "healthy",
}


def wait_for_vulkan_inference_health(
    *,
    host_port: int,
    timeout_seconds: float = 120.0,
) -> JsonObject:
    deadline = (
        time.monotonic()
        + max(
            1.0,
            float(timeout_seconds),
        )
    )

    url = (
        f"http://127.0.0.1:"
        f"{int(host_port)}/health"
    )

    last_error = ""

    while time.monotonic() < deadline:
        try:
            request = urllib.request.Request(
                url,
                method="GET",
                headers={
                    "Accept": "application/json",
                },
            )

            with urllib.request.urlopen(
                request,
                timeout=3.0,
            ) as response:
                status_code = response.status
                body = response.read()

            if status_code != 200:
                last_error = (
                    f"HTTP {status_code}"
                )

            else:
                payload = json.loads(
                    body.decode("utf-8")
                )

                if not isinstance(
                    payload,
                    dict,
                ):
                    last_error = (
                        "health payload was not an object"
                    )

                else:
                    raw_status = payload.get(
                        "status"
                    )

                    status = (
                        str(raw_status)
                        .strip()
                        .lower()
                        if raw_status is not None
                        else None
                    )

                    if (
                        status is None
                        or status
                        in READY_HEALTH_STATES
                    ):
                        return payload

                    last_error = (
                        "health status="
                        f"{status!r}"
                    )

        except Exception as error:
            last_error = str(error)

        time.sleep(0.5)

    raise VulkanExecutionLifecycleError(
        "Vulkan inference server did not become "
        "healthy before timeout: "
        + (
            last_error
            or "unknown error"
        )
    )


def minimal_vulkan_inference(
    *,
    host_port: int,
) -> JsonObject:
    url = (
        f"http://127.0.0.1:"
        f"{int(host_port)}/completion"
    )

    payload = {
        "prompt": (
            "Reply with exactly one short word: OK"
        ),
        "n_predict": 8,
        "temperature": 0.0,
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(
            payload
        ).encode(
            "utf-8"
        ),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=30.0,
        ) as response:
            status_code = response.status
            body = response.read()

    except urllib.error.URLError as error:
        raise VulkanExecutionLifecycleError(
            "Minimal Vulkan inference request "
            f"failed: {error}"
        ) from error

    if status_code != 200:
        raise VulkanExecutionLifecycleError(
            "Minimal Vulkan inference returned "
            f"HTTP {status_code}."
        )

    try:
        decoded = json.loads(
            body.decode(
                "utf-8"
            )
        )

    except ValueError as error:
        raise VulkanExecutionLifecycleError(
            "Minimal Vulkan inference returned "
            "invalid JSON."
        ) from error

    if not isinstance(
        decoded,
        dict,
    ):
        raise VulkanExecutionLifecycleError(
            "Minimal Vulkan inference response "
            "was not an object."
        )

    content = str(
        decoded.get(
            "content"
        )
        or ""
    ).strip()

    if not content:
        raise VulkanExecutionLifecycleError(
            "Minimal Vulkan inference returned "
            "empty generated text."
        )

    return {
        "content": content,
        "response": decoded,
    }


def _verify_spec_matches_request(
    *,
    request: VulkanMultiDeviceExecutionRequest,
    spec: ManagedContainerSpec,
) -> None:
    if spec.image != request.image:
        raise ValueError(
            "C2D2A spec image does not match "
            "the frozen execution request"
        )

    if tuple(
        request.container_device_paths
    ) != spec.container_device_paths:
        raise ValueError(
            "C2D2A spec changed Vulkan "
            "device-path authority"
        )

    if tuple(
        request.command
    ) != spec.command:
        raise ValueError(
            "C2D2A spec command does not match "
            "the frozen execution request"
        )

    if spec.gpu_devices:
        raise ValueError(
            "C2D2A Vulkan execution must not use "
            "Docker NVIDIA --gpus authority"
        )


def _verify_started_container(
    *,
    request: VulkanMultiDeviceExecutionRequest,
    spec: ManagedContainerSpec,
    inspection,
) -> None:
    if inspection.error:
        raise VulkanExecutionLifecycleError(
            inspection.error
        )

    if not inspection.exists:
        raise VulkanExecutionLifecycleError(
            "C2D2A Docker container disappeared "
            "after start."
        )

    if not inspection.running:
        raise VulkanExecutionLifecycleError(
            "C2D2A Docker container did not "
            "reach running state."
        )

    if inspection.image_id != request.image_id:
        raise VulkanExecutionLifecycleError(
            "C2D2A running container image ID "
            "does not match frozen execution evidence."
        )

    raw = inspection.raw

    if not isinstance(
        raw,
        dict,
    ):
        raise VulkanExecutionLifecycleError(
            "C2D2A Docker inspection omitted "
            "raw container evidence."
        )

    config = (
        raw.get("Config")
        if isinstance(
            raw.get("Config"),
            dict,
        )
        else {}
    )

    host_config = (
        raw.get("HostConfig")
        if isinstance(
            raw.get("HostConfig"),
            dict,
        )
        else {}
    )

    if host_config.get(
        "DeviceRequests"
    ):
        raise VulkanExecutionLifecycleError(
            "C2D2A Vulkan container unexpectedly "
            "contains a Docker GPU DeviceRequest."
        )

    devices = host_config.get(
        "Devices"
    )

    if not isinstance(
        devices,
        list,
    ):
        devices = []

    observed_paths = tuple(
        str(
            device.get(
                "PathOnHost"
            )
            or ""
        )
        for device in devices
        if isinstance(
            device,
            dict,
        )
    )

    expected_paths = tuple(
        request.container_device_paths
    )

    if observed_paths != expected_paths:
        raise VulkanExecutionLifecycleError(
            "C2D2A running container device paths "
            "do not exactly match the frozen "
            "multi-device execution request."
        )

    command = config.get(
        "Cmd"
    )

    if not isinstance(
        command,
        list,
    ):
        raise VulkanExecutionLifecycleError(
            "C2D2A Docker inspection omitted "
            "the managed runtime command."
        )

    if tuple(
        str(value)
        for value in command
    ) != spec.command:
        raise VulkanExecutionLifecycleError(
            "C2D2A running container command "
            "does not match the frozen "
            "managed specification."
        )


class VulkanExecutionLifecycleExecutor:
    def __init__(
        self,
        *,
        docker_manager: (
            RuntimeInstanceDockerManager
            | None
        ) = None,
        health_probe: (
            HealthProbe
            | None
        ) = None,
        inference_probe: (
            InferenceProbe
            | None
        ) = None,
    ) -> None:
        self.docker_manager = (
            docker_manager
            or RuntimeInstanceDockerManager()
        )

        self.health_probe = (
            health_probe
            or wait_for_vulkan_inference_health
        )

        self.inference_probe = (
            inference_probe
            or minimal_vulkan_inference
        )

    def execute(
        self,
        *,
        request: VulkanMultiDeviceExecutionRequest,
        spec: ManagedContainerSpec,
    ) -> VulkanMultiDeviceExecutionObservation:
        _verify_spec_matches_request(
            request=request,
            spec=spec,
        )

        observed_image_id = (
            self.docker_manager.image_id(
                spec.image
            )
        )

        if (
            observed_image_id
            != request.image_id
        ):
            raise VulkanExecutionLifecycleError(
                "C2D2A local Docker image identity "
                "does not match the immutable "
                "execution request."
            )

        existing = (
            self.docker_manager.inspect_container(
                spec.container_name
            )
        )

        if existing.error:
            raise VulkanExecutionLifecycleError(
                existing.error
            )

        if existing.exists:
            raise VulkanExecutionLifecycleError(
                "C2D2A refuses to reuse an existing "
                "container."
            )

        created = False
        started = False

        process_started = False
        model_loaded = False
        server_ready = False
        inference_succeeded = False

        raw_parts: list[str] = []
        execution_error: Exception | None = None

        try:
            create_result = (
                self.docker_manager.create_container(
                    spec
                )
            )

            if not create_result.success:
                raise VulkanExecutionLifecycleError(
                    create_result.error
                    or (
                        "C2D2A Docker container "
                        "creation failed."
                    )
                )

            created = True

            start_result = (
                self.docker_manager.start_container(
                    spec.container_name
                )
            )

            if not start_result.success:
                raise VulkanExecutionLifecycleError(
                    start_result.error
                    or (
                        "C2D2A Docker container "
                        "start failed."
                    )
                )

            started = True

            inspection = (
                self.docker_manager.inspect_container(
                    spec.container_name
                )
            )

            _verify_started_container(
                request=request,
                spec=spec,
                inspection=inspection,
            )

            process_started = True

            health = self.health_probe(
                host_port=spec.host_port
            )

            raw_parts.append(
                "health="
                + json.dumps(
                    health,
                    sort_keys=True,
                    default=str,
                )
            )

            # A server that has reached its inference-ready
            # health endpoint has completed model initialization.
            model_loaded = True
            server_ready = True

            inference = self.inference_probe(
                host_port=spec.host_port
            )

            content = str(
                inference.get(
                    "content"
                )
                or ""
            ).strip()

            if not content:
                raise VulkanExecutionLifecycleError(
                    "C2D2A inference probe returned "
                    "no generated content."
                )

            raw_parts.append(
                "inference="
                + json.dumps(
                    inference,
                    sort_keys=True,
                    default=str,
                )
            )

            inference_succeeded = True

            logs = (
                self.docker_manager.container_logs(
                    spec.container_name,
                    tail=500,
                )
            )

            if logs.success and logs.output:
                raw_parts.append(
                    "container_logs=\n"
                    + logs.output
                )

            elif logs.error:
                raw_parts.append(
                    "container_logs_error="
                    + logs.error
                )

        except Exception as error:
            execution_error = error

            if created:
                logs = (
                    self.docker_manager.container_logs(
                        spec.container_name,
                        tail=500,
                    )
                )

                if logs.success and logs.output:
                    raw_parts.append(
                        "container_logs=\n"
                        + logs.output
                    )

                elif logs.error:
                    raw_parts.append(
                        "container_logs_error="
                        + logs.error
                    )

        finally:
            cleanup_errors: list[str] = []

            if started:
                stop_result = (
                    self.docker_manager.stop_container(
                        spec.container_name
                    )
                )

                if not stop_result.success:
                    cleanup_errors.append(
                        stop_result.error
                        or "container stop failed"
                    )

            if created:
                remove_result = (
                    self.docker_manager.remove_container(
                        spec.container_name
                    )
                )

                if not remove_result.success:
                    cleanup_errors.append(
                        remove_result.error
                        or "container removal failed"
                    )

                final_inspection = (
                    self.docker_manager.inspect_container(
                        spec.container_name
                    )
                )

                if final_inspection.error:
                    cleanup_errors.append(
                        "post-cleanup inspection: "
                        + final_inspection.error
                    )

                elif final_inspection.exists:
                    cleanup_errors.append(
                        "C2D2A container remained after cleanup"
                    )

            if cleanup_errors:
                message = (
                    "C2D2A cleanup verification failed:\n- "
                    + "\n- ".join(
                        cleanup_errors
                    )
                )

                if execution_error is not None:
                    message = (
                        str(execution_error)
                        + "\n"
                        + message
                    )

                raise VulkanExecutionLifecycleError(
                    message
                ) from execution_error

        if execution_error is not None:
            raise VulkanExecutionLifecycleError(
                "C2D2A real inference lifecycle failed: "
                + str(execution_error)
            ) from execution_error

        return VulkanMultiDeviceExecutionObservation(
            request=request,
            process_started=process_started,
            model_loaded=model_loaded,
            server_ready=server_ready,
            inference_succeeded=(
                inference_succeeded
            ),

            # C2D2A NEVER fabricates activity evidence.
            active_runtime_device_names=[],

            raw_output="\n".join(
                raw_parts
            ),
        )
