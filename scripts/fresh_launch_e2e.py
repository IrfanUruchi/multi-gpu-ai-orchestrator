from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


BASE_URL = os.getenv(
    "MGAI_BASE_URL",
    "http://127.0.0.1:8000",
).rstrip("/")

TARGET_TIMEOUT = int(
    os.getenv(
        "MGAI_E2E_MODEL_TIMEOUT_SECONDS",
        "240",
    )
)

POLL_INTERVAL = 3.0


class E2EError(RuntimeError):
    pass


def section(title: str) -> None:
    print()
    print("━" * 52)
    print(title)
    print("━" * 52)


def request_json(
    method: str,
    path: str,
    payload: dict[str, Any] | None = None,
    *,
    timeout: int = 180,
    allowed_statuses: set[int] | None = None,
) -> Any:
    url = f"{BASE_URL}{path}"

    body = None

    headers = {
        "Accept": "application/json",
    }

    if payload is not None:
        body = json.dumps(payload).encode(
            "utf-8"
        )

        headers["Content-Type"] = (
            "application/json"
        )

    request = Request(
        url,
        data=body,
        headers=headers,
        method=method,
    )

    try:
        with urlopen(
            request,
            timeout=timeout,
        ) as response:
            raw = response.read()

            if not raw:
                return {}

            return json.loads(
                raw.decode("utf-8")
            )

    except HTTPError as error:
        raw = error.read().decode(
            "utf-8",
            errors="replace",
        )

        if (
            allowed_statuses
            and error.code in allowed_statuses
        ):
            if not raw:
                return {}

            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                return {
                    "status_code": error.code,
                    "body": raw,
                }

        raise E2EError(
            f"{method} {path} returned "
            f"{error.code}:\n{raw[:4000]}"
        ) from error

    except URLError as error:
        raise E2EError(
            f"Could not reach {url}: {error}"
        ) from error


def normalize_list(
    payload: Any,
    keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    if isinstance(payload, list):
        return [
            item
            for item in payload
            if isinstance(item, dict)
        ]

    if isinstance(payload, dict):
        for key in keys:
            value = payload.get(key)

            if isinstance(value, list):
                return [
                    item
                    for item in value
                    if isinstance(item, dict)
                ]

    return []


def registry_models(
) -> list[dict[str, Any]]:
    payload = request_json(
        "GET",
        "/api/v1/models",
    )

    return normalize_list(
        payload,
        (
            "models",
            "items",
            "data",
        ),
    )


def runtime_instances(
) -> list[dict[str, Any]]:
    payload = request_json(
        "GET",
        "/api/v1/runtime-instances",
    )

    return normalize_list(
        payload,
        (
            "instances",
            "runtime_instances",
            "items",
            "data",
        ),
    )


def instance_id(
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


def instance_status(
    instance: dict[str, Any],
) -> str:
    status = instance.get("status")

    if isinstance(status, str):
        return status.lower()

    return "unknown"


def instance_health(
    instance: dict[str, Any],
) -> str:
    health = instance.get("health")

    if isinstance(health, str):
        return health.lower()

    return "unknown"


def model_matches_instance(
    model: dict[str, Any],
    instance: dict[str, Any],
) -> bool:
    serialized = json.dumps(
        instance,
        sort_keys=True,
    ).lower()

    candidates = (
        model.get("model_id"),
        model.get("file_name"),
        model.get("path"),
        model.get("runtime_model_path"),
    )

    return any(
        isinstance(candidate, str)
        and candidate
        and candidate.lower() in serialized
        for candidate in candidates
    )


def find_model(
    models: list[dict[str, Any]],
    *,
    file_fragment: str,
) -> dict[str, Any]:
    fragment = file_fragment.lower()

    for model in models:
        if model.get("status") != "available":
            continue

        searchable = " ".join(
            str(
                model.get(key, "")
            )
            for key in (
                "name",
                "file_name",
                "path",
            )
        ).lower()

        if fragment in searchable:
            return model

    raise E2EError(
        f"Could not find an available model "
        f"matching '{file_fragment}'."
    )


def get_instance(
    target_instance_id: str,
) -> dict[str, Any]:
    payload = request_json(
        "GET",
        (
            "/api/v1/runtime-instances/"
            f"{target_instance_id}"
        ),
    )

    if not isinstance(payload, dict):
        raise E2EError(
            "Runtime instance response is invalid."
        )

    for key in (
        "instance",
        "runtime_instance",
        "data",
    ):
        nested = payload.get(key)

        if isinstance(nested, dict):
            return nested

    return payload


def reconcile() -> None:
    request_json(
        "POST",
        "/api/v1/runtime-reconciliation/run",
        {},
    )


def direct_health(
    port: int,
) -> bool:
    try:
        with urlopen(
            f"http://127.0.0.1:{port}/health",
            timeout=5,
        ) as response:
            payload = json.loads(
                response.read().decode(
                    "utf-8"
                )
            )

        return (
            payload.get("status")
            == "ok"
        )

    except Exception:
        return False


def wait_healthy(
    target_instance_id: str,
    host_port: int,
    *,
    timeout: int = TARGET_TIMEOUT,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_instance: dict[str, Any] = {}

    while time.monotonic() < deadline:
        try:
            last_instance = get_instance(
                target_instance_id
            )

            status = instance_status(
                last_instance
            )

            health = instance_health(
                last_instance
            )

            if (
                status == "error"
                or health == "unhealthy"
            ):
                container_reference = (
                    last_instance.get(
                        "container_name"
                    )
                    or last_instance.get(
                        "container_id"
                    )
                )

                logs = ""

                if isinstance(
                    container_reference,
                    str,
                ):
                    result = subprocess.run(
                        [
                            "docker",
                            "logs",
                            "--tail",
                            "200",
                            container_reference,
                        ],
                        capture_output=True,
                        text=True,
                        check=False,
                    )

                    logs = (
                        result.stdout
                        + result.stderr
                    ).strip()

                raise E2EError(
                    "Managed model entered an "
                    "error state.\n\n"
                    "Instance:\n"
                    + json.dumps(
                        last_instance,
                        indent=2,
                    )
                    + "\n\nContainer logs:\n"
                    + (
                        logs
                        or "<no logs available>"
                    )
                )

            if direct_health(host_port):
                try:
                    reconcile()
                except Exception:
                    pass

                last_instance = get_instance(
                    target_instance_id
                )

                if (
                    instance_status(
                        last_instance
                    )
                    == "running"
                    and instance_health(
                        last_instance
                    )
                    == "healthy"
                ):
                    return last_instance

            print(
                "   waiting:",
                target_instance_id,
                "| status:",
                status,
                "| health:",
                health,
            )

        except Exception as error:
            print(
                "   waiting:",
                str(error)[:200],
            )

        time.sleep(POLL_INTERVAL)

    raise E2EError(
        "Instance did not become healthy "
        f"within {timeout} seconds.\n"
        f"Last state: "
        f"{json.dumps(last_instance, indent=2)}"
    )


def wait_stopped(
    target_instance_id: str,
    *,
    timeout: int = 90,
) -> dict[str, Any]:
    deadline = time.monotonic() + timeout
    last_instance: dict[str, Any] = {}

    while time.monotonic() < deadline:
        last_instance = get_instance(
            target_instance_id
        )

        if instance_status(
            last_instance
        ) == "stopped":
            return last_instance

        time.sleep(2)

    raise E2EError(
        "Instance did not stop.\n"
        + json.dumps(
            last_instance,
            indent=2,
        )
    )


def stop_instance(
    target_instance_id: str,
) -> None:
    request_json(
        "POST",
        (
            "/api/v1/runtime-instances/"
            f"{target_instance_id}/stop"
        ),
        {},
    )


def start_instance(
    target_instance_id: str,
    model_directory: str,
) -> Any:
    return request_json(
        "POST",
        (
            "/api/v1/runtime-instances/"
            f"{target_instance_id}/start"
        ),
        {
            "host_models_directory": (
                model_directory
            )
        },
    )


def restart_instance(
    target_instance_id: str,
    model_directory: str,
) -> Any:
    return request_json(
        "POST",
        (
            "/api/v1/runtime-instances/"
            f"{target_instance_id}/restart"
        ),
        {
            "host_models_directory": (
                model_directory
            )
        },
    )


def launch_model(
    model: dict[str, Any],
    *,
    goal: str,
    conflict_policy: str,
) -> dict[str, Any]:
    payload = request_json(
        "POST",
        "/api/v1/launch",
        {
            "model_id": model["model_id"],
            "goal": goal,
            "conflict_policy": (
                conflict_policy
            ),
        },
        timeout=180,
    )

    if not isinstance(payload, dict):
        raise E2EError(
            "Launch response is invalid."
        )

    return payload


def create_plan(
    model: dict[str, Any],
    *,
    goal: str,
    conflict_policy: str,
) -> dict[str, Any]:
    payload = request_json(
        "POST",
        "/api/v1/launch/plan",
        {
            "model_id": model["model_id"],
            "goal": goal,
            "conflict_policy": (
                conflict_policy
            ),
        },
    )

    if not isinstance(payload, dict):
        raise E2EError(
            "Planner response is invalid."
        )

    return payload


def wait_gateway_model(
    target_instance_id: str,
    *,
    timeout: int = 90,
) -> str:
    deadline = time.monotonic() + timeout

    while time.monotonic() < deadline:
        payload = request_json(
            "GET",
            "/v1/models",
        )

        models = normalize_list(
            payload,
            ("data", "models"),
        )

        for model in models:
            mgai = model.get("mgai")

            if not isinstance(mgai, dict):
                continue

            if (
                mgai.get("instance_id")
                == target_instance_id
                and mgai.get("health")
                == "healthy"
            ):
                model_id_value = model.get("id")

                if isinstance(
                    model_id_value,
                    str,
                ):
                    return model_id_value

        time.sleep(2)

    raise E2EError(
        "Healthy model never appeared in "
        "the compatibility gateway."
    )


def run_chat_completion(
    gateway_model_id: str,
) -> str:
    payload = request_json(
        "POST",
        "/v1/chat/completions",
        {
            "model": gateway_model_id,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Reply with exactly: "
                        "fresh launch works"
                    ),
                }
            ],
            "temperature": 0,
            "max_tokens": 32,
            "stream": False,
        },
        timeout=180,
    )

    if not isinstance(payload, dict):
        raise E2EError(
            "Completion response is invalid."
        )

    choices = payload.get("choices")

    if not isinstance(choices, list) or not choices:
        raise E2EError(
            "Completion response has no choices:\n"
            + json.dumps(
                payload,
                indent=2,
            )
        )

    choice = choices[0]

    if not isinstance(choice, dict):
        raise E2EError(
            "Completion choice is invalid."
        )

    text = choice.get("text")

    if not isinstance(text, str):
        message = choice.get("message")

        if isinstance(message, dict):
            content = message.get("content")

            if isinstance(content, str):
                text = content

    if not isinstance(text, str) or not text.strip():
        raise E2EError(
            "Inference returned empty output:\n"
            + json.dumps(
                payload,
                indent=2,
            )
        )

    return text.strip()


def container_restart_policy(
    container_name: str,
) -> str:
    result = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            "{{.HostConfig.RestartPolicy.Name}}",
            container_name,
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        return "unknown"

    return result.stdout.strip()


def harden_restart_policy(
    container_name: str,
) -> str:
    policy = container_restart_policy(
        container_name
    )

    if policy == "unless-stopped":
        return policy

    result = subprocess.run(
        [
            "docker",
            "update",
            "--restart",
            "unless-stopped",
            container_name,
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    if result.returncode != 0:
        raise E2EError(
            "Could not apply restart policy:\n"
            + result.stderr
        )

    return container_restart_policy(
        container_name
    )


def remove_runtime_instance(
    target_instance_id: str,
) -> None:
    try:
        instance = get_instance(
            target_instance_id
        )

        if instance_status(instance) != "stopped":
            stop_instance(
                target_instance_id
            )

            wait_stopped(
                target_instance_id
            )

    except Exception as error:
        print(
            "   cleanup stop warning:",
            str(error)[:300],
        )

    request_json(
        "DELETE",
        (
            "/api/v1/runtime-instances/"
            f"{target_instance_id}/container"
        ),
        allowed_statuses={404},
    )

    request_json(
        "DELETE",
        (
            "/api/v1/runtime-instances/"
            f"{target_instance_id}"
        ),
        allowed_statuses={404},
    )


def restore_model(
    model: dict[str, Any],
) -> dict[str, Any]:
    response = launch_model(
        model,
        goal="balanced",
        conflict_policy="fail",
    )

    instance = response.get("instance")

    if not isinstance(instance, dict):
        raise E2EError(
            "Restore response has no instance."
        )

    restored_id = instance_id(instance)

    host_port = instance.get("host_port")

    if not isinstance(restored_id, str):
        raise E2EError(
            "Restored instance has no ID."
        )

    if not isinstance(host_port, int):
        raise E2EError(
            "Restored instance has no host port."
        )

    return wait_healthy(
        restored_id,
        host_port,
    )


def main() -> int:
    section("🔎 Fresh-launch preflight")

    request_json(
        "GET",
        "/health",
    )

    models = registry_models()

    gemma = find_model(
        models,
        file_fragment="gemma-3-1b",
    )

    claude = find_model(
        models,
        file_fragment="claude2-alpaca-13b",
    )

    instances_before = runtime_instances()

    claude_instance = next(
        (
            item
            for item in instances_before
            if model_matches_instance(
                claude,
                item,
            )
        ),
        None,
    )

    claude_was_running = bool(
        claude_instance
        and instance_status(
            claude_instance
        )
        in {
            "running",
            "starting",
        }
    )

    claude_instance_id = (
        instance_id(claude_instance)
        if claude_instance
        else None
    )

    print(
        "✅ Target:",
        gemma["model_id"],
        "|",
        gemma["file_name"],
    )

    print(
        "✅ Restore model:",
        claude["model_id"],
        "|",
        claude["file_name"],
    )

    print(
        "✅ Claude initially running:",
        claude_was_running,
    )

    target_instance_id: str | None = None
    success = False

    try:
        section(
            "🧠 Verifying fresh single-GPU plan"
        )

        plan = create_plan(
            gemma,
            goal="balanced",
            conflict_policy="fail",
        )

        print(
            json.dumps(
                plan,
                indent=2,
            )
        )

        if (
            plan.get("execution_mode")
            != "single_gpu"
        ):
            raise E2EError(
                "Gemma 3 1B should select "
                "single_gpu mode."
            )

        selected_gpus = plan.get(
            "gpu_devices"
        )

        if (
            not isinstance(
                selected_gpus,
                list,
            )
            or len(selected_gpus) != 1
        ):
            raise E2EError(
                "Expected exactly one selected GPU."
            )

        if claude_was_running:
            if not claude_instance_id:
                raise E2EError(
                    "Claude instance ID is missing."
                )

            section(
                "🛑 Temporarily stopping Claude"
            )

            stop_instance(
                claude_instance_id
            )

            wait_stopped(
                claude_instance_id
            )

            print(
                "✅ Claude stopped cleanly"
            )

        section(
            "🚀 Launching Gemma from model ID"
        )

        before_ids = {
            instance_id(instance)
            for instance in runtime_instances()
        }

        launch_response = launch_model(
            gemma,
            goal="balanced",
            conflict_policy="fail",
        )

        print(
            json.dumps(
                launch_response,
                indent=2,
            )
        )

        if launch_response.get("reused") is True:
            raise E2EError(
                "Expected a new Gemma runtime, "
                "but an old instance was reused."
            )

        launched_instance = (
            launch_response.get("instance")
        )

        if not isinstance(
            launched_instance,
            dict,
        ):
            raise E2EError(
                "Launch response contains "
                "no runtime instance."
            )

        target_instance_id = instance_id(
            launched_instance
        )

        if not target_instance_id:
            raise E2EError(
                "Fresh runtime has no instance ID."
            )

        if target_instance_id in before_ids:
            raise E2EError(
                "Fresh launch reused an existing "
                "runtime record unexpectedly."
            )

        host_port = launched_instance.get(
            "host_port"
        )

        if not isinstance(host_port, int):
            host_port = (
                launch_response.get(
                    "plan",
                    {},
                ).get("host_port")
            )

        if not isinstance(host_port, int):
            raise E2EError(
                "Fresh runtime has no host port."
            )

        section(
            "⏳ Waiting for fresh model health"
        )

        healthy_instance = wait_healthy(
            target_instance_id,
            host_port,
        )

        print(
            json.dumps(
                healthy_instance,
                indent=2,
            )
        )

        container_name = (
            healthy_instance.get(
                "container_name"
            )
        )

        if not isinstance(
            container_name,
            str,
        ):
            raise E2EError(
                "Fresh runtime has no container name."
            )

        policy = harden_restart_policy(
            container_name
        )

        if policy != "unless-stopped":
            raise E2EError(
                "Fresh container restart policy "
                f"is '{policy}'."
            )

        print(
            "✅ Restart policy:",
            policy,
        )

        section(
            "🤖 Testing real gateway inference"
        )

        gateway_model_id = (
            wait_gateway_model(
                target_instance_id
            )
        )

        print(
            "✅ Gateway model:",
            gateway_model_id,
        )

        completion = run_chat_completion(
            gateway_model_id
        )

        print(
            "✅ Model output:",
            completion,
        )

        section(
            "🛑 Testing stop lifecycle"
        )

        stop_instance(
            target_instance_id
        )

        wait_stopped(
            target_instance_id
        )

        print(
            "✅ Stop lifecycle passed"
        )

        section(
            "▶️ Testing start lifecycle"
        )

        start_instance(
            target_instance_id,
            gemma["directory"],
        )

        wait_healthy(
            target_instance_id,
            host_port,
        )

        print(
            "✅ Start lifecycle passed"
        )

        section(
            "🔄 Testing restart lifecycle"
        )

        restart_instance(
            target_instance_id,
            gemma["directory"],
        )

        wait_healthy(
            target_instance_id,
            host_port,
        )

        print(
            "✅ Restart lifecycle passed"
        )

        section(
            "🧹 Removing temporary Gemma runtime"
        )

        remove_runtime_instance(
            target_instance_id
        )

        remaining_ids = {
            instance_id(instance)
            for instance in runtime_instances()
        }

        if target_instance_id in remaining_ids:
            raise E2EError(
                "Temporary runtime record "
                "still exists."
            )

        print(
            "✅ Temporary runtime fully removed"
        )

        target_instance_id = None

        if claude_was_running:
            section(
                "♻️ Restoring Claude automatically"
            )

            restored = restore_model(
                claude
            )

            restored_id = instance_id(
                restored
            )

            if (
                claude_instance_id
                and restored_id
                != claude_instance_id
            ):
                raise E2EError(
                    "Claude restoration created "
                    "a different runtime instance."
                )

            tensor_split = restored.get(
                "tensor_split"
            )

            if tensor_split != [0.6, 0.4]:
                raise E2EError(
                    "Claude restored with unexpected "
                    f"tensor split: {tensor_split}"
                )

            print(
                "✅ Claude restored:",
                restored_id,
            )

            print(
                "✅ Tensor split:",
                tensor_split,
            )

        reconcile()

        success = True

    finally:
        if target_instance_id:
            print()
            print(
                "⚠️ Emergency cleanup of "
                "temporary Gemma runtime"
            )

            try:
                remove_runtime_instance(
                    target_instance_id
                )
            except Exception as error:
                print(
                    "Cleanup warning:",
                    error,
                    file=sys.stderr,
                )

        if claude_was_running:
            try:
                current_instances = (
                    runtime_instances()
                )

                currently_healthy = any(
                    model_matches_instance(
                        claude,
                        instance,
                    )
                    and instance_status(
                        instance
                    )
                    == "running"
                    and instance_health(
                        instance
                    )
                    == "healthy"
                    for instance
                    in current_instances
                )

                if not currently_healthy:
                    print()
                    print(
                        "♻️ Emergency Claude restore"
                    )

                    restore_model(
                        claude
                    )

            except Exception as error:
                print(
                    "CRITICAL: Claude emergency "
                    f"restore failed: {error}",
                    file=sys.stderr,
                )

                if success:
                    raise

    if not success:
        raise E2EError(
            "Fresh launch E2E did not complete."
        )

    section(
        "🏆 FRESH LAUNCH E2E V1 PASSED"
    )

    print(
        "✅ Registry-only model selection"
    )
    print(
        "✅ Fresh managed-container creation"
    )
    print(
        "✅ Single-GPU automatic planning"
    )
    print(
        "✅ Real chat completion"
    )
    print(
        "✅ Stop/start/restart lifecycle"
    )
    print(
        "✅ Temporary runtime cleanup"
    )
    print(
        "✅ Claude automatic restoration"
    )

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())

    except KeyboardInterrupt:
        print(
            "\nInterrupted by user.",
            file=sys.stderr,
        )

        raise SystemExit(130)

    except Exception as error:
        print(
            "\n❌ Fresh Launch E2E failed:",
            error,
            file=sys.stderr,
        )

        raise SystemExit(1)
