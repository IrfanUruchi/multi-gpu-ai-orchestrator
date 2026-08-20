from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ContainerInspection:
    exists: bool
    container_id: str | None = None
    container_name: str | None = None
    image: str | None = None
    image_id: str | None = None
    state: str | None = None
    running: bool = False
    health: str | None = None
    exit_code: int | None = None
    error: str | None = None
    raw: dict[str, Any] | None = None


@dataclass(frozen=True)
class ContainerOperationResult:
    success: bool
    output: str = ""
    error: str | None = None


class RuntimeInstanceDockerManager:
    def __init__(
        self,
        *,
        command_timeout_seconds: float = 30.0,
    ) -> None:
        self.command_timeout_seconds = (
            command_timeout_seconds
        )

    def _run(
        self,
        command: list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=(
                timeout
                if timeout is not None
                else self.command_timeout_seconds
            ),
        )

    def inspect_container(
        self,
        container_reference: str,
    ) -> ContainerInspection:
        try:
            result = self._run(
                [
                    "docker",
                    "container",
                    "inspect",
                    container_reference,
                ]
            )
        except FileNotFoundError:
            return ContainerInspection(
                exists=False,
                error=(
                    "Docker CLI is not installed "
                    "or is not available in PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return ContainerInspection(
                exists=False,
                error=(
                    "Docker container inspection timed out."
                ),
            )
        except OSError as exc:
            return ContainerInspection(
                exists=False,
                error=str(exc),
            )

        if result.returncode != 0:
            stderr = result.stderr.strip()
            lowered = stderr.lower()

            if (
                "no such container" in lowered
                or "no such object" in lowered
            ):
                return ContainerInspection(
                    exists=False
                )

            return ContainerInspection(
                exists=False,
                error=(
                    stderr
                    or "Docker container inspection failed."
                ),
            )

        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            return ContainerInspection(
                exists=False,
                error=(
                    "Docker returned invalid container "
                    "inspection JSON."
                ),
            )

        if not isinstance(payload, list) or not payload:
            return ContainerInspection(
                exists=False,
                error=(
                    "Docker returned an empty container "
                    "inspection result."
                ),
            )

        details = payload[0]

        if not isinstance(details, dict):
            return ContainerInspection(
                exists=False,
                error=(
                    "Docker returned an unexpected "
                    "container inspection result."
                ),
            )

        state = details.get("State") or {}
        config = details.get("Config") or {}

        container_name = details.get("Name")

        if isinstance(container_name, str):
            container_name = container_name.lstrip("/")
        else:
            container_name = None

        health_block = state.get("Health") or {}
        health = health_block.get("Status")

        return ContainerInspection(
            exists=True,
            container_id=details.get("Id"),
            container_name=container_name,
            image=config.get("Image"),
            image_id=details.get("Image"),
            state=state.get("Status"),
            running=bool(state.get("Running")),
            health=(
                health
                if isinstance(health, str)
                else None
            ),
            exit_code=(
                state.get("ExitCode")
                if isinstance(
                    state.get("ExitCode"),
                    int,
                )
                else None
            ),
            raw=details,
        )

    def start_container(
        self,
        container_reference: str,
    ) -> ContainerOperationResult:
        return self._simple_operation(
            [
                "docker",
                "start",
                container_reference,
            ],
            operation_name="start",
        )

    def stop_container(
        self,
        container_reference: str,
        *,
        timeout_seconds: int = 20,
    ) -> ContainerOperationResult:
        timeout_seconds = max(
            1,
            min(timeout_seconds, 300),
        )

        return self._simple_operation(
            [
                "docker",
                "stop",
                "--time",
                str(timeout_seconds),
                container_reference,
            ],
            operation_name="stop",
            timeout=timeout_seconds + 10,
        )

    def restart_container(
        self,
        container_reference: str,
        *,
        timeout_seconds: int = 20,
    ) -> ContainerOperationResult:
        timeout_seconds = max(
            1,
            min(timeout_seconds, 300),
        )

        return self._simple_operation(
            [
                "docker",
                "restart",
                "--time",
                str(timeout_seconds),
                container_reference,
            ],
            operation_name="restart",
            timeout=timeout_seconds + 10,
        )

    def remove_container(
        self,
        container_reference: str,
    ) -> ContainerOperationResult:
        return self._simple_operation(
            [
                "docker",
                "rm",
                container_reference,
            ],
            operation_name="remove",
        )

    def container_logs(
        self,
        container_reference: str,
        *,
        tail: int = 200,
    ) -> ContainerOperationResult:
        tail = max(
            1,
            min(tail, 5000),
        )

        try:
            result = self._run(
                [
                    "docker",
                    "logs",
                    "--tail",
                    str(tail),
                    container_reference,
                ]
            )
        except FileNotFoundError:
            return ContainerOperationResult(
                success=False,
                error=(
                    "Docker CLI is not installed "
                    "or is not available in PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return ContainerOperationResult(
                success=False,
                error=(
                    "Docker log retrieval timed out."
                ),
            )
        except OSError as exc:
            return ContainerOperationResult(
                success=False,
                error=str(exc),
            )

        output = "\n".join(
            part
            for part in (
                result.stdout.rstrip(),
                result.stderr.rstrip(),
            )
            if part
        )

        if result.returncode != 0:
            return ContainerOperationResult(
                success=False,
                output=output,
                error=(
                    result.stderr.strip()
                    or "Docker log retrieval failed."
                ),
            )

        return ContainerOperationResult(
            success=True,
            output=output,
        )


    def image_exists(
        self,
        image: str,
    ) -> bool:
        try:
            result = self._run(
                [
                    "docker",
                    "image",
                    "inspect",
                    image,
                ]
            )
        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            OSError,
        ):
            return False

        return result.returncode == 0

    def image_id(
        self,
        image: str,
    ) -> str | None:
        """
        Return Docker's immutable image ID.

        Calibration profiles must be invalidated when the
        runtime image changes even if the mutable tag remains
        identical.
        """
        try:
            result = self._run(
                [
                    "docker",
                    "image",
                    "inspect",
                    image,
                    "--format",
                    "{{.Id}}",
                ]
            )
        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            OSError,
        ):
            return None

        if result.returncode != 0:
            return None

        value = result.stdout.strip()

        return value or None

    def create_container(
        self,
        spec: ManagedContainerSpec,
    ) -> ContainerOperationResult:
        command = [
            "docker",
            "create",
            "--name",
            spec.container_name,
        ]

        command.extend(
            [
                "--label",
                "mgai.managed=true",
            ]
        )

        for label in spec.labels:
            command.extend(
                [
                    "--label",
                    label,
                ]
            )

        command.extend(
            [
                "-p",
                (
                    f"{spec.host_port}:"
                    f"{spec.container_port}"
                ),
            ]
        )

        if spec.gpu_devices:
            # Docker parses --gpus as a CSV-style value.
            # The inner quotation marks keep multiple
            # comma-separated UUIDs in one device field.
            gpu_request = (
                '"device='
                + ",".join(spec.gpu_devices)
                + '"'
            )

            command.extend(
                [
                    "--gpus",
                    gpu_request,
                ]
            )

        # CONTAINER_DEVICE_PASSTHROUGH_V2_4D4D1
        #
        # Explicit Linux device nodes are separate from
        # Docker's NVIDIA --gpus DeviceRequest mechanism.
        #
        # Preserve adapter-provided ordering exactly.
        for device_path in spec.container_device_paths:
            command.extend(
                [
                    "--device",
                    device_path,
                ]
            )

        if spec.ipc_host:
            command.append("--ipc=host")

        if spec.shm_size:
            command.extend(
                [
                    "--shm-size",
                    spec.shm_size,
                ]
            )

        for volume in spec.volumes:
            command.extend(
                [
                    "--volume",
                    volume,
                ]
            )

        for variable in spec.environment:
            command.extend(
                [
                    "--env",
                    variable,
                ]
            )

        command.append(spec.image)
        command.extend(spec.command)

        try:
            result = self._run(
                command,
                timeout=120,
            )
        except FileNotFoundError:
            return ContainerOperationResult(
                success=False,
                error=(
                    "Docker CLI is not installed "
                    "or unavailable in PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return ContainerOperationResult(
                success=False,
                error=(
                    "Docker container creation "
                    "timed out."
                ),
            )
        except OSError as exc:
            return ContainerOperationResult(
                success=False,
                error=str(exc),
            )

        output = "\n".join(
            part.strip()
            for part in (
                result.stdout,
                result.stderr,
            )
            if part.strip()
        )

        if result.returncode != 0:
            return ContainerOperationResult(
                success=False,
                output=output,
                error=(
                    result.stderr.strip()
                    or (
                        "Docker container creation "
                        "failed."
                    )
                ),
            )

        container_id = result.stdout.strip()

        if not container_id:
            return ContainerOperationResult(
                success=False,
                output=output,
                error=(
                    "Docker created the container "
                    "but did not return a "
                    "container ID."
                ),
            )

        return ContainerOperationResult(
            success=True,
            output=container_id,
        )

    def _simple_operation(
        self,
        command: list[str],
        *,
        operation_name: str,
        timeout: float | None = None,
    ) -> ContainerOperationResult:
        try:
            result = self._run(
                command,
                timeout=timeout,
            )
        except FileNotFoundError:
            return ContainerOperationResult(
                success=False,
                error=(
                    "Docker CLI is not installed "
                    "or is not available in PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return ContainerOperationResult(
                success=False,
                error=(
                    f"Docker container {operation_name} "
                    "timed out."
                ),
            )
        except OSError as exc:
            return ContainerOperationResult(
                success=False,
                error=str(exc),
            )

        output = "\n".join(
            part.strip()
            for part in (
                result.stdout,
                result.stderr,
            )
            if part.strip()
        )

        if result.returncode != 0:
            return ContainerOperationResult(
                success=False,
                output=output,
                error=(
                    result.stderr.strip()
                    or (
                        "Docker container "
                        f"{operation_name} failed."
                    )
                ),
            )

        return ContainerOperationResult(
            success=True,
            output=output,
        )


@dataclass(frozen=True)
class ManagedContainerSpec:
    image: str
    container_name: str

    host_port: int
    container_port: int = 8080

    command: tuple[str, ...] = ()
    gpu_devices: tuple[str, ...] = ()

    # CONTAINER_DEVICE_PASSTHROUGH_V2_4D4D1
    #
    # Backend-neutral Linux device passthrough.
    #
    # Examples:
    #
    #   Vulkan / Intel:
    #       /dev/dri
    #
    #   ROCm:
    #       /dev/kfd
    #       /dev/dri
    #
    # CUDA continues to use Docker --gpus and leaves
    # this field empty.
    container_device_paths: tuple[str, ...] = ()

    volumes: tuple[str, ...] = ()
    environment: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()

    ipc_host: bool = True
    shm_size: str | None = "8g"


class RuntimeImagePullError(Exception):
    pass


class RuntimeContainerCreateError(Exception):
    pass
