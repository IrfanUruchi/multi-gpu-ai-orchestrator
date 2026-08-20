from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DockerImageInspection:
    installed: bool
    details: dict[str, Any] | None = None
    error: str | None = None


@dataclass(frozen=True)
class DockerContainerInspection:
    running_instances: int
    error: str | None = None


@dataclass(frozen=True)
class DockerOperationResult:
    success: bool
    output: str = ""
    error: str | None = None


@dataclass(frozen=True)
class DockerContainerRecord:
    container_id: str
    container_name: str


class DockerRuntimeManager:
    def __init__(
        self,
        *,
        command_timeout_seconds: float = 10.0,
        lifecycle_timeout_seconds: float = 1800.0,
    ) -> None:
        self.command_timeout_seconds = (
            command_timeout_seconds
        )
        self.lifecycle_timeout_seconds = (
            lifecycle_timeout_seconds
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

    def inspect_image(
        self,
        image: str,
    ) -> DockerImageInspection:
        try:
            result = self._run(
                [
                    "docker",
                    "image",
                    "inspect",
                    image,
                ]
            )
        except FileNotFoundError:
            return DockerImageInspection(
                installed=False,
                error=(
                    "Docker CLI is not installed "
                    "or is not available in PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return DockerImageInspection(
                installed=False,
                error=(
                    "Docker image inspection timed out."
                ),
            )
        except OSError as exc:
            return DockerImageInspection(
                installed=False,
                error=str(exc),
            )

        if result.returncode != 0:
            stderr = result.stderr.strip()

            missing_markers = (
                "no such image",
                "no such object",
            )

            if any(
                marker in stderr.lower()
                for marker in missing_markers
            ):
                return DockerImageInspection(
                    installed=False,
                )

            return DockerImageInspection(
                installed=False,
                error=(
                    stderr
                    or "Docker image inspection failed."
                ),
            )

        try:
            payload = json.loads(result.stdout)
        except json.JSONDecodeError:
            return DockerImageInspection(
                installed=False,
                error=(
                    "Docker returned invalid image "
                    "inspection JSON."
                ),
            )

        if not isinstance(payload, list) or not payload:
            return DockerImageInspection(
                installed=False,
                error=(
                    "Docker returned an empty image "
                    "inspection result."
                ),
            )

        image_details = payload[0]

        if not isinstance(image_details, dict):
            return DockerImageInspection(
                installed=False,
                error=(
                    "Docker returned an unexpected image "
                    "inspection result."
                ),
            )

        return DockerImageInspection(
            installed=True,
            details=image_details,
        )

    def count_running_containers(
        self,
        image: str,
    ) -> DockerContainerInspection:
        containers = self.list_running_containers(
            image
        )

        if isinstance(containers, str):
            return DockerContainerInspection(
                running_instances=0,
                error=containers,
            )

        return DockerContainerInspection(
            running_instances=len(containers),
        )

    def list_running_containers(
        self,
        image: str,
    ) -> list[DockerContainerRecord] | str:
        try:
            result = self._run(
                [
                    "docker",
                    "ps",
                    "--filter",
                    f"ancestor={image}",
                    "--format",
                    "{{.ID}}\t{{.Names}}",
                ]
            )
        except FileNotFoundError:
            return (
                "Docker CLI is not installed "
                "or is not available in PATH."
            )
        except subprocess.TimeoutExpired:
            return (
                "Docker container inspection timed out."
            )
        except OSError as exc:
            return str(exc)

        if result.returncode != 0:
            return (
                result.stderr.strip()
                or "Docker container inspection failed."
            )

        containers: list[DockerContainerRecord] = []

        for line in result.stdout.splitlines():
            line = line.strip()

            if not line:
                continue

            parts = line.split("\t", maxsplit=1)

            container_id = parts[0]
            container_name = (
                parts[1]
                if len(parts) > 1
                else parts[0]
            )

            containers.append(
                DockerContainerRecord(
                    container_id=container_id,
                    container_name=container_name,
                )
            )

        return containers

    def container_logs(
        self,
        container_id: str,
        *,
        tail: int = 200,
    ) -> DockerOperationResult:
        safe_tail = max(
            1,
            min(tail, 5000),
        )

        try:
            result = self._run(
                [
                    "docker",
                    "logs",
                    "--tail",
                    str(safe_tail),
                    container_id,
                ]
            )
        except FileNotFoundError:
            return DockerOperationResult(
                success=False,
                error=(
                    "Docker CLI is not installed "
                    "or is not available in PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return DockerOperationResult(
                success=False,
                error="Docker log retrieval timed out.",
            )
        except OSError as exc:
            return DockerOperationResult(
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
            return DockerOperationResult(
                success=False,
                output=output,
                error=(
                    result.stderr.strip()
                    or "Docker log retrieval failed."
                ),
            )

        return DockerOperationResult(
            success=True,
            output=output,
        )
