from __future__ import annotations

import subprocess

from collections.abc import Callable
from uuid import uuid4

from backend.runtime_binding.vulkan_domain_probe import (
    VulkanDomainProbeObservation,
    VulkanDomainProbeRequest,
    parse_vulkan_domain_probe_output,
)


class VulkanDomainProbeExecutionError(
    RuntimeError
):
    pass


Runner = Callable[
    ...,
    subprocess.CompletedProcess[str],
]

NameFactory = Callable[
    [],
    str,
]


def _combined_output(
    result: subprocess.CompletedProcess[str],
) -> str:
    parts = [
        str(
            value or ""
        ).rstrip()
        for value
        in (
            result.stdout,
            result.stderr,
        )
        if str(
            value or ""
        ).rstrip()
    ]

    return "\n".join(
        parts
    )


class VulkanDomainProbeExecutor:
    def __init__(
        self,
        *,
        runner: Runner | None = None,
        name_factory: NameFactory | None = None,
        timeout_seconds: float = 30.0,
        cleanup_timeout_seconds: float = 10.0,
    ) -> None:
        self._runner = (
            runner
            or subprocess.run
        )

        self._name_factory = (
            name_factory
            or self._default_name
        )

        self.timeout_seconds = max(
            1.0,
            float(
                timeout_seconds
            ),
        )

        self.cleanup_timeout_seconds = max(
            1.0,
            float(
                cleanup_timeout_seconds
            ),
        )

    @staticmethod
    def _default_name(
    ) -> str:
        return (
            "mgai-domain-probe-"
            + uuid4().hex[:12]
        )

    def _run(
        self,
        command: list[str],
        *,
        timeout: float,
    ) -> subprocess.CompletedProcess[str]:
        return self._runner(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )

    def _cleanup(
        self,
        container_name: str,
    ) -> None:
        try:
            self._run(
                [
                    "docker",
                    "rm",
                    "-f",
                    container_name,
                ],
                timeout=(
                    self.cleanup_timeout_seconds
                ),
            )
        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            OSError,
        ):
            pass

    @staticmethod
    def _validate_request(
        request: VulkanDomainProbeRequest,
    ) -> None:
        if (
            request.runtime_id
            != "llamacpp-vulkan"
        ):
            raise ValueError(
                "combined Vulkan domain executor requires "
                "runtime_id='llamacpp-vulkan'"
            )

        if request.backend != "vulkan":
            raise ValueError(
                "combined Vulkan domain executor requires "
                "backend='vulkan'"
            )

        if request.probe_arguments != [
            "--list-devices",
        ]:
            raise ValueError(
                "combined Vulkan domain executor may only "
                "execute --list-devices"
            )

        if (
            len(
                request.container_device_paths
            )
            < 2
        ):
            raise ValueError(
                "combined Vulkan domain executor requires "
                "at least two device paths"
            )

    def execute(
        self,
        *,
        request: VulkanDomainProbeRequest,
    ) -> VulkanDomainProbeObservation:
        self._validate_request(
            request
        )

        container_name = str(
            self._name_factory()
        ).strip()

        if (
            not container_name
            or not container_name.startswith(
                "mgai-domain-probe-"
            )
        ):
            raise ValueError(
                "combined Vulkan probe container name must "
                "start with 'mgai-domain-probe-'"
            )

        command = [
            "docker",
            "run",
            "--rm",
            "--pull=never",
            "--network",
            "none",
            "--name",
            container_name,
            "--label",
            "mgai.probe=true",
        ]

        for path in (
            request.container_device_paths
        ):
            command.extend(
                [
                    "--device",
                    path,
                ]
            )

        command.extend(
            [
                request.image,
                *request.probe_arguments,
            ]
        )

        result: (
            subprocess.CompletedProcess[str]
            | None
        ) = None

        try:
            try:
                result = self._run(
                    command,
                    timeout=self.timeout_seconds,
                )
            except FileNotFoundError as error:
                raise VulkanDomainProbeExecutionError(
                    "Docker CLI is not installed "
                    "or unavailable in PATH."
                ) from error

            except subprocess.TimeoutExpired as error:
                raise VulkanDomainProbeExecutionError(
                    "Combined Vulkan domain probe "
                    "timed out."
                ) from error

            except OSError as error:
                raise VulkanDomainProbeExecutionError(
                    str(
                        error
                    )
                ) from error

        finally:
            self._cleanup(
                container_name
            )

        assert result is not None

        output = _combined_output(
            result
        )

        if result.returncode != 0:
            detail = (
                output.strip()
                or (
                    "Docker returned a non-zero "
                    "probe exit status."
                )
            )

            raise VulkanDomainProbeExecutionError(
                "Combined Vulkan domain probe failed: "
                + detail
            )

        return parse_vulkan_domain_probe_output(
            request=request,
            output=output,
        )
