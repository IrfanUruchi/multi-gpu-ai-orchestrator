from __future__ import annotations

import subprocess

from collections.abc import (
    Callable,
)

from uuid import uuid4

from backend.runtime_binding.isolated_probe import (
    IsolatedRuntimeProbeObservation,
    IsolatedRuntimeProbeRequest,
    parse_isolated_runtime_probe_output,
)


# ISOLATED_VULKAN_PROBE_EXECUTOR_V2_4D4D4A3B1
#
# This executor is intentionally separate from managed
# inference container execution.
#
# Probe security / lifecycle shape:
#
#   docker run
#     --rm
#     --pull=never
#     --network none
#     --name mgai-probe-...
#     --device /dev/dri/renderD...
#     IMAGE
#     --list-devices
#
# Important:
#
# - no model volume
# - no port publication
# - no NVIDIA --gpus request
# - no CUDA environment
# - no automatic image pull
# - exactly one resolved device path
# - --list-devices only
# - best-effort forced cleanup in finally
#
# A3B1 does not:
#
# - decide Runtime Pack readiness
# - resolve physical access
# - derive physical/runtime correlation
# - authorize activation
# - launch inference


class IsolatedVulkanProbeExecutionError(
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
        str(value).rstrip()
        for value in (
            result.stdout,
            result.stderr,
        )
        if str(
            value
            or ""
        ).rstrip()
    ]

    return "\n".join(
        parts
    )


class IsolatedVulkanProbeExecutor:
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
            "mgai-probe-"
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
        # Cleanup is intentionally best-effort.
        #
        # The original execution/parse failure must remain
        # authoritative even when Docker reports that --rm
        # already deleted the container.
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
        request: IsolatedRuntimeProbeRequest,
    ) -> None:
        if (
            request.runtime_id
            != "llamacpp-vulkan"
        ):
            raise ValueError(
                "A3B1 isolated Vulkan executor requires "
                "runtime_id='llamacpp-vulkan'."
            )

        if request.backend != "vulkan":
            raise ValueError(
                "A3B1 isolated Vulkan executor requires "
                "backend='vulkan'."
            )

        if request.probe_arguments != [
            "--list-devices",
        ]:
            raise ValueError(
                "A3B1 isolated Vulkan executor may only "
                "execute --list-devices."
            )

    def execute(
        self,
        *,
        request: IsolatedRuntimeProbeRequest,
    ) -> IsolatedRuntimeProbeObservation:
        self._validate_request(
            request
        )

        container_name = str(
            self._name_factory()
        ).strip()

        if (
            not container_name
            or not container_name.startswith(
                "mgai-probe-"
            )
        ):
            raise ValueError(
                "isolated probe container name must "
                "start with 'mgai-probe-'"
            )

        command = [
            "docker",
            "run",

            # Normal successful probes disappear by
            # themselves.
            "--rm",

            # CRITICAL:
            # probing must never implicitly install a
            # Runtime Pack.
            "--pull=never",

            # Device enumeration requires no network.
            "--network",
            "none",

            "--name",
            container_name,

            "--label",
            "mgai.probe=true",

            # Exactly one independently resolved path.
            "--device",
            request.isolated_device_path,

            request.image,

            # B2 validates this exact argument vector.
            *request.probe_arguments,
        ]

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
                raise (
                    IsolatedVulkanProbeExecutionError(
                        "Docker CLI is not installed "
                        "or unavailable in PATH."
                    )
                ) from error

            except subprocess.TimeoutExpired as error:
                raise (
                    IsolatedVulkanProbeExecutionError(
                        "Isolated Vulkan device probe "
                        "timed out."
                    )
                ) from error

            except OSError as error:
                raise (
                    IsolatedVulkanProbeExecutionError(
                        str(error)
                    )
                ) from error

        finally:
            # A timed-out docker client may leave the
            # container alive even though --rm was supplied.
            #
            # Always attempt forced cleanup.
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

            raise (
                IsolatedVulkanProbeExecutionError(
                    "Isolated Vulkan device probe failed: "
                    + detail
                )
            )

        # Parsing happens only AFTER cleanup has been
        # attempted. A parser failure therefore cannot leak
        # the temporary container.
        return parse_isolated_runtime_probe_output(
            request=request,
            output=output,
        )
