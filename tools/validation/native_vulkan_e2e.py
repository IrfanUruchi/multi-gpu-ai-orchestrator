#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import platform
import re
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


# NATIVE_VULKAN_REAL_PROOF_HARNESS_V2_4D4D4A4A1
#
# IMPORTANT:
#
# This tool is an observer/controller around the production
# HTTP API.
#
# It does NOT own Vulkan execution policy.
#
# Real launch remains:
#
#   production /start
#       -> D1 LaunchGate
#       -> A3C1 fresh activation
#       -> isolated runtime probe
#       -> physical/runtime correlation
#       -> D2 immutable execution
#
# This harness must never:
#
# - install or pull a Runtime Pack
# - infer render-node/runtime ordinals
# - build a Vulkan ManagedContainerSpec
# - call Docker create/start/stop/rm
# - bypass the production /start endpoint
#
# Docker access in this file is READ-ONLY:
#
# - docker version
# - docker ps
# - docker inspect


RUNTIME_ID = "llamacpp-vulkan"

ACTIVE_INSTANCE_STATES = {
    "starting",
    "running",
    "stopping",
    "restarting",
    "removing",
}

SUPPORTED_PROOF_VENDORS = {
    "amd",
    "intel",
}

READY_HEALTH_STATES = {
    "ok",
    "ready",
    "healthy",
}

VULKAN_DEVICE = re.compile(
    r"^Vulkan[0-9]+$"
)


class HarnessError(
    RuntimeError
):
    pass


class HarnessHttpError(
    HarnessError
):
    def __init__(
        self,
        *,
        status: int,
        method: str,
        url: str,
        body: str,
    ) -> None:
        self.status = int(
            status
        )

        self.method = method
        self.url = url
        self.body = body

        detail = body.strip()

        try:
            payload = json.loads(
                detail
            )

            if isinstance(
                payload,
                dict,
            ):
                candidate = payload.get(
                    "detail"
                )

                if candidate:
                    detail = str(
                        candidate
                    )

        except (
            ValueError,
            TypeError,
        ):
            pass

        super().__init__(
            f"{method} {url} returned HTTP "
            f"{status}: {detail or '<empty>'}"
        )


@dataclass(
    frozen=True,
)
class HostFacts:
    linux: bool
    is_wsl: bool
    architecture: str


@dataclass(
    frozen=True,
)
class ProofSelection:
    gpu_id: str
    model_id: str
    host_port: int
    context_size: int


JsonObject = dict[
    str,
    Any,
]


def _normalize_architecture(
    value: str,
) -> str:
    normalized = str(
        value
        or ""
    ).strip().lower()

    aliases = {
        "x86_64": "amd64",
        "amd64": "amd64",
        "aarch64": "arm64",
        "arm64": "arm64",
    }

    return aliases.get(
        normalized,
        normalized,
    )


def local_host_facts(
) -> HostFacts:
    linux = sys.platform.startswith(
        "linux"
    )

    release = platform.release()

    is_wsl = (
        linux
        and "microsoft"
        in release.lower()
    )

    if linux:
        osrelease = Path(
            "/proc/sys/kernel/osrelease"
        )

        try:
            value = osrelease.read_text(
                encoding="utf-8"
            )

        except (
            OSError,
            UnicodeError,
        ):
            value = ""

        if "microsoft" in value.lower():
            is_wsl = True

    return HostFacts(
        linux=linux,
        is_wsl=is_wsl,
        architecture=(
            _normalize_architecture(
                platform.machine()
            )
        ),
    )


def port_is_free(
    port: int,
) -> bool:
    if not (
        1
        <= int(
            port
        )
        <= 65535
    ):
        return False

    sock = socket.socket(
        socket.AF_INET,
        socket.SOCK_STREAM,
    )

    try:
        sock.setsockopt(
            socket.SOL_SOCKET,
            socket.SO_REUSEADDR,
            1,
        )

        sock.bind(
            (
                "0.0.0.0",
                int(
                    port
                ),
            )
        )

    except OSError:
        return False

    finally:
        sock.close()

    return True


class ApiClient:
    def __init__(
        self,
        base_url: str,
        *,
        timeout_seconds: float = 20.0,
    ) -> None:
        self.base_url = (
            str(
                base_url
            ).rstrip(
                "/"
            )
        )

        self.timeout_seconds = max(
            1.0,
            float(
                timeout_seconds
            ),
        )

    def _url(
        self,
        path: str,
    ) -> str:
        path = str(
            path
        )

        if not path.startswith(
            "/"
        ):
            path = "/" + path

        return (
            self.base_url
            + path
        )

    def request_json(
        self,
        method: str,
        path: str,
        *,
        payload: (
            JsonObject
            | None
        ) = None,
    ) -> JsonObject:
        url = self._url(
            path
        )

        data = None

        headers = {
            "Accept":
                "application/json",
        }

        if payload is not None:
            data = json.dumps(
                payload
            ).encode(
                "utf-8"
            )

            headers[
                "Content-Type"
            ] = (
                "application/json"
            )

        request = urllib.request.Request(
            url,
            data=data,
            method=method.upper(),
            headers=headers,
        )

        try:
            with urllib.request.urlopen(
                request,
                timeout=self.timeout_seconds,
            ) as response:
                body = response.read()

        except urllib.error.HTTPError as error:
            try:
                body = error.read().decode(
                    "utf-8",
                    errors="replace",
                )

            except Exception:
                body = ""

            raise HarnessHttpError(
                status=error.code,
                method=method.upper(),
                url=url,
                body=body,
            ) from error

        except urllib.error.URLError as error:
            raise HarnessError(
                f"{method.upper()} {url} failed: "
                f"{error.reason}"
            ) from error

        text = body.decode(
            "utf-8"
        ).strip()

        if not text:
            return {}

        try:
            decoded = json.loads(
                text
            )

        except ValueError as error:
            raise HarnessError(
                f"{method.upper()} {url} returned "
                "non-JSON content."
            ) from error

        if not isinstance(
            decoded,
            dict,
        ):
            raise HarnessError(
                f"{method.upper()} {url} returned "
                "a non-object JSON payload."
            )

        return decoded

    def health(
        self,
    ) -> JsonObject:
        return self.request_json(
            "GET",
            "/health",
        )

    def hardware(
        self,
    ) -> JsonObject:
        return self.request_json(
            "GET",
            "/api/v1/hardware",
        )

    def vulkan_pack(
        self,
    ) -> JsonObject:
        return self.request_json(
            "GET",
            (
                "/api/v1/runtime-packs/"
                "llamacpp-vulkan"
            ),
        )

    def models(
        self,
    ) -> list[
        JsonObject
    ]:
        payload = self.request_json(
            "GET",
            "/api/v1/models",
        )

        models = payload.get(
            "models",
            [],
        )

        return [
            item
            for item in models
            if isinstance(
                item,
                dict,
            )
        ]

    def instances(
        self,
    ) -> list[
        JsonObject
    ]:
        payload = self.request_json(
            "GET",
            "/api/v1/runtime-instances",
        )

        instances = payload.get(
            "instances",
            [],
        )

        return [
            item
            for item in instances
            if isinstance(
                item,
                dict,
            )
        ]

    def get_instance(
        self,
        instance_id: str,
    ) -> JsonObject:
        return self.request_json(
            "GET",
            (
                "/api/v1/runtime-instances/"
                + instance_id
            ),
        )

    def create_instance(
        self,
        payload: JsonObject,
    ) -> JsonObject:
        return self.request_json(
            "POST",
            "/api/v1/runtime-instances",
            payload=payload,
        )

    def start_instance(
        self,
        instance_id: str,
        payload: JsonObject,
    ) -> JsonObject:
        return self.request_json(
            "POST",
            (
                "/api/v1/runtime-instances/"
                f"{instance_id}/start"
            ),
            payload=payload,
        )

    def stop_instance(
        self,
        instance_id: str,
    ) -> JsonObject:
        return self.request_json(
            "POST",
            (
                "/api/v1/runtime-instances/"
                f"{instance_id}/stop"
            ),
        )

    def remove_container(
        self,
        instance_id: str,
    ) -> JsonObject:
        return self.request_json(
            "DELETE",
            (
                "/api/v1/runtime-instances/"
                f"{instance_id}/container"
            ),
        )

    def delete_instance(
        self,
        instance_id: str,
    ) -> JsonObject:
        return self.request_json(
            "DELETE",
            (
                "/api/v1/runtime-instances/"
                f"{instance_id}"
            ),
        )


Runner = Callable[
    ...,
    subprocess.CompletedProcess[
        str
    ],
]


class DockerReadOnly:
    """
    Docker observer.

    This class intentionally has no mutation method.
    """

    def __init__(
        self,
        *,
        runner: (
            Runner
            | None
        ) = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self._runner = (
            runner
            or subprocess.run
        )

        self.timeout_seconds = max(
            1.0,
            float(
                timeout_seconds
            ),
        )

    def _command(
        self,
        *arguments: str,
    ) -> subprocess.CompletedProcess[
        str
    ]:
        try:
            return self._runner(
                [
                    "docker",
                    *arguments,
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=(
                    self.timeout_seconds
                ),
            )

        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            OSError,
        ) as error:
            raise HarnessError(
                f"Docker observation failed: "
                f"{error}"
            ) from error

    def available(
        self,
    ) -> bool:
        result = self._command(
            "version",
            "--format",
            "{{.Server.Version}}",
        )

        return (
            result.returncode == 0
            and bool(
                result.stdout.strip()
            )
        )

    def probe_container_names(
        self,
    ) -> set[
        str
    ]:
        result = self._command(
            "ps",
            "-a",
            "--format",
            "{{.Names}}",
        )

        if result.returncode != 0:
            raise HarnessError(
                result.stderr.strip()
                or "docker ps failed"
            )

        return {
            line.strip()
            for line in (
                result.stdout
                .splitlines()
            )
            if (
                line.strip()
                .startswith(
                    "mgai-probe-"
                )
            )
        }

    def managed_container_ids(
        self,
        *,
        running_only: bool = False,
    ) -> set[
        str
    ]:
        arguments = [
            "ps",
        ]

        if not running_only:
            arguments.append(
                "-a"
            )

        arguments.extend(
            [
                "--filter",
                "label=mgai.managed=true",
                "--format",
                "{{.ID}}",
            ]
        )

        result = self._command(
            *arguments
        )

        if result.returncode != 0:
            raise HarnessError(
                result.stderr.strip()
                or "docker ps failed"
            )

        return {
            line.strip()
            for line in (
                result.stdout
                .splitlines()
            )
            if line.strip()
        }

    def inspect_container(
        self,
        reference: str,
    ) -> JsonObject:
        result = self._command(
            "inspect",
            reference,
        )

        if result.returncode != 0:
            raise HarnessError(
                result.stderr.strip()
                or (
                    "docker inspect "
                    "failed"
                )
            )

        try:
            payload = json.loads(
                result.stdout
            )

        except ValueError as error:
            raise HarnessError(
                "docker inspect returned "
                "invalid JSON."
            ) from error

        if (
            not isinstance(
                payload,
                list,
            )
            or len(
                payload
            )
            != 1
            or not isinstance(
                payload[
                    0
                ],
                dict,
            )
        ):
            raise HarnessError(
                "docker inspect returned "
                "an unexpected payload."
            )

        return payload[
            0
        ]


def default_access_resolver(
    gpu: JsonObject,
) -> JsonObject:
    # Reuse the frozen production evidence contract.
    #
    # This is read-only.
    from backend.runtime_binding.physical_access import (
        derive_linux_drm_access_evidence,
    )
    from backend.schemas.hardware import (
        GpuDevice,
    )

    device = GpuDevice.model_validate(
        gpu
    )

    evidence = (
        derive_linux_drm_access_evidence(
            device=device,
        )
    )

    return evidence.model_dump(
        mode="json"
    )


AccessResolver = Callable[
    [
        JsonObject,
    ],
    JsonObject,
]


PortChecker = Callable[
    [
        int,
    ],
    bool,
]


HostFactsProvider = Callable[
    [],
    HostFacts,
]


def _find_by_id(
    items: list[
        JsonObject
    ],
    *,
    key: str,
    value: (
        str
        | None
    ),
) -> (
    JsonObject
    | None
):
    if value is None:
        return None

    matches = [
        item
        for item in items
        if str(
            item.get(
                key,
                ""
            )
        )
        == value
    ]

    if len(
        matches
    ) == 1:
        return matches[
            0
        ]

    return None


def build_readiness(
    *,
    api: ApiClient,
    docker: DockerReadOnly,
    gpu_id: str | None,
    model_id: str | None,
    host_port: int | None,
    access_resolver: (
        AccessResolver
        | None
    ) = None,
    port_checker: (
        PortChecker
        | None
    ) = None,
    host_facts_provider: (
        HostFactsProvider
        | None
    ) = None,
) -> JsonObject:
    access_resolver = (
        access_resolver
        or default_access_resolver
    )

    port_checker = (
        port_checker
        or port_is_free
    )

    host_facts_provider = (
        host_facts_provider
        or local_host_facts
    )

    reasons: list[
        str
    ] = []

    api_health = api.health()

    hardware = api.hardware()
    pack = api.vulkan_pack()
    models = api.models()
    instances = api.instances()

    local = host_facts_provider()

    system = (
        hardware.get(
            "system",
            {}
        )
        if isinstance(
            hardware.get(
                "system"
            ),
            dict,
        )
        else {}
    )

    api_linux = (
        str(
            system.get(
                "operating_system",
                ""
            )
        ).strip().lower()
        == "linux"
    )

    api_wsl = bool(
        system.get(
            "is_wsl"
        )
    )

    api_architecture = (
        _normalize_architecture(
            str(
                system.get(
                    "architecture",
                    ""
                )
            )
        )
    )

    native_linux = (
        local.linux
        and not local.is_wsl
        and api_linux
        and not api_wsl
    )

    if not native_linux:
        reasons.append(
            "Real Vulkan proof requires "
            "native Linux and explicitly "
            "rejects WSL."
        )

    supported_architectures = {
        _normalize_architecture(
            str(
                value
            )
        )
        for value in pack.get(
            "supported_architectures",
            [],
        )
    }

    if (
        local.architecture
        not in supported_architectures
    ):
        reasons.append(
            "Local architecture is not "
            "supported by the Vulkan "
            "Runtime Pack."
        )

    if (
        api_architecture
        != local.architecture
    ):
        reasons.append(
            "Control-plane and local "
            "architecture observations "
            "do not agree."
        )

    docker_available = (
        docker.available()
    )

    if not docker_available:
        reasons.append(
            "Docker is unavailable."
        )

    probe_names = (
        docker.probe_container_names()
        if docker_available
        else set()
    )

    if probe_names:
        reasons.append(
            "Existing mgai-probe-* "
            "containers are present."
        )

    running_managed = (
        docker.managed_container_ids(
            running_only=True,
        )
        if docker_available
        else set()
    )

    if running_managed:
        reasons.append(
            "Managed inference "
            "containers are already "
            "running."
        )

    active_instances = [
        instance
        for instance
        in instances
        if str(
            instance.get(
                "status",
                ""
            )
        )
        in ACTIVE_INSTANCE_STATES
    ]

    if active_instances:
        reasons.append(
            "Active RuntimeInstance "
            "records already exist."
        )

    if (
        pack.get(
            "pack_id"
        )
        != RUNTIME_ID
    ):
        reasons.append(
            "Unexpected Vulkan Runtime "
            "Pack identity."
        )

    if (
        pack.get(
            "backend"
        )
        != "vulkan"
    ):
        reasons.append(
            "Runtime Pack backend is "
            "not Vulkan."
        )

    if (
        pack.get(
            "auto_install"
        )
        is not False
    ):
        reasons.append(
            "Vulkan Runtime Pack must "
            "have auto_install=false."
        )

    if (
        pack.get(
            "compatible"
        )
        is not True
    ):
        reasons.append(
            "Vulkan Runtime Pack is not "
            "compatible."
        )

    if (
        pack.get(
            "installed"
        )
        is not True
    ):
        reasons.append(
            "Vulkan Runtime Pack is not "
            "already installed."
        )

    if (
        pack.get(
            "status"
        )
        != "ready"
    ):
        reasons.append(
            "Vulkan Runtime Pack is not "
            "ready."
        )

    pack_image = str(
        pack.get(
            "image"
        )
        or ""
    ).strip()

    pack_image_id = str(
        pack.get(
            "image_id"
        )
        or ""
    ).strip()

    if not pack_image:
        reasons.append(
            "Vulkan Runtime Pack has no "
            "image."
        )

    if not (
        pack_image_id.startswith(
            "sha256:"
        )
        and pack_image_id[
            len(
                "sha256:"
            ):
        ]
    ):
        reasons.append(
            "Vulkan Runtime Pack has no "
            "immutable image ID."
        )

    gpus = [
        gpu
        for gpu in hardware.get(
            "gpus",
            []
        )
        if isinstance(
            gpu,
            dict,
        )
    ]

    candidate_gpus = [
        {
            "id":
                gpu.get(
                    "id"
                ),
            "vendor":
                gpu.get(
                    "vendor"
                ),
            "name":
                gpu.get(
                    "name"
                ),
            "pcie_bus_id":
                gpu.get(
                    "pcie_bus_id"
                ),
        }
        for gpu in gpus
        if str(
            gpu.get(
                "vendor",
                ""
            )
        ).lower()
        in SUPPORTED_PROOF_VENDORS
    ]

    selected_gpu = _find_by_id(
        gpus,
        key="id",
        value=gpu_id,
    )

    physical_access = None

    if gpu_id is None:
        reasons.append(
            "Real proof requires an "
            "explicit --gpu-id."
        )

    elif selected_gpu is None:
        reasons.append(
            "Selected physical GPU ID "
            "was not found exactly once."
        )

    else:
        vendor = str(
            selected_gpu.get(
                "vendor",
                ""
            )
        ).lower()

        if (
            vendor
            not in SUPPORTED_PROOF_VENDORS
        ):
            reasons.append(
                "A4A1 real proof initially "
                "supports AMD or Intel only."
            )

        else:
            physical_access = (
                access_resolver(
                    selected_gpu
                )
            )

            if (
                physical_access.get(
                    "status"
                )
                != "resolved"
            ):
                reasons.append(
                    "Selected GPU physical "
                    "DRM access is not "
                    "resolved."
                )

            paths = (
                physical_access.get(
                    "container_device_paths",
                    [],
                )
            )

            if (
                not isinstance(
                    paths,
                    list,
                )
                or len(
                    paths
                )
                != 1
            ):
                reasons.append(
                    "Selected GPU does not "
                    "resolve to exactly one "
                    "DRM render node."
                )

    available_gguf = [
        model
        for model in models
        if (
            str(
                model.get(
                    "format",
                    ""
                )
            ).lower()
            == "gguf"
            and model.get(
                "status"
            )
            == "available"
        )
    ]

    available_gguf.sort(
        key=lambda model: int(
            model.get(
                "size_bytes"
            )
            or 0
        )
    )

    candidate_models = [
        {
            "model_id":
                model.get(
                    "model_id"
                ),
            "name":
                model.get(
                    "name"
                ),
            "size_bytes":
                model.get(
                    "size_bytes"
                ),
            "path":
                model.get(
                    "path"
                ),
        }
        for model in (
            available_gguf[
                :20
            ]
        )
    ]

    selected_model = _find_by_id(
        available_gguf,
        key="model_id",
        value=model_id,
    )

    if model_id is None:
        reasons.append(
            "Real proof requires an "
            "explicit --model-id."
        )

    elif selected_model is None:
        reasons.append(
            "Selected model is not one "
            "available GGUF model."
        )

    else:
        path = Path(
            str(
                selected_model.get(
                    "path"
                )
                or ""
            )
        )

        directory = Path(
            str(
                selected_model.get(
                    "directory"
                )
                or ""
            )
        )

        runtime_model_path = str(
            selected_model.get(
                "runtime_model_path"
            )
            or ""
        ).strip()

        if not path.is_file():
            reasons.append(
                "Selected registered model "
                "file is not present on the "
                "validation host."
            )

        if not directory.is_dir():
            reasons.append(
                "Selected registered model "
                "directory is not present."
            )

        if not runtime_model_path.startswith(
            "/models/"
        ):
            reasons.append(
                "Selected registered model "
                "has no canonical runtime "
                "model path."
            )

    port_free = False

    if host_port is None:
        reasons.append(
            "Real proof requires an "
            "explicit --host-port."
        )

    elif not (
        1
        <= int(
            host_port
        )
        <= 65535
    ):
        reasons.append(
            "Selected host port is invalid."
        )

    else:
        port_free = (
            port_checker(
                int(
                    host_port
                )
            )
        )

        if not port_free:
            reasons.append(
                "Selected host port is "
                "already bound."
            )

        reserved = [
            instance
            for instance in instances
            if (
                int(
                    instance.get(
                        "host_port"
                    )
                    or 0
                )
                == int(
                    host_port
                )
                and str(
                    instance.get(
                        "status",
                        ""
                    )
                )
                not in {
                    "stopped",
                    "error",
                }
            )
        ]

        if reserved:
            reasons.append(
                "Selected host port is "
                "reserved by a live "
                "RuntimeInstance record."
            )

    return {
        "mode":
            "check",

        "api_health":
            api_health,

        "native_linux":
            native_linux,

        "local_linux":
            local.linux,

        "local_is_wsl":
            local.is_wsl,

        "api_is_wsl":
            api_wsl,

        "architecture":
            local.architecture,

        "docker_available":
            docker_available,

        "probe_containers":
            sorted(
                probe_names
            ),

        "running_managed_containers":
            sorted(
                running_managed
            ),

        "active_instance_ids": [
            instance.get(
                "instance_id"
            )
            for instance
            in active_instances
        ],

        "runtime_pack":
            {
                key:
                    pack.get(
                        key
                    )
                for key in (
                    "pack_id",
                    "backend",
                    "image",
                    "image_id",
                    "compatible",
                    "installed",
                    "installable",
                    "status",
                    "auto_install",
                    "supported_architectures",
                )
            },

        "candidate_gpus":
            candidate_gpus,

        "selected_gpu":
            selected_gpu,

        "physical_access":
            physical_access,

        "candidate_models":
            candidate_models,

        "selected_model":
            selected_model,

        "host_port":
            host_port,

        "port_free":
            port_free,

        "execution_allowed":
            not reasons,

        "reasons":
            reasons,
    }


def _extract_device_flag(
    command: list[
        Any
    ],
) -> str:
    values = [
        str(
            item
        )
        for item in command
    ]

    indexes = [
        index
        for index, value
        in enumerate(
            values
        )
        if value
        == "--device"
    ]

    if len(
        indexes
    ) != 1:
        raise HarnessError(
            "Managed Vulkan command must "
            "contain exactly one --device "
            "selector."
        )

    index = indexes[
        0
    ]

    if (
        index + 1
        >= len(
            values
        )
    ):
        raise HarnessError(
            "Managed Vulkan --device "
            "selector has no value."
        )

    runtime_name = values[
        index + 1
    ]

    if not VULKAN_DEVICE.fullmatch(
        runtime_name
    ):
        raise HarnessError(
            "Managed Vulkan command did "
            "not contain one runtime-local "
            "VulkanN identity."
        )

    return runtime_name


def verify_started_container(
    *,
    started_instance: JsonObject,
    inspection: JsonObject,
    expected_device_path: str,
) -> JsonObject:
    instance_id = str(
        started_instance.get(
            "instance_id"
        )
        or ""
    )

    runtime_id = str(
        started_instance.get(
            "runtime_id"
        )
        or ""
    )

    if runtime_id != RUNTIME_ID:
        raise HarnessError(
            "Started instance is not "
            "llamacpp-vulkan."
        )

    if (
        started_instance.get(
            "status"
        )
        != "running"
    ):
        raise HarnessError(
            "RuntimeInstance did not reach "
            "running state."
        )

    config = (
        inspection.get(
            "Config"
        )
        if isinstance(
            inspection.get(
                "Config"
            ),
            dict,
        )
        else {}
    )

    host_config = (
        inspection.get(
            "HostConfig"
        )
        if isinstance(
            inspection.get(
                "HostConfig"
            ),
            dict,
        )
        else {}
    )

    labels = (
        config.get(
            "Labels"
        )
        if isinstance(
            config.get(
                "Labels"
            ),
            dict,
        )
        else {}
    )

    if (
        labels.get(
            "mgai.managed"
        )
        != "true"
        or labels.get(
            "mgai.instance_id"
        )
        != instance_id
        or labels.get(
            "mgai.runtime_id"
        )
        != RUNTIME_ID
    ):
        raise HarnessError(
            "Managed container ownership "
            "labels do not match the proof "
            "RuntimeInstance."
        )

    docker_image_id = str(
        inspection.get(
            "Image"
        )
        or ""
    )

    persisted_image = str(
        started_instance.get(
            "image"
        )
        or ""
    )

    persisted_image_id = str(
        started_instance.get(
            "image_id"
        )
        or ""
    )

    if not docker_image_id.startswith(
        "sha256:"
    ):
        raise HarnessError(
            "Docker inspection did not "
            "report an immutable image ID."
        )

    if not (
        persisted_image
        == persisted_image_id
        == docker_image_id
    ):
        raise HarnessError(
            "Started Vulkan container did "
            "not persist the same immutable "
            "image identity used by Docker."
        )

    requests = host_config.get(
        "DeviceRequests"
    )

    if requests:
        raise HarnessError(
            "Vulkan proof container "
            "unexpectedly contains a "
            "Docker GPU DeviceRequest."
        )

    devices = host_config.get(
        "Devices"
    )

    if not isinstance(
        devices,
        list,
    ):
        devices = []

    device_paths = [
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
    ]

    if device_paths != [
        expected_device_path
    ]:
        raise HarnessError(
            "Vulkan proof container does "
            "not expose exactly the "
            "currently correlated DRM "
            "render node."
        )

    command = config.get(
        "Cmd"
    )

    if not isinstance(
        command,
        list,
    ):
        raise HarnessError(
            "Docker inspection omitted "
            "the managed runtime command."
        )

    runtime_device_name = (
        _extract_device_flag(
            command
        )
    )

    return {
        "instance_id":
            instance_id,

        "container_id":
            started_instance.get(
                "container_id"
            ),

        "image_id":
            docker_image_id,

        "device_path":
            expected_device_path,

        "runtime_device_name":
            runtime_device_name,

        "ownership_labels_verified":
            True,

        "no_docker_gpu_device_request":
            True,
    }


def wait_for_inference_health(
    *,
    host_port: int,
    timeout_seconds: float = 120.0,
) -> JsonObject:
    deadline = time.monotonic() + max(
        1.0,
        float(
            timeout_seconds
        ),
    )

    url = (
        f"http://127.0.0.1:"
        f"{int(host_port)}/health"
    )

    last_error = ""

    while (
        time.monotonic()
        < deadline
    ):
        try:
            request = urllib.request.Request(
                url,
                method="GET",
                headers={
                    "Accept":
                        "application/json",
                },
            )

            with urllib.request.urlopen(
                request,
                timeout=3.0,
            ) as response:
                body = response.read()

            if response.status != 200:
                last_error = (
                    f"HTTP {response.status}"
                )

            else:
                payload = json.loads(
                    body.decode(
                        "utf-8"
                    )
                )

                if not isinstance(
                    payload,
                    dict,
                ):
                    last_error = (
                        "health payload "
                        "was not an object"
                    )

                else:
                    raw_status = payload.get(
                        "status"
                    )

                    status = (
                        str(
                            raw_status
                        ).strip().lower()
                        if raw_status
                        is not None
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
            last_error = str(
                error
            )

        time.sleep(
            0.5
        )

    raise HarnessError(
        "Inference server did not become "
        "healthy before timeout: "
        + (
            last_error
            or "unknown error"
        )
    )


def minimal_inference(
    *,
    host_port: int,
) -> JsonObject:
    url = (
        f"http://127.0.0.1:"
        f"{int(host_port)}/completion"
    )

    payload = {
        "prompt":
            (
                "Reply with exactly one "
                "short word: OK"
            ),
        "n_predict":
            8,
        "temperature":
            0.0,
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
            "Accept":
                "application/json",
            "Content-Type":
                "application/json",
        },
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=30.0,
        ) as response:
            body = response.read()

    except urllib.error.URLError as error:
        raise HarnessError(
            "Minimal inference request "
            f"failed: {error}"
        ) from error

    if response.status != 200:
        raise HarnessError(
            "Minimal inference returned "
            f"HTTP {response.status}."
        )

    try:
        decoded = json.loads(
            body.decode(
                "utf-8"
            )
        )

    except ValueError as error:
        raise HarnessError(
            "Minimal inference returned "
            "invalid JSON."
        ) from error

    if not isinstance(
        decoded,
        dict,
    ):
        raise HarnessError(
            "Minimal inference response "
            "was not an object."
        )

    content = str(
        decoded.get(
            "content"
        )
        or ""
    ).strip()

    if not content:
        raise HarnessError(
            "Minimal inference returned "
            "empty generated text."
        )

    return {
        "content":
            content,

        "response":
            decoded,
    }


def _instance_ids(
    instances: list[
        JsonObject
    ],
) -> set[
    str
]:
    return {
        str(
            instance.get(
                "instance_id"
            )
        )
        for instance
        in instances
        if instance.get(
            "instance_id"
        )
    }


def cleanup_temporary_instance(
    *,
    api: ApiClient,
    instance_id: str,
) -> list[
    str
]:
    errors: list[
        str
    ] = []

    try:
        instance = api.get_instance(
            instance_id
        )

    except HarnessHttpError as error:
        if error.status == 404:
            return errors

        return [
            str(
                error
            )
        ]

    except Exception as error:
        return [
            str(
                error
            )
        ]

    container_id = instance.get(
        "container_id"
    )

    status = str(
        instance.get(
            "status"
        )
        or ""
    )

    if (
        container_id
        and status
        not in {
            "stopped",
            "created",
        }
    ):
        try:
            instance = (
                api.stop_instance(
                    instance_id
                )
            )

        except Exception as error:
            errors.append(
                "stop: "
                + str(
                    error
                )
            )

    try:
        instance = api.get_instance(
            instance_id
        )

    except Exception:
        instance = {}

    if instance.get(
        "container_id"
    ):
        try:
            api.remove_container(
                instance_id
            )

        except Exception as error:
            errors.append(
                "remove container: "
                + str(
                    error
                )
            )

    try:
        api.delete_instance(
            instance_id
        )

    except Exception as error:
        errors.append(
            "delete instance: "
            + str(
                error
            )
        )

    return errors


def _fresh_access_for_selected_gpu(
    *,
    api: ApiClient,
    gpu_id: str,
    access_resolver: AccessResolver,
) -> JsonObject:
    hardware = api.hardware()

    gpus = [
        gpu
        for gpu in hardware.get(
            "gpus",
            []
        )
        if isinstance(
            gpu,
            dict,
        )
    ]

    gpu = _find_by_id(
        gpus,
        key="id",
        value=gpu_id,
    )

    if gpu is None:
        raise HarnessError(
            "Selected GPU disappeared "
            "from fresh hardware "
            "discovery."
        )

    access = access_resolver(
        gpu
    )

    paths = access.get(
        "container_device_paths",
        [],
    )

    if (
        access.get(
            "status"
        )
        != "resolved"
        or not isinstance(
            paths,
            list,
        )
        or len(
            paths
        )
        != 1
    ):
        raise HarnessError(
            "Fresh post-start physical "
            "access is no longer exactly "
            "resolved."
        )

    return access


HealthProbe = Callable[
    ...,
    JsonObject,
]


InferenceProbe = Callable[
    ...,
    JsonObject,
]


def execute_real_proof(
    *,
    api: ApiClient,
    docker: DockerReadOnly,
    selection: ProofSelection,
    access_resolver: (
        AccessResolver
        | None
    ) = None,
    port_checker: (
        PortChecker
        | None
    ) = None,
    host_facts_provider: (
        HostFactsProvider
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
) -> JsonObject:
    access_resolver = (
        access_resolver
        or default_access_resolver
    )

    health_probe = (
        health_probe
        or wait_for_inference_health
    )

    inference_probe = (
        inference_probe
        or minimal_inference
    )

    readiness = build_readiness(
        api=api,
        docker=docker,
        gpu_id=selection.gpu_id,
        model_id=selection.model_id,
        host_port=(
            selection.host_port
        ),
        access_resolver=(
            access_resolver
        ),
        port_checker=(
            port_checker
        ),
        host_facts_provider=(
            host_facts_provider
        ),
    )

    if not readiness[
        "execution_allowed"
    ]:
        raise HarnessError(
            "Real Vulkan proof denied "
            "before mutation:\n- "
            + "\n- ".join(
                readiness[
                    "reasons"
                ]
            )
        )

    selected_gpu = readiness[
        "selected_gpu"
    ]

    selected_model = readiness[
        "selected_model"
    ]

    assert isinstance(
        selected_gpu,
        dict,
    )

    assert isinstance(
        selected_model,
        dict,
    )

    before_instances = _instance_ids(
        api.instances()
    )

    before_managed = (
        docker.managed_container_ids(
            running_only=False,
        )
    )

    before_probes = (
        docker.probe_container_names()
    )

    created_instance_id: (
        str
        | None
    ) = None

    proof_error: (
        Exception
        | None
    ) = None

    result: (
        JsonObject
        | None
    ) = None

    try:
        create_payload = {
            "runtime_id":
                RUNTIME_ID,

            # RuntimeInstance model_path is a container-side
            # execution path. Production /start also receives
            # it explicitly as container_model_path.
            "model_path":
                selected_model[
                    "runtime_model_path"
                ],

            "model_name":
                selected_model[
                    "name"
                ],

            "host_port":
                selection.host_port,

            "gpu_devices": [
                selection.gpu_id,
            ],

            "tensor_split":
                [],

            "context_size":
                selection.context_size,

            "fit_target_mb":
                [],

            "placement_authority":
                "runtime_fit",

            "metadata": {
                "validation":
                    (
                        "native-vulkan-"
                        "e2e-a4a1"
                    ),
            },
        }

        created = api.create_instance(
            create_payload
        )

        created_instance_id = str(
            created.get(
                "instance_id"
            )
            or ""
        )

        if not created_instance_id:
            raise HarnessError(
                "RuntimeInstance create "
                "returned no instance_id."
            )

        start_payload = {
            "host_models_directory":
                selected_model[
                    "directory"
                ],

            "container_model_path":
                selected_model[
                    "runtime_model_path"
                ],

            "context_size":
                selection.context_size,

            "parallel":
                1,
        }

        # CRITICAL:
        #
        # This is the only launch action in the proof.
        #
        # It enters the frozen production D3 -> D1 -> A3C1
        # -> D2 chain.
        started = api.start_instance(
            created_instance_id,
            start_payload,
        )

        container_id = str(
            started.get(
                "container_id"
            )
            or ""
        )

        if not container_id:
            raise HarnessError(
                "Started RuntimeInstance "
                "returned no container_id."
            )

        fresh_access = (
            _fresh_access_for_selected_gpu(
                api=api,
                gpu_id=(
                    selection.gpu_id
                ),
                access_resolver=(
                    access_resolver
                ),
            )
        )

        expected_device_path = (
            fresh_access[
                "container_device_paths"
            ][
                0
            ]
        )

        inspection = (
            docker.inspect_container(
                container_id
            )
        )

        container_proof = (
            verify_started_container(
                started_instance=(
                    started
                ),
                inspection=(
                    inspection
                ),
                expected_device_path=(
                    expected_device_path
                ),
            )
        )

        health = health_probe(
            host_port=(
                selection.host_port
            )
        )

        inference = inference_probe(
            host_port=(
                selection.host_port
            )
        )

        result = {
            "status":
                "proof_succeeded",

            "instance_id":
                created_instance_id,

            "gpu_id":
                selection.gpu_id,

            "model_id":
                selection.model_id,

            "host_port":
                selection.host_port,

            "physical_access":
                fresh_access,

            "container_proof":
                container_proof,

            "health":
                health,

            "inference":
                inference,
        }

    except Exception as error:
        proof_error = error

    finally:
        cleanup_errors: list[
            str
        ] = []

        if created_instance_id:
            cleanup_errors = (
                cleanup_temporary_instance(
                    api=api,
                    instance_id=(
                        created_instance_id
                    ),
                )
            )

        try:
            after_instances = _instance_ids(
                api.instances()
            )

            if (
                after_instances
                != before_instances
            ):
                cleanup_errors.append(
                    "RuntimeInstance set did "
                    "not return to its exact "
                    "pre-proof state."
                )

        except Exception as error:
            cleanup_errors.append(
                "instance-state verification: "
                + str(
                    error
                )
            )

        try:
            after_managed = (
                docker.managed_container_ids(
                    running_only=False,
                )
            )

            if (
                after_managed
                != before_managed
            ):
                cleanup_errors.append(
                    "Managed container set did "
                    "not return to its exact "
                    "pre-proof state."
                )

        except Exception as error:
            cleanup_errors.append(
                "container-state verification: "
                + str(
                    error
                )
            )

        try:
            after_probes = (
                docker.probe_container_names()
            )

            if (
                after_probes
                != before_probes
            ):
                cleanup_errors.append(
                    "Probe container set did "
                    "not return to its exact "
                    "pre-proof state."
                )

        except Exception as error:
            cleanup_errors.append(
                "probe-state verification: "
                + str(
                    error
                )
            )

        if proof_error is not None:
            message = (
                "Real Vulkan proof failed: "
                + str(
                    proof_error
                )
            )

            if cleanup_errors:
                message += (
                    "\nCleanup errors:\n- "
                    + "\n- ".join(
                        cleanup_errors
                    )
                )

            raise HarnessError(
                message
            ) from proof_error

        if cleanup_errors:
            raise HarnessError(
                "Real Vulkan proof completed "
                "but cleanup verification "
                "failed:\n- "
                + "\n- ".join(
                    cleanup_errors
                )
            )

    assert result is not None

    result[
        "cleanup_verified"
    ] = True

    return result


def parser(
) -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        description=(
            "Fail-closed native-Linux "
            "llama.cpp Vulkan end-to-end "
            "validation harness."
        )
    )

    mode = (
        result
        .add_mutually_exclusive_group()
    )

    mode.add_argument(
        "--check",
        action="store_true",
        help=(
            "Readiness only. This is "
            "the default and performs "
            "no mutation or probe."
        ),
    )

    mode.add_argument(
        "--execute-real-vulkan",
        action="store_true",
        help=(
            "Explicitly opt into one real "
            "native-Linux Vulkan proof."
        ),
    )

    result.add_argument(
        "--base-url",
        default=(
            "http://127.0.0.1:8000"
        ),
    )

    result.add_argument(
        "--gpu-id",
        default=None,
    )

    result.add_argument(
        "--model-id",
        default=None,
    )

    result.add_argument(
        "--host-port",
        type=int,
        default=None,
    )

    result.add_argument(
        "--context-size",
        type=int,
        default=1024,
    )

    result.add_argument(
        "--api-timeout-seconds",
        type=float,
        default=20.0,
    )

    return result


def validate_real_arguments(
    arguments: argparse.Namespace,
) -> ProofSelection:
    if arguments.gpu_id is None:
        raise HarnessError(
            "--execute-real-vulkan "
            "requires --gpu-id."
        )

    if arguments.model_id is None:
        raise HarnessError(
            "--execute-real-vulkan "
            "requires --model-id."
        )

    if arguments.host_port is None:
        raise HarnessError(
            "--execute-real-vulkan "
            "requires --host-port."
        )

    if not (
        128
        <= arguments.context_size
        <= 1048576
    ):
        raise HarnessError(
            "--context-size must be "
            "between 128 and 1048576."
        )

    return ProofSelection(
        gpu_id=str(
            arguments.gpu_id
        ),
        model_id=str(
            arguments.model_id
        ),
        host_port=int(
            arguments.host_port
        ),
        context_size=int(
            arguments.context_size
        ),
    )


def main(
    argv: (
        list[
            str
        ]
        | None
    ) = None,
) -> int:
    arguments = parser().parse_args(
        argv
    )

    api = ApiClient(
        arguments.base_url,
        timeout_seconds=(
            arguments
            .api_timeout_seconds
        ),
    )

    docker = DockerReadOnly()

    try:
        if arguments.execute_real_vulkan:
            selection = (
                validate_real_arguments(
                    arguments
                )
            )

            result = execute_real_proof(
                api=api,
                docker=docker,
                selection=selection,
            )

            print(
                json.dumps(
                    result,
                    indent=2,
                    sort_keys=True,
                )
            )

            return 0

        report = build_readiness(
            api=api,
            docker=docker,
            gpu_id=arguments.gpu_id,
            model_id=arguments.model_id,
            host_port=(
                arguments.host_port
            ),
        )

        print(
            json.dumps(
                report,
                indent=2,
                sort_keys=True,
            )
        )

        # --check reports readiness truthfully but is not
        # itself considered a failed command when the host
        # is ineligible.
        return 0

    except HarnessError as error:
        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )

        return 2


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
