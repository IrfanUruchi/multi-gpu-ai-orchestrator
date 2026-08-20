from __future__ import annotations

import json
import os
import platform
from collections.abc import Iterator
from typing import Any

from backend.hardware.detector import (
    detect_hardware,
)
from backend.runtime_packs.docker_engine import (
    DockerEngineClient,
    DockerEngineError,
)
from backend.runtime_packs.models import (
    RuntimeHostProfile,
)


def _normalize_architecture(
    value: str,
) -> str:
    normalized = value.strip().lower()

    aliases = {
        "x86_64": "amd64",
        "x64": "amd64",
        "aarch64": "arm64",
    }

    return aliases.get(
        normalized,
        normalized or "unknown",
    )


def _strings(
    value: Any,
) -> Iterator[str]:
    if value is None:
        return

    if hasattr(
        value,
        "model_dump",
    ):
        value = value.model_dump()

    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
        return

    if isinstance(
        value,
        (list, tuple, set),
    ):
        for item in value:
            yield from _strings(item)
        return

    yield str(value)


def _detect_accelerators(
) -> tuple[list[str], list[str]]:
    try:
        snapshot = detect_hardware()
        values = list(
            _strings(snapshot)
        )
    except Exception:
        values = []

    joined = " ".join(
        values
    ).lower()

    vendors: list[str] = []
    accelerators: list[str] = []

    rules = (
        ("nvidia", ("nvidia", "geforce", "quadro", "tesla")),
        ("amd", ("advanced micro devices", "radeon", "amd gpu")),
        ("intel", ("intel arc", "intel gpu", "xe graphics")),
        ("apple", ("apple gpu", "apple silicon", "metal")),
    )

    for vendor, markers in rules:
        if any(
            marker in joined
            for marker in markers
        ):
            vendors.append(vendor)

    for value in values:
        lowered = value.lower()

        if any(
            marker in lowered
            for marker in (
                "nvidia",
                "geforce",
                "radeon",
                "intel arc",
                "apple gpu",
            )
        ):
            if value not in accelerators:
                accelerators.append(
                    value
                )

    if not vendors:
        vendors.append("cpu")

    return (
        sorted(set(vendors)),
        accelerators[:32],
    )


def detect_runtime_host(
    docker: DockerEngineClient | None = None,
) -> RuntimeHostProfile:
    docker = docker or DockerEngineClient()

    operating_system = (
        platform.system().lower()
        or "unknown"
    )

    architecture = (
        _normalize_architecture(
            platform.machine()
        )
    )

    override = os.getenv(
        "MGAI_HOST_PLATFORM",
        "",
    ).strip().lower()

    if override in {
        "mac",
        "macos",
        "darwin",
    }:
        host_platform = "macos"
        source = "environment"
    elif override in {
        "windows",
        "windows-wsl",
        "wsl",
    }:
        host_platform = "windows-wsl"
        source = "environment"
    elif override:
        host_platform = override
        source = "environment"
    else:
        host_platform = (
            "macos"
            if operating_system == "darwin"
            else "windows-wsl"
            if (
                operating_system == "linux"
                and (
                    os.getenv("WSL_INTEROP")
                    or "microsoft"
                    in platform.release().lower()
                )
            )
            else operating_system
        )
        source = "runtime"

    vendors, accelerators = (
        _detect_accelerators()
    )

    docker_available = False
    docker_os = None
    docker_arch = None

    try:
        information = docker.info()
        docker_available = True
        docker_os = str(
            information.get(
                "OSType",
                "",
            )
            or information.get(
                "OperatingSystem",
                "",
            )
            or ""
        ) or None

        docker_arch = (
            _normalize_architecture(
                str(
                    information.get(
                        "Architecture",
                        "",
                    )
                )
            )
            or None
        )
    except DockerEngineError:
        pass

    if host_platform == "macos":
        vendors = sorted(
            set(vendors)
            | {"apple"}
            - {"cpu"}
        )

    return RuntimeHostProfile(
        host_platform=host_platform,
        operating_system=operating_system,
        architecture=architecture,
        vendors=vendors,
        accelerators=accelerators,
        docker_available=docker_available,
        docker_operating_system=docker_os,
        docker_architecture=docker_arch,
        platform_source=source,
    )
