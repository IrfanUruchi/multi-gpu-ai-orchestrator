#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import stat
import subprocess
import sys

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence


# NATIVE_VULKAN_PROOF_HOST_READINESS_V2_4D4D4A4A3
#
# Stage-0 only.
#
# This tool answers:
#
#   "Is this physical host a plausible candidate for the
#    controlled native-Linux Vulkan proof?"
#
# It does not:
#
# - install anything
# - pull anything
# - create/start/stop/remove containers
# - execute a Vulkan runtime probe
# - infer runtime-local Vulkan identities
# - create RuntimeInstances
# - call the inference API
# - authorize the A4A1 real proof
#
# A4A1 remains the real-proof execution authority.


SUPPORTED_ARCHITECTURES = {
    "amd64",
    "arm64",
}

SUPPORTED_PROOF_VENDORS = {
    "amd",
    "intel",
}

PCI_VENDOR_NAMES = {
    "0x1002":
        "amd",

    "0x8086":
        "intel",

    "0x10de":
        "nvidia",
}


class HostReadinessError(
    RuntimeError
):
    pass


@dataclass(
    frozen=True,
)
class HostFacts:
    linux: bool
    is_wsl: bool
    architecture: str
    kernel_release: str


@dataclass(
    frozen=True,
)
class DockerFacts:
    available: bool
    server_version: str | None
    probe_containers: tuple[str, ...]
    running_managed_containers: tuple[str, ...]
    error: str | None


Runner = Callable[
    ...,
    subprocess.CompletedProcess[str],
]

StatFunction = Callable[
    [str | bytes | os.PathLike[str] | os.PathLike[bytes]],
    os.stat_result,
]

AccessFunction = Callable[
    [str | bytes | os.PathLike[str] | os.PathLike[bytes], int],
    bool,
]

RenderFinder = Callable[
    [],
    Sequence[Path],
]

HostFactsProvider = Callable[
    [],
    HostFacts,
]


def normalize_architecture(
    value: str,
) -> str:
    normalized = str(
        value
        or ""
    ).strip().lower()

    aliases = {
        "x86_64":
            "amd64",

        "amd64":
            "amd64",

        "aarch64":
            "arm64",

        "arm64":
            "arm64",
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
        path = Path(
            "/proc/sys/kernel/osrelease"
        )

        try:
            text = path.read_text(
                encoding="utf-8"
            )

        except (
            OSError,
            UnicodeError,
        ):
            text = ""

        if "microsoft" in text.lower():
            is_wsl = True

    return HostFacts(
        linux=linux,
        is_wsl=is_wsl,
        architecture=normalize_architecture(
            platform.machine()
        ),
        kernel_release=release,
    )


class DockerObserver:
    """
    Read-only Docker observation.

    No mutation methods exist.
    """

    def __init__(
        self,
        *,
        runner: Runner | None = None,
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

    def _run(
        self,
        arguments: Sequence[str],
    ) -> subprocess.CompletedProcess[str]:
        try:
            return self._runner(
                [
                    "docker",
                    *arguments,
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )

        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            OSError,
        ) as error:
            raise HostReadinessError(
                f"Docker observation failed: {error}"
            ) from error

    def observe(
        self,
    ) -> DockerFacts:
        version = self._run(
            [
                "version",
                "--format",
                "{{.Server.Version}}",
            ]
        )

        if version.returncode != 0:
            return DockerFacts(
                available=False,
                server_version=None,
                probe_containers=(),
                running_managed_containers=(),
                error=(
                    version.stderr.strip()
                    or version.stdout.strip()
                    or "Docker server unavailable."
                ),
            )

        server_version = (
            version.stdout.strip()
            or None
        )

        all_names = self._run(
            [
                "ps",
                "-a",
                "--format",
                "{{.Names}}",
            ]
        )

        if all_names.returncode != 0:
            return DockerFacts(
                available=False,
                server_version=server_version,
                probe_containers=(),
                running_managed_containers=(),
                error=(
                    all_names.stderr.strip()
                    or "docker ps failed."
                ),
            )

        running_managed = self._run(
            [
                "ps",
                "--filter",
                "label=mgai.managed=true",
                "--format",
                "{{.Names}}",
            ]
        )

        if running_managed.returncode != 0:
            return DockerFacts(
                available=False,
                server_version=server_version,
                probe_containers=(),
                running_managed_containers=(),
                error=(
                    running_managed.stderr.strip()
                    or "managed-container observation failed."
                ),
            )

        probe_names = tuple(
            sorted(
                line.strip()
                for line
                in all_names.stdout.splitlines()
                if line.strip().startswith(
                    "mgai-probe-"
                )
            )
        )

        managed_names = tuple(
            sorted(
                line.strip()
                for line
                in running_managed.stdout.splitlines()
                if line.strip()
            )
        )

        return DockerFacts(
            available=True,
            server_version=server_version,
            probe_containers=probe_names,
            running_managed_containers=managed_names,
            error=None,
        )


def default_render_finder(
) -> Sequence[Path]:
    root = Path(
        "/dev/dri"
    )

    if not root.is_dir():
        return ()

    return tuple(
        sorted(
            root.glob(
                "renderD*"
            ),
            key=lambda path: path.name,
        )
    )


def read_text_optional(
    path: Path,
) -> str | None:
    try:
        value = path.read_text(
            encoding="utf-8"
        ).strip()

    except (
        OSError,
        UnicodeError,
    ):
        return None

    return (
        value
        if value
        else None
    )


def vendor_from_pci_id(
    value: str | None,
) -> str:
    if value is None:
        return "unknown"

    return PCI_VENDOR_NAMES.get(
        value.strip().lower(),
        "unknown",
    )


def inspect_render_node(
    path: Path,
    *,
    sysfs_root: Path = Path(
        "/sys/class/drm"
    ),
    stat_function: StatFunction = os.stat,
    access_function: AccessFunction = os.access,
) -> dict[str, Any]:
    exact_path = Path(
        path
    )

    try:
        device_stat = stat_function(
            exact_path
        )

    except OSError as error:
        return {
            "path":
                str(
                    exact_path
                ),

            "exists":
                False,

            "is_char_device":
                False,

            "major":
                None,

            "minor":
                None,

            "readable":
                False,

            "writable":
                False,

            "sysfs_path":
                None,

            "pci_vendor_id":
                None,

            "vendor":
                "unknown",

            "pci_bus_id":
                None,

            "candidate":
                False,

            "error":
                str(
                    error
                ),
        }

    is_char = stat.S_ISCHR(
        device_stat.st_mode
    )

    major = (
        os.major(
            device_stat.st_rdev
        )
        if is_char
        else None
    )

    minor = (
        os.minor(
            device_stat.st_rdev
        )
        if is_char
        else None
    )

    sysfs_path = (
        sysfs_root
        / exact_path.name
        / "device"
    )

    vendor_file = (
        sysfs_path
        / "vendor"
    )

    vendor_id = read_text_optional(
        vendor_file
    )

    vendor = vendor_from_pci_id(
        vendor_id
    )

    pci_bus_id = None

    try:
        resolved = sysfs_path.resolve(
            strict=True
        )

        name = resolved.name

        if (
            name.count(":") >= 1
            and "." in name
        ):
            pci_bus_id = name

    except OSError:
        pass

    candidate = (
        is_char
        and vendor
        in SUPPORTED_PROOF_VENDORS
    )

    return {
        "path":
            str(
                exact_path
            ),

        "exists":
            True,

        "is_char_device":
            is_char,

        "major":
            major,

        "minor":
            minor,

        # Advisory only.
        #
        # Docker may run as root or rootless and container-side
        # permissions are a separate execution concern.
        "readable":
            access_function(
                exact_path,
                os.R_OK,
            ),

        "writable":
            access_function(
                exact_path,
                os.W_OK,
            ),

        "sysfs_path":
            str(
                sysfs_path
            ),

        "pci_vendor_id":
            vendor_id,

        "vendor":
            vendor,

        "pci_bus_id":
            pci_bus_id,

        "candidate":
            candidate,

        "error":
            None,
    }


def memory_total_bytes(
) -> int | None:
    path = Path(
        "/proc/meminfo"
    )

    try:
        lines = path.read_text(
            encoding="utf-8"
        ).splitlines()

    except (
        OSError,
        UnicodeError,
    ):
        return None

    for line in lines:
        if not line.startswith(
            "MemTotal:"
        ):
            continue

        parts = line.split()

        if len(parts) < 2:
            return None

        try:
            kib = int(
                parts[1]
            )

        except ValueError:
            return None

        return kib * 1024

    return None


def disk_free_bytes(
) -> int | None:
    try:
        usage = shutil.disk_usage(
            "/"
        )

    except OSError:
        return None

    return int(
        usage.free
    )


def build_stage0_readiness(
    *,
    docker: DockerObserver,
    selected_render_node: str | None = None,
    host_facts_provider: HostFactsProvider | None = None,
    render_finder: RenderFinder | None = None,
    sysfs_root: Path = Path(
        "/sys/class/drm"
    ),
    stat_function: StatFunction = os.stat,
    access_function: AccessFunction = os.access,
) -> dict[str, Any]:
    host_facts_provider = (
        host_facts_provider
        or local_host_facts
    )

    render_finder = (
        render_finder
        or default_render_finder
    )

    host = host_facts_provider()

    docker_facts = docker.observe()

    reasons: list[str] = []

    if not host.linux:
        reasons.append(
            "Proof host must run Linux."
        )

    if host.is_wsl:
        reasons.append(
            "Proof host must be native Linux; WSL is rejected."
        )

    if (
        host.architecture
        not in SUPPORTED_ARCHITECTURES
    ):
        reasons.append(
            "Proof host architecture is not supported."
        )

    if not docker_facts.available:
        reasons.append(
            "Docker server is unavailable."
        )

    if docker_facts.probe_containers:
        reasons.append(
            "Existing mgai-probe-* containers are present."
        )

    if (
        docker_facts
        .running_managed_containers
    ):
        reasons.append(
            "Managed MGAI inference containers are already running."
        )

    render_nodes = [
        inspect_render_node(
            path,
            sysfs_root=sysfs_root,
            stat_function=stat_function,
            access_function=access_function,
        )
        for path in render_finder()
    ]

    candidate_nodes = [
        node
        for node in render_nodes
        if node[
            "candidate"
        ]
    ]

    if not candidate_nodes:
        reasons.append(
            "No AMD/Intel DRM render-node candidate was found."
        )

    selected = None

    if selected_render_node is not None:
        matches = [
            node
            for node in candidate_nodes
            if node[
                "path"
            ]
            == selected_render_node
        ]

        if len(
            matches
        ) != 1:
            reasons.append(
                "Explicit render node does not match exactly one "
                "AMD/Intel candidate."
            )

        else:
            selected = matches[
                0
            ]

    tools = {
        "docker":
            shutil.which(
                "docker"
            ),

        "vulkaninfo":
            shutil.which(
                "vulkaninfo"
            ),

        "lspci":
            shutil.which(
                "lspci"
            ),
    }

    report = {
        "schema":
            "mgai-native-vulkan-proof-host-stage0-v1",

        "mode":
            "stage0_check",

        "host":
            {
                "linux":
                    host.linux,

                "is_wsl":
                    host.is_wsl,

                "architecture":
                    host.architecture,

                "kernel_release":
                    host.kernel_release,
            },

        "docker":
            {
                "available":
                    docker_facts.available,

                "server_version":
                    docker_facts.server_version,

                "probe_containers":
                    list(
                        docker_facts.probe_containers
                    ),

                "running_managed_containers":
                    list(
                        docker_facts.running_managed_containers
                    ),

                "error":
                    docker_facts.error,
            },

        "render_nodes":
            render_nodes,

        "candidate_render_nodes":
            candidate_nodes,

        "selected_render_node":
            selected,

        "advisory_tools":
            tools,

        "advisory_memory_total_bytes":
            memory_total_bytes(),

        "advisory_root_disk_free_bytes":
            disk_free_bytes(),

        # IMPORTANT:
        #
        # Stage-0 readiness means only that the host is worth
        # preparing further.
        #
        # It is NOT A4A1 execution authorization.
        "stage0_ready":
            not reasons,

        "real_execution_authorized":
            False,

        "reasons":
            reasons,

        "next_required_gate":
            (
                "Deploy the frozen project/control plane, "
                "prepare the Vulkan Runtime Pack manually, "
                "then run frozen A4A1 --check. "
                "A4A1 remains authoritative."
            ),
    }

    return report


def build_parser(
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Read-only Stage-0 readiness check for a future "
            "native-Linux AMD/Intel Vulkan proof host."
        )
    )

    parser.add_argument(
        "--check",
        action="store_true",
        help=(
            "Run the read-only Stage-0 check. "
            "This is also the default mode."
        ),
    )

    parser.add_argument(
        "--render-node",
        default=None,
        help=(
            "Optional exact /dev/dri/renderD* path to validate. "
            "No ordinal inference is performed."
        ),
    )

    return parser


def main(
    argv: list[str] | None = None,
) -> int:
    arguments = build_parser().parse_args(
        argv
    )

    try:
        report = build_stage0_readiness(
            docker=DockerObserver(),
            selected_render_node=(
                arguments.render_node
            ),
        )

    except HostReadinessError as error:
        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )

        return 2

    print(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
    )

    # Like A4A1 --check, an ineligible host is truthfully
    # reported but is not itself a command failure.
    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
