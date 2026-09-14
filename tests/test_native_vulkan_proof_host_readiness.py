from __future__ import annotations

import os
import stat
import subprocess

from pathlib import Path

from tools.validation import (
    native_vulkan_proof_host_readiness as readiness,
)


class FakeStat:
    def __init__(
        self,
        *,
        char_device: bool,
        major: int = 226,
        minor: int = 128,
    ) -> None:
        self.st_mode = (
            stat.S_IFCHR
            if char_device
            else stat.S_IFREG
        )

        self.st_rdev = os.makedev(
            major,
            minor,
        )


def fake_char_stat(
    _path,
):
    return FakeStat(
        char_device=True
    )


def fake_access(
    _path,
    _mode,
) -> bool:
    return True


class FakeDocker:
    def __init__(
        self,
        *,
        available: bool = True,
        probes=(),
        managed=(),
    ) -> None:
        self.available = available
        self.probes = tuple(
            probes
        )
        self.managed = tuple(
            managed
        )

    def observe(
        self,
    ) -> readiness.DockerFacts:
        return readiness.DockerFacts(
            available=self.available,
            server_version=(
                "29.0"
                if self.available
                else None
            ),
            probe_containers=(
                self.probes
            ),
            running_managed_containers=(
                self.managed
            ),
            error=(
                None
                if self.available
                else "unavailable"
            ),
        )


def native_amd64(
) -> readiness.HostFacts:
    return readiness.HostFacts(
        linux=True,
        is_wsl=False,
        architecture="amd64",
        kernel_release="6.8-test",
    )


def wsl_amd64(
) -> readiness.HostFacts:
    return readiness.HostFacts(
        linux=True,
        is_wsl=True,
        architecture="amd64",
        kernel_release="6.6-microsoft",
    )


def non_linux(
) -> readiness.HostFacts:
    return readiness.HostFacts(
        linux=False,
        is_wsl=False,
        architecture="amd64",
        kernel_release="test",
    )


def create_render_sysfs(
    tmp_path: Path,
    *,
    node_name: str,
    vendor_id: str,
) -> tuple[
    Path,
    Path,
]:
    dev_root = (
        tmp_path
        / "dev"
        / "dri"
    )

    dev_root.mkdir(
        parents=True
    )

    node = (
        dev_root
        / node_name
    )

    node.write_text(
        "",
        encoding="utf-8",
    )

    sysfs = (
        tmp_path
        / "sys"
        / "class"
        / "drm"
    )

    vendor = (
        sysfs
        / node_name
        / "device"
        / "vendor"
    )

    vendor.parent.mkdir(
        parents=True
    )

    vendor.write_text(
        vendor_id
        + "\n",
        encoding="utf-8",
    )

    return (
        node,
        sysfs,
    )


def build(
    *,
    tmp_path: Path,
    vendor_id: str = "0x1002",
    host_provider=native_amd64,
    docker=None,
    selected=None,
):
    node, sysfs = (
        create_render_sysfs(
            tmp_path,
            node_name="renderD128",
            vendor_id=vendor_id,
        )
    )

    return readiness.build_stage0_readiness(
        docker=(
            docker
            or FakeDocker()
        ),
        selected_render_node=selected,
        host_facts_provider=(
            host_provider
        ),
        render_finder=lambda: [
            node
        ],
        sysfs_root=sysfs,
        stat_function=(
            fake_char_stat
        ),
        access_function=(
            fake_access
        ),
    )


def test_architecture_aliases(
) -> None:
    assert (
        readiness.normalize_architecture(
            "x86_64"
        )
        == "amd64"
    )

    assert (
        readiness.normalize_architecture(
            "aarch64"
        )
        == "arm64"
    )


def test_pci_vendor_mapping(
) -> None:
    assert (
        readiness.vendor_from_pci_id(
            "0x1002"
        )
        == "amd"
    )

    assert (
        readiness.vendor_from_pci_id(
            "0x8086"
        )
        == "intel"
    )

    assert (
        readiness.vendor_from_pci_id(
            "0x10de"
        )
        == "nvidia"
    )


def test_wsl_is_rejected(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        host_provider=wsl_amd64,
    )

    assert (
        report[
            "stage0_ready"
        ]
        is False
    )

    assert any(
        "WSL"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_non_linux_is_rejected(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        host_provider=non_linux,
    )

    assert (
        report[
            "stage0_ready"
        ]
        is False
    )

    assert any(
        "must run Linux"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_docker_unavailable_is_rejected(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        docker=FakeDocker(
            available=False
        ),
    )

    assert (
        report[
            "stage0_ready"
        ]
        is False
    )

    assert any(
        "Docker server"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_no_render_candidate_is_rejected(
) -> None:
    report = readiness.build_stage0_readiness(
        docker=FakeDocker(),
        host_facts_provider=(
            native_amd64
        ),
        render_finder=lambda: [],
    )

    assert (
        report[
            "stage0_ready"
        ]
        is False
    )

    assert any(
        "No AMD/Intel"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_amd_render_candidate_is_ready(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        vendor_id="0x1002",
    )

    assert (
        report[
            "stage0_ready"
        ]
        is True
    )

    assert (
        report[
            "candidate_render_nodes"
        ][
            0
        ][
            "vendor"
        ]
        == "amd"
    )

    assert (
        report[
            "real_execution_authorized"
        ]
        is False
    )


def test_intel_render_candidate_is_ready(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        vendor_id="0x8086",
    )

    assert (
        report[
            "stage0_ready"
        ]
        is True
    )

    assert (
        report[
            "candidate_render_nodes"
        ][
            0
        ][
            "vendor"
        ]
        == "intel"
    )


def test_nvidia_render_node_is_not_initial_candidate(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        vendor_id="0x10de",
    )

    assert (
        report[
            "stage0_ready"
        ]
        is False
    )

    assert (
        report[
            "candidate_render_nodes"
        ]
        == []
    )


def test_explicit_render_node_must_match_candidate(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        selected=(
            "/dev/dri/renderD999"
        ),
    )

    assert (
        report[
            "stage0_ready"
        ]
        is False
    )

    assert any(
        "does not match exactly one"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_existing_probe_container_blocks_readiness(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        docker=FakeDocker(
            probes=(
                "mgai-probe-old",
            )
        ),
    )

    assert (
        report[
            "stage0_ready"
        ]
        is False
    )

    assert any(
        "mgai-probe"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_running_managed_container_blocks_readiness(
    tmp_path,
) -> None:
    report = build(
        tmp_path=tmp_path,
        docker=FakeDocker(
            managed=(
                "mgai-existing",
            )
        ),
    )

    assert (
        report[
            "stage0_ready"
        ]
        is False
    )

    assert any(
        "already running"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_docker_observer_has_no_mutating_surface(
) -> None:
    import inspect

    source = inspect.getsource(
        readiness.DockerObserver
    )

    for forbidden in (
        '"create"',
        '"start"',
        '"stop"',
        '"restart"',
        '"rm"',
        '"run"',
        '"pull"',
    ):
        assert forbidden not in source
