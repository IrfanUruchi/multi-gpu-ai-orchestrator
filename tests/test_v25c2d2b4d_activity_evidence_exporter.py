from __future__ import annotations

import json
import subprocess
import tarfile

from pathlib import Path

import pytest

from tools.validation import (
    export_native_vulkan_multi_device_activity_evidence
    as exporter,
)


def _git(
    root: Path,
    *arguments: str,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            "git",
            *arguments,
        ],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    )


def _repo(
    tmp_path: Path,
) -> tuple[
    Path,
    str,
    str,
]:
    root = (
        tmp_path
        / "source"
    )

    root.mkdir()

    _git(
        root,
        "init",
        "-q",
    )

    _git(
        root,
        "config",
        "user.email",
        "c2d2b4@example.invalid",
    )

    _git(
        root,
        "config",
        "user.name",
        "C2D2B4 Test",
    )

    (
        root
        / "tracked.txt"
    ).write_text(
        "frozen-source\n",
        encoding="utf-8",
    )

    _git(
        root,
        "add",
        "tracked.txt",
    )

    _git(
        root,
        "commit",
        "-q",
        "-m",
        "frozen source",
    )

    commit = _git(
        root,
        "rev-parse",
        "HEAD",
    ).stdout.strip()

    tag = (
        "v2.5c2d2b4-test-final"
    )

    _git(
        root,
        "tag",
        "-a",
        tag,
        "-m",
        "synthetic frozen B4",
    )

    return (
        root,
        commit,
        tag,
    )


def _report(
    *,
    physical_status: str = "proven",
) -> dict[str, object]:
    return {
        "schema":
            exporter.REPORT_SCHEMA,

        "milestone":
            exporter.MILESTONE,

        "host": {
            "linux": True,
            "is_wsl": False,
            "architecture": "amd64",
            "kernel_release": "synthetic",
        },

        "physical_activity": {
            "status":
                physical_status,
            "window_id":
                "native-window",
            "devices":
                [],
        },

        "runtime_activity": {
            "status":
                "not_proven",
            "active_runtime_device_names":
                [],
        },

        "proof_boundaries": {
            "physical_multi_device_activity":
                physical_status,

            "physical_to_runtime_mapping":
                "not_proven",

            "c2d1_final_execution":
                "not_proven",

            "production_multi_device_vulkan":
                "locked",
        },
    }


def test_export_creates_source_pinned_evidence_bundle(
    tmp_path,
) -> None:
    root, commit, tag = _repo(
        tmp_path
    )

    output = (
        tmp_path
        / "bundle"
    )

    result = exporter.export_activity_evidence_bundle(
        report=_report(),
        project_root=root,
        output_directory=output,
        source_tag=tag,
    )

    assert result.source_commit == commit
    assert result.source_tag == tag

    assert result.report_path.is_file()
    assert result.manifest_path.is_file()
    assert result.archive_path.is_file()
    assert result.checksums_path.is_file()

    manifest = json.loads(
        result.manifest_path.read_text(
            encoding="utf-8"
        )
    )

    assert manifest["schema"] == (
        exporter.BUNDLE_SCHEMA
    )

    assert manifest["milestone"] == (
        "V2.5C2D2B4"
    )

    assert manifest[
        "source_commit"
    ] == commit

    assert manifest[
        "source_tag"
    ] == tag

    assert manifest[
        "physical_activity_status"
    ] == "proven"

    assert manifest[
        "physical_to_runtime_mapping"
    ] == "not_proven"

    assert manifest[
        "c2d1_final_execution"
    ] == "not_proven"

    assert manifest[
        "production_multi_device_vulkan"
    ] == "locked"

    assert manifest[
        "runtime_install_embedded"
    ] is False

    assert manifest[
        "image_pull_embedded"
    ] is False

    verify = subprocess.run(
        [
            "sha256sum",
            "-c",
            "SHA256SUMS",
        ],
        cwd=output,
        check=False,
        capture_output=True,
        text=True,
    )

    assert verify.returncode == 0, (
        verify.stdout
        + verify.stderr
    )

    with tarfile.open(
        result.archive_path,
        "r:gz",
    ) as archive:
        names = set(
            archive.getnames()
        )

        assert "tracked.txt" in names

        member = archive.extractfile(
            "tracked.txt"
        )

        assert member is not None

        assert member.read() == (
            b"frozen-source\n"
        )


def test_export_archive_ignores_untracked_worktree_junk(
    tmp_path,
) -> None:
    root, _, tag = _repo(
        tmp_path
    )

    (
        root
        / "untracked-junk.txt"
    ).write_text(
        "must-not-enter-source-proof\n",
        encoding="utf-8",
    )

    result = exporter.export_activity_evidence_bundle(
        report=_report(),
        project_root=root,
        output_directory=(
            tmp_path
            / "bundle"
        ),
        source_tag=tag,
    )

    with tarfile.open(
        result.archive_path,
        "r:gz",
    ) as archive:
        names = set(
            archive.getnames()
        )

    assert "tracked.txt" in names

    assert (
        "untracked-junk.txt"
        not in names
    )


def test_export_rejects_dirty_tracked_source(
    tmp_path,
) -> None:
    root, _, tag = _repo(
        tmp_path
    )

    (
        root
        / "tracked.txt"
    ).write_text(
        "changed-after-freeze\n",
        encoding="utf-8",
    )

    with pytest.raises(
        exporter.ActivityEvidenceExportError,
        match="tracked working tree must be clean",
    ):
        exporter.export_activity_evidence_bundle(
            report=_report(),
            project_root=root,
            output_directory=(
                tmp_path
                / "bundle"
            ),
            source_tag=tag,
        )


def test_export_rejects_tag_that_is_not_current_head(
    tmp_path,
) -> None:
    root, _, old_tag = _repo(
        tmp_path
    )

    (
        root
        / "second.txt"
    ).write_text(
        "new-head\n",
        encoding="utf-8",
    )

    _git(
        root,
        "add",
        "second.txt",
    )

    _git(
        root,
        "commit",
        "-q",
        "-m",
        "move head",
    )

    with pytest.raises(
        exporter.ActivityEvidenceExportError,
        match="source tag does not resolve to current HEAD",
    ):
        exporter.export_activity_evidence_bundle(
            report=_report(),
            project_root=root,
            output_directory=(
                tmp_path
                / "bundle"
            ),
            source_tag=old_tag,
        )


def test_export_rejects_strengthened_proof_claims(
    tmp_path,
) -> None:
    root, _, tag = _repo(
        tmp_path
    )

    report = _report()

    report[
        "runtime_activity"
    ][
        "status"
    ] = "proven"

    with pytest.raises(
        exporter.ActivityEvidenceExportError,
        match="runtime activity must remain not_proven",
    ):
        exporter.export_activity_evidence_bundle(
            report=report,
            project_root=root,
            output_directory=(
                tmp_path
                / "bundle"
            ),
            source_tag=tag,
        )
