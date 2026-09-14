#!/usr/bin/env python3

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tarfile

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


REPORT_SCHEMA = (
    "mgai-native-vulkan-multi-device-"
    "physical-activity-proof-v1"
)

BUNDLE_SCHEMA = (
    "mgai-native-vulkan-multi-device-"
    "activity-evidence-bundle-v1"
)

MILESTONE = "V2.5C2D2B4"

_COMMIT = re.compile(
    r"^[0-9a-f]{40}$"
)


class ActivityEvidenceExportError(
    RuntimeError
):
    pass


@dataclass(frozen=True)
class ActivityEvidenceBundleResult:
    output_directory: Path
    report_path: Path
    manifest_path: Path
    archive_path: Path
    checksums_path: Path
    source_commit: str
    source_tag: str


def sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    with path.open(
        "rb"
    ) as stream:
        for chunk in iter(
            lambda: stream.read(
                1024 * 1024
            ),
            b"",
        ):
            digest.update(
                chunk
            )

    return digest.hexdigest()


def _run_git(
    project_root: Path,
    arguments: Sequence[str],
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            [
                "git",
                *arguments,
            ],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (
        FileNotFoundError,
        subprocess.TimeoutExpired,
        OSError,
    ) as error:
        raise ActivityEvidenceExportError(
            f"git command failed: {error}"
        ) from error


def _git_text(
    project_root: Path,
    arguments: Sequence[str],
) -> str:
    result = _run_git(
        project_root,
        arguments,
    )

    if result.returncode != 0:
        raise ActivityEvidenceExportError(
            result.stderr.strip()
            or result.stdout.strip()
            or "git command failed"
        )

    return result.stdout.strip()


def resolve_source_identity(
    *,
    project_root: Path,
    source_tag: str,
) -> tuple[str, str]:
    project_root = (
        project_root
        .resolve()
    )

    if not (
        project_root
        / ".git"
    ).exists():
        raise ActivityEvidenceExportError(
            "project_root must be a Git working tree"
        )

    exact_tag = str(
        source_tag
    ).strip()

    if not exact_tag:
        raise ActivityEvidenceExportError(
            "source_tag must not be empty"
        )

    commit = _git_text(
        project_root,
        [
            "rev-parse",
            "HEAD",
        ],
    ).lower()

    if not _COMMIT.fullmatch(
        commit
    ):
        raise ActivityEvidenceExportError(
            "HEAD did not resolve to a canonical commit"
        )

    tag_commit = _git_text(
        project_root,
        [
            "rev-list",
            "-n",
            "1",
            exact_tag,
        ],
    ).lower()

    if tag_commit != commit:
        raise ActivityEvidenceExportError(
            "source tag does not resolve to current HEAD"
        )

    tracked = _run_git(
        project_root,
        [
            "diff",
            "--quiet",
            "HEAD",
            "--",
        ],
    )

    if tracked.returncode != 0:
        raise ActivityEvidenceExportError(
            "tracked working tree must be clean"
        )

    staged = _run_git(
        project_root,
        [
            "diff",
            "--cached",
            "--quiet",
        ],
    )

    if staged.returncode != 0:
        raise ActivityEvidenceExportError(
            "staged tree must be clean"
        )

    return commit, exact_tag


def _validate_report(
    report: dict[str, Any],
) -> None:
    if report.get(
        "schema"
    ) != REPORT_SCHEMA:
        raise ActivityEvidenceExportError(
            "report schema is not the frozen B4 schema"
        )

    if report.get(
        "milestone"
    ) != MILESTONE:
        raise ActivityEvidenceExportError(
            "report milestone is not V2.5C2D2B4"
        )

    if "status" in report:
        raise ActivityEvidenceExportError(
            "B4 report must not contain a misleading "
            "top-level proof status"
        )

    runtime_activity = report.get(
        "runtime_activity"
    )

    if (
        not isinstance(
            runtime_activity,
            dict,
        )
        or runtime_activity.get(
            "status"
        ) != "not_proven"
    ):
        raise ActivityEvidenceExportError(
            "B4 runtime activity must remain not_proven"
        )

    boundaries = report.get(
        "proof_boundaries"
    )

    if not isinstance(
        boundaries,
        dict,
    ):
        raise ActivityEvidenceExportError(
            "B4 report omitted proof boundaries"
        )

    if boundaries.get(
        "physical_to_runtime_mapping"
    ) != "not_proven":
        raise ActivityEvidenceExportError(
            "physical/runtime mapping must remain not_proven"
        )

    if boundaries.get(
        "c2d1_final_execution"
    ) != "not_proven":
        raise ActivityEvidenceExportError(
            "C2D1 final execution must remain not_proven"
        )

    if boundaries.get(
        "production_multi_device_vulkan"
    ) != "locked":
        raise ActivityEvidenceExportError(
            "production multi-device Vulkan must remain locked"
        )

    physical_status = boundaries.get(
        "physical_multi_device_activity"
    )

    if physical_status not in {
        "proven",
        "not_proven",
    }:
        raise ActivityEvidenceExportError(
            "physical activity boundary is invalid"
        )

    physical = report.get(
        "physical_activity"
    )

    if (
        not isinstance(
            physical,
            dict,
        )
        or physical.get(
            "status"
        ) != physical_status
    ):
        raise ActivityEvidenceExportError(
            "physical activity report and boundary disagree"
        )


def write_checksums(
    *,
    output_directory: Path,
    files: Sequence[Path],
) -> Path:
    target = (
        output_directory
        / "SHA256SUMS"
    )

    target.write_text(
        "".join(
            (
                f"{sha256_file(path)}  "
                f"{path.name}\n"
            )
            for path in files
        ),
        encoding="utf-8",
    )

    return target


def export_activity_evidence_bundle(
    *,
    report: dict[str, Any],
    project_root: Path,
    output_directory: Path,
    source_tag: str,
) -> ActivityEvidenceBundleResult:
    _validate_report(
        report
    )

    project_root = (
        project_root
        .resolve()
    )

    output_directory = (
        output_directory
        .resolve()
    )

    commit, exact_tag = resolve_source_identity(
        project_root=project_root,
        source_tag=source_tag,
    )

    if output_directory.exists():
        if any(
            output_directory.iterdir()
        ):
            raise ActivityEvidenceExportError(
                "output directory already exists "
                "and is not empty"
            )
    else:
        output_directory.mkdir(
            parents=True,
            exist_ok=False,
        )

    report_path = (
        output_directory
        / "proof-report.json"
    )

    report_path.write_text(
        json.dumps(
            report,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    archive_path = (
        output_directory
        / "source-tree.tar.gz"
    )

    archive = _run_git(
        project_root,
        [
            "archive",
            "--format=tar.gz",
            f"--output={archive_path}",
            commit,
        ],
    )

    if archive.returncode != 0:
        raise ActivityEvidenceExportError(
            archive.stderr.strip()
            or "git archive failed"
        )

    try:
        with tarfile.open(
            archive_path,
            "r:gz",
        ) as source_archive:
            if not source_archive.getnames():
                raise ActivityEvidenceExportError(
                    "source archive is empty"
                )
    except (
        tarfile.TarError,
        OSError,
    ) as error:
        raise ActivityEvidenceExportError(
            f"source archive is invalid: {error}"
        ) from error

    report_sha = sha256_file(
        report_path
    )

    archive_sha = sha256_file(
        archive_path
    )

    manifest_path = (
        output_directory
        / "bundle-manifest.json"
    )

    manifest = {
        "schema":
            BUNDLE_SCHEMA,

        "milestone":
            MILESTONE,

        "source_commit":
            commit,

        "source_tag":
            exact_tag,

        "source_archive":
            archive_path.name,

        "source_archive_sha256":
            archive_sha,

        "proof_report":
            report_path.name,

        "proof_report_sha256":
            report_sha,

        "physical_activity_status":
            report[
                "proof_boundaries"
            ][
                "physical_multi_device_activity"
            ],

        "physical_to_runtime_mapping":
            "not_proven",

        "c2d1_final_execution":
            "not_proven",

        "production_multi_device_vulkan":
            "locked",

        "runtime_install_embedded":
            False,

        "image_pull_embedded":
            False,
    }

    manifest_path.write_text(
        json.dumps(
            manifest,
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    checksums_path = write_checksums(
        output_directory=output_directory,
        files=[
            report_path,
            archive_path,
            manifest_path,
        ],
    )

    return ActivityEvidenceBundleResult(
        output_directory=output_directory,
        report_path=report_path,
        manifest_path=manifest_path,
        archive_path=archive_path,
        checksums_path=checksums_path,
        source_commit=commit,
        source_tag=exact_tag,
    )
