#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


# PORTABLE_NATIVE_VULKAN_STAGE0_BUNDLE_V2_4D4D4A4A4
#
# This exporter packages the exact frozen A4A3 Stage-0
# readiness tool for standalone use on another machine.
#
# The exported bundle:
#
# - requires Python 3
# - optionally observes Docker
# - does not require MGAI source
# - does not require the control plane
# - does not require a Runtime Pack
# - cannot authorize real execution


EXPECTED_TAG = (
    "v2.4d4d4a4a3-"
    "proof-host-stage0-readiness-final"
)

EXPECTED_COMMIT = (
    "9bcde114f500d7e51b6f8a835a7621e5064b28e7"
)

STAGE0_SOURCE_PATH = (
    "tools/validation/"
    "native_vulkan_proof_host_readiness.py"
)

EXPECTED_STAGE0_SHA256 = (
    "f780524c1beb08d684bd5bbfb746c073"
    "eaffe8758f38ca6941751084dcfc0fd9"
)


class Stage0BundleExportError(
    RuntimeError
):
    pass


@dataclass(
    frozen=True,
)
class Stage0BundleResult:
    output_directory: Path
    stage0_path: Path
    launcher_path: Path
    manifest_path: Path
    readme_path: Path
    checksums_path: Path
    source_commit: str
    source_tag: str


def sha256_bytes(
    payload: bytes,
) -> str:
    return hashlib.sha256(
        payload
    ).hexdigest()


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


def run_git_text(
    project_root: Path,
    arguments: Sequence[str],
) -> str:
    try:
        result = subprocess.run(
            [
                "git",
                *arguments,
            ],
            cwd=project_root,
            check=False,
            capture_output=True,
            text=True,
            timeout=60,
        )

    except (
        FileNotFoundError,
        subprocess.TimeoutExpired,
        OSError,
    ) as error:
        raise Stage0BundleExportError(
            f"Git command failed: {error}"
        ) from error

    if result.returncode != 0:
        raise Stage0BundleExportError(
            result.stderr.strip()
            or "Git command failed."
        )

    return result.stdout.strip()


def git_blob(
    project_root: Path,
    *,
    commit: str,
    path: str,
) -> bytes:
    try:
        result = subprocess.run(
            [
                "git",
                "show",
                f"{commit}:{path}",
            ],
            cwd=project_root,
            check=False,
            capture_output=True,
            timeout=60,
        )

    except (
        FileNotFoundError,
        subprocess.TimeoutExpired,
        OSError,
    ) as error:
        raise Stage0BundleExportError(
            f"Frozen blob read failed: {error}"
        ) from error

    if result.returncode != 0:
        raise Stage0BundleExportError(
            result.stderr.decode(
                "utf-8",
                errors="replace",
            ).strip()
            or "Frozen Stage-0 blob unavailable."
        )

    return result.stdout


def resolve_frozen_commit(
    project_root: Path,
) -> str:
    commit = run_git_text(
        project_root,
        [
            "rev-list",
            "-n",
            "1",
            EXPECTED_TAG,
        ],
    )

    if commit != EXPECTED_COMMIT:
        raise Stage0BundleExportError(
            "Frozen A4A3 tag does not resolve "
            "to the expected commit."
        )

    return commit


def frozen_stage0_blob(
    project_root: Path,
    *,
    commit: str,
) -> bytes:
    payload = git_blob(
        project_root,
        commit=commit,
        path=STAGE0_SOURCE_PATH,
    )

    actual = sha256_bytes(
        payload
    )

    if actual != EXPECTED_STAGE0_SHA256:
        raise Stage0BundleExportError(
            "Frozen Stage-0 blob hash mismatch."
        )

    return payload


def launcher_text(
) -> str:
    return r'''#!/usr/bin/env bash
set -Eeuo pipefail

HERE="$(
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
    pwd
)"

TOOL="$HERE/native_vulkan_proof_host_readiness.py"

for ARG in "$@"; do
    if [[ "$ARG" == "--execute-real-vulkan" ]]; then
        echo "ERROR: Stage-0 never executes a real Vulkan proof." >&2
        exit 2
    fi
done

if command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
elif command -v python >/dev/null 2>&1; then
    PYTHON="$(command -v python)"
else
    echo "ERROR: Python 3 is required." >&2
    exit 2
fi

exec "$PYTHON" "$TOOL" \
    --check \
    "$@"
'''


def readme_text(
    *,
    source_commit: str,
    source_tag: str,
) -> str:
    return f"""Multi-GPU AI Orchestrator
Portable Native-Linux Vulkan Stage-0 Bundle
V2.4D4D4A4A4

Frozen Stage-0 source:

  commit: {source_commit}
  tag:    {source_tag}

Purpose:

  Determine whether a machine is a plausible physical
  native-Linux AMD/Intel Vulkan proof host.

This bundle is standalone.

It does NOT require:

  - an MGAI project checkout
  - the control plane
  - a model
  - a Runtime Pack
  - a Vulkan inference image

Usage:

  ./RUN_STAGE0_CHECK.sh

Optional exact render node:

  ./RUN_STAGE0_CHECK.sh \\
      --render-node /dev/dri/renderD128

Stage-0 observes:

  - native Linux vs WSL
  - architecture
  - Docker server availability
  - existing MGAI probe containers
  - running MGAI-managed containers
  - DRM render nodes
  - DRM sysfs vendor evidence
  - AMD / Intel candidate identity
  - advisory vulkaninfo/lspci presence
  - advisory RAM/disk values

Stage-0 does NOT:

  - infer VulkanN
  - run a Vulkan runtime probe
  - create RuntimeInstances
  - install Runtime Packs
  - pull images
  - mutate Docker
  - execute inference
  - authorize real execution

A green Stage-0 report means only:

  "This host is physically plausible."

It does NOT mean:

  "Run inference now."

The next authoritative gate remains frozen A4A1 --check.
"""


def write_checksums(
    output_directory: Path,
    files: Sequence[Path],
) -> Path:
    target = (
        output_directory
        / "SHA256SUMS"
    )

    lines = [
        (
            f"{sha256_file(path)}  "
            f"{path.name}"
        )
        for path in files
    ]

    target.write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )

    return target


def export_bundle(
    *,
    project_root: Path,
    output_directory: Path,
) -> Stage0BundleResult:
    project_root = (
        project_root
        .resolve()
    )

    output_directory = (
        output_directory
        .resolve()
    )

    if not (
        project_root
        / ".git"
    ).is_dir():
        raise Stage0BundleExportError(
            "project_root must be a Git working tree."
        )

    if output_directory.exists():
        if any(
            output_directory.iterdir()
        ):
            raise Stage0BundleExportError(
                "output directory already exists "
                "and is not empty."
            )

    else:
        output_directory.mkdir(
            parents=True,
            exist_ok=False,
        )

    commit = resolve_frozen_commit(
        project_root
    )

    payload = frozen_stage0_blob(
        project_root,
        commit=commit,
    )

    stage0_path = (
        output_directory
        / "native_vulkan_proof_host_readiness.py"
    )

    stage0_path.write_bytes(
        payload
    )

    stage0_path.chmod(
        0o755
    )

    launcher_path = (
        output_directory
        / "RUN_STAGE0_CHECK.sh"
    )

    launcher_path.write_text(
        launcher_text(),
        encoding="utf-8",
    )

    launcher_path.chmod(
        0o755
    )

    manifest_path = (
        output_directory
        / "bundle-manifest.json"
    )

    manifest = {
        "schema":
            "mgai-native-vulkan-stage0-bundle-v1",

        "milestone":
            "V2.4D4D4A4A4",

        "source_tag":
            EXPECTED_TAG,

        "source_commit":
            commit,

        "stage0_filename":
            stage0_path.name,

        "stage0_sha256":
            EXPECTED_STAGE0_SHA256,

        "launcher_filename":
            launcher_path.name,

        "launcher_mode":
            "stage0_check_only",

        "project_checkout_required":
            False,

        "control_plane_required":
            False,

        "runtime_pack_required":
            False,

        "model_required":
            False,

        "real_execution_authorized":
            False,

        "runtime_probe_embedded":
            False,

        "docker_mutation_embedded":
            False,

        "image_pull_embedded":
            False,

        "install_embedded":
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

    readme_path = (
        output_directory
        / "README.txt"
    )

    readme_path.write_text(
        readme_text(
            source_commit=commit,
            source_tag=EXPECTED_TAG,
        ),
        encoding="utf-8",
    )

    checksums_path = write_checksums(
        output_directory,
        [
            stage0_path,
            launcher_path,
            manifest_path,
            readme_path,
        ],
    )

    return Stage0BundleResult(
        output_directory=output_directory,
        stage0_path=stage0_path,
        launcher_path=launcher_path,
        manifest_path=manifest_path,
        readme_path=readme_path,
        checksums_path=checksums_path,
        source_commit=commit,
        source_tag=EXPECTED_TAG,
    )


def build_parser(
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export the frozen A4A3 Stage-0 readiness "
            "tool as a standalone portable bundle."
        )
    )

    parser.add_argument(
        "--project-root",
        type=Path,
        default=Path.cwd(),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
    )

    return parser


def main(
    argv: list[str] | None = None,
) -> int:
    arguments = build_parser().parse_args(
        argv
    )

    try:
        result = export_bundle(
            project_root=(
                arguments.project_root
            ),
            output_directory=(
                arguments.output_dir
            ),
        )

    except Stage0BundleExportError as error:
        print(
            f"ERROR: {error}",
            file=sys.stderr,
        )

        return 2

    print(
        json.dumps(
            {
                "status":
                    "exported",

                "output_directory":
                    str(
                        result.output_directory
                    ),

                "source_commit":
                    result.source_commit,

                "source_tag":
                    result.source_tag,

                "stage0":
                    str(
                        result.stage0_path
                    ),

                "launcher":
                    str(
                        result.launcher_path
                    ),

                "launcher_mode":
                    "stage0_check_only",
            },
            indent=2,
            sort_keys=True,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
