#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tarfile

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


# PORTABLE_NATIVE_VULKAN_PROOF_BUNDLE_V2_4D4D4A4A2
#
# This exporter packages the exact frozen A4A1 repository
# state for transport to another native-Linux machine.
#
# It does NOT:
#
# - build/start Docker containers
# - install dependencies
# - install Runtime Packs
# - pull images
# - execute a Vulkan probe
# - execute inference
#
# The generated launcher is CHECK-ONLY and explicitly rejects
# --execute-real-vulkan.


EXPECTED_TAG = (
    "v2.4d4d4a4a1-"
    "native-vulkan-real-proof-harness-final"
)

EXPECTED_COMMIT = (
    "1a6baf5eb6f9f52ed9979decb3175fe235a63217"
)

HARNESS_PATH = (
    "tools/validation/native_vulkan_e2e.py"
)

HARNESS_TEST_PATH = (
    "tests/test_native_vulkan_e2e_harness.py"
)

EXPECTED_HARNESS_SHA256 = (
    "ebff086bdabdffb6d0d5e50c492019f9"
    "8c634524db08f451d9b165156e58669c"
)

EXPECTED_HARNESS_TEST_SHA256 = (
    "570e8d60b28cf5ba95dc67a9230aca3b"
    "04a56b9704751483d060f67b92193978"
)


class BundleExportError(
    RuntimeError
):
    pass


@dataclass(
    frozen=True,
)
class BundleExportResult:
    output_directory: Path
    archive_path: Path
    archive_sha256: str
    manifest_path: Path
    launcher_path: Path
    readme_path: Path
    checksums_path: Path
    commit: str
    tag: str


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
        raise BundleExportError(
            f"Git command failed: {error}"
        ) from error

    if result.returncode != 0:
        raise BundleExportError(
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
        raise BundleExportError(
            f"Git blob read failed: {error}"
        ) from error

    if result.returncode != 0:
        raise BundleExportError(
            result.stderr.decode(
                "utf-8",
                errors="replace",
            ).strip()
            or (
                "Could not read frozen "
                f"blob '{path}'."
            )
        )

    return result.stdout


def resolve_frozen_commit(
    project_root: Path,
) -> str:
    resolved = run_git_text(
        project_root,
        [
            "rev-list",
            "-n",
            "1",
            EXPECTED_TAG,
        ],
    )

    if resolved != EXPECTED_COMMIT:
        raise BundleExportError(
            "Frozen A4A1 tag does not resolve "
            "to the expected commit."
        )

    return resolved


def verify_frozen_blobs(
    project_root: Path,
    *,
    commit: str,
) -> dict[str, str]:
    harness = git_blob(
        project_root,
        commit=commit,
        path=HARNESS_PATH,
    )

    tests = git_blob(
        project_root,
        commit=commit,
        path=HARNESS_TEST_PATH,
    )

    harness_sha = sha256_bytes(
        harness
    )

    test_sha = sha256_bytes(
        tests
    )

    if (
        harness_sha
        != EXPECTED_HARNESS_SHA256
    ):
        raise BundleExportError(
            "Frozen harness blob hash "
            "does not match A4A1."
        )

    if (
        test_sha
        != EXPECTED_HARNESS_TEST_SHA256
    ):
        raise BundleExportError(
            "Frozen harness test blob hash "
            "does not match A4A1."
        )

    return {
        HARNESS_PATH:
            harness_sha,

        HARNESS_TEST_PATH:
            test_sha,
    }


def check_only_launcher(
    *,
    expected_commit: str,
    expected_tag: str,
) -> str:
    return f"""#!/usr/bin/env bash
set -Eeuo pipefail

export GIT_PAGER=cat
export PAGER=cat

EXPECTED_COMMIT="{expected_commit}"
EXPECTED_TAG="{expected_tag}"

SCHEME="http"
HOST="127.0.0.1"
PORT="8000"
BASE="${{SCHEME}}://${{HOST}}:${{PORT}}"

PROJECT_DIR="${{1:-$PWD}}"

if [[ "$#" -gt 0 ]]; then
    shift
fi

for ARG in "$@"; do
    if [[ "$ARG" == "--execute-real-vulkan" ]]; then
        echo "ERROR: this launcher is CHECK-ONLY." >&2
        echo "Real execution must be invoked manually after review." >&2
        exit 2
    fi
done

cd "$PROJECT_DIR"

HARNESS="tools/validation/native_vulkan_e2e.py"

[[ -f "$HARNESS" ]] || {{
    echo "ERROR: harness missing: $HARNESS" >&2
    exit 2
}}

if command -v git >/dev/null 2>&1 && [[ -d .git ]]; then
    RESOLVED="$(git rev-list -n 1 "$EXPECTED_TAG")"

    [[ "$RESOLVED" == "$EXPECTED_COMMIT" ]] || {{
        echo "ERROR: frozen A4A1 tag mismatch." >&2
        exit 2
    }}
fi

if [[ -x .venv/bin/python ]]; then
    PYTHON=".venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
else
    echo "ERROR: Python 3 unavailable." >&2
    exit 2
fi

if ! curl -fsS "$BASE/health" >/dev/null; then
    echo "ERROR: control-plane API is not already healthy." >&2
    echo "This launcher will NOT build or start it automatically." >&2
    exit 2
fi

exec "$PYTHON" "$HARNESS" \
    --check \
    --base-url "$BASE" \
    "$@"
"""


def bundle_readme(
    *,
    commit: str,
    tag: str,
) -> str:
    return f"""Multi-GPU AI Orchestrator
Portable Native-Linux Vulkan Proof Bundle
V2.4D4D4A4A2

Frozen source:
  commit: {commit}
  tag:    {tag}

Purpose:
  Move the frozen A4A1 validation harness to a native-Linux
  AMD or Intel machine without changing production policy.

IMPORTANT:
  RUN_CHECK_ONLY.sh is intentionally incapable of invoking
  --execute-real-vulkan.

The launcher does NOT:
  - build the control plane
  - start the control plane
  - install Python packages
  - install a Runtime Pack
  - pull a Docker image
  - run the isolated Vulkan probe
  - create inference
  - mutate Docker

Before using the launcher:
  1. Extract source-tree.tar.gz.
  2. Prepare the project Python environment normally.
  3. Have the existing control-plane API healthy on port 8000.
  4. Run the launcher from outside or inside the extracted tree.

Example:
  ./RUN_CHECK_ONLY.sh /path/to/extracted/project

With explicit readiness selections:
  ./RUN_CHECK_ONLY.sh /path/to/project \\
      --gpu-id amd-pci-0000:03:00.0 \\
      --model-id mdl_example \\
      --host-port 18080

Only after the JSON report says:
  "execution_allowed": true

should a human separately consider running:
  tools/validation/native_vulkan_e2e.py
  --execute-real-vulkan

The portable bundle itself never performs that action.
"""


def write_checksums(
    output_directory: Path,
    files: Sequence[Path],
) -> Path:
    target = (
        output_directory
        / "SHA256SUMS"
    )

    lines = []

    for path in files:
        lines.append(
            f"{sha256_file(path)}  {path.name}"
        )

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
) -> BundleExportResult:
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
    ).exists():
        raise BundleExportError(
            "project_root must be a Git "
            "working tree."
        )

    if output_directory.exists():
        if any(
            output_directory.iterdir()
        ):
            raise BundleExportError(
                "output directory already "
                "exists and is not empty."
            )

    else:
        output_directory.mkdir(
            parents=True,
            exist_ok=False,
        )

    commit = resolve_frozen_commit(
        project_root
    )

    frozen_hashes = verify_frozen_blobs(
        project_root,
        commit=commit,
    )

    archive_path = (
        output_directory
        / "source-tree.tar.gz"
    )

    try:
        result = subprocess.run(
            [
                "git",
                "archive",
                "--format=tar.gz",
                f"--output={archive_path}",
                commit,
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
        raise BundleExportError(
            f"git archive failed: {error}"
        ) from error

    if result.returncode != 0:
        raise BundleExportError(
            result.stderr.strip()
            or "git archive failed."
        )

    try:
        with tarfile.open(
            archive_path,
            "r:gz",
        ) as archive:
            names = set(
                archive.getnames()
            )

    except (
        tarfile.TarError,
        OSError,
    ) as error:
        raise BundleExportError(
            f"exported archive is invalid: {error}"
        ) from error

    required = {
        HARNESS_PATH,
        HARNESS_TEST_PATH,
    }

    if not required.issubset(
        names
    ):
        raise BundleExportError(
            "exported archive omitted "
            "required A4A1 files."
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
            "mgai-native-vulkan-proof-bundle-v1",

        "milestone":
            "V2.4D4D4A4A2",

        "source_tag":
            EXPECTED_TAG,

        "source_commit":
            commit,

        "source_archive":
            archive_path.name,

        "source_archive_sha256":
            archive_sha,

        "frozen_files":
            frozen_hashes,

        "launcher_mode":
            "check_only",

        "real_execution_embedded":
            False,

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

    launcher_path = (
        output_directory
        / "RUN_CHECK_ONLY.sh"
    )

    launcher_path.write_text(
        check_only_launcher(
            expected_commit=commit,
            expected_tag=EXPECTED_TAG,
        ),
        encoding="utf-8",
    )

    launcher_path.chmod(
        0o755
    )

    readme_path = (
        output_directory
        / "README.txt"
    )

    readme_path.write_text(
        bundle_readme(
            commit=commit,
            tag=EXPECTED_TAG,
        ),
        encoding="utf-8",
    )

    checksums_path = write_checksums(
        output_directory,
        [
            archive_path,
            manifest_path,
            launcher_path,
            readme_path,
        ],
    )

    return BundleExportResult(
        output_directory=output_directory,
        archive_path=archive_path,
        archive_sha256=archive_sha,
        manifest_path=manifest_path,
        launcher_path=launcher_path,
        readme_path=readme_path,
        checksums_path=checksums_path,
        commit=commit,
        tag=EXPECTED_TAG,
    )


def build_parser(
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Export the frozen A4A1 native "
            "Vulkan proof harness as a "
            "portable check-only bundle."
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

    except BundleExportError as error:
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
                    result.commit,

                "source_tag":
                    result.tag,

                "archive":
                    str(
                        result.archive_path
                    ),

                "archive_sha256":
                    result.archive_sha256,

                "launcher":
                    str(
                        result.launcher_path
                    ),

                "launcher_mode":
                    "check_only",
            },
            indent=2,
            sort_keys=True,
        )
    )

    return 0


if __name__ == "__main__":
    import sys

    raise SystemExit(
        main()
    )
