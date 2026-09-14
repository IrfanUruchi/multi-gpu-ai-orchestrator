from __future__ import annotations

import hashlib
import json
import subprocess

from pathlib import Path

import pytest

from tools.validation import (
    export_native_vulkan_stage0_bundle as exporter,
)


ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


def test_frozen_identity_constants_are_exact(
) -> None:
    assert exporter.EXPECTED_COMMIT == (
        "9bcde114f500d7e51b6f8a835a7621e5064b28e7"
    )

    assert exporter.EXPECTED_TAG == (
        "v2.4d4d4a4a3-"
        "proof-host-stage0-readiness-final"
    )


def test_frozen_stage0_hash_constant_is_exact(
) -> None:
    assert (
        exporter.EXPECTED_STAGE0_SHA256
        == (
            "f780524c1beb08d684bd5bbfb746c073"
            "eaffe8758f38ca6941751084dcfc0fd9"
        )
    )


def test_frozen_stage0_blob_hash_is_exact(
) -> None:
    commit = exporter.resolve_frozen_commit(
        ROOT
    )

    payload = exporter.frozen_stage0_blob(
        ROOT,
        commit=commit,
    )

    assert hashlib.sha256(
        payload
    ).hexdigest() == (
        exporter.EXPECTED_STAGE0_SHA256
    )


def test_launcher_is_stage0_check_only(
) -> None:
    launcher = exporter.launcher_text()

    assert "--check" in launcher

    assert (
        "--execute-real-vulkan"
        in launcher
    )

    assert (
        "never executes a real Vulkan proof"
        in launcher
    )


def test_launcher_contains_no_docker_mutation(
) -> None:
    launcher = exporter.launcher_text()

    for forbidden in (
        "docker create",
        "docker run",
        "docker start",
        "docker stop",
        "docker restart",
        "docker rm",
        "docker pull",
        "docker compose",
        "curl ",
        "wget ",
        "pip install",
    ):
        assert forbidden not in launcher


def test_export_creates_expected_artifacts(
    tmp_path,
) -> None:
    output = (
        tmp_path
        / "bundle"
    )

    result = exporter.export_bundle(
        project_root=ROOT,
        output_directory=output,
    )

    assert result.stage0_path.is_file()
    assert result.launcher_path.is_file()
    assert result.manifest_path.is_file()
    assert result.readme_path.is_file()
    assert result.checksums_path.is_file()


def test_exported_stage0_is_exact_frozen_blob(
    tmp_path,
) -> None:
    output = (
        tmp_path
        / "bundle"
    )

    result = exporter.export_bundle(
        project_root=ROOT,
        output_directory=output,
    )

    assert hashlib.sha256(
        result.stage0_path.read_bytes()
    ).hexdigest() == (
        exporter.EXPECTED_STAGE0_SHA256
    )


def test_manifest_is_standalone_and_never_authorizes_execution(
    tmp_path,
) -> None:
    output = (
        tmp_path
        / "bundle"
    )

    exporter.export_bundle(
        project_root=ROOT,
        output_directory=output,
    )

    manifest = json.loads(
        (
            output
            / "bundle-manifest.json"
        ).read_text(
            encoding="utf-8"
        )
    )

    assert manifest[
        "source_commit"
    ] == exporter.EXPECTED_COMMIT

    assert manifest[
        "launcher_mode"
    ] == "stage0_check_only"

    assert manifest[
        "project_checkout_required"
    ] is False

    assert manifest[
        "control_plane_required"
    ] is False

    assert manifest[
        "runtime_pack_required"
    ] is False

    assert manifest[
        "model_required"
    ] is False

    assert manifest[
        "real_execution_authorized"
    ] is False

    assert manifest[
        "runtime_probe_embedded"
    ] is False

    assert manifest[
        "docker_mutation_embedded"
    ] is False


def test_sha256sums_verify(
    tmp_path,
) -> None:
    output = (
        tmp_path
        / "bundle"
    )

    exporter.export_bundle(
        project_root=ROOT,
        output_directory=output,
    )

    result = subprocess.run(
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

    assert result.returncode == 0, (
        result.stdout
        + result.stderr
    )


def test_nonempty_output_directory_is_rejected(
    tmp_path,
) -> None:
    output = (
        tmp_path
        / "bundle"
    )

    output.mkdir()

    (
        output
        / "existing.txt"
    ).write_text(
        "occupied\n",
        encoding="utf-8",
    )

    with pytest.raises(
        exporter.Stage0BundleExportError,
        match="not empty",
    ):
        exporter.export_bundle(
            project_root=ROOT,
            output_directory=output,
        )
