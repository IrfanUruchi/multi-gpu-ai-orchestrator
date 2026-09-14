from __future__ import annotations

import hashlib
import json
import subprocess
import tarfile

from pathlib import Path

import pytest

from tools.validation import (
    export_native_vulkan_bundle as exporter,
)


ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


def test_frozen_identity_constants_are_exact(
) -> None:
    assert exporter.EXPECTED_COMMIT == (
        "1a6baf5eb6f9f52ed9979decb3175fe235a63217"
    )

    assert exporter.EXPECTED_TAG == (
        "v2.4d4d4a4a1-"
        "native-vulkan-real-proof-harness-final"
    )


def test_frozen_harness_hash_constants_are_exact(
) -> None:
    assert (
        exporter.EXPECTED_HARNESS_SHA256
        == (
            "ebff086bdabdffb6d0d5e50c492019f9"
            "8c634524db08f451d9b165156e58669c"
        )
    )

    assert (
        exporter.EXPECTED_HARNESS_TEST_SHA256
        == (
            "570e8d60b28cf5ba95dc67a9230aca3b"
            "04a56b9704751483d060f67b92193978"
        )
    )


def test_launcher_is_check_only(
) -> None:
    launcher = exporter.check_only_launcher(
        expected_commit=exporter.EXPECTED_COMMIT,
        expected_tag=exporter.EXPECTED_TAG,
    )

    assert "--check" in launcher

    assert (
        '--execute-real-vulkan'
        in launcher
    )

    assert (
        "this launcher is CHECK-ONLY"
        in launcher
    )


def test_launcher_has_no_docker_mutation_commands(
) -> None:
    launcher = exporter.check_only_launcher(
        expected_commit=exporter.EXPECTED_COMMIT,
        expected_tag=exporter.EXPECTED_TAG,
    )

    for forbidden in (
        "docker create",
        "docker run",
        "docker start",
        "docker stop",
        "docker restart",
        "docker rm",
        "docker pull",
        "docker compose up",
        "docker compose down",
    ):
        assert forbidden not in launcher


def test_exporter_source_has_no_network_or_runtime_install(
) -> None:
    source = Path(
        exporter.__file__
    ).read_text(
        encoding="utf-8"
    )

    for forbidden in (
        "urllib.request",
        "requests.get",
        "pip install",
        "docker pull",
        "install_pack(",
        "install_runtime(",
    ):
        assert forbidden not in source


def test_export_bundle_creates_expected_artifacts(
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

    assert result.archive_path.is_file()
    assert result.manifest_path.is_file()
    assert result.launcher_path.is_file()
    assert result.readme_path.is_file()
    assert result.checksums_path.is_file()

    assert result.commit == (
        exporter.EXPECTED_COMMIT
    )

    assert result.tag == (
        exporter.EXPECTED_TAG
    )


def test_export_manifest_pins_frozen_source(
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
        "source_tag"
    ] == exporter.EXPECTED_TAG

    assert manifest[
        "launcher_mode"
    ] == "check_only"

    assert manifest[
        "real_execution_embedded"
    ] is False

    assert manifest[
        "runtime_install_embedded"
    ] is False

    assert manifest[
        "image_pull_embedded"
    ] is False


def test_exported_archive_contains_frozen_harness(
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

    with tarfile.open(
        result.archive_path,
        "r:gz",
    ) as archive:
        member = archive.extractfile(
            exporter.HARNESS_PATH
        )

        assert member is not None

        payload = member.read()

    assert hashlib.sha256(
        payload
    ).hexdigest() == (
        exporter.EXPECTED_HARNESS_SHA256
    )


def test_sha256sums_matches_exported_files(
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


def test_imported_main_error_path_reports_clean_error(
    tmp_path,
    monkeypatch,
    capsys,
) -> None:
    def fail_export(
        **_kwargs,
    ):
        raise exporter.BundleExportError(
            "synthetic export failure"
        )

    monkeypatch.setattr(
        exporter,
        "export_bundle",
        fail_export,
    )

    result = exporter.main(
        [
            "--project-root",
            str(ROOT),
            "--output-dir",
            str(
                tmp_path
                / "bundle"
            ),
        ]
    )

    captured = capsys.readouterr()

    assert result == 2

    assert (
        "ERROR: synthetic export failure"
        in captured.err
    )
