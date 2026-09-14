from __future__ import annotations

import hashlib
import json

from pathlib import Path

import pytest

from tools.validation import (
    export_native_vulkan_stage0_bundle as stage0_exporter,
)

from tools.validation import (
    validate_external_stage0_evidence as validator,
)


ROOT = (
    Path(__file__)
    .resolve()
    .parents[1]
)


def sha(
    path: Path,
) -> str:
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def make_report(
    *,
    green: bool,
) -> dict:
    if green:
        reasons = []

        candidates = [
            {
                "path":
                    "/dev/dri/renderD128",

                "vendor":
                    "intel",

                "candidate":
                    True,
            }
        ]

    else:
        reasons = [
            "Proof host must be native Linux; WSL is rejected."
        ]

        candidates = []

    return {
        "schema":
            "mgai-native-vulkan-proof-host-stage0-v1",

        "mode":
            "stage0_check",

        "host":
            {
                "linux":
                    True,

                "is_wsl":
                    not green,

                "architecture":
                    "amd64",

                "kernel_release":
                    "6.8-test",
            },

        "docker":
            {
                "available":
                    True,

                "server_version":
                    "29.0",

                "probe_containers":
                    [],

                "running_managed_containers":
                    [],

                "error":
                    None,
            },

        "render_nodes":
            candidates,

        "candidate_render_nodes":
            candidates,

        "selected_render_node":
            None,

        "stage0_ready":
            green,

        "real_execution_authorized":
            False,

        "reasons":
            reasons,
    }


def build_fixture(
    tmp_path: Path,
    *,
    green: bool,
) -> tuple[
    Path,
    Path,
]:
    reference = (
        tmp_path
        / "reference"
    )

    stage0_exporter.export_bundle(
        project_root=ROOT,
        output_directory=reference,
    )

    evidence = (
        tmp_path
        / "evidence"
    )

    evidence.mkdir()

    (
        evidence
        / "stage0-report.json"
    ).write_text(
        json.dumps(
            make_report(
                green=green,
            ),
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    (
        evidence
        / "host-uname.txt"
    ).write_text(
        "Linux proof-host 6.8-test x86_64 GNU/Linux\n",
        encoding="utf-8",
    )

    (
        evidence
        / "evidence-time-utc.txt"
    ).write_text(
        "2026-08-15T10:30:00Z\n",
        encoding="utf-8",
    )

    names = (
        *validator.REFERENCE_FILES,
        *validator.RETURNED_FILES,
    )

    lines = []

    for name in names:
        path = (
            reference
            / name
            if name
            in validator.REFERENCE_FILES
            else evidence
            / name
        )

        lines.append(
            f"{sha(path)}  {name}"
        )

    (
        evidence
        / "returned-evidence.sha256"
    ).write_text(
        "\n".join(
            lines
        )
        + "\n",
        encoding="utf-8",
    )

    return (
        evidence,
        reference,
    )


def test_frozen_identity_constants(
) -> None:
    assert (
        validator.EXPECTED_STAGE0_SHA256
        == (
            "f780524c1beb08d684bd5bbfb746c073"
            "eaffe8758f38ca6941751084dcfc0fd9"
        )
    )

    assert (
        validator.EXPECTED_LAUNCHER_SHA256
        == (
            "cb6b8d430bcad0c7e9a216f98fc7c96"
            "d908d75b7322542a3799f7eb2668942d1"
        )
    )


def test_parse_sha256_manifest_accepts_exact_set(
    tmp_path,
) -> None:
    evidence, _ = build_fixture(
        tmp_path,
        green=False,
    )

    parsed = (
        validator.parse_sha256_manifest(
            evidence
            / "returned-evidence.sha256"
        )
    )

    assert set(
        parsed
    ) == set(
        validator.REQUIRED_HASH_ENTRIES
    )


def test_parse_sha256_manifest_rejects_malformed_line(
    tmp_path,
) -> None:
    path = (
        tmp_path
        / "returned-evidence.sha256"
    )

    path.write_text(
        "not-a-hash\n",
        encoding="utf-8",
    )

    with pytest.raises(
        validator.ExternalEvidenceError,
        match="Malformed",
    ):
        validator.parse_sha256_manifest(
            path
        )


def test_parse_sha256_manifest_rejects_duplicate(
    tmp_path,
) -> None:
    evidence, _ = build_fixture(
        tmp_path,
        green=False,
    )

    path = (
        evidence
        / "returned-evidence.sha256"
    )

    text = path.read_text(
        encoding="utf-8"
    )

    first = text.splitlines()[
        0
    ]

    path.write_text(
        text
        + first
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        validator.ExternalEvidenceError,
        match="Duplicate",
    ):
        validator.parse_sha256_manifest(
            path
        )


def test_parse_sha256_manifest_rejects_missing_entry(
    tmp_path,
) -> None:
    evidence, _ = build_fixture(
        tmp_path,
        green=False,
    )

    path = (
        evidence
        / "returned-evidence.sha256"
    )

    lines = path.read_text(
        encoding="utf-8"
    ).splitlines()

    path.write_text(
        "\n".join(
            lines[:-1]
        )
        + "\n",
        encoding="utf-8",
    )

    with pytest.raises(
        validator.ExternalEvidenceError,
        match="hash set mismatch",
    ):
        validator.parse_sha256_manifest(
            path
        )


def test_valid_green_external_evidence(
    tmp_path,
) -> None:
    evidence, reference = (
        build_fixture(
            tmp_path,
            green=True,
        )
    )

    result = (
        validator.validate_external_evidence(
            evidence_dir=evidence,
            reference_bundle_dir=reference,
        )
    )

    assert result.evidence_valid is True
    assert result.stage0_ready is True

    assert (
        result.candidate_native_linux
        is True
    )

    assert (
        result.classification
        == "valid_stage0_green"
    )

    assert (
        result.real_execution_authorized
        is False
    )


def test_valid_red_external_evidence(
    tmp_path,
) -> None:
    evidence, reference = (
        build_fixture(
            tmp_path,
            green=False,
        )
    )

    result = (
        validator.validate_external_evidence(
            evidence_dir=evidence,
            reference_bundle_dir=reference,
        )
    )

    assert result.evidence_valid is True
    assert result.stage0_ready is False

    assert (
        result.classification
        == "valid_stage0_red"
    )

    assert (
        result.real_execution_authorized
        is False
    )


def test_tampered_report_is_rejected(
    tmp_path,
) -> None:
    evidence, reference = (
        build_fixture(
            tmp_path,
            green=True,
        )
    )

    path = (
        evidence
        / "stage0-report.json"
    )

    path.write_text(
        path.read_text(
            encoding="utf-8"
        )
        + " ",
        encoding="utf-8",
    )

    with pytest.raises(
        validator.ExternalEvidenceError,
        match="hash mismatch",
    ):
        validator.validate_external_evidence(
            evidence_dir=evidence,
            reference_bundle_dir=reference,
        )


def test_reference_stage0_tamper_is_rejected(
    tmp_path,
) -> None:
    evidence, reference = (
        build_fixture(
            tmp_path,
            green=False,
        )
    )

    path = (
        reference
        / "native_vulkan_proof_host_readiness.py"
    )

    path.write_text(
        "# tampered\n",
        encoding="utf-8",
    )

    with pytest.raises(
        validator.ExternalEvidenceError,
        match="frozen A4A3",
    ):
        validator.validate_external_evidence(
            evidence_dir=evidence,
            reference_bundle_dir=reference,
        )


def test_report_schema_mismatch_is_rejected(
    tmp_path,
) -> None:
    report = make_report(
        green=False
    )

    report[
        "schema"
    ] = "wrong"

    with pytest.raises(
        validator.ExternalEvidenceError,
        match="schema mismatch",
    ):
        validator.validate_stage0_report(
            report
        )


def test_claimed_execution_authorization_is_rejected(
) -> None:
    report = make_report(
        green=True
    )

    report[
        "real_execution_authorized"
    ] = True

    with pytest.raises(
        validator.ExternalEvidenceError,
        match="authorization",
    ):
        validator.validate_stage0_report(
            report
        )


def test_invalid_evidence_time_is_rejected(
) -> None:
    with pytest.raises(
        validator.ExternalEvidenceError,
        match="YYYY-MM-DD",
    ):
        validator.validate_evidence_time(
            "15-08-2026 10:30"
        )
