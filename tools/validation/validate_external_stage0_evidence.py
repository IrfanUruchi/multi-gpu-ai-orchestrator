#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


# EXTERNAL_STAGE0_EVIDENCE_INTAKE_V2_4D4D4A4B2
#
# This validator verifies provenance and consistency of
# evidence returned from an external A4A4 Stage-0 run.
#
# It does NOT:
#
# - run Stage-0 itself
# - mutate Docker
# - create RuntimeInstances
# - execute a Vulkan probe
# - install or pull anything
# - execute inference
# - authorize real execution


EXPECTED_SOURCE_COMMIT = (
    "9bcde114f500d7e51b6f8a835a7621e5064b28e7"
)

EXPECTED_SOURCE_TAG = (
    "v2.4d4d4a4a3-"
    "proof-host-stage0-readiness-final"
)

EXPECTED_STAGE0_SHA256 = (
    "f780524c1beb08d684bd5bbfb746c073"
    "eaffe8758f38ca6941751084dcfc0fd9"
)

EXPECTED_LAUNCHER_SHA256 = (
    "cb6b8d430bcad0c7e9a216f98fc7c96"
    "d908d75b7322542a3799f7eb2668942d1"
)


REFERENCE_FILES = (
    "native_vulkan_proof_host_readiness.py",
    "RUN_STAGE0_CHECK.sh",
    "bundle-manifest.json",
    "README.txt",
    "SHA256SUMS",
)


RETURNED_FILES = (
    "stage0-report.json",
    "host-uname.txt",
    "evidence-time-utc.txt",
)


REQUIRED_HASH_ENTRIES = frozenset(
    (
        *REFERENCE_FILES,
        *RETURNED_FILES,
    )
)


SHA256_LINE = re.compile(
    r"^([0-9A-Fa-f]{64})\s+\*?(.+)$"
)


UTC_TIME = re.compile(
    r"^\d{4}-\d{2}-\d{2}T"
    r"\d{2}:\d{2}:\d{2}Z$"
)


class ExternalEvidenceError(
    RuntimeError
):
    pass


@dataclass(
    frozen=True,
)
class ExternalEvidenceResult:
    evidence_valid: bool
    stage0_ready: bool
    candidate_native_linux: bool
    architecture: str
    evidence_time_utc: str
    report_sha256: str
    real_execution_authorized: bool
    classification: str
    reasons: tuple[str, ...]

    def to_dict(
        self,
    ) -> dict[str, Any]:
        return {
            "schema":
                "mgai-external-stage0-evidence-intake-v1",

            "evidence_valid":
                self.evidence_valid,

            "stage0_ready":
                self.stage0_ready,

            "candidate_native_linux":
                self.candidate_native_linux,

            "architecture":
                self.architecture,

            "evidence_time_utc":
                self.evidence_time_utc,

            "report_sha256":
                self.report_sha256,

            # B2 never converts evidence into execution authority.
            "real_execution_authorized":
                self.real_execution_authorized,

            "classification":
                self.classification,

            "reasons":
                list(
                    self.reasons
                ),

            "next_gate":
                (
                    "Human review is required. "
                    "If Stage-0 is green, frozen A4A1 --check "
                    "remains the next authoritative gate."
                ),
        }


def sha256_file(
    path: Path,
) -> str:
    digest = hashlib.sha256()

    try:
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

    except OSError as error:
        raise ExternalEvidenceError(
            f"Could not hash {path}: {error}"
        ) from error

    return digest.hexdigest()


def read_text(
    path: Path,
) -> str:
    try:
        return path.read_text(
            encoding="utf-8"
        )

    except (
        OSError,
        UnicodeError,
    ) as error:
        raise ExternalEvidenceError(
            f"Could not read {path}: {error}"
        ) from error


def parse_sha256_manifest(
    path: Path,
) -> dict[str, str]:
    text = read_text(
        path
    )

    entries: dict[str, str] = {}

    for line_number, raw in enumerate(
        text.splitlines(),
        start=1,
    ):
        line = raw.strip()

        if not line:
            raise ExternalEvidenceError(
                "returned-evidence.sha256 contains "
                f"a blank line at {line_number}."
            )

        match = SHA256_LINE.fullmatch(
            line
        )

        if match is None:
            raise ExternalEvidenceError(
                "Malformed SHA-256 line "
                f"{line_number}."
            )

        digest = match.group(
            1
        ).lower()

        name = match.group(
            2
        )

        candidate = Path(
            name
        )

        if (
            candidate.name != name
            or name in {
                ".",
                "..",
            }
        ):
            raise ExternalEvidenceError(
                "Evidence hash entry must use "
                f"a plain filename: {name!r}."
            )

        if name in entries:
            raise ExternalEvidenceError(
                f"Duplicate SHA-256 entry: {name}."
            )

        entries[
            name
        ] = digest

    actual_names = frozenset(
        entries
    )

    if actual_names != REQUIRED_HASH_ENTRIES:
        missing = sorted(
            REQUIRED_HASH_ENTRIES
            - actual_names
        )

        extra = sorted(
            actual_names
            - REQUIRED_HASH_ENTRIES
        )

        raise ExternalEvidenceError(
            "Evidence hash set mismatch. "
            f"missing={missing}, extra={extra}."
        )

    return entries


def load_json_object(
    path: Path,
) -> dict[str, Any]:
    text = read_text(
        path
    )

    try:
        value = json.loads(
            text
        )

    except json.JSONDecodeError as error:
        raise ExternalEvidenceError(
            f"Invalid JSON in {path.name}: {error}"
        ) from error

    if not isinstance(
        value,
        dict,
    ):
        raise ExternalEvidenceError(
            f"{path.name} must contain a JSON object."
        )

    return value


def validate_reference_bundle(
    reference_bundle_dir: Path,
) -> dict[str, str]:
    root = reference_bundle_dir.resolve()

    if not root.is_dir():
        raise ExternalEvidenceError(
            "Reference Stage-0 bundle directory "
            "does not exist."
        )

    for name in REFERENCE_FILES:
        path = root / name

        if not path.is_file():
            raise ExternalEvidenceError(
                f"Reference bundle missing {name}."
            )

    hashes = {
        name:
            sha256_file(
                root / name
            )
        for name in REFERENCE_FILES
    }

    if (
        hashes[
            "native_vulkan_proof_host_readiness.py"
        ]
        != EXPECTED_STAGE0_SHA256
    ):
        raise ExternalEvidenceError(
            "Reference bundle Stage-0 hash "
            "does not match frozen A4A3."
        )

    if (
        hashes[
            "RUN_STAGE0_CHECK.sh"
        ]
        != EXPECTED_LAUNCHER_SHA256
    ):
        raise ExternalEvidenceError(
            "Reference bundle launcher hash "
            "does not match frozen A4A4."
        )

    manifest = load_json_object(
        root
        / "bundle-manifest.json"
    )

    expected_manifest = {
        "schema":
            "mgai-native-vulkan-stage0-bundle-v1",

        "source_commit":
            EXPECTED_SOURCE_COMMIT,

        "source_tag":
            EXPECTED_SOURCE_TAG,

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

    for key, expected in (
        expected_manifest.items()
    ):
        actual = manifest.get(
            key
        )

        if actual != expected:
            raise ExternalEvidenceError(
                "Reference manifest mismatch for "
                f"{key}: expected {expected!r}, "
                f"got {actual!r}."
            )

    internal = parse_reference_checksums(
        root
        / "SHA256SUMS"
    )

    for name in (
        "native_vulkan_proof_host_readiness.py",
        "RUN_STAGE0_CHECK.sh",
        "bundle-manifest.json",
        "README.txt",
    ):
        if internal.get(
            name
        ) != hashes[
            name
        ]:
            raise ExternalEvidenceError(
                "Reference SHA256SUMS mismatch "
                f"for {name}."
            )

    return hashes


def parse_reference_checksums(
    path: Path,
) -> dict[str, str]:
    text = read_text(
        path
    )

    entries: dict[str, str] = {}

    for line_number, raw in enumerate(
        text.splitlines(),
        start=1,
    ):
        line = raw.strip()

        if not line:
            continue

        match = SHA256_LINE.fullmatch(
            line
        )

        if match is None:
            raise ExternalEvidenceError(
                "Malformed reference SHA256SUMS "
                f"line {line_number}."
            )

        digest = match.group(
            1
        ).lower()

        name = match.group(
            2
        )

        if Path(
            name
        ).name != name:
            raise ExternalEvidenceError(
                "Reference SHA256SUMS contains "
                f"non-local path {name!r}."
            )

        if name in entries:
            raise ExternalEvidenceError(
                "Duplicate reference checksum "
                f"for {name}."
            )

        entries[
            name
        ] = digest

    return entries


def validate_evidence_time(
    raw: str,
) -> str:
    value = raw.strip()

    if UTC_TIME.fullmatch(
        value
    ) is None:
        raise ExternalEvidenceError(
            "evidence-time-utc.txt must use "
            "YYYY-MM-DDTHH:MM:SSZ."
        )

    try:
        parsed = datetime.fromisoformat(
            value.replace(
                "Z",
                "+00:00",
            )
        )

    except ValueError as error:
        raise ExternalEvidenceError(
            "Evidence UTC timestamp is invalid."
        ) from error

    if parsed.tzinfo != timezone.utc:
        raise ExternalEvidenceError(
            "Evidence timestamp is not UTC."
        )

    return value


def require_bool(
    mapping: Mapping[str, Any],
    key: str,
    *,
    context: str,
) -> bool:
    value = mapping.get(
        key
    )

    if type(
        value
    ) is not bool:
        raise ExternalEvidenceError(
            f"{context}.{key} must be boolean."
        )

    return value


def validate_stage0_report(
    report: Mapping[str, Any],
) -> tuple[
    bool,
    bool,
    str,
    tuple[str, ...],
]:
    if report.get(
        "schema"
    ) != "mgai-native-vulkan-proof-host-stage0-v1":
        raise ExternalEvidenceError(
            "Stage-0 report schema mismatch."
        )

    if report.get(
        "mode"
    ) != "stage0_check":
        raise ExternalEvidenceError(
            "Stage-0 report mode mismatch."
        )

    stage0_ready = require_bool(
        report,
        "stage0_ready",
        context="report",
    )

    authorized = require_bool(
        report,
        "real_execution_authorized",
        context="report",
    )

    if authorized:
        raise ExternalEvidenceError(
            "Stage-0 evidence claims real execution "
            "authorization; reject."
        )

    host = report.get(
        "host"
    )

    if not isinstance(
        host,
        dict,
    ):
        raise ExternalEvidenceError(
            "Stage-0 report.host must be an object."
        )

    linux = require_bool(
        host,
        "linux",
        context="host",
    )

    is_wsl = require_bool(
        host,
        "is_wsl",
        context="host",
    )

    architecture = host.get(
        "architecture"
    )

    if (
        not isinstance(
            architecture,
            str,
        )
        or not architecture.strip()
    ):
        raise ExternalEvidenceError(
            "host.architecture must be non-empty."
        )

    docker = report.get(
        "docker"
    )

    if not isinstance(
        docker,
        dict,
    ):
        raise ExternalEvidenceError(
            "Stage-0 report.docker must be an object."
        )

    docker_available = require_bool(
        docker,
        "available",
        context="docker",
    )

    candidate_nodes = report.get(
        "candidate_render_nodes"
    )

    if not isinstance(
        candidate_nodes,
        list,
    ):
        raise ExternalEvidenceError(
            "candidate_render_nodes must be a list."
        )

    reasons_value = report.get(
        "reasons"
    )

    if not isinstance(
        reasons_value,
        list,
    ):
        raise ExternalEvidenceError(
            "Stage-0 report.reasons must be a list."
        )

    if not all(
        isinstance(
            item,
            str,
        )
        for item in reasons_value
    ):
        raise ExternalEvidenceError(
            "Stage-0 reasons must contain strings."
        )

    reasons = tuple(
        reasons_value
    )

    native_linux = (
        linux
        and not is_wsl
    )

    if stage0_ready:
        if not native_linux:
            raise ExternalEvidenceError(
                "Green Stage-0 report is inconsistent: "
                "host is not native Linux."
            )

        if not docker_available:
            raise ExternalEvidenceError(
                "Green Stage-0 report is inconsistent: "
                "Docker unavailable."
            )

        if not candidate_nodes:
            raise ExternalEvidenceError(
                "Green Stage-0 report is inconsistent: "
                "no candidate render nodes."
            )

        if reasons:
            raise ExternalEvidenceError(
                "Green Stage-0 report is inconsistent: "
                "reasons are non-empty."
            )

    return (
        stage0_ready,
        native_linux,
        architecture.strip(),
        reasons,
    )


def validate_external_evidence(
    *,
    evidence_dir: Path,
    reference_bundle_dir: Path,
) -> ExternalEvidenceResult:
    evidence_root = evidence_dir.resolve()

    if not evidence_root.is_dir():
        raise ExternalEvidenceError(
            "Evidence directory does not exist."
        )

    for name in (
        *RETURNED_FILES,
        "returned-evidence.sha256",
    ):
        path = evidence_root / name

        if not path.is_file():
            raise ExternalEvidenceError(
                f"Evidence directory missing {name}."
            )

    reference_hashes = (
        validate_reference_bundle(
            reference_bundle_dir
        )
    )

    returned_hashes = (
        parse_sha256_manifest(
            evidence_root
            / "returned-evidence.sha256"
        )
    )

    for name in REFERENCE_FILES:
        if returned_hashes[
            name
        ] != reference_hashes[
            name
        ]:
            raise ExternalEvidenceError(
                "External evidence references a different "
                f"bundle file: {name}."
            )

    for name in RETURNED_FILES:
        actual = sha256_file(
            evidence_root
            / name
        )

        expected = returned_hashes[
            name
        ]

        if actual != expected:
            raise ExternalEvidenceError(
                "Returned evidence file hash mismatch "
                f"for {name}."
            )

    evidence_time = (
        validate_evidence_time(
            read_text(
                evidence_root
                / "evidence-time-utc.txt"
            )
        )
    )

    uname = read_text(
        evidence_root
        / "host-uname.txt"
    ).strip()

    if not uname:
        raise ExternalEvidenceError(
            "host-uname.txt is empty."
        )

    report_path = (
        evidence_root
        / "stage0-report.json"
    )

    report = load_json_object(
        report_path
    )

    (
        stage0_ready,
        native_linux,
        architecture,
        reasons,
    ) = validate_stage0_report(
        report
    )

    classification = (
        "valid_stage0_green"
        if stage0_ready
        else "valid_stage0_red"
    )

    return ExternalEvidenceResult(
        evidence_valid=True,
        stage0_ready=stage0_ready,
        candidate_native_linux=(
            native_linux
        ),
        architecture=architecture,
        evidence_time_utc=evidence_time,
        report_sha256=sha256_file(
            report_path
        ),
        real_execution_authorized=False,
        classification=classification,
        reasons=reasons,
    )


def build_parser(
) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Validate evidence returned from an external "
            "A4A4 Stage-0 host-readiness run."
        )
    )

    parser.add_argument(
        "--evidence-dir",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--reference-bundle-dir",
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
        result = validate_external_evidence(
            evidence_dir=(
                arguments.evidence_dir
            ),
            reference_bundle_dir=(
                arguments.reference_bundle_dir
            ),
        )

    except ExternalEvidenceError as error:
        print(
            json.dumps(
                {
                    "schema":
                        "mgai-external-stage0-evidence-intake-v1",

                    "evidence_valid":
                        False,

                    "real_execution_authorized":
                        False,

                    "error":
                        str(
                            error
                        ),
                },
                indent=2,
                sort_keys=True,
            )
        )

        return 2

    print(
        json.dumps(
            result.to_dict(),
            indent=2,
            sort_keys=True,
        )
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
