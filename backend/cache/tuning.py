from __future__ import annotations

import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.cache.fingerprints import (
    sampled_file_identity,
    tuning_fingerprint,
    tuning_identity,
)
from backend.cache.io import (
    atomic_write_json,
    payload_checksum,
    quarantine,
    read_json,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
TUNING_ROOT = (
    PROJECT_ROOT
    / "data"
    / "autotune"
)

TUNING_SCHEMA_VERSION = 1
AUTOTUNER_VERSION = (
    "llamacpp-layer-autotune-v1"
)


def resolve_image_digest(
    image: str,
) -> str | None:
    try:
        result = subprocess.run(
            [
                "docker",
                "image",
                "inspect",
                image,
                "--format",
                "{{.Id}}",
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )

    except (
        OSError,
        subprocess.TimeoutExpired,
    ):
        return None

    value = result.stdout.strip()

    return value or None


def _legacy_profile_path(
    spec: dict[str, Any],
) -> Path:
    path = Path(
        spec["host_model_path"]
    )

    stat = path.stat()

    arguments = spec.get(
        "server_arguments",
        [],
    )

    try:
        ctx_index = arguments.index(
            "--ctx-size"
        )

        context_size = arguments[
            ctx_index + 1
        ]

    except (
        ValueError,
        IndexError,
    ):
        context_size = None

    source = {
        "path":
            str(path.resolve()),
        "size":
            stat.st_size,
        "modified_ns":
            stat.st_mtime_ns,
        "image":
            spec["image"],
        "context_size":
            context_size,
        "gpu_ids": [
            item["gpu_id"]
            for item
            in spec["plan"][
                "assignments"
            ]
        ],
    }

    digest = hashlib.sha256(
        json.dumps(
            source,
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()[:20]

    return (
        TUNING_ROOT
        / f"{digest}.json"
    )


def _migrate_legacy_profile(
    spec: dict[str, Any],
    *,
    image_digest: str | None,
) -> dict[str, Any] | None:
    expected_model_path = str(
        Path(
            spec["host_model_path"]
        ).expanduser().resolve()
    )

    expected_gpus = [
        item.get("gpu_id")
        for item
        in spec["plan"]["assignments"]
    ]

    candidates: list[Path] = []

    calculated_path = (
        _legacy_profile_path(spec)
    )

    if calculated_path.exists():
        candidates.append(
            calculated_path
        )

    if TUNING_ROOT.exists():
        for candidate in sorted(
            TUNING_ROOT.glob("*.json")
        ):
            if (
                candidate not in candidates
                and not candidate.name.startswith(
                    "tune-v1_"
                )
            ):
                candidates.append(
                    candidate
                )

    for legacy_path in candidates:
        try:
            legacy = read_json(
                legacy_path
            )

        except (
            OSError,
            ValueError,
            json.JSONDecodeError,
        ):
            continue

        if (
            legacy.get(
                "autotuner_version"
            )
            != AUTOTUNER_VERSION
        ):
            continue

        if (
            legacy.get("image")
            != spec.get("image")
        ):
            continue

        legacy_model_path = (
            legacy.get("model_path")
        )

        if not legacy_model_path:
            continue

        try:
            resolved_legacy_model = str(
                Path(
                    legacy_model_path
                ).expanduser().resolve()
            )

        except OSError:
            continue

        if (
            resolved_legacy_model
            != expected_model_path
        ):
            continue

        cached_gpus = [
            item.get("gpu_id")
            for item
            in legacy.get(
                "gpu_assignments",
                [],
            )
        ]

        if (
            cached_gpus
            != expected_gpus
        ):
            continue

        winner = legacy.get(
            "winner"
        )

        if (
            not isinstance(
                winner,
                dict,
            )
            or winner.get("status")
            != "complete"
            or not winner.get(
                "tensor_split"
            )
        ):
            continue

        target = save_tuning_profile(
            spec,
            legacy,
            image_digest=
                image_digest,
        )

        try:
            migrated_from = str(
                legacy_path.relative_to(
                    PROJECT_ROOT
                )
            )

        except ValueError:
            migrated_from = str(
                legacy_path
            )

        return {
            "status": "restored",
            "cache_hit": True,
            "fingerprint":
                target.stem.replace(
                    "tune-v1_",
                    "tune-v1:",
                ),
            "invalidations": [],
            "profile": legacy,
            "migrated_from":
                migrated_from,
        }

    return None

def build_tuning_cache_document(
    spec: dict[str, Any],
    result: dict[str, Any],
    *,
    image_digest: str | None = None,
) -> tuple[
    str,
    dict[str, Any],
]:
    model = sampled_file_identity(
        Path(
            spec["host_model_path"]
        )
    )

    identity = tuning_identity(
        spec,
        model_identity=model,
        runtime_image_digest=
            image_digest,
        autotuner_version=
            AUTOTUNER_VERSION,
    )

    fingerprint = tuning_fingerprint(
        spec,
        model_identity=model,
        runtime_image_digest=
            image_digest,
        autotuner_version=
            AUTOTUNER_VERSION,
    )

    document = {
        "schema_version":
            TUNING_SCHEMA_VERSION,
        "kind":
            "llamacpp_tuning_profile",
        "created_at":
            datetime.now(
                timezone.utc
            ).isoformat(),
        "fingerprint":
            fingerprint,
        "identity":
            identity,
        "data":
            result,
    }

    document["checksum"] = (
        payload_checksum(document)
    )

    return fingerprint, document


def save_tuning_profile(
    spec: dict[str, Any],
    result: dict[str, Any],
    *,
    output_path: Path | None = None,
    image_digest: str | None = None,
) -> Path:
    (
        fingerprint,
        document,
    ) = build_tuning_cache_document(
        spec,
        result,
        image_digest=image_digest,
    )

    TUNING_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    target = (
        TUNING_ROOT
        / (
            fingerprint.replace(
                ":",
                "_",
            )
            + ".json"
        )
    )

    atomic_write_json(
        target,
        document,
    )

    if output_path is not None:
        atomic_write_json(
            output_path,
            result,
        )

    return target


def restore_tuning_profile(
    spec: dict[str, Any],
    *,
    image_digest: str | None = None,
) -> dict[str, Any]:
    try:
        model = sampled_file_identity(
            Path(
                spec[
                    "host_model_path"
                ]
            )
        )

    except OSError as error:
        return {
            "status": "unsafe",
            "cache_hit": False,
            "invalidations": [
                "Model file unavailable: "
                f"{error}"
            ],
        }

    fingerprint = tuning_fingerprint(
        spec,
        model_identity=model,
        runtime_image_digest=
            image_digest,
        autotuner_version=
            AUTOTUNER_VERSION,
    )

    path = (
        TUNING_ROOT
        / (
            fingerprint.replace(
                ":",
                "_",
            )
            + ".json"
        )
    )

    if not path.exists():
        migrated = (
            _migrate_legacy_profile(
                spec,
                image_digest=
                    image_digest,
            )
        )

        if migrated is not None:
            return migrated

        return {
            "status": "missing",
            "cache_hit": False,
            "fingerprint":
                fingerprint,
            "invalidations": [
                "No matching tuning profile exists."
            ],
        }

    try:
        document = read_json(path)

        expected = document.get(
            "checksum"
        )

        unsigned = dict(document)
        unsigned.pop(
            "checksum",
            None,
        )

        if expected != payload_checksum(
            unsigned
        ):
            raise ValueError(
                "Cache checksum mismatch."
            )

        if (
            document.get(
                "schema_version"
            )
            != TUNING_SCHEMA_VERSION
        ):
            return {
                "status": "stale",
                "cache_hit": False,
                "fingerprint":
                    fingerprint,
                "invalidations": [
                    "Tuning cache schema version changed."
                ],
            }

        if (
            document.get(
                "fingerprint"
            )
            != fingerprint
        ):
            return {
                "status": "stale",
                "cache_hit": False,
                "fingerprint":
                    fingerprint,
                "invalidations": [
                    "Tuning fingerprint changed."
                ],
            }

        profile = document["data"]
        winner = profile.get("winner")

        if (
            not isinstance(
                winner,
                dict,
            )
            or winner.get("status")
            != "complete"
            or not winner.get(
                "tensor_split"
            )
        ):
            path.unlink(
                missing_ok=True
            )

            migrated = (
                _migrate_legacy_profile(
                    spec,
                    image_digest=
                        image_digest,
                )
            )

            if migrated is not None:
                return migrated

            return {
                "status": "stale",
                "cache_hit": False,
                "fingerprint":
                    fingerprint,
                "invalidations": [
                    "Cached tuning profile has no valid winner."
                ],
            }

        return {
            "status": "restored",
            "cache_hit": True,
            "fingerprint":
                fingerprint,
            "invalidations": [],
            "profile":
                profile,
        }

    except Exception as error:
        quarantined = quarantine(
            path,
            (
                f"{type(error).__name__}: "
                f"{error}"
            ),
        )

        return {
            "status": "corrupt",
            "cache_hit": False,
            "fingerprint":
                fingerprint,
            "invalidations": [
                "Profile was quarantined: "
                f"{quarantined.name}"
            ],
        }


def list_tuning_profiles(
) -> list[dict[str, Any]]:
    profiles: list[
        dict[str, Any]
    ] = []

    if not TUNING_ROOT.exists():
        return profiles

    for path in sorted(
        TUNING_ROOT.glob(
            "*.json"
        )
    ):
        try:
            document = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            if (
                document.get("kind")
                == "llamacpp_tuning_profile"
            ):
                profiles.append(
                    {
                        "path": str(
                            path.relative_to(
                                PROJECT_ROOT
                            )
                        ),
                        "fingerprint":
                            document.get(
                                "fingerprint"
                            ),
                        "created_at":
                            document.get(
                                "created_at"
                            ),
                        "winner":
                            document.get(
                                "data",
                                {},
                            ).get(
                                "winner"
                            ),
                    }
                )

            else:
                profiles.append(
                    {
                        "path": str(
                            path.relative_to(
                                PROJECT_ROOT
                            )
                        ),
                        "legacy": True,
                        "winner":
                            document.get(
                                "winner"
                            ),
                    }
                )

        except (
            OSError,
            json.JSONDecodeError,
        ):
            profiles.append(
                {
                    "path": str(
                        path.relative_to(
                            PROJECT_ROOT
                        )
                    ),
                    "corrupt": True,
                }
            )

    return profiles
