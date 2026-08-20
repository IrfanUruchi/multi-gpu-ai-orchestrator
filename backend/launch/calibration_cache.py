from __future__ import annotations

import hashlib
import json
import os

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.launch.models import LaunchPlan


PROJECT_ROOT = Path(__file__).resolve().parents[2]

CALIBRATION_ROOT = (
    PROJECT_ROOT
    / "data"
    / "placement_calibration_v2"
)

CALIBRATION_SCHEMA_VERSION = 1

CALIBRATOR_VERSION = (
    "llamacpp-placement-calibration-v2"
)


def _canonical_json(
    payload: Any,
) -> bytes:
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")


def _sha256(
    payload: Any,
) -> str:
    return hashlib.sha256(
        _canonical_json(payload)
    ).hexdigest()


def calibration_identity(
    plan: LaunchPlan,
    *,
    image_id: str,
) -> dict[str, Any]:
    """
    Deliberately excludes current free VRAM.

    Free VRAM is ephemeral and must be revalidated on every
    launch. The cache stores learned model/runtime/topology
    behavior, not a stale memory snapshot.
    """
    return {
        "schema_version":
            CALIBRATION_SCHEMA_VERSION,

        "calibrator_version":
            CALIBRATOR_VERSION,

        "model": {
            "model_id":
                plan.model_id,
            "model_path":
                plan.model_path,
            "model_file":
                plan.model_file,
            "estimated_model_mb":
                plan.estimated_model_mb,
        },

        "runtime": {
            "runtime_id":
                plan.runtime_id,
            "image_id":
                image_id,
        },

        "ordered_gpu_ids":
            list(plan.gpu_devices),

        "context_length":
            plan.context_length,
    }


def calibration_fingerprint(
    plan: LaunchPlan,
    *,
    image_id: str,
) -> str:
    digest = _sha256(
        calibration_identity(
            plan,
            image_id=image_id,
        )
    )

    return (
        "placement-v2:"
        + digest[:32]
    )


class PlacementCalibrationCache:
    def __init__(
        self,
        *,
        root: Path | None = None,
    ) -> None:
        self.root = (
            root
            if root is not None
            else CALIBRATION_ROOT
        )

    def _path(
        self,
        fingerprint: str,
    ) -> Path:
        return (
            self.root
            / (
                fingerprint.replace(
                    ":",
                    "_",
                )
                + ".json"
            )
        )

    def restore(
        self,
        plan: LaunchPlan,
        *,
        image_id: str,
    ) -> dict[str, Any] | None:
        fingerprint = (
            calibration_fingerprint(
                plan,
                image_id=image_id,
            )
        )

        path = self._path(
            fingerprint
        )

        if not path.exists():
            return None

        try:
            document = json.loads(
                path.read_text(
                    encoding="utf-8"
                )
            )

            checksum = document.get(
                "checksum"
            )

            unsigned = dict(document)
            unsigned.pop(
                "checksum",
                None,
            )

            if (
                not isinstance(
                    checksum,
                    str,
                )
                or checksum
                != _sha256(unsigned)
            ):
                raise ValueError(
                    "Calibration cache checksum mismatch."
                )

            if (
                document.get(
                    "schema_version"
                )
                != CALIBRATION_SCHEMA_VERSION
            ):
                return None

            if (
                document.get(
                    "calibrator_version"
                )
                != CALIBRATOR_VERSION
            ):
                return None

            if (
                document.get(
                    "fingerprint"
                )
                != fingerprint
            ):
                return None

            if (
                document.get(
                    "identity"
                )
                != calibration_identity(
                    plan,
                    image_id=image_id,
                )
            ):
                return None

            profile = document.get(
                "profile"
            )

            if not isinstance(
                profile,
                dict,
            ):
                return None

            gpu_layers = profile.get(
                "gpu_layers"
            )

            offload_units = profile.get(
                "offload_units"
            )

            tensor_split = profile.get(
                "tensor_split"
            )

            if (
                not isinstance(
                    gpu_layers,
                    int,
                )
                or isinstance(
                    gpu_layers,
                    bool,
                )
                or gpu_layers < 0
            ):
                return None

            if (
                not isinstance(
                    offload_units,
                    int,
                )
                or isinstance(
                    offload_units,
                    bool,
                )
                or offload_units <= 0
            ):
                return None

            if gpu_layers > offload_units:
                return None

            if (
                not isinstance(
                    tensor_split,
                    list,
                )
                or len(tensor_split)
                != len(
                    plan.gpu_devices
                )
                or not tensor_split
            ):
                return None

            try:
                normalized = [
                    float(value)
                    for value
                    in tensor_split
                ]
            except (
                TypeError,
                ValueError,
            ):
                return None

            if any(
                value <= 0
                for value in normalized
            ):
                return None

            return {
                "fingerprint":
                    fingerprint,
                "path":
                    str(path),
                "profile":
                    profile,
            }

        except Exception as error:
            self._quarantine(
                path,
                reason=(
                    f"{type(error).__name__}: "
                    f"{error}"
                ),
            )

            return None

    def save(
        self,
        plan: LaunchPlan,
        *,
        image_id: str,
        gpu_layers: int,
        tensor_split: list[float],
        offload_units: int,
        free_vram_mb: dict[str, int],
        target_free_vram_mb: dict[str, int],
    ) -> str:
        fingerprint = (
            calibration_fingerprint(
                plan,
                image_id=image_id,
            )
        )

        identity = (
            calibration_identity(
                plan,
                image_id=image_id,
            )
        )

        document: dict[
            str,
            Any,
        ] = {
            "schema_version":
                CALIBRATION_SCHEMA_VERSION,

            "calibrator_version":
                CALIBRATOR_VERSION,

            "created_at":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "fingerprint":
                fingerprint,

            "identity":
                identity,

            "profile": {
                "gpu_layers":
                    int(gpu_layers),

                "offload_units":
                    int(offload_units),

                "tensor_split": [
                    float(value)
                    for value
                    in tensor_split
                ],

                # Evidence only. These values are NOT part
                # of cache identity and are never blindly
                # trusted on a later launch.
                "verified_free_vram_mb": {
                    key: int(value)
                    for (
                        key,
                        value,
                    ) in free_vram_mb.items()
                },

                "target_free_vram_mb": {
                    key: int(value)
                    for (
                        key,
                        value,
                    )
                    in target_free_vram_mb.items()
                },
            },
        }

        document["checksum"] = (
            _sha256(document)
        )

        self.root.mkdir(
            parents=True,
            exist_ok=True,
        )

        path = self._path(
            fingerprint
        )

        temporary = path.with_suffix(
            path.suffix
            + (
                ".tmp-"
                + os.urandom(6).hex()
            )
        )

        temporary.write_text(
            json.dumps(
                document,
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        os.replace(
            temporary,
            path,
        )

        return fingerprint

    def invalidate(
        self,
        fingerprint: str,
    ) -> bool:
        path = self._path(
            fingerprint
        )

        if not path.exists():
            return False

        path.unlink(
            missing_ok=True
        )

        return True

    @staticmethod
    def _quarantine(
        path: Path,
        *,
        reason: str,
    ) -> None:
        if not path.exists():
            return

        suffix = (
            datetime.now(
                timezone.utc
            )
            .strftime(
                "%Y%m%dT%H%M%SZ"
            )
        )

        target = path.with_name(
            path.name
            + f".corrupt-{suffix}"
        )

        try:
            path.replace(
                target
            )

            target.with_suffix(
                target.suffix
                + ".reason.txt"
            ).write_text(
                reason + "\n",
                encoding="utf-8",
            )

        except OSError:
            pass
