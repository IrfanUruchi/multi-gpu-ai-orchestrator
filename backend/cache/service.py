from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

try:
    import torch
except ModuleNotFoundError:
    # The production control plane intentionally
    # excludes PyTorch. GPU execution belongs to
    # managed runtime containers.
    torch = None  # type: ignore[assignment]

TORCH_AVAILABLE = torch is not None
from backend.cache.fingerprints import (
    benchmark_fingerprint,
    hardware_fingerprint,
)
from backend.cache.io import (
    atomic_write_json,
    payload_checksum,
    quarantine,
    read_json,
)
from backend.cache.safety import (
    SafetyCheck,
    run_hardware_safety_checks,
)
from backend.hardware.detector import detect_hardware
from backend.schemas.benchmark import GpuBenchmarkSuite
from backend.schemas.hardware import HardwareSnapshot


BENCHMARK_VERSION = "torch-cuda-v1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CACHE_ROOT = PROJECT_ROOT / "data" / "cache"
BENCHMARK_CACHE_PATH = CACHE_ROOT / "benchmarks.json"

CACHE_SCHEMA_VERSION = 1


def _checks_payload(
    checks: list[SafetyCheck],
) -> list[dict[str, Any]]:
    return [
        {
            "name": item.name,
            "passed": item.passed,
            "detail": item.detail,
        }
        for item in checks
    ]


def save_benchmark_cache(
    suite: GpuBenchmarkSuite,
    snapshot: HardwareSnapshot,
) -> dict[str, Any]:
    identity = {
        "hardware_fingerprint":
            hardware_fingerprint(snapshot),
        "benchmark_fingerprint":
            benchmark_fingerprint(
                snapshot,
                benchmark_version=
                    BENCHMARK_VERSION,
                torch_version=
                    torch.__version__,
                cuda_version=
                    torch.version.cuda,
            ),
    }

    payload = {
        "schema_version":
            CACHE_SCHEMA_VERSION,
        "kind":
            "gpu_benchmark_cache",
        "created_at":
            datetime.now(
                timezone.utc
            ).isoformat(),
        "identity":
            identity,
        "data":
            suite.model_dump(
                mode="json"
            ),
    }

    payload["checksum"] = (
        payload_checksum(payload)
    )

    atomic_write_json(
        BENCHMARK_CACHE_PATH,
        payload,
    )

    return payload


def restore_benchmark_cache(
    snapshot: HardwareSnapshot | None = None,
    *,
    run_safety_checks: bool = True,
    safety_runner: Callable[
        [HardwareSnapshot],
        list[SafetyCheck],
    ] = run_hardware_safety_checks,
) -> dict[str, Any]:
    snapshot = snapshot or detect_hardware()

    current = {
        "hardware_fingerprint":
            hardware_fingerprint(snapshot),
        "benchmark_fingerprint":
            benchmark_fingerprint(
                snapshot,
                benchmark_version=
                    BENCHMARK_VERSION,
                torch_version=
                    torch.__version__,
                cuda_version=
                    torch.version.cuda,
            ),
    }

    if not BENCHMARK_CACHE_PATH.exists():
        return {
            "status": "missing",
            "cache_hit": False,
            "identity": current,
            "invalidations": [
                "No benchmark cache exists."
            ],
            "safety_checks": [],
        }

    try:
        payload = read_json(
            BENCHMARK_CACHE_PATH
        )

        expected = payload.get(
            "checksum"
        )

        unsigned = dict(payload)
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
            payload.get(
                "schema_version"
            )
            != CACHE_SCHEMA_VERSION
        ):
            return {
                "status": "stale",
                "cache_hit": False,
                "identity": current,
                "invalidations": [
                    "Cache schema version changed."
                ],
                "safety_checks": [],
            }

        invalidations: list[str] = []

        cached_identity = payload.get(
            "identity",
            {},
        )

        for key, value in current.items():
            if (
                cached_identity.get(key)
                != value
            ):
                invalidations.append(
                    f"{key} changed."
                )

        if invalidations:
            return {
                "status": "stale",
                "cache_hit": False,
                "identity": current,
                "invalidations":
                    invalidations,
                "safety_checks": [],
            }

        checks = (
            safety_runner(snapshot)
            if run_safety_checks
            else []
        )

        if any(
            not item.passed
            for item in checks
        ):
            return {
                "status": "unsafe",
                "cache_hit": False,
                "identity": current,
                "invalidations": [
                    "One or more live safety checks failed."
                ],
                "safety_checks":
                    _checks_payload(checks),
            }

        suite = (
            GpuBenchmarkSuite
            .model_validate(
                payload["data"]
            )
        )

        return {
            "status": "restored",
            "cache_hit": True,
            "identity": current,
            "invalidations": [],
            "safety_checks":
                _checks_payload(checks),
            "suite": suite,
        }

    except Exception as error:
        quarantined = quarantine(
            BENCHMARK_CACHE_PATH,
            (
                f"{type(error).__name__}: "
                f"{error}"
            ),
        )

        return {
            "status": "corrupt",
            "cache_hit": False,
            "identity": current,
            "invalidations": [
                "Cache was quarantined: "
                f"{quarantined.name}"
            ],
            "safety_checks": [],
        }


def cache_status(
    snapshot: HardwareSnapshot | None = None,
    *,
    run_safety_checks: bool = False,
) -> dict[str, Any]:
    snapshot = snapshot or detect_hardware()

    benchmark = restore_benchmark_cache(
        snapshot,
        run_safety_checks=
            run_safety_checks,
    )

    profiles = sorted(
        (
            PROJECT_ROOT
            / "data"
            / "autotune"
        ).glob("*.json")
    )

    return {
        "hardware_fingerprint":
            hardware_fingerprint(snapshot),
        "benchmark_cache": {
            key: value
            for key, value
            in benchmark.items()
            if key != "suite"
        },
        "tuning_profile_count":
            len(profiles),
    }
