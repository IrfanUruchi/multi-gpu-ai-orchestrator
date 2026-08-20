import json
from pathlib import Path

from backend.schemas.benchmark import (
    GpuBenchmarkSuite,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = (
    PROJECT_ROOT
    / "data"
    / "gpu-benchmarks.json"
)


def load_benchmark_suite(
    *,
    restore_cache: bool = True,
) -> GpuBenchmarkSuite | None:
    if restore_cache:
        try:
            from backend.cache.service import (
                restore_benchmark_cache,
            )

            decision = (
                restore_benchmark_cache(
                    run_safety_checks=False
                )
            )

            if (
                decision.get("status")
                == "restored"
            ):
                return decision["suite"]

        except Exception:
            # Legacy storage remains a
            # migration-safe fallback.
            pass

    if not BENCHMARK_PATH.exists():
        return None

    try:
        payload = json.loads(
            BENCHMARK_PATH.read_text(
                encoding="utf-8"
            )
        )

        return (
            GpuBenchmarkSuite
            .model_validate(payload)
        )

    except (
        OSError,
        json.JSONDecodeError,
        ValueError,
    ):
        return None
