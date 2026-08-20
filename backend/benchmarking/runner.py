import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.hardware.detector import (
    detect_hardware,
)
from backend.schemas.benchmark import (
    GpuBenchmarkResult,
    GpuBenchmarkSuite,
)
from backend.schemas.hardware import (
    GpuDevice,
)


BENCHMARK_VERSION = "torch-cuda-v1"

PROJECT_ROOT = Path(__file__).resolve().parents[2]
BENCHMARK_PATH = (
    PROJECT_ROOT
    / "data"
    / "gpu-benchmarks.json"
)


def _failed_result(
    gpu: GpuDevice,
    error: str,
) -> GpuBenchmarkResult:
    now = datetime.now(
        timezone.utc
    )

    return GpuBenchmarkResult(
        gpu_id=gpu.id,
        provider_index=
            gpu.provider_index,
        name=gpu.name,
        benchmark_version=
            BENCHMARK_VERSION,
        status="failed",
        started_at=now,
        completed_at=now,
        duration_seconds=0,
        error=error,
    )


def _run_gpu_worker(
    gpu: GpuDevice,
    timeout_seconds: int,
) -> GpuBenchmarkResult:
    if not gpu.uuid:
        return _failed_result(
            gpu,
            (
                "GPU does not expose "
                "a stable UUID."
            ),
        )

    environment = (
        os.environ.copy()
    )

    environment[
        "CUDA_VISIBLE_DEVICES"
    ] = gpu.uuid

    environment[
        "PYTHONUNBUFFERED"
    ] = "1"

    command = [
        sys.executable,
        "-m",
        "backend.benchmarking.worker",
        "--gpu-id",
        gpu.uuid,
    ]

    try:
        process = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            env=environment,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )

    except subprocess.TimeoutExpired:
        return _failed_result(
            gpu,
            (
                "Benchmark exceeded "
                f"the {timeout_seconds}-"
                "second timeout."
            ),
        )

    except OSError as error:
        return _failed_result(
            gpu,
            (
                "Could not start "
                "benchmark worker: "
                f"{error}"
            ),
        )

    output_lines = [
        line.strip()
        for line
        in process.stdout.splitlines()
        if line.strip()
    ]

    if not output_lines:
        details = (
            process.stderr.strip()
            or
            "Worker produced no output."
        )

        return _failed_result(
            gpu,
            details,
        )

    try:
        payload: dict[
            str,
            Any,
        ] = json.loads(
            output_lines[-1]
        )

    except json.JSONDecodeError as error:
        return _failed_result(
            gpu,
            (
                "Worker returned "
                "invalid JSON: "
                f"{error}"
            ),
        )

    payload.pop(
        "detected_name",
        None,
    )

    payload["provider_index"] = (
        gpu.provider_index
    )

    payload["name"] = gpu.name

    if (
        process.returncode != 0
        and payload.get("status")
        != "failed"
    ):
        payload["status"] = "failed"

        payload["error"] = (
            process.stderr.strip()
            or
            (
                "Worker exited with "
                f"status "
                f"{process.returncode}."
            )
        )

    try:
        return (
            GpuBenchmarkResult
            .model_validate(payload)
        )

    except Exception as error:
        return _failed_result(
            gpu,
            (
                "Invalid worker result: "
                f"{type(error).__name__}: "
                f"{error}"
            ),
        )


def _assign_relative_scores(
    results: list[
        GpuBenchmarkResult
    ],
) -> None:
    successful = [
        result
        for result in results
        if (
            result.status
            == "complete"
            and
            result.matmul_tflops
            is not None
            and
            result.device_copy_gbps
            is not None
        )
    ]

    if not successful:
        return

    maximum_matmul = max(
        result.matmul_tflops or 0
        for result in successful
    )

    maximum_copy = max(
        result.device_copy_gbps or 0
        for result in successful
    )

    for result in successful:
        matmul_component = (
            (
                result.matmul_tflops
                or 0
            )
            / maximum_matmul
            if maximum_matmul > 0
            else 0
        )

        copy_component = (
            (
                result.device_copy_gbps
                or 0
            )
            / maximum_copy
            if maximum_copy > 0
            else 0
        )

        # Compute dominates inference
        # performance, while device-memory
        # movement still matters for model
        # execution and KV-cache traffic.
        score = 100 * (
            0.80 * matmul_component
            + 0.20 * copy_component
        )

        result.relative_compute_score = (
            round(
                score,
                2,
            )
        )


def save_benchmark_suite(
    suite: GpuBenchmarkSuite,
) -> None:
    BENCHMARK_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = (
        BENCHMARK_PATH.with_suffix(
            ".json.tmp"
        )
    )

    temporary_path.write_text(
        json.dumps(
            suite.model_dump(
                mode="json"
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(
        BENCHMARK_PATH
    )


def run_gpu_benchmarks(
    timeout_seconds: int = 180,
) -> GpuBenchmarkSuite:
    hardware = detect_hardware()

    results = [
        _run_gpu_worker(
            gpu=gpu,
            timeout_seconds=
                timeout_seconds,
        )
        for gpu in hardware.gpus
    ]

    _assign_relative_scores(
        results
    )

    suite = GpuBenchmarkSuite(
        benchmark_version=
            BENCHMARK_VERSION,
        generated_at=datetime.now(
            timezone.utc
        ),
        results=results,
        score_policy=(
            "Relative score uses 80% "
            "FP16 matrix throughput and "
            "20% device-copy throughput. "
            "The fastest detected result "
            "is normalized against a "
            "maximum component score "
            "of 100."
        ),
        warnings=list(
            hardware.warnings
        ),
    )

    save_benchmark_suite(
        suite
    )

    # Also persist a fingerprinted cache
    # document for automatic restoration.
    from backend.cache.service import (
        save_benchmark_cache,
    )

    save_benchmark_cache(
        suite,
        hardware,
    )

    return suite


def main() -> None:
    suite = (
        run_gpu_benchmarks()
    )

    print(
        json.dumps(
            suite.model_dump(
                mode="json"
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
