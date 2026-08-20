import argparse
import json
import sys
import time
from datetime import datetime, timezone
from typing import Any


BENCHMARK_VERSION = "torch-cuda-v1"


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def benchmark_matmul(
    torch: Any,
    matrix_size: int,
    warmup_iterations: int,
    iterations: int,
) -> tuple[float, float]:
    device = torch.device("cuda:0")
    dtype = torch.float16

    left = torch.randn(
        (matrix_size, matrix_size),
        device=device,
        dtype=dtype,
    )
    right = torch.randn(
        (matrix_size, matrix_size),
        device=device,
        dtype=dtype,
    )

    for _ in range(warmup_iterations):
        torch.mm(left, right)

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    output = None
    for _ in range(iterations):
        output = torch.mm(left, right)

    end.record()
    torch.cuda.synchronize()

    elapsed_ms = start.elapsed_time(end)
    average_ms = elapsed_ms / iterations

    operations_per_matmul = 2 * matrix_size**3
    seconds_per_matmul = average_ms / 1000
    tflops = operations_per_matmul / seconds_per_matmul / 1e12

    # Force the final result to remain live through the timed workload.
    if output is not None:
        _ = output[0, 0].item()

    del left
    del right
    del output

    return round(average_ms, 4), round(tflops, 4)


def benchmark_device_copy(
    torch: Any,
    buffer_size_mb: int,
    warmup_iterations: int,
    iterations: int,
) -> float:
    device = torch.device("cuda:0")
    byte_count = buffer_size_mb * 1024**2

    source = torch.empty(
        byte_count,
        device=device,
        dtype=torch.uint8,
    )
    destination = torch.empty_like(source)

    for _ in range(warmup_iterations):
        destination.copy_(source)

    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)

    start.record()

    for _ in range(iterations):
        destination.copy_(source)

    end.record()
    torch.cuda.synchronize()

    elapsed_seconds = start.elapsed_time(end) / 1000
    total_bytes = byte_count * iterations
    gigabytes_per_second = total_bytes / elapsed_seconds / 1e9

    del source
    del destination

    return round(gigabytes_per_second, 4)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started_at = utc_now()
    wall_start = time.perf_counter()

    try:
        # Import only after CUDA_VISIBLE_DEVICES is set by the parent.
        import torch

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable inside benchmark worker.")

        if torch.cuda.device_count() != 1:
            raise RuntimeError(
                "Benchmark worker expected exactly one visible GPU, "
                f"but detected {torch.cuda.device_count()}."
            )

        properties = torch.cuda.get_device_properties(0)
        major, minor = torch.cuda.get_device_capability(0)

        average_ms, matmul_tflops = benchmark_matmul(
            torch=torch,
            matrix_size=args.matrix_size,
            warmup_iterations=args.warmup_iterations,
            iterations=args.iterations,
        )

        device_copy_gbps = benchmark_device_copy(
            torch=torch,
            buffer_size_mb=args.copy_buffer_mb,
            warmup_iterations=args.warmup_iterations,
            iterations=args.copy_iterations,
        )

        torch.cuda.empty_cache()

        completed_at = utc_now()

        return {
            "gpu_id": args.gpu_id,
            "benchmark_version": BENCHMARK_VERSION,
            "status": "complete",
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round(
                time.perf_counter() - wall_start,
                4,
            ),
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "compute_capability": f"{major}.{minor}",
            "dtype": "float16",
            "matrix_size": args.matrix_size,
            "iterations": args.iterations,
            "average_matmul_ms": average_ms,
            "matmul_tflops": matmul_tflops,
            "device_copy_gbps": device_copy_gbps,
            "error": None,
            "detected_name": properties.name,
        }

    except Exception as error:
        completed_at = utc_now()

        return {
            "gpu_id": args.gpu_id,
            "benchmark_version": BENCHMARK_VERSION,
            "status": "failed",
            "started_at": started_at.isoformat(),
            "completed_at": completed_at.isoformat(),
            "duration_seconds": round(
                time.perf_counter() - wall_start,
                4,
            ),
            "error": f"{type(error).__name__}: {error}",
        }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument("--gpu-id", required=True)
    parser.add_argument("--matrix-size", type=int, default=4096)
    parser.add_argument("--warmup-iterations", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--copy-buffer-mb", type=int, default=256)
    parser.add_argument("--copy-iterations", type=int, default=50)

    return parser.parse_args()


def main() -> int:
    result = run(parse_args())
    print(json.dumps(result), flush=True)

    return 0 if result["status"] == "complete" else 1


if __name__ == "__main__":
    sys.exit(main())
