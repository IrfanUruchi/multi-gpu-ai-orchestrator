import argparse
import hashlib
import json
import statistics
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pynvml as nvml


DEFAULT_SPEC_PATH = Path(
    "/tmp/real-llamacpp-launch-spec.json"
)
DEFAULT_RESULT_PATH = Path(
    "/tmp/llamacpp-autotune-result.json"
)

HEALTH_URL = "http://localhost:8080/health"
CHAT_URL = "http://localhost:8080/v1/chat/completions"

CANDIDATE_CONTAINER = "autotune-llamacpp"
MEASUREMENT_TOKENS = 128


def load_spec(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))

    if payload.get("status") != "ready":
        raise ValueError(
            "Launch specification is not ready."
        )

    if not payload.get("command"):
        raise ValueError(
            "Launch specification contains no command."
        )

    return payload


def _set_flag_value(
    command: list[str],
    flag: str,
    value: str,
) -> None:
    try:
        index = command.index(flag)
    except ValueError as error:
        raise ValueError(
            f"Command does not contain required flag {flag!r}."
        ) from error

    if index + 1 >= len(command):
        raise ValueError(
            f"Command flag {flag!r} has no value."
        )

    command[index + 1] = value


def build_candidate_command(
    spec: dict[str, Any],
    primary_ratio: float,
    container_name: str = CANDIDATE_CONTAINER,
) -> list[str]:
    command = list(spec["command"])

    if command[:2] != ["docker", "run"]:
        raise ValueError(
            "Expected a docker run command."
        )

    # Run detached so the tuner can perform HTTP measurements.
    if "-d" not in command[:5]:
        command.insert(2, "-d")

    while "--rm" in command:
        command.remove("--rm")

    _set_flag_value(
        command,
        "--name",
        container_name,
    )

    split = (
        f"{primary_ratio:.6f},"
        f"{1.0 - primary_ratio:.6f}"
    )

    _set_flag_value(
        command,
        "--tensor-split",
        split,
    )

    return command


def generate_candidate_ratios(
    spec: dict[str, Any],
) -> list[float]:
    plan = spec["plan"]
    assignments = plan["assignments"]

    if len(assignments) != 2:
        raise ValueError(
            "Auto-tuner v1 requires exactly two GPU assignments."
        )

    required_vram_mb = float(
        plan["required_vram_mb"]
    )

    primary_capacity = float(
        assignments[0]["allocatable_vram_mb"]
    )
    secondary_capacity = float(
        assignments[1]["allocatable_vram_mb"]
    )

    minimum_primary = max(
        0.05,
        1.0 - secondary_capacity / required_vram_mb,
    )
    maximum_primary = min(
        0.95,
        primary_capacity / required_vram_mb,
    )

    baseline = float(
        assignments[0]["split_fraction"]
    )

    raw_candidates = [
        baseline,
        0.60,
        0.66,
        0.70,
        0.73,
    ]

    candidates: list[float] = []

    for candidate in raw_candidates:
        rounded = round(candidate, 3)

        if not (
            minimum_primary
            <= rounded
            <= maximum_primary
        ):
            continue

        if rounded not in candidates:
            candidates.append(rounded)

    if not candidates:
        raise ValueError(
            "No candidate split fits current allocatable VRAM."
        )

    return candidates


def http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict[str, Any] | None = None,
    timeout_seconds: float = 180,
) -> dict[str, Any]:
    body = None
    headers: dict[str, str] = {}

    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(
        url,
        data=body,
        headers=headers,
        method=method,
    )

    with urllib.request.urlopen(
        request,
        timeout=timeout_seconds,
    ) as response:
        return json.loads(
            response.read().decode("utf-8")
        )


def wait_for_server(
    timeout_seconds: float = 180,
) -> None:
    deadline = time.monotonic() + timeout_seconds
    last_error: Exception | None = None

    while time.monotonic() < deadline:
        try:
            health = http_json(
                HEALTH_URL,
                timeout_seconds=5,
            )

            if health.get("status") == "ok":
                return

        except (
            OSError,
            urllib.error.URLError,
            json.JSONDecodeError,
        ) as error:
            last_error = error

        time.sleep(0.5)

    raise TimeoutError(
        "llama.cpp server did not become healthy. "
        f"Last error: {last_error}"
    )


def docker_remove(container_name: str) -> None:
    subprocess.run(
        [
            "docker",
            "rm",
            "-f",
            container_name,
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )


def docker_logs(container_name: str) -> str:
    result = subprocess.run(
        [
            "docker",
            "logs",
            container_name,
        ],
        capture_output=True,
        text=True,
        check=False,
    )

    return (
        result.stdout
        + result.stderr
    )[-12000:]


class NvmlSampler:
    def __init__(
        self,
        gpu_ids: list[str],
        interval_seconds: float = 0.2,
    ) -> None:
        self.gpu_ids = gpu_ids
        self.interval_seconds = interval_seconds
        self.samples: dict[
            str,
            list[dict[str, float]],
        ] = {
            gpu_id: []
            for gpu_id in gpu_ids
        }

        self.error: str | None = None
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._thread = threading.Thread(
            target=self._sample_loop,
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()

        if self._thread is not None:
            self._thread.join(timeout=5)

    def _sample_loop(self) -> None:
        initialized = False

        try:
            nvml.nvmlInit()
            initialized = True

            handles: dict[str, Any] = {}

            for index in range(
                nvml.nvmlDeviceGetCount()
            ):
                handle = (
                    nvml.nvmlDeviceGetHandleByIndex(
                        index
                    )
                )

                uuid = nvml.nvmlDeviceGetUUID(
                    handle
                )

                if isinstance(uuid, bytes):
                    uuid = uuid.decode(
                        "utf-8",
                        errors="replace",
                    )

                if uuid in self.samples:
                    handles[uuid] = handle

            while not self._stop_event.is_set():
                for gpu_id, handle in handles.items():
                    utilization = (
                        nvml.nvmlDeviceGetUtilizationRates(
                            handle
                        )
                    )
                    memory = (
                        nvml.nvmlDeviceGetMemoryInfo(
                            handle
                        )
                    )

                    self.samples[gpu_id].append(
                        {
                            "utilization_percent": float(
                                utilization.gpu
                            ),
                            "memory_used_mb": (
                                memory.used / 1024**2
                            ),
                        }
                    )

                self._stop_event.wait(
                    self.interval_seconds
                )

        except Exception as error:
            self.error = (
                f"{type(error).__name__}: {error}"
            )

        finally:
            if initialized:
                try:
                    nvml.nvmlShutdown()
                except Exception:
                    pass

    def summary(
        self,
    ) -> dict[str, dict[str, float | int]]:
        result: dict[
            str,
            dict[str, float | int],
        ] = {}

        for gpu_id, samples in self.samples.items():
            if not samples:
                result[gpu_id] = {
                    "sample_count": 0,
                    "average_utilization_percent": 0,
                    "maximum_utilization_percent": 0,
                    "average_memory_used_mb": 0,
                    "maximum_memory_used_mb": 0,
                }
                continue

            utilization = [
                sample["utilization_percent"]
                for sample in samples
            ]
            memory = [
                sample["memory_used_mb"]
                for sample in samples
            ]

            result[gpu_id] = {
                "sample_count": len(samples),
                "average_utilization_percent": round(
                    statistics.fmean(utilization),
                    2,
                ),
                "maximum_utilization_percent": round(
                    max(utilization),
                    2,
                ),
                "average_memory_used_mb": round(
                    statistics.fmean(memory),
                    2,
                ),
                "maximum_memory_used_mb": round(
                    max(memory),
                    2,
                ),
            }

        return result


def benchmark_request(
    gpu_ids: list[str],
) -> tuple[
    dict[str, Any],
    dict[str, dict[str, float | int]],
    str | None,
]:
    # Warm up CUDA kernels and the server slot.
    http_json(
        CHAT_URL,
        method="POST",
        payload={
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Briefly define model sharding."
                    ),
                }
            ],
            "temperature": 0,
            "max_tokens": 16,
        },
    )

    sampler = NvmlSampler(gpu_ids)
    sampler.start()

    started = time.perf_counter()

    try:
        response = http_json(
            CHAT_URL,
            method="POST",
            payload={
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Write a detailed technical "
                            "explanation of heterogeneous "
                            "multi-GPU inference, model "
                            "sharding, memory allocation, "
                            "and performance tradeoffs."
                        ),
                    }
                ],
                "temperature": 0,
                "max_tokens": MEASUREMENT_TOKENS,
            },
            timeout_seconds=300,
        )
    finally:
        elapsed = time.perf_counter() - started
        sampler.stop()

    response["_wall_seconds"] = round(elapsed, 4)

    return (
        response,
        sampler.summary(),
        sampler.error,
    )


def model_fingerprint(spec: dict[str, Any]) -> str:
    from backend.cache.fingerprints import sampled_file_identity, tuning_fingerprint

    return tuning_fingerprint(
        spec,
        model_identity=sampled_file_identity(Path(spec["host_model_path"])),
    ).replace(":", "_")


def run_candidate(
    spec: dict[str, Any],
    ratio: float,
) -> dict[str, Any]:
    docker_remove(CANDIDATE_CONTAINER)

    command = build_candidate_command(
        spec,
        primary_ratio=ratio,
    )

    split = (
        f"{ratio:.6f},"
        f"{1.0 - ratio:.6f}"
    )

    print()
    print(f"Testing layer split {split}")

    start_result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        check=False,
    )

    if start_result.returncode != 0:
        return {
            "status": "failed",
            "primary_ratio": ratio,
            "tensor_split": split,
            "stage": "container_start",
            "error": (
                start_result.stdout
                + start_result.stderr
            ).strip(),
        }

    try:
        wait_for_server()

        gpu_ids = [
            assignment["gpu_id"]
            for assignment in spec[
                "plan"
            ]["assignments"]
        ]

        response, gpu_metrics, sampler_error = (
            benchmark_request(gpu_ids)
        )

        timings = response.get(
            "timings",
            {},
        )
        usage = response.get(
            "usage",
            {},
        )

        predicted_tps = timings.get(
            "predicted_per_second"
        )

        if predicted_tps is None:
            raise ValueError(
                "Response did not contain "
                "timings.predicted_per_second."
            )

        result = {
            "status": "complete",
            "primary_ratio": ratio,
            "secondary_ratio": round(
                1.0 - ratio,
                3,
            ),
            "tensor_split": split,
            "predicted_tokens_per_second": (
                predicted_tps
            ),
            "prompt_tokens_per_second": (
                timings.get(
                    "prompt_per_second"
                )
            ),
            "prompt_tokens": usage.get(
                "prompt_tokens"
            ),
            "completion_tokens": usage.get(
                "completion_tokens"
            ),
            "wall_seconds": response[
                "_wall_seconds"
            ],
            "gpu_metrics": gpu_metrics,
            "sampler_error": sampler_error,
        }

        print(
            "  generation: "
            f"{predicted_tps:.3f} tok/s"
        )

        for assignment in spec[
            "plan"
        ]["assignments"]:
            gpu_id = assignment["gpu_id"]
            metrics = gpu_metrics.get(
                gpu_id,
                {},
            )

            print(
                f"  {assignment['name']}: "
                f"avg {metrics.get(
                    'average_utilization_percent',
                    0
                )}% | "
                f"max {metrics.get(
                    'maximum_utilization_percent',
                    0
                )}%"
            )

        return result

    except Exception as error:
        return {
            "status": "failed",
            "primary_ratio": ratio,
            "tensor_split": split,
            "stage": "benchmark",
            "error": (
                f"{type(error).__name__}: {error}"
            ),
            "container_logs": docker_logs(
                CANDIDATE_CONTAINER
            ),
        }

    finally:
        docker_remove(CANDIDATE_CONTAINER)


def save_result(
    spec: dict[str, Any],
    result: dict[str, Any],
    output_path: Path,
) -> Path:
    from backend.cache.tuning import resolve_image_digest, save_tuning_profile

    return save_tuning_profile(
        spec,
        result,
        output_path=output_path,
        image_digest=resolve_image_digest(spec["image"]),
    )


def run_tuning(
    spec_path: Path,
    output_path: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    spec = load_spec(spec_path)

    if not force:
        from backend.cache.tuning import resolve_image_digest, restore_tuning_profile

        cached = restore_tuning_profile(
            spec,
            image_digest=resolve_image_digest(spec["image"]),
        )

        if cached.get("status") == "restored":
            result = cached["profile"]

            output_path.write_text(
                json.dumps(
                    result,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )

            print(
                "Restored matching auto-tuning profile from cache."
            )

            return result

    ratios = generate_candidate_ratios(spec)

    # Stop the normal server so port 8080 is available.
    docker_remove("multi-gpu-llamacpp")
    docker_remove(CANDIDATE_CONTAINER)

    print("Candidate primary-GPU ratios:")
    print(", ".join(
        f"{ratio:.1%}"
        for ratio in ratios
    ))

    results = [
        run_candidate(spec, ratio)
        for ratio in ratios
    ]

    successful = [
        result
        for result in results
        if result["status"] == "complete"
    ]

    winner = None

    if successful:
        winner = max(
            successful,
            key=lambda result: result[
                "predicted_tokens_per_second"
            ],
        )

    result = {
        "autotuner_version": (
            "llamacpp-layer-autotune-v1"
        ),
        "model_path": spec["host_model_path"],
        "image": spec["image"],
        "gpu_assignments": spec[
            "plan"
        ]["assignments"],
        "candidates": results,
        "winner": winner,
    }

    persistent_path = save_result(
        spec,
        result,
        output_path,
    )

    print()
    print("Auto-tuning complete.")

    if winner is not None:
        print(
            "Winner: "
            f"{winner['tensor_split']} at "
            f"{winner[
                'predicted_tokens_per_second'
            ]:.3f} tok/s"
        )
    else:
        print("No candidate completed successfully.")

    print(f"Result: {output_path}")
    print(f"Persisted: {persistent_path}")

    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--spec",
        type=Path,
        default=DEFAULT_SPEC_PATH,
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULT_PATH,
    )

    parser.add_argument(
        "--force",
        action="store_true",
        help=(
            "Ignore a matching cached profile "
            "and re-optimize."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    run_tuning(
        spec_path=args.spec,
        output_path=args.output,
        force=args.force,
    )


if __name__ == "__main__":
    main()
