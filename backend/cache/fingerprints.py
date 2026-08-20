from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

from backend.schemas.hardware import HardwareSnapshot


FINGERPRINT_SCHEMA_VERSION = "fingerprint-v1"
MODEL_SAMPLE_BYTES = 1024 * 1024


def canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
    )


def sha256_fingerprint(
    value: Any,
    *,
    prefix: str,
) -> str:
    digest = hashlib.sha256(
        canonical_json(value).encode(
            "utf-8"
        )
    ).hexdigest()

    return f"{prefix}:{digest}"


def _stable_gpu_record(
    gpu: Any,
) -> dict[str, Any]:
    return {
        "uuid": gpu.uuid or gpu.id,
        "vendor": gpu.vendor,
        "name": gpu.name,
        "vram_total_mb": gpu.vram_total_mb,
        "cuda_compute_capability":
            gpu.cuda_compute_capability,
        "pcie_bus_id": gpu.pcie_bus_id,
        "pcie_generation_max":
            gpu.pcie_generation_max,
        "pcie_width_max":
            gpu.pcie_width_max,
    }


def hardware_identity(
    snapshot: HardwareSnapshot,
) -> dict[str, Any]:
    gpus = sorted(
        (
            _stable_gpu_record(gpu)
            for gpu in snapshot.gpus
        ),
        key=lambda item: item["uuid"],
    )

    return {
        "schema":
            FINGERPRINT_SCHEMA_VERSION,
        "system": {
            "architecture":
                snapshot.system.architecture,
            "cpu_model":
                snapshot.system.cpu_model,
            "physical_cpu_cores":
                snapshot.system.physical_cpu_cores,
            "logical_cpu_cores":
                snapshot.system.logical_cpu_cores,
            "ram_total_mb":
                snapshot.system.ram_total_mb,
            "is_wsl":
                snapshot.system.is_wsl,
            "wsl_distribution":
                snapshot.system.wsl_distribution,
        },
        "gpus": gpus,
    }


def hardware_fingerprint(
    snapshot: HardwareSnapshot,
) -> str:
    return sha256_fingerprint(
        hardware_identity(snapshot),
        prefix="hw-v1",
    )


def benchmark_identity(
    snapshot: HardwareSnapshot,
    *,
    benchmark_version: str,
    torch_version: str | None = None,
    cuda_version: str | None = None,
) -> dict[str, Any]:
    return {
        "schema":
            FINGERPRINT_SCHEMA_VERSION,
        "hardware_fingerprint":
            hardware_fingerprint(snapshot),
        "benchmark_version":
            benchmark_version,
        "nvidia_driver_version":
            snapshot.nvidia_driver_version,
        "torch_version":
            torch_version,
        "cuda_version":
            cuda_version,
    }


def benchmark_fingerprint(
    snapshot: HardwareSnapshot,
    *,
    benchmark_version: str,
    torch_version: str | None = None,
    cuda_version: str | None = None,
) -> str:
    return sha256_fingerprint(
        benchmark_identity(
            snapshot,
            benchmark_version=
                benchmark_version,
            torch_version=
                torch_version,
            cuda_version=
                cuda_version,
        ),
        prefix="bench-v1",
    )


def sampled_file_identity(
    path: Path,
) -> dict[str, Any]:
    resolved = path.expanduser().resolve()
    stat = resolved.stat()
    size = stat.st_size

    offsets = sorted(
        {
            0,
            max(
                0,
                size // 2
                - MODEL_SAMPLE_BYTES // 2,
            ),
            max(
                0,
                size - MODEL_SAMPLE_BYTES,
            ),
        }
    )

    digest = hashlib.sha256()

    with resolved.open("rb") as handle:
        for offset in offsets:
            handle.seek(offset)

            chunk = handle.read(
                MODEL_SAMPLE_BYTES
            )

            digest.update(
                str(offset).encode("ascii")
            )

            digest.update(
                len(chunk).to_bytes(
                    8,
                    "big",
                )
            )

            digest.update(chunk)

    return {
        "resolved_path": str(resolved),
        "size": size,
        "modified_ns": stat.st_mtime_ns,
        "sample_sha256":
            digest.hexdigest(),
        "sample_bytes":
            MODEL_SAMPLE_BYTES,
    }


def _flag_value(
    arguments: list[str],
    flag: str,
) -> str | None:
    try:
        index = arguments.index(flag)
    except ValueError:
        return None

    if index + 1 >= len(arguments):
        return None

    return arguments[index + 1]


def relevant_server_settings(
    arguments: Iterable[str],
) -> dict[str, Any]:
    values = list(arguments)

    flags = (
        "--ctx-size",
        "--parallel",
        "--split-mode",
        "--n-gpu-layers",
        "--fit",
        "--batch-size",
        "--ubatch-size",
        "--flash-attn",
        "--cache-type-k",
        "--cache-type-v",
    )

    return {
        flag: _flag_value(
            values,
            flag,
        )
        for flag in flags
        if _flag_value(
            values,
            flag,
        ) is not None
    }


def tuning_identity(
    spec: dict[str, Any],
    *,
    model_identity: dict[str, Any],
    runtime_image_digest:
        str | None = None,
    autotuner_version:
        str = "llamacpp-layer-autotune-v1",
) -> dict[str, Any]:
    assignments = (
        spec["plan"]["assignments"]
    )

    ordered_gpus = [
        item["gpu_id"]
        for item in assignments
    ]

    return {
        "schema":
            FINGERPRINT_SCHEMA_VERSION,
        "model":
            model_identity,
        "runtime":
            "llama.cpp",
        "image":
            spec["image"],
        "image_digest":
            runtime_image_digest,
        "adapter_version":
            spec.get("adapter_version"),
        "autotuner_version":
            autotuner_version,
        "ordered_gpu_ids":
            ordered_gpus,
        "server_settings":
            relevant_server_settings(
                spec.get(
                    "server_arguments",
                    [],
                )
            ),
    }


def tuning_fingerprint(
    spec: dict[str, Any],
    *,
    model_identity: dict[str, Any],
    runtime_image_digest:
        str | None = None,
    autotuner_version:
        str = "llamacpp-layer-autotune-v1",
) -> str:
    return sha256_fingerprint(
        tuning_identity(
            spec,
            model_identity=
                model_identity,
            runtime_image_digest=
                runtime_image_digest,
            autotuner_version=
                autotuner_version,
        ),
        prefix="tune-v1",
    )
