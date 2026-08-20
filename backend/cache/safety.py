from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Callable

from backend.schemas.hardware import (
    HardwareSnapshot,
)


@dataclass(frozen=True)
class SafetyCheck:
    name: str
    passed: bool
    detail: str


def _cuda_probe_worker(
    gpu_uuid: str,
    timeout_seconds: int = 20,
) -> SafetyCheck:
    code = (
        "import torch; "
        "assert torch.cuda.is_available(); "
        "x=torch.ones(16, device='cuda'); "
        "y=x+x; "
        "torch.cuda.synchronize(); "
        "assert float(y.sum()) == 32.0"
    )

    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                code,
            ],
            env={
                **os.environ,
                "CUDA_VISIBLE_DEVICES":
                    gpu_uuid,
            },
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
        )

    except Exception as error:
        return SafetyCheck(
            "cuda_probe",
            False,
            (
                f"{gpu_uuid}: "
                f"{type(error).__name__}: "
                f"{error}"
            ),
        )

    if result.returncode != 0:
        detail = (
            result.stderr
            or result.stdout
            or "CUDA probe failed."
        ).strip()

        return SafetyCheck(
            "cuda_probe",
            False,
            f"{gpu_uuid}: {detail}",
        )

    return SafetyCheck(
        "cuda_probe",
        True,
        (
            f"{gpu_uuid}: allocation "
            "and kernel succeeded"
        ),
    )


def run_hardware_safety_checks(
    snapshot: HardwareSnapshot,
    *,
    probe: Callable[
        [str],
        SafetyCheck,
    ] = _cuda_probe_worker,
) -> list[SafetyCheck]:
    checks: list[SafetyCheck] = []

    uuids = [
        gpu.uuid
        for gpu in snapshot.gpus
    ]

    stable = (
        all(uuids)
        and len(set(uuids)) == len(uuids)
    )

    checks.append(
        SafetyCheck(
            "stable_gpu_uuids",
            stable,
            (
                "All GPUs expose unique "
                "stable UUIDs."
                if stable
                else
                "One or more GPUs lack "
                "a unique stable UUID."
            ),
        )
    )

    if not stable:
        return checks

    checks.extend(
        probe(uuid)
        for uuid in uuids
        if uuid
    )

    return checks
