from datetime import datetime, timezone
from pathlib import Path

import pytest

from backend.runtimes.llamacpp.adapter import (
    build_llamacpp_launch_spec,
)
from backend.schemas.capabilities import (
    GpuCapabilityProfile,
    HardwareCapabilitySnapshot,
)
from backend.schemas.runtime import LlamaCppLaunchSpecRequest


def make_capabilities() -> HardwareCapabilitySnapshot:
    now = datetime.now(timezone.utc)

    return HardwareCapabilitySnapshot(
        generated_at=now,
        source_generated_at=now,
        reserve_policy="Test reserve policy",
        total_physical_vram_mb=14295,
        total_free_vram_mb=12232,
        total_allocatable_vram_mb=11067,
        gpus=[
            GpuCapabilityProfile(
                id="gpu-3050",
                provider_index=0,
                vendor="nvidia",
                name="RTX 3050",
                uuid="gpu-3050",
                total_vram_mb=6144,
                free_vram_mb=5277,
                reserved_vram_mb=512,
                allocatable_vram_mb=4765,
                supports_cuda=True,
                planner_eligible=True,
                planning_status="ready",
                capacity_rank=2,
                benchmark_status="complete",
                relative_compute_score=37.28,
            ),
            GpuCapabilityProfile(
                id="gpu-5060",
                provider_index=1,
                vendor="nvidia",
                name="RTX 5060",
                uuid="gpu-5060",
                total_vram_mb=8151,
                free_vram_mb=6955,
                reserved_vram_mb=653,
                allocatable_vram_mb=6302,
                supports_cuda=True,
                planner_eligible=True,
                planning_status="ready",
                capacity_rank=1,
                benchmark_status="complete",
                relative_compute_score=100.0,
            ),
        ],
        warnings=[],
    )


def create_model(tmp_path: Path) -> Path:
    model_path = tmp_path / "test-model.gguf"
    model_path.write_bytes(b"GGUF")
    return model_path


def test_builds_runtime_ready_docker_spec(
    tmp_path: Path,
) -> None:
    model_path = create_model(tmp_path)

    spec = build_llamacpp_launch_spec(
        LlamaCppLaunchSpecRequest(
            model_path=str(model_path),
            model_vram_mb=8000,
            context_size=8192,
            host_port=8080,
        ),
        make_capabilities(),
    )

    assert spec.status == "ready"
    assert spec.plan.status == "ready"

    assert spec.environment["CUDA_VISIBLE_DEVICES"] == (
        "gpu-5060,gpu-3050"
    )

    gpu_flag_index = spec.command.index("--gpus")
    assert spec.command[gpu_flag_index + 1] == (
        '"device=gpu-5060,gpu-3050"'
    )
    assert "--rm" not in spec.command

    assert "--device" in spec.server_arguments
    assert "CUDA0,CUDA1" in spec.server_arguments

    assert "--split-mode" in spec.server_arguments
    assert "layer" in spec.server_arguments

    assert "--tensor-split" in spec.server_arguments
    assert "0.664875,0.335125" in spec.server_arguments

    assert "--fit" in spec.server_arguments
    assert "off" in spec.server_arguments

    assert str(model_path.parent) in " ".join(spec.command)
    assert "/models/test-model.gguf" in spec.server_arguments

    assert spec.shell_command is not None
    assert spec.shell_command.startswith("docker run")


def test_refuses_insufficient_capacity(
    tmp_path: Path,
) -> None:
    model_path = create_model(tmp_path)

    spec = build_llamacpp_launch_spec(
        LlamaCppLaunchSpecRequest(
            model_path=str(model_path),
            model_vram_mb=12000,
        ),
        make_capabilities(),
    )

    assert spec.status == "planning_failed"
    assert spec.plan.status == "insufficient_capacity"
    assert spec.command == []
    assert spec.shell_command is None


def test_rejects_non_gguf_file(
    tmp_path: Path,
) -> None:
    model_path = tmp_path / "model.bin"
    model_path.write_bytes(b"test")

    with pytest.raises(ValueError, match="GGUF"):
        build_llamacpp_launch_spec(
            LlamaCppLaunchSpecRequest(
                model_path=str(model_path),
                model_vram_mb=1000,
            ),
            make_capabilities(),
        )
