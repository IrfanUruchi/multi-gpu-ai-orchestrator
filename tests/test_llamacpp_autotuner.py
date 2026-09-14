from backend.autotuning.llamacpp import (
    build_candidate_command,
    generate_candidate_ratios,
)


def make_spec() -> dict:
    return {
        "status": "ready",
        "command": [
            "docker",
            "run",
            "--name",
            "multi-gpu-llamacpp",
            "--gpus",
            '"device=gpu-fast,gpu-slow"',
            "image",
            "--tensor-split",
            "0.66,0.34",
        ],
        "plan": {
            "required_vram_mb": 8486,
            "assignments": [
                {
                    "gpu_id": "gpu-fast",
                    "allocatable_vram_mb": 6343,
                    "split_fraction": 0.663092,
                },
                {
                    "gpu_id": "gpu-slow",
                    "allocatable_vram_mb": 4882,
                    "split_fraction": 0.336908,
                },
            ],
        },
    }


def test_generates_capacity_safe_candidates() -> None:
    candidates = generate_candidate_ratios(
        make_spec()
    )

    assert 0.663 in candidates
    assert 0.70 in candidates
    assert 0.73 in candidates

    assert all(
        candidate <= 6343 / 8486
        for candidate in candidates
    )


def test_builds_detached_candidate_command() -> None:
    command = build_candidate_command(
        make_spec(),
        primary_ratio=0.73,
        container_name="test-autotune",
    )

    assert command[:3] == [
        "docker",
        "run",
        "-d",
    ]

    name_index = command.index("--name")
    assert command[name_index + 1] == (
        "test-autotune"
    )

    split_index = command.index(
        "--tensor-split"
    )
    assert command[split_index + 1] == (
        "0.730000,0.270000"
    )

    assert "--rm" not in command
