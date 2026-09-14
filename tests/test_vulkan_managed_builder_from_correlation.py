from __future__ import annotations

import subprocess

import pytest

from backend.runtime_binding.isolated_probe import (
    build_isolated_runtime_probe_request,
    parse_isolated_runtime_probe_output,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.physical_runtime_correlation import (
    derive_physical_runtime_correlation,
)
from backend.runtime_instances.docker import (
    RuntimeInstanceDockerManager,
)
from backend.runtime_instances.llamacpp import (
    DEFAULT_LLAMACPP_VULKAN_IMAGE,
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
)


# VULKAN_MANAGED_BUILDER_CONSUMPTION_V2_4D4D4A2_TESTS


def _correlation(
    *,
    physical_id: str = (
        "amd-pci-0000:03:00.0"
    ),
    path: str = (
        "/dev/dri/renderD199"
    ),
    runtime_name: str = "Vulkan7",
    runtime_output: str | None = None,
):
    access = PhysicalDeviceAccessEvidence(
        physical_device_id=physical_id,
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="resolved",
        candidate_device_paths=[
            path,
        ],
        container_device_paths=[
            path,
        ],
    )

    request = (
        build_isolated_runtime_probe_request(
            access=access,
            runtime_id="llamacpp-vulkan",
            backend="vulkan",
            image="synthetic-vulkan-image",
        )
    )

    output = (
        runtime_output
        if runtime_output is not None
        else (
            "Available devices:\n"
            f"{runtime_name}: Synthetic GPU\n"
        )
    )

    observation = (
        parse_isolated_runtime_probe_output(
            request=request,
            output=output,
        )
    )

    return (
        derive_physical_runtime_correlation(
            access=access,
            observation=observation,
        )
    )


def _instance(
    *,
    physical_ids: list[str] | None = None,
    authority=(
        RuntimePlacementAuthority.RUNTIME_FIT
    ),
    gpu_layers: int | None = None,
) -> RuntimeInstance:
    return RuntimeInstance.model_construct(
        instance_id="inst-a2-vulkan",
        runtime_id="llamacpp-vulkan",
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-a2-vulkan",
        host_port=8099,
        gpu_devices=(
            physical_ids
            if physical_ids is not None
            else [
                "amd-pci-0000:03:00.0",
            ]
        ),
        tensor_split=[
            1.0,
        ],
        context_size=4096,
        fit_target_mb=[],
        placement_authority=authority,
        gpu_layers=gpu_layers,
        offload_units=None,
        image=None,
        planner_id="synthetic",
    )


def test_authorized_correlation_builds_vulkan_managed_spec(
    tmp_path,
) -> None:
    spec = build_llamacpp_container_spec(
        _instance(),
        host_models_directory=str(
            tmp_path
        ),
        vulkan_correlation=(
            _correlation()
        ),
    )

    assert spec.image == (
        DEFAULT_LLAMACPP_VULKAN_IMAGE
    )

    assert spec.gpu_devices == ()

    assert spec.container_device_paths == (
        "/dev/dri/renderD199",
    )

    assert spec.environment == ()

    device_index = spec.command.index(
        "--device"
    )

    assert (
        spec.command[
            device_index + 1
        ]
        == "Vulkan7"
    )

    assert "--split-mode" not in (
        spec.command
    )


def test_docker_and_llama_device_namespaces_remain_separate(
    tmp_path,
    monkeypatch,
) -> None:
    spec = build_llamacpp_container_spec(
        _instance(),
        host_models_directory=str(
            tmp_path
        ),
        vulkan_correlation=(
            _correlation()
        ),
    )

    manager = RuntimeInstanceDockerManager()

    captured: dict[
        str,
        list[str],
    ] = {}

    def fake_run(
        command: list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        captured[
            "command"
        ] = list(
            command
        )

        return subprocess.CompletedProcess(
            args=command,
            returncode=0,
            stdout="container-id\n",
            stderr="",
        )

    monkeypatch.setattr(
        manager,
        "_run",
        fake_run,
    )

    result = manager.create_container(
        spec
    )

    assert result.success

    command = captured[
        "command"
    ]

    assert "--gpus" not in command

    image_index = command.index(
        DEFAULT_LLAMACPP_VULKAN_IMAGE
    )

    docker_side = command[
        :image_index
    ]

    runtime_side = command[
        image_index + 1:
    ]

    docker_device_index = (
        docker_side.index(
            "--device"
        )
    )

    assert (
        docker_side[
            docker_device_index + 1
        ]
        == "/dev/dri/renderD199"
    )

    runtime_device_index = (
        runtime_side.index(
            "--device"
        )
    )

    assert (
        runtime_side[
            runtime_device_index + 1
        ]
        == "Vulkan7"
    )


def test_vulkan_without_correlation_is_rejected(
    tmp_path,
) -> None:
    with pytest.raises(
        ValueError,
        match="correlation evidence",
    ):
        build_llamacpp_container_spec(
            _instance(),
            host_models_directory=str(
                tmp_path
            ),
        )


def test_physical_id_must_match_correlated_identity(
    tmp_path,
) -> None:
    with pytest.raises(
        RuntimeError,
        match="physical device ordering",
    ):
        build_llamacpp_container_spec(
            _instance(
                physical_ids=[
                    "different-physical-gpu",
                ]
            ),
            host_models_directory=str(
                tmp_path
            ),
            vulkan_correlation=(
                _correlation()
            ),
        )


def test_uncorrelated_evidence_is_rejected(
    tmp_path,
) -> None:
    correlation = _correlation(
        runtime_output=(
            "Available devices:\n"
        ),
    )

    assert correlation.status == (
        "uncorrelated"
    )

    with pytest.raises(
        ValueError,
        match="No managed runtime binding",
    ):
        build_llamacpp_container_spec(
            _instance(),
            host_models_directory=str(
                tmp_path
            ),
            vulkan_correlation=(
                correlation
            ),
        )


def test_vulkan_multi_gpu_is_not_enabled_yet(
    tmp_path,
) -> None:
    with pytest.raises(
        ValueError,
        match="exactly one physical GPU",
    ):
        build_llamacpp_container_spec(
            _instance(
                physical_ids=[
                    "gpu-a",
                    "gpu-b",
                ]
            ),
            host_models_directory=str(
                tmp_path
            ),
            vulkan_correlation=(
                _correlation()
            ),
        )


def test_vulkan_explicit_single_device_is_consumed(
    tmp_path,
) -> None:
    spec = build_llamacpp_container_spec(
        _instance(
            authority=(
                RuntimePlacementAuthority.MGAI_EXPLICIT
            ),
            gpu_layers=None,
        ),
        host_models_directory=str(
            tmp_path
        ),
        vulkan_correlation=(
            _correlation()
        ),
    )

    assert spec.gpu_devices == ()

    assert spec.container_device_paths == (
        "/dev/dri/renderD199",
    )

    device_index = spec.command.index(
        "--device"
    )

    assert (
        spec.command[
            device_index + 1
        ]
        == "Vulkan7"
    )

    assert "--split-mode" not in spec.command
    assert "--gpu-layers" not in spec.command

    fit_index = spec.command.index("--fit")
    assert spec.command[fit_index + 1] == "on"


def test_vulkan_explicit_gpu_layers_are_rejected(
    tmp_path,
) -> None:
    with pytest.raises(
        ValueError,
        match="does not accept gpu_layers",
    ):
        build_llamacpp_container_spec(
            _instance(
                authority=(
                    RuntimePlacementAuthority.MGAI_EXPLICIT
                ),
                gpu_layers=36,
            ),
            host_models_directory=str(
                tmp_path
            ),
            vulkan_correlation=(
                _correlation()
            ),
        )

def test_vulkan_correlation_cannot_be_supplied_to_cuda(
    tmp_path,
) -> None:
    instance = RuntimeInstance.model_construct(
        instance_id="inst-a2-cuda",
        runtime_id="llamacpp-cuda",
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-a2-cuda",
        host_port=8099,
        gpu_devices=[
            "GPU-5060",
        ],
        tensor_split=[
            1.0,
        ],
        context_size=4096,
        fit_target_mb=[
            652,
        ],
        placement_authority=(
            RuntimePlacementAuthority.RUNTIME_FIT
        ),
        gpu_layers=None,
        offload_units=None,
        image=None,
        planner_id="synthetic",
    )

    with pytest.raises(
        ValueError,
        match="only be supplied",
    ):
        build_llamacpp_container_spec(
            instance,
            host_models_directory=str(
                tmp_path
            ),
            vulkan_correlation=(
                _correlation()
            ),
        )
