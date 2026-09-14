from __future__ import annotations

import argparse
import inspect
import json
import subprocess

from pathlib import Path

import pytest

from tools.validation import (
    native_vulkan_e2e as harness,
)


READY_PACK = {
    "pack_id":
        "llamacpp-vulkan",

    "backend":
        "vulkan",

    "image":
        (
            "ghcr.io/ggml-org/"
            "llama.cpp:server-vulkan"
        ),

    "image_id":
        "sha256:vulkan-proof-image",

    "compatible":
        True,

    "installed":
        True,

    "installable":
        True,

    "status":
        "ready",

    "auto_install":
        False,

    "supported_architectures": [
        "amd64",
        "arm64",
    ],
}


def native_hardware(
) -> dict:
    return {
        "system": {
            "operating_system":
                "Linux",
            "is_wsl":
                False,
            "architecture":
                "x86_64",
        },
        "gpus": [
            {
                "id":
                    (
                        "amd-pci-"
                        "0000:03:00.0"
                    ),
                "vendor":
                    "amd",
                "name":
                    "AMD test GPU",
                "uuid":
                    None,
                "pcie_bus_id":
                    "0000:03:00.0",
            },
        ],
    }


def wsl_hardware(
) -> dict:
    payload = native_hardware()

    payload[
        "system"
    ][
        "is_wsl"
    ] = True

    return payload


def resolved_access(
    _gpu: dict,
) -> dict:
    return {
        "physical_device_id":
            (
                "amd-pci-"
                "0000:03:00.0"
            ),
        "vendor":
            "amd",
        "pci_bus_id":
            "0000:03:00.0",
        "source":
            "linux-drm-sysfs",
        "status":
            "resolved",
        "candidate_device_paths": [
            "/dev/dri/renderD129",
        ],
        "container_device_paths": [
            "/dev/dri/renderD129",
        ],
        "reason":
            None,
    }


class FakeApi:
    def __init__(
        self,
        *,
        tmp_path: Path,
        hardware: dict | None = None,
        pack: dict | None = None,
        active_instances: (
            list[
                dict
            ]
            | None
        ) = None,
    ) -> None:
        model_file = (
            tmp_path
            / "tiny.gguf"
        )

        model_file.write_bytes(
            b"GGUF-test"
        )

        self._hardware = (
            hardware
            or native_hardware()
        )

        self._pack = dict(
            pack
            or READY_PACK
        )

        self._models = [
            {
                "model_id":
                    "mdl-proof",
                "status":
                    "available",
                "name":
                    "Proof Model",
                "format":
                    "gguf",
                "path":
                    str(
                        model_file
                    ),
                "directory":
                    str(
                        tmp_path
                    ),
                "runtime_model_path":
                    "/models/tiny.gguf",
                "size_bytes":
                    model_file.stat().st_size,
            },
        ]

        self._instances = list(
            active_instances
            or []
        )

        self.calls: list[
            str
        ] = []

        self.mutation_calls: list[
            str
        ] = []

        self._proof: (
            dict
            | None
        ) = None

    def health(
        self,
    ) -> dict:
        self.calls.append(
            "health"
        )

        return {
            "status":
                "healthy",
        }

    def hardware(
        self,
    ) -> dict:
        self.calls.append(
            "hardware"
        )

        return json.loads(
            json.dumps(
                self._hardware
            )
        )

    def vulkan_pack(
        self,
    ) -> dict:
        self.calls.append(
            "pack"
        )

        return dict(
            self._pack
        )

    def models(
        self,
    ) -> list[
        dict
    ]:
        self.calls.append(
            "models"
        )

        return json.loads(
            json.dumps(
                self._models
            )
        )

    def instances(
        self,
    ) -> list[
        dict
    ]:
        self.calls.append(
            "instances"
        )

        values = list(
            self._instances
        )

        if self._proof is not None:
            values.append(
                dict(
                    self._proof
                )
            )

        return values

    def get_instance(
        self,
        instance_id: str,
    ) -> dict:
        self.calls.append(
            "get"
        )

        if (
            self._proof is None
            or self._proof[
                "instance_id"
            ]
            != instance_id
        ):
            raise harness.HarnessHttpError(
                status=404,
                method="GET",
                url="/fake",
                body="not found",
            )

        return dict(
            self._proof
        )

    def create_instance(
        self,
        payload: dict,
    ) -> dict:
        self.mutation_calls.append(
            "create"
        )

        self._proof = {
            "instance_id":
                "inst-proof",
            "runtime_id":
                "llamacpp-vulkan",
            "status":
                "created",
            "container_id":
                None,
            "host_port":
                payload[
                    "host_port"
                ],
        }

        return dict(
            self._proof
        )

    def start_instance(
        self,
        instance_id: str,
        payload: dict,
    ) -> dict:
        del payload

        self.mutation_calls.append(
            "start"
        )

        assert self._proof is not None
        assert (
            instance_id
            == self._proof[
                "instance_id"
            ]
        )

        self._proof.update(
            {
                "status":
                    "running",
                "container_id":
                    "container-proof",
                "image":
                    (
                        "sha256:"
                        "vulkan-proof-image"
                    ),
                "image_id":
                    (
                        "sha256:"
                        "vulkan-proof-image"
                    ),
            }
        )

        return dict(
            self._proof
        )

    def stop_instance(
        self,
        instance_id: str,
    ) -> dict:
        self.mutation_calls.append(
            "stop"
        )

        assert self._proof is not None
        assert (
            instance_id
            == self._proof[
                "instance_id"
            ]
        )

        self._proof[
            "status"
        ] = "stopped"

        return dict(
            self._proof
        )

    def remove_container(
        self,
        instance_id: str,
    ) -> dict:
        self.mutation_calls.append(
            "remove"
        )

        assert self._proof is not None
        assert (
            instance_id
            == self._proof[
                "instance_id"
            ]
        )

        self._proof[
            "container_id"
        ] = None

        return dict(
            self._proof
        )

    def delete_instance(
        self,
        instance_id: str,
    ) -> dict:
        self.mutation_calls.append(
            "delete"
        )

        assert self._proof is not None

        deleted = dict(
            self._proof
        )

        assert (
            instance_id
            == deleted[
                "instance_id"
            ]
        )

        self._proof = None

        return deleted


class FakeDocker:
    def __init__(
        self,
    ) -> None:
        self._inspection = {
            "Image":
                (
                    "sha256:"
                    "vulkan-proof-image"
                ),

            "Config": {
                "Labels": {
                    "mgai.managed":
                        "true",
                    "mgai.instance_id":
                        "inst-proof",
                    "mgai.runtime_id":
                        "llamacpp-vulkan",
                },
                "Cmd": [
                    "--host",
                    "0.0.0.0",
                    "--device",
                    "Vulkan0",
                ],
            },

            "HostConfig": {
                "DeviceRequests":
                    None,

                "Devices": [
                    {
                        "PathOnHost":
                            (
                                "/dev/dri/"
                                "renderD129"
                            ),
                        "PathInContainer":
                            (
                                "/dev/dri/"
                                "renderD129"
                            ),
                    },
                ],
            },
        }

    def available(
        self,
    ) -> bool:
        return True

    def probe_container_names(
        self,
    ) -> set[
        str
    ]:
        return set()

    def managed_container_ids(
        self,
        *,
        running_only: bool = False,
    ) -> set[
        str
    ]:
        del running_only

        return set()

    def inspect_container(
        self,
        reference: str,
    ) -> dict:
        assert (
            reference
            == "container-proof"
        )

        return json.loads(
            json.dumps(
                self._inspection
            )
        )


def native_facts(
) -> harness.HostFacts:
    return harness.HostFacts(
        linux=True,
        is_wsl=False,
        architecture="amd64",
    )


def wsl_facts(
) -> harness.HostFacts:
    return harness.HostFacts(
        linux=True,
        is_wsl=True,
        architecture="amd64",
    )


def test_parser_defaults_to_check_mode(
) -> None:
    arguments = (
        harness.parser()
        .parse_args(
            []
        )
    )

    assert (
        arguments.execute_real_vulkan
        is False
    )


def test_real_mode_requires_explicit_selection(
) -> None:
    arguments = argparse.Namespace(
        gpu_id=None,
        model_id=None,
        host_port=None,
        context_size=1024,
    )

    with pytest.raises(
        harness.HarnessError,
        match="gpu-id",
    ):
        harness.validate_real_arguments(
            arguments
        )


def test_wsl_check_denies_execution_without_mutation(
    tmp_path,
) -> None:
    api = FakeApi(
        tmp_path=tmp_path,
        hardware=wsl_hardware(),
    )

    docker = FakeDocker()

    report = harness.build_readiness(
        api=api,
        docker=docker,
        gpu_id="amd-pci-0000:03:00.0",
        model_id="mdl-proof",
        host_port=18080,
        access_resolver=(
            resolved_access
        ),
        port_checker=lambda _: True,
        host_facts_provider=(
            wsl_facts
        ),
    )

    assert (
        report[
            "execution_allowed"
        ]
        is False
    )

    assert any(
        "WSL" in reason
        for reason in report[
            "reasons"
        ]
    )

    assert (
        api.mutation_calls
        == []
    )


def test_native_ready_host_can_become_execution_eligible(
    tmp_path,
) -> None:
    api = FakeApi(
        tmp_path=tmp_path,
    )

    report = harness.build_readiness(
        api=api,
        docker=FakeDocker(),
        gpu_id="amd-pci-0000:03:00.0",
        model_id="mdl-proof",
        host_port=18080,
        access_resolver=(
            resolved_access
        ),
        port_checker=lambda _: True,
        host_facts_provider=(
            native_facts
        ),
    )

    assert (
        report[
            "execution_allowed"
        ]
        is True
    )

    assert report[
        "reasons"
    ] == []


def test_nvidia_is_outside_initial_real_proof_scope(
    tmp_path,
) -> None:
    hardware = native_hardware()

    hardware[
        "gpus"
    ][
        0
    ][
        "vendor"
    ] = "nvidia"

    hardware[
        "gpus"
    ][
        0
    ][
        "id"
    ] = "GPU-test"

    api = FakeApi(
        tmp_path=tmp_path,
        hardware=hardware,
    )

    report = harness.build_readiness(
        api=api,
        docker=FakeDocker(),
        gpu_id="GPU-test",
        model_id="mdl-proof",
        host_port=18080,
        access_resolver=(
            resolved_access
        ),
        port_checker=lambda _: True,
        host_facts_provider=(
            native_facts
        ),
    )

    assert (
        report[
            "execution_allowed"
        ]
        is False
    )

    assert any(
        "AMD or Intel"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_runtime_pack_must_already_be_ready(
    tmp_path,
) -> None:
    pack = dict(
        READY_PACK
    )

    pack[
        "installed"
    ] = False

    pack[
        "status"
    ] = "not_installed"

    pack[
        "image_id"
    ] = None

    api = FakeApi(
        tmp_path=tmp_path,
        pack=pack,
    )

    report = harness.build_readiness(
        api=api,
        docker=FakeDocker(),
        gpu_id="amd-pci-0000:03:00.0",
        model_id="mdl-proof",
        host_port=18080,
        access_resolver=(
            resolved_access
        ),
        port_checker=lambda _: True,
        host_facts_provider=(
            native_facts
        ),
    )

    assert (
        report[
            "execution_allowed"
        ]
        is False
    )

    assert any(
        "already installed"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_active_instance_blocks_real_proof(
    tmp_path,
) -> None:
    api = FakeApi(
        tmp_path=tmp_path,
        active_instances=[
            {
                "instance_id":
                    "inst-existing",
                "status":
                    "running",
                "host_port":
                    9000,
            },
        ],
    )

    report = harness.build_readiness(
        api=api,
        docker=FakeDocker(),
        gpu_id="amd-pci-0000:03:00.0",
        model_id="mdl-proof",
        host_port=18080,
        access_resolver=(
            resolved_access
        ),
        port_checker=lambda _: True,
        host_facts_provider=(
            native_facts
        ),
    )

    assert (
        report[
            "execution_allowed"
        ]
        is False
    )

    assert any(
        "Active RuntimeInstance"
        in reason
        for reason in report[
            "reasons"
        ]
    )


def test_real_mode_on_wsl_fails_before_any_mutation(
    tmp_path,
) -> None:
    api = FakeApi(
        tmp_path=tmp_path,
        hardware=wsl_hardware(),
    )

    with pytest.raises(
        harness.HarnessError,
        match="before mutation",
    ):
        harness.execute_real_proof(
            api=api,
            docker=FakeDocker(),
            selection=(
                harness.ProofSelection(
                    gpu_id=(
                        "amd-pci-"
                        "0000:03:00.0"
                    ),
                    model_id=(
                        "mdl-proof"
                    ),
                    host_port=18080,
                    context_size=1024,
                )
            ),
            access_resolver=(
                resolved_access
            ),
            port_checker=(
                lambda _: True
            ),
            host_facts_provider=(
                wsl_facts
            ),
        )

    assert (
        api.mutation_calls
        == []
    )


def test_container_proof_accepts_exact_vulkan_geometry(
) -> None:
    docker = FakeDocker()

    started = {
        "instance_id":
            "inst-proof",
        "runtime_id":
            "llamacpp-vulkan",
        "status":
            "running",
        "container_id":
            "container-proof",
        "image":
            (
                "sha256:"
                "vulkan-proof-image"
            ),
        "image_id":
            (
                "sha256:"
                "vulkan-proof-image"
            ),
    }

    proof = (
        harness.verify_started_container(
            started_instance=started,
            inspection=(
                docker._inspection
            ),
            expected_device_path=(
                "/dev/dri/renderD129"
            ),
        )
    )

    assert (
        proof[
            "runtime_device_name"
        ]
        == "Vulkan0"
    )

    assert (
        proof[
            "no_docker_gpu_device_request"
        ]
        is True
    )


def test_container_proof_rejects_docker_gpu_device_request(
) -> None:
    docker = FakeDocker()

    inspection = json.loads(
        json.dumps(
            docker._inspection
        )
    )

    inspection[
        "HostConfig"
    ][
        "DeviceRequests"
    ] = [
        {
            "Driver":
                "nvidia",
        },
    ]

    started = {
        "instance_id":
            "inst-proof",
        "runtime_id":
            "llamacpp-vulkan",
        "status":
            "running",
        "image":
            (
                "sha256:"
                "vulkan-proof-image"
            ),
        "image_id":
            (
                "sha256:"
                "vulkan-proof-image"
            ),
    }

    with pytest.raises(
        harness.HarnessError,
        match="DeviceRequest",
    ):
        harness.verify_started_container(
            started_instance=started,
            inspection=inspection,
            expected_device_path=(
                "/dev/dri/renderD129"
            ),
        )


def test_container_proof_rejects_wrong_render_node(
) -> None:
    docker = FakeDocker()

    started = {
        "instance_id":
            "inst-proof",
        "runtime_id":
            "llamacpp-vulkan",
        "status":
            "running",
        "image":
            (
                "sha256:"
                "vulkan-proof-image"
            ),
        "image_id":
            (
                "sha256:"
                "vulkan-proof-image"
            ),
    }

    with pytest.raises(
        harness.HarnessError,
        match="render node",
    ):
        harness.verify_started_container(
            started_instance=started,
            inspection=(
                docker._inspection
            ),
            expected_device_path=(
                "/dev/dri/renderD130"
            ),
        )


def test_synthetic_real_success_uses_api_and_cleans_up(
    tmp_path,
) -> None:
    api = FakeApi(
        tmp_path=tmp_path,
    )

    docker = FakeDocker()

    result = harness.execute_real_proof(
        api=api,
        docker=docker,
        selection=(
            harness.ProofSelection(
                gpu_id=(
                    "amd-pci-"
                    "0000:03:00.0"
                ),
                model_id=(
                    "mdl-proof"
                ),
                host_port=18080,
                context_size=1024,
            )
        ),
        access_resolver=(
            resolved_access
        ),
        port_checker=lambda _: True,
        host_facts_provider=(
            native_facts
        ),
        health_probe=(
            lambda **_: {
                "status":
                    "healthy",
            }
        ),
        inference_probe=(
            lambda **_: {
                "content":
                    "OK",
            }
        ),
    )

    assert (
        result[
            "status"
        ]
        == "proof_succeeded"
    )

    assert (
        result[
            "cleanup_verified"
        ]
        is True
    )

    assert (
        api.mutation_calls
        == [
            "create",
            "start",
            "stop",
            "remove",
            "delete",
        ]
    )

    assert (
        api._proof
        is None
    )


def test_docker_observer_has_no_mutating_command_surface(
) -> None:
    source = inspect.getsource(
        harness.DockerReadOnly
    )

    for forbidden in (
        '"create"',
        '"start"',
        '"stop"',
        '"restart"',
        '"rm"',
        '"run"',
        '"pull"',
    ):
        assert forbidden not in source


def test_harness_does_not_duplicate_production_vulkan_policy(
) -> None:
    source = Path(
        harness.__file__
    ).read_text(
        encoding="utf-8"
    )

    for forbidden in (
        "build_llamacpp_container_spec",
        "IsolatedVulkanProbeExecutor",
        "derive_physical_runtime_correlation",
        "install_pack",
        "install_runtime",
        "pull_image",
    ):
        assert forbidden not in source
