from __future__ import annotations

import inspect

from types import SimpleNamespace

import pytest

from fastapi import HTTPException

import backend.runtime_instances.router as api

from backend.runtime_instances.lifecycle import (
    RuntimeInstanceDockerError,
    RuntimeInstanceImageMissingError,
)
from backend.runtime_instances.service import (
    RuntimeInstanceNotFoundError,
    RuntimeInstanceValidationError,
)


class RecordingGate:
    def __init__(
        self,
        *,
        preparation=None,
        error: Exception | None = None,
    ) -> None:
        self.preparation = preparation

        self.error = error

        self.calls = []

    def prepare_start(
        self,
        instance_id: str,
        **kwargs,
    ):
        self.calls.append(
            (
                instance_id,
                dict(
                    kwargs
                ),
            )
        )

        if self.error is not None:
            raise self.error

        return self.preparation


class RecordingBarrier:
    def __init__(
        self,
        *,
        result=None,
        error: Exception | None = None,
    ) -> None:
        self.result = result

        self.error = error

        self.calls = []

    def execute(
        self,
        preparation,
    ):
        self.calls.append(
            preparation
        )

        if self.error is not None:
            raise self.error

        return self.result


def _request(
) -> api.RuntimeInstanceStartRequest:
    return api.RuntimeInstanceStartRequest(
        host_models_directory=(
            "/tmp/models"
        ),
        container_model_path=(
            "/models/custom.gguf"
        ),
        context_size=16384,
        parallel=3,
    )


def test_start_forwards_every_request_field_and_uses_barrier(
    monkeypatch,
) -> None:
    preparation = SimpleNamespace(
        instance_id="inst-vulkan",
        runtime_id="llamacpp-vulkan",
        mode="vulkan_fresh_reprovision",
    )

    result = SimpleNamespace(
        instance_id="inst-vulkan",
        runtime_id="llamacpp-vulkan",
    )

    gate = RecordingGate(
        preparation=preparation,
    )

    barrier = RecordingBarrier(
        result=result,
    )

    monkeypatch.setattr(
        api,
        "_launch_gate",
        gate,
    )

    monkeypatch.setattr(
        api,
        "_execution_barrier",
        barrier,
    )

    returned = (
        api.start_runtime_instance(
            "inst-vulkan",
            _request(),
        )
    )

    assert returned is result

    assert gate.calls == [
        (
            "inst-vulkan",
            {
                "host_models_directory":
                    "/tmp/models",
                "container_model_path":
                    "/models/custom.gguf",
                "context_size":
                    16384,
                "parallel":
                    3,
            },
        )
    ]

    assert barrier.calls == [
        preparation
    ]


def test_start_not_found_maps_to_404_before_execution(
    monkeypatch,
) -> None:
    gate = RecordingGate(
        error=RuntimeInstanceNotFoundError(
            "inst-missing"
        ),
    )

    barrier = RecordingBarrier()

    monkeypatch.setattr(
        api,
        "_launch_gate",
        gate,
    )

    monkeypatch.setattr(
        api,
        "_execution_barrier",
        barrier,
    )

    with pytest.raises(
        HTTPException
    ) as captured:
        api.start_runtime_instance(
            "inst-missing",
            _request(),
        )

    assert (
        captured.value.status_code
        == 404
    )

    assert barrier.calls == []


def test_start_validation_denial_maps_to_400_before_execution(
    monkeypatch,
) -> None:
    gate = RecordingGate(
        error=(
            RuntimeInstanceValidationError(
                "Vulkan denied."
            )
        ),
    )

    barrier = RecordingBarrier()

    monkeypatch.setattr(
        api,
        "_launch_gate",
        gate,
    )

    monkeypatch.setattr(
        api,
        "_execution_barrier",
        barrier,
    )

    with pytest.raises(
        HTTPException
    ) as captured:
        api.start_runtime_instance(
            "inst-vulkan",
            _request(),
        )

    assert (
        captured.value.status_code
        == 400
    )

    assert (
        captured.value.detail
        == "Vulkan denied."
    )

    assert barrier.calls == []


def test_start_image_missing_maps_to_409(
    monkeypatch,
) -> None:
    preparation = SimpleNamespace(
        instance_id="inst-vulkan",
    )

    gate = RecordingGate(
        preparation=preparation,
    )

    barrier = RecordingBarrier(
        error=(
            RuntimeInstanceImageMissingError(
                "Runtime image missing."
            )
        ),
    )

    monkeypatch.setattr(
        api,
        "_launch_gate",
        gate,
    )

    monkeypatch.setattr(
        api,
        "_execution_barrier",
        barrier,
    )

    with pytest.raises(
        HTTPException
    ) as captured:
        api.start_runtime_instance(
            "inst-vulkan",
            _request(),
        )

    assert (
        captured.value.status_code
        == 409
    )

    assert barrier.calls == [
        preparation
    ]


def test_start_docker_failure_maps_to_502(
    monkeypatch,
) -> None:
    preparation = SimpleNamespace(
        instance_id="inst-vulkan",
    )

    gate = RecordingGate(
        preparation=preparation,
    )

    barrier = RecordingBarrier(
        error=RuntimeInstanceDockerError(
            "Docker failed."
        ),
    )

    monkeypatch.setattr(
        api,
        "_launch_gate",
        gate,
    )

    monkeypatch.setattr(
        api,
        "_execution_barrier",
        barrier,
    )

    with pytest.raises(
        HTTPException
    ) as captured:
        api.start_runtime_instance(
            "inst-vulkan",
            _request(),
        )

    assert (
        captured.value.status_code
        == 502
    )

    assert barrier.calls == [
        preparation
    ]


def test_restart_stays_on_frozen_raw_lifecycle_path(
    monkeypatch,
) -> None:
    result = SimpleNamespace(
        instance_id="inst-cuda",
    )

    class Lifecycle:
        def __init__(
            self,
        ) -> None:
            self.calls = []

        def restart_instance(
            self,
            instance_id: str,
            *,
            timeout_seconds: int = 20,
        ):
            self.calls.append(
                (
                    instance_id,
                    timeout_seconds,
                )
            )

            return result

    lifecycle = Lifecycle()

    class MustNotRun:
        def __getattr__(
            self,
            name,
        ):
            raise AssertionError(
                "D3 restart must not use "
                f"start gate/barrier: {name}"
            )

    monkeypatch.setattr(
        api,
        "_lifecycle_service",
        lifecycle,
    )

    monkeypatch.setattr(
        api,
        "_launch_gate",
        MustNotRun(),
    )

    monkeypatch.setattr(
        api,
        "_execution_barrier",
        MustNotRun(),
    )

    returned = (
        api.restart_runtime_instance(
            "inst-cuda",
            timeout_seconds=27,
        )
    )

    assert returned is result

    assert lifecycle.calls == [
        (
            "inst-cuda",
            27,
        )
    ]


def test_fresh_physical_access_resolver_matches_id_or_uuid_and_fails_closed(
    monkeypatch,
) -> None:
    amd = SimpleNamespace(
        id="amd-pci-0000:03:00.0",
        uuid=None,
    )

    intel = SimpleNamespace(
        id="intel-pci-0000:04:00.0",
        uuid="intel-uuid-test",
    )

    snapshot = SimpleNamespace(
        gpus=[
            amd,
            intel,
        ]
    )

    monkeypatch.setattr(
        api,
        "detect_hardware",
        lambda: snapshot,
    )

    resolved = []

    def fake_derive(
        *,
        device,
    ):
        resolved.append(
            device
        )

        return SimpleNamespace(
            physical_device_id=(
                device.id
            ),
        )

    monkeypatch.setattr(
        api,
        "derive_linux_drm_access_evidence",
        fake_derive,
    )

    first = (
        api._resolve_vulkan_physical_access(
            "amd-pci-0000:03:00.0"
        )
    )

    second = (
        api._resolve_vulkan_physical_access(
            "intel-uuid-test"
        )
    )

    assert first.physical_device_id == (
        "amd-pci-0000:03:00.0"
    )

    assert second.physical_device_id == (
        "intel-pci-0000:04:00.0"
    )

    assert resolved == [
        amd,
        intel,
    ]

    with pytest.raises(
        RuntimeInstanceValidationError,
        match="not present",
    ):
        api._resolve_vulkan_physical_access(
            "missing-device"
        )

    duplicate = SimpleNamespace(
        id="duplicate-id",
        uuid="intel-uuid-test",
    )

    monkeypatch.setattr(
        api,
        "detect_hardware",
        lambda: SimpleNamespace(
            gpus=[
                intel,
                duplicate,
            ]
        ),
    )

    with pytest.raises(
        RuntimeInstanceValidationError,
        match="multiple",
    ):
        api._resolve_vulkan_physical_access(
            "intel-uuid-test"
        )


def test_router_source_has_one_start_authority_and_restart_remains_legacy(
) -> None:
    start_source = inspect.getsource(
        api.start_runtime_instance
    )

    restart_source = inspect.getsource(
        api.restart_runtime_instance
    )

    assert (
        "_launch_gate.prepare_start"
        in start_source
    )

    assert (
        "_execution_barrier.execute"
        in start_source
    )

    assert (
        "build_llamacpp_container_spec"
        not in start_source
    )

    assert (
        "provision_and_start"
        not in start_source
    )

    assert (
        "llamacpp-cuda"
        not in start_source
    )

    assert (
        "llamacpp-cpu"
        not in start_source
    )

    assert (
        "_lifecycle_service.restart_instance"
        in restart_source
    )

    assert (
        "_launch_gate"
        not in restart_source
    )

    assert (
        "_execution_barrier"
        not in restart_source
    )
