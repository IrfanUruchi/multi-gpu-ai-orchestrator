from __future__ import annotations

import pytest

from pydantic import ValidationError

from backend.native_worker import (
    NativeWorkerIdentity,
    NativeWorkerInventory,
    NativeWorkerRuntimeCapability,
    NativeWorkerRuntimeState,
)


def _metal_capability():
    return NativeWorkerRuntimeCapability(
        runtime_id="llamacpp-metal-native",
        provider="apple",
        backend="metal",
        supported_model_formats=[
            "GGUF",
            "gguf",
            " gguf ",
        ],
    )


def _cuda_capability():
    return NativeWorkerRuntimeCapability(
        runtime_id="llamacpp-cuda-native-test",
        provider="nvidia",
        backend="cuda",
        supported_model_formats=[
            "gguf",
        ],
    )


def _identity():
    return NativeWorkerIdentity(
        worker_id="mac-worker-01",
        platform="macos",
        architecture="arm64",
    )


def test_apple_metal_gguf_capability_is_representable():
    capability = _metal_capability()

    assert capability.runtime_id == (
        "llamacpp-metal-native"
    )

    assert capability.provider == "apple"
    assert capability.backend == "metal"

    assert capability.supported_model_formats == [
        "gguf",
    ]


def test_native_worker_contract_is_provider_neutral():
    capability = _cuda_capability()

    assert capability.provider == "nvidia"
    assert capability.backend == "cuda"

    state = NativeWorkerRuntimeState(
        capability=capability,
        status="ready",
        executable_path="/opt/mgai/llama-server",
        version="test-version",
    )

    assert state.status == "ready"


def test_not_installed_cannot_claim_executable():
    with pytest.raises(
        ValidationError,
        match="must not expose an executable",
    ):
        NativeWorkerRuntimeState(
            capability=_metal_capability(),
            status="not_installed",
            executable_path="/usr/local/bin/llama-server",
        )


@pytest.mark.parametrize(
    "status",
    [
        "ready",
        "running",
        "stopped",
    ],
)
def test_installed_runtime_states_require_executable(
    status,
):
    with pytest.raises(
        ValidationError,
        match="requires executable_path",
    ):
        NativeWorkerRuntimeState(
            capability=_metal_capability(),
            status=status,
        )


def test_error_state_requires_error_message():
    with pytest.raises(
        ValidationError,
        match="requires an error message",
    ):
        NativeWorkerRuntimeState(
            capability=_metal_capability(),
            status="error",
        )


def test_non_error_state_cannot_carry_error_text():
    with pytest.raises(
        ValidationError,
        match="only valid when status=error",
    ):
        NativeWorkerRuntimeState(
            capability=_metal_capability(),
            status="ready",
            executable_path="/usr/local/bin/llama-server",
            error="stale failure",
        )


def test_inventory_rejects_duplicate_runtime_ids():
    capability = _metal_capability()

    first = NativeWorkerRuntimeState(
        capability=capability,
        status="ready",
        executable_path="/opt/a/llama-server",
    )

    second = NativeWorkerRuntimeState(
        capability=capability,
        status="running",
        executable_path="/opt/b/llama-server",
    )

    with pytest.raises(
        ValidationError,
        match="duplicate runtime IDs",
    ):
        NativeWorkerInventory(
            identity=_identity(),
            runtimes=[
                first,
                second,
            ],
        )


def test_valid_inventory_preserves_worker_and_runtime_identity():
    state = NativeWorkerRuntimeState(
        capability=_metal_capability(),
        status="running",
        executable_path="/usr/local/bin/llama-server",
        version="b6000",
    )

    inventory = NativeWorkerInventory(
        identity=_identity(),
        runtimes=[
            state,
        ],
    )

    assert inventory.identity.worker_id == (
        "mac-worker-01"
    )

    assert inventory.identity.platform == "macos"
    assert inventory.identity.architecture == "arm64"

    assert len(inventory.runtimes) == 1

    assert (
        inventory.runtimes[0]
        .capability.runtime_id
        == "llamacpp-metal-native"
    )
