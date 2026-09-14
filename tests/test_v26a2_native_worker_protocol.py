from __future__ import annotations

import pytest

from pydantic import ValidationError

from backend.native_worker import (
    NativeWorkerIdentity,
    NativeWorkerInventory,
    NativeWorkerRuntimeCapability,
    NativeWorkerRuntimeState,
)
from backend.native_worker_protocol import (
    NativeWorkerCommand,
    NativeWorkerCommandResult,
    NativeWorkerHeartbeat,
    NativeWorkerProtocolError,
    NativeWorkerRegistration,
    validate_native_worker_command_result,
)


def _inventory(
    *,
    worker_id: str = "mac-worker-01",
) -> NativeWorkerInventory:
    capability = NativeWorkerRuntimeCapability(
        runtime_id="llamacpp-metal-native",
        provider="apple",
        backend="metal",
        supported_model_formats=[
            "gguf",
        ],
    )

    runtime = NativeWorkerRuntimeState(
        capability=capability,
        status="ready",
        executable_path=(
            "/usr/local/bin/llama-server"
        ),
        version="test-metal-runtime",
    )

    return NativeWorkerInventory(
        identity=NativeWorkerIdentity(
            worker_id=worker_id,
            platform="macos",
            architecture="arm64",
        ),
        runtimes=[
            runtime,
        ],
    )


def _command() -> NativeWorkerCommand:
    return NativeWorkerCommand(
        protocol_version="1",
        request_id="req-001",
        worker_id="mac-worker-01",
        runtime_id="llamacpp-metal-native",
        action="inspect",
        parameters={
            "model_path":
                "/models/test.gguf",
        },
    )


def _result() -> NativeWorkerCommandResult:
    return NativeWorkerCommandResult(
        protocol_version="1",
        request_id="req-001",
        worker_id="mac-worker-01",
        runtime_id="llamacpp-metal-native",
        action="inspect",
        status="completed",
        details={
            "state": "ready",
        },
    )


def test_registration_accepts_matching_inventory():
    registration = NativeWorkerRegistration(
        protocol_version="1",
        request_id="registration-001",
        worker_id="mac-worker-01",
        inventory=_inventory(),
    )

    assert registration.worker_id == (
        registration.inventory.identity.worker_id
    )

    assert registration.protocol_version == "1"


def test_registration_rejects_inventory_identity_mismatch():
    with pytest.raises(
        ValidationError,
        match=(
            "registration worker_id does not match "
            "inventory identity"
        ),
    ):
        NativeWorkerRegistration(
            request_id="registration-002",
            worker_id="wrong-worker",
            inventory=_inventory(),
        )


def test_heartbeat_preserves_sequence_and_inventory():
    heartbeat = NativeWorkerHeartbeat(
        request_id="heartbeat-001",
        worker_id="mac-worker-01",
        sequence=42,
        inventory=_inventory(),
    )

    assert heartbeat.sequence == 42
    assert heartbeat.worker_id == (
        heartbeat.inventory.identity.worker_id
    )


def test_heartbeat_rejects_inventory_identity_mismatch():
    with pytest.raises(
        ValidationError,
        match=(
            "heartbeat worker_id does not match "
            "inventory identity"
        ),
    ):
        NativeWorkerHeartbeat(
            request_id="heartbeat-002",
            worker_id="wrong-worker",
            sequence=1,
            inventory=_inventory(),
        )


def test_protocol_version_is_fail_closed():
    with pytest.raises(
        ValidationError,
    ):
        NativeWorkerCommand(
            protocol_version="2",
            request_id="req-version",
            worker_id="mac-worker-01",
            runtime_id="llamacpp-metal-native",
            action="inspect",
        )


def test_command_normalizes_identity_and_parameters():
    command = NativeWorkerCommand(
        request_id=" req-002 ",
        worker_id=" mac-worker-01 ",
        runtime_id=" llamacpp-metal-native ",
        action="start",
        parameters={
            " model_path ":
                "/models/test.gguf",
        },
    )

    assert command.request_id == "req-002"
    assert command.worker_id == "mac-worker-01"

    assert command.runtime_id == (
        "llamacpp-metal-native"
    )

    assert command.parameters == {
        "model_path":
            "/models/test.gguf",
    }


def test_command_rejects_parameter_key_collision_after_normalization():
    with pytest.raises(
        ValidationError,
        match=(
            "parameter keys must remain unique "
            "after normalization"
        ),
    ):
        NativeWorkerCommand(
            request_id="req-003",
            worker_id="mac-worker-01",
            runtime_id="llamacpp-metal-native",
            action="start",
            parameters={
                "model_path":
                    "/models/a.gguf",
                " model_path ":
                    "/models/b.gguf",
            },
        )


def test_error_result_requires_error_message():
    with pytest.raises(
        ValidationError,
        match="requires an error message",
    ):
        NativeWorkerCommandResult(
            request_id="req-004",
            worker_id="mac-worker-01",
            runtime_id="llamacpp-metal-native",
            action="start",
            status="error",
        )


def test_non_error_result_rejects_error_text():
    with pytest.raises(
        ValidationError,
        match="must not contain error text",
    ):
        NativeWorkerCommandResult(
            request_id="req-005",
            worker_id="mac-worker-01",
            runtime_id="llamacpp-metal-native",
            action="start",
            status="completed",
            error="stale failure",
        )


def test_exact_command_result_correlation_succeeds():
    command = _command()
    result = _result()

    validated = (
        validate_native_worker_command_result(
            command=command,
            result=result,
        )
    )

    assert validated is result


@pytest.mark.parametrize(
    (
        "field_name",
        "wrong_value",
    ),
    [
        (
            "protocol_version",
            "999",
        ),
        (
            "request_id",
            "req-other",
        ),
        (
            "worker_id",
            "other-worker",
        ),
        (
            "runtime_id",
            "other-runtime",
        ),
        (
            "action",
            "start",
        ),
    ],
)
def test_command_result_correlation_rejects_identity_drift(
    field_name,
    wrong_value,
):
    command = _command()

    result = _result().model_copy(
        update={
            field_name:
                wrong_value,
        }
    )

    with pytest.raises(
        NativeWorkerProtocolError,
        match=(
            f"{field_name} mismatch"
        ),
    ):
        validate_native_worker_command_result(
            command=command,
            result=result,
        )
