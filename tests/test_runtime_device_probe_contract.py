from __future__ import annotations

import pytest

from backend.runtime_binding.device_probe import (
    RuntimeDeviceProbeEvidence,
    RuntimeDeviceProbeParseError,
    parse_llamacpp_list_devices,
)


# RUNTIME_LOCAL_DEVICE_PROBE_V2_4D4D3A_TESTS


def test_parses_cuda_device(
) -> None:
    evidence = (
        parse_llamacpp_list_devices(
            runtime_id="llamacpp-cuda",
            backend="cuda",
            output=(
                "Available devices:\n"
                "  CUDA0: NVIDIA GeForce RTX 4070 "
                "Laptop GPU "
                "(8187 MiB, 7068 MiB free)\n"
            ),
        )
    )

    assert evidence.runtime_id == (
        "llamacpp-cuda"
    )

    assert evidence.backend == "cuda"

    assert evidence.probe_arguments == [
        "--list-devices",
    ]

    assert len(
        evidence.devices
    ) == 1

    device = evidence.devices[
        0
    ]

    assert (
        device.runtime_device_name
        == "CUDA0"
    )

    assert device.ordinal == 0

    assert (
        "NVIDIA GeForce RTX 4070"
        in device.description
    )


def test_parses_multi_vendor_vulkan_order(
) -> None:
    evidence = (
        parse_llamacpp_list_devices(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            output=(
                "Available devices:\n"
                "  Vulkan0: Intel(R) UHD Graphics "
                "630 (CFL GT2) "
                "(72144 MiB, 64930 MiB free)\n"
                "  Vulkan1: Quadro T1000 "
                "(4342 MiB, 3815 MiB free)\n"
            ),
        )
    )

    assert [
        device.runtime_device_name
        for device
        in evidence.devices
    ] == [
        "Vulkan0",
        "Vulkan1",
    ]

    assert [
        device.ordinal
        for device
        in evidence.devices
    ] == [
        0,
        1,
    ]

    assert "Intel" in (
        evidence.devices[
            0
        ].description
    )

    assert "Quadro" in (
        evidence.devices[
            1
        ].description
    )


def test_zero_device_probe_is_valid_evidence(
) -> None:
    evidence = (
        parse_llamacpp_list_devices(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            output=(
                "ggml_vulkan: No devices found.\n"
                "Available devices:\n"
            ),
        )
    )

    assert evidence.devices == []

    assert (
        "Runtime reported zero devices."
        in evidence.warnings
    )


def test_missing_available_devices_header_fails_closed(
) -> None:
    with pytest.raises(
        RuntimeDeviceProbeParseError,
        match=(
            "Available devices"
        ),
    ):
        parse_llamacpp_list_devices(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            output=(
                "ggml_vulkan: "
                "No devices found.\n"
            ),
        )


def test_duplicate_runtime_device_name_fails_closed(
) -> None:
    with pytest.raises(
        RuntimeDeviceProbeParseError,
        match="Duplicate",
    ):
        parse_llamacpp_list_devices(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            output=(
                "Available devices:\n"
                "Vulkan0: GPU A\n"
                "Vulkan0: GPU B\n"
            ),
        )


def test_unknown_post_header_lines_become_warnings(
) -> None:
    evidence = (
        parse_llamacpp_list_devices(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            output=(
                "backend initialization log\n"
                "Available devices:\n"
                "this is not a device row\n"
                "Vulkan0: Test GPU\n"
            ),
        )
    )

    assert [
        device.runtime_device_name
        for device
        in evidence.devices
    ] == [
        "Vulkan0",
    ]

    assert evidence.warnings == [
        (
            "Unrecognized list-devices line: "
            "this is not a device row"
        )
    ]


def test_probe_evidence_claims_no_physical_mapping(
) -> None:
    evidence = (
        parse_llamacpp_list_devices(
            runtime_id=(
                "llamacpp-vulkan"
            ),
            backend="vulkan",
            output=(
                "Available devices:\n"
                "Vulkan0: Test GPU\n"
            ),
        )
    )

    payload = evidence.model_dump(
        mode="json"
    )

    assert (
        "physical_device_ids"
        not in payload
    )

    assert (
        "physical_device_id"
        not in payload[
            "devices"
        ][0]
    )

    assert (
        payload[
            "devices"
        ][0][
            "runtime_device_name"
        ]
        == "Vulkan0"
    )


def test_runtime_id_is_normalized_without_changing_backend(
) -> None:
    evidence = RuntimeDeviceProbeEvidence(
        runtime_id=(
            "  llamacpp-vulkan  "
        ),
        backend="vulkan",
        devices=[],
        raw_output=(
            "Available devices:\n"
        ),
        warnings=[
            "Runtime reported zero devices.",
        ],
    )

    assert evidence.runtime_id == (
        "llamacpp-vulkan"
    )

    assert evidence.backend == (
        "vulkan"
    )
