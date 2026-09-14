from __future__ import annotations

import pytest

from backend.runtime_selection.authority import (
    RuntimeAuthorityError,
    launch_adapter_available,
    normalize_model_format,
    runtime_for_provider,
    select_host_runtime,
    select_production_launch_runtime,
)


# RUNTIME_SELECTION_AUTHORITY_V2_4B2_TESTS


def test_gguf_nvidia_maps_to_existing_cuda_contract(
) -> None:
    value = select_host_runtime(
        model_format="gguf",
        vendors=["nvidia"],
    )

    assert value is not None
    assert value.model_format == "gguf"
    assert value.provider == "nvidia"
    assert (
        value.runtime_id
        == "llamacpp-cuda"
    )
    assert value.launch_supported is True


def test_gguf_cpu_maps_to_existing_cpu_contract(
) -> None:
    value = (
        select_production_launch_runtime(
            model_format=".gguf",
            execution_class="cpu",
        )
    )

    assert value.provider == "cpu"
    assert (
        value.runtime_id
        == "llamacpp-cpu"
    )
    assert value.launch_supported is True
    assert (
        normalize_model_format(
            ".gguf"
        )
        == "gguf"
    )


def test_safetensors_nvidia_is_known_but_staged(
) -> None:
    value = select_host_runtime(
        model_format="safetensors",
        vendors=["nvidia"],
    )

    assert value is not None
    assert (
        value.runtime_id
        == "vllm-cuda"
    )
    assert value.launch_supported is False

    assert (
        runtime_for_provider(
            model_format=(
                "safetensors"
            ),
            provider="nvidia",
        )
        == "vllm-cuda"
    )

    assert (
        launch_adapter_available(
            "vllm-cuda"
        )
        is False
    )


def test_host_provider_priority_preserves_nvidia_first(
) -> None:
    value = select_host_runtime(
        model_format="gguf",
        vendors=[
            "cpu",
            "nvidia",
        ],
    )

    assert value is not None

    # Preserve the V7.2 recommendation contract.
    assert value.provider == "nvidia"

    assert (
        value.runtime_id
        == "llamacpp-cuda"
    )


def test_production_selector_refuses_staged_adapter(
) -> None:
    with pytest.raises(
        RuntimeAuthorityError,
        match=(
            "vllm-cuda.*"
            "not production-enabled"
        ),
    ):
        select_production_launch_runtime(
            model_format="safetensors",
            execution_class="gpu",
        )


def test_cpu_production_preserves_frozen_unsupported_format_error(
) -> None:
    """
    Centralizing runtime authority must not change the
    frozen B1 CPU_ONLY unsupported-format contract.
    """
    with pytest.raises(
        RuntimeAuthorityError,
        match=(
            "Runtime 'llamacpp-cpu' does not "
            "support model format 'safetensors'"
        ),
    ):
        select_production_launch_runtime(
            model_format="safetensors",
            execution_class="cpu",
        )
