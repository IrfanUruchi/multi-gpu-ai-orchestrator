from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


from backend.execution.models import (
    ExecutionProvider,
)


# RUNTIME_SELECTION_AUTHORITY_V2_4B2
#
# This module owns deterministic model-format/provider/runtime
# mapping and production launch-adapter availability.
#
# It deliberately does NOT own:
#
# - host/runtime compatibility
# - installation/readiness
# - runtime lifecycle
# - GPU placement
# - active runtime reuse
#
# Runtime Packs remain compatibility/lifecycle authority.
# The launch planner remains placement authority.


ExecutionClass = Literal[
    "cpu",
    "gpu",
]


class RuntimeAuthorityError(
    RuntimeError
):
    pass


@dataclass(
    frozen=True,
    slots=True,
)
class RuntimeAuthoritySelection:
    model_format: str
    provider: ExecutionProvider
    runtime_id: str
    launch_supported: bool


_FORMAT_ALIASES = {
    "gguf": "gguf",
    ".gguf": "gguf",
    "safetensor": "safetensors",
    "safetensors": "safetensors",
    ".safetensors": "safetensors",
    "transformer": "transformers",
    "transformers": "transformers",
    "hf": "transformers",
    "mlx": "mlx",
}


_PROVIDER_PRIORITY: tuple[
    ExecutionProvider,
    ...,
] = (
    "nvidia",
    "amd",
    "intel",
    "apple",
    "cpu",
)


_PROVIDER_MATRIX = {
    "gguf": {
        "nvidia": "llamacpp-cuda",
        "amd": "llamacpp-rocm",
        "intel": "llamacpp-intel",
        "apple": "llamacpp-metal-native",
        "cpu": "llamacpp-cpu",
    },
    "safetensors": {
        "nvidia": "vllm-cuda",
        "amd": "vllm-rocm",
        "intel": "vllm-xpu",
        "apple": "vllm-metal-native",
    },
    "transformers": {
        "nvidia": "vllm-cuda",
        "amd": "vllm-rocm",
        "intel": "vllm-xpu",
        "apple": "vllm-metal-native",
    },
}


# Only these adapters are genuinely executable by the
# orchestrated launch path today.
#
# Staged Runtime Packs remain discoverable/recommendable but
# cannot become production launch contracts until their
# adapters are implemented explicitly.
_LAUNCH_ADAPTERS = frozenset(
    {
        "llamacpp-cuda",
        "llamacpp-vulkan",
        "llamacpp-cpu",
    }
)


def normalize_model_format(
    value: str | None,
) -> str:
    normalized = (
        str(value or "")
        .strip()
        .lower()
    )

    return _FORMAT_ALIASES.get(
        normalized,
        normalized or "unknown",
    )


def runtime_for_provider(
    *,
    model_format: str,
    provider: str,
) -> str | None:
    normalized_format = (
        normalize_model_format(
            model_format
        )
    )

    normalized_provider = (
        str(provider or "")
        .strip()
        .lower()
    )

    return (
        _PROVIDER_MATRIX
        .get(
            normalized_format,
            {},
        )
        .get(
            normalized_provider
        )
    )


def launch_adapter_available(
    runtime_id: str,
) -> bool:
    return (
        str(runtime_id or "").strip()
        in _LAUNCH_ADAPTERS
    )



# PROVIDER_FOR_RUNTIME_V2_4C2
#
# Reverse lookup for OBSERVATIONAL topology only.
#
# The canonical provider matrix remains the single source of
# runtime-family/provider truth. This helper deliberately
# derives from that matrix rather than introducing another
# runtime/provider mapping.
def provider_for_runtime(
    runtime_id: str,
) -> ExecutionProvider | None:
    normalized_runtime = (
        str(runtime_id or "")
        .strip()
    )

    if not normalized_runtime:
        return None

    matches = {
        provider
        for mapping in (
            _PROVIDER_MATRIX.values()
        )
        for (
            provider,
            candidate_runtime,
        ) in mapping.items()
        if (
            candidate_runtime
            == normalized_runtime
        )
    }

    if len(matches) != 1:
        return None

    provider = next(
        iter(matches)
    )

    if provider not in {
        "nvidia",
        "amd",
        "intel",
        "apple",
        "cpu",
    }:
        return None

    return provider



def select_host_runtime(
    *,
    model_format: str,
    vendors: list[str],
) -> RuntimeAuthoritySelection | None:
    """
    Select the same host/provider runtime family used by the
    existing Runtime-Aware Launch recommendation surface.

    This function may return a staged runtime whose launch
    adapter is not production-enabled. That distinction is
    represented by launch_supported.
    """
    normalized_format = (
        normalize_model_format(
            model_format
        )
    )

    normalized_vendors = {
        str(vendor or "")
        .strip()
        .lower()
        for vendor in vendors
        if str(vendor or "").strip()
    }

    if not normalized_vendors:
        normalized_vendors = {
            "cpu"
        }

    for provider in _PROVIDER_PRIORITY:
        if (
            provider
            not in normalized_vendors
        ):
            continue

        runtime_id = (
            runtime_for_provider(
                model_format=(
                    normalized_format
                ),
                provider=provider,
            )
        )

        if runtime_id is None:
            continue

        return RuntimeAuthoritySelection(
            model_format=(
                normalized_format
            ),
            provider=provider,
            runtime_id=runtime_id,
            launch_supported=(
                launch_adapter_available(
                    runtime_id
                )
            ),
        )

    return None


def select_production_launch_runtime(
    *,
    model_format: str,
    execution_class: ExecutionClass,
) -> RuntimeAuthoritySelection:
    """
    Resolve a fresh production launch contract.

    B2 intentionally preserves the already-shipped execution
    surface:

        CPU -> provider "cpu"
        GPU -> provider "nvidia"

    Future provider-aware milestones may supply AMD/Intel/etc.
    here only after their physical discovery and launch
    adapters genuinely exist.
    """
    normalized_format = (
        normalize_model_format(
            model_format
        )
    )

    provider: ExecutionProvider

    if execution_class == "cpu":
        provider = "cpu"

    elif execution_class == "gpu":
        # V2.4B2 preservation contract.
        #
        # The current physical launch path is NVIDIA CUDA.
        # Do not silently activate staged AMD/Intel/Vulkan
        # runtimes merely because they exist in the catalog.
        provider = "nvidia"

    else:
        raise RuntimeAuthorityError(
            "Unknown execution class: "
            f"{execution_class!r}."
        )

    runtime_id = runtime_for_provider(
        model_format=normalized_format,
        provider=provider,
    )

    if runtime_id is None:
        # PRESERVE_B1_FORMAT_REJECTION_V2_4B2
        #
        # Before central authority existed, fresh launch
        # always resolved the current production execution
        # contract first:
        #
        #   GPU -> llamacpp-cuda
        #   CPU -> llamacpp-cpu
        #
        # B1 then rejected unsupported model formats against
        # that existing runtime contract.
        #
        # B2 centralizes selection but must not silently
        # change that frozen rejection contract merely
        # because the canonical format/provider matrix has
        # no entry.
        existing_runtime_id = (
            "llamacpp-cpu"
            if execution_class == "cpu"
            else "llamacpp-cuda"
        )

        raise RuntimeAuthorityError(
            f"Runtime '{existing_runtime_id}' does not "
            f"support model format "
            f"'{normalized_format}'."
        )

    if not launch_adapter_available(
        runtime_id
    ):
        raise RuntimeAuthorityError(
            "Runtime "
            f"'{runtime_id}' is known for "
            f"model format '{normalized_format}' "
            f"and provider '{provider}', but its "
            "orchestrated launch adapter is not "
            "production-enabled."
        )

    return RuntimeAuthoritySelection(
        model_format=normalized_format,
        provider=provider,
        runtime_id=runtime_id,
        launch_supported=True,
    )
