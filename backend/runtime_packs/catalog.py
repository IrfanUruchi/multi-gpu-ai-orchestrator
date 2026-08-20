from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RuntimePackDefinition:
    pack_id: str
    display_name: str
    engine: str
    backend: str
    description: str
    image: str | None
    install_mode: str
    release_stage: str
    supported_model_formats: tuple[str, ...]
    supported_vendors: tuple[str, ...]
    supported_platforms: tuple[str, ...]
    supported_architectures: tuple[str, ...]
    required_devices: tuple[str, ...] = ()


def _image(
    environment_name: str,
    default: str,
) -> str:
    return (
        os.getenv(
            environment_name,
            default,
        ).strip()
        or default
    )


def runtime_pack_catalog(
) -> tuple[RuntimePackDefinition, ...]:
    return (
        RuntimePackDefinition(
            pack_id="llamacpp-cuda",
            display_name="llama.cpp CUDA",
            engine="llama.cpp",
            backend="cuda",
            description=(
                "Default GGUF runtime for NVIDIA GPUs, "
                "including heterogeneous multi-GPU sharding."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_CUDA",
                "ghcr.io/ggml-org/llama.cpp:server-cuda",
            ),
            install_mode="docker_image",
            release_stage="stable",
            supported_model_formats=("gguf",),
            supported_vendors=("nvidia",),
            supported_platforms=("linux", "windows-wsl"),
            supported_architectures=("amd64", "arm64"),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-rocm",
            display_name="llama.cpp ROCm",
            engine="llama.cpp",
            backend="rocm",
            description=(
                "GGUF runtime for supported AMD GPUs "
                "using ROCm/HIP."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_ROCM",
                "ghcr.io/ggml-org/llama.cpp:server-rocm",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=("gguf",),
            supported_vendors=("amd",),
            supported_platforms=("linux",),
            supported_architectures=("amd64",),
            required_devices=("/dev/kfd", "/dev/dri"),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-intel",
            display_name="llama.cpp Intel SYCL",
            engine="llama.cpp",
            backend="sycl",
            description=(
                "GGUF runtime for Intel Arc and compatible "
                "Intel GPU devices."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_INTEL",
                "ghcr.io/ggml-org/llama.cpp:server-intel",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=("gguf",),
            supported_vendors=("intel",),
            supported_platforms=("linux",),
            supported_architectures=("amd64",),
            required_devices=("/dev/dri",),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-vulkan",
            display_name="llama.cpp Vulkan",
            engine="llama.cpp",
            backend="vulkan",
            description=(
                "Portable GGUF GPU fallback for systems "
                "where the vendor backend is unavailable."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_VULKAN",
                "ghcr.io/ggml-org/llama.cpp:server-vulkan",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=("gguf",),
            supported_vendors=("nvidia", "amd", "intel"),
            supported_platforms=("linux",),
            supported_architectures=("amd64", "arm64"),
            required_devices=("/dev/dri",),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-cpu",
            display_name="llama.cpp CPU",
            engine="llama.cpp",
            backend="cpu",
            description=(
                "Small universal GGUF fallback with no "
                "GPU framework bundled into the control plane."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_CPU",
                "ghcr.io/ggml-org/llama.cpp:server",
            ),
            install_mode="docker_image",
            release_stage="stable",
            supported_model_formats=("gguf",),
            supported_vendors=("cpu",),
            supported_platforms=("linux", "windows-wsl", "macos"),
            supported_architectures=("amd64", "arm64"),
        ),
        RuntimePackDefinition(
            pack_id="vllm-cuda",
            display_name="vLLM CUDA",
            engine="vllm",
            backend="cuda",
            description=(
                "High-throughput Transformers runtime for "
                "NVIDIA GPUs and concurrent serving."
            ),
            image=_image(
                "MGAI_IMAGE_VLLM_CUDA",
                "vllm/vllm-openai:latest",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=(
                "safetensors",
                "transformers",
            ),
            supported_vendors=("nvidia",),
            supported_platforms=("linux", "windows-wsl"),
            supported_architectures=("amd64",),
        ),
        RuntimePackDefinition(
            pack_id="vllm-rocm",
            display_name="vLLM ROCm",
            engine="vllm",
            backend="rocm",
            description=(
                "High-throughput Transformers runtime for "
                "supported AMD ROCm GPUs."
            ),
            image=_image(
                "MGAI_IMAGE_VLLM_ROCM",
                "vllm/vllm-openai-rocm:latest",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=(
                "safetensors",
                "transformers",
            ),
            supported_vendors=("amd",),
            supported_platforms=("linux",),
            supported_architectures=("amd64",),
            required_devices=("/dev/kfd", "/dev/dri"),
        ),
        RuntimePackDefinition(
            pack_id="vllm-xpu",
            display_name="vLLM Intel XPU",
            engine="vllm",
            backend="xpu",
            description=(
                "High-throughput Transformers runtime for "
                "supported Intel XPU devices."
            ),
            image=_image(
                "MGAI_IMAGE_VLLM_XPU",
                "vllm/vllm-openai-xpu:latest",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=(
                "safetensors",
                "transformers",
            ),
            supported_vendors=("intel",),
            supported_platforms=("linux",),
            supported_architectures=("amd64",),
            required_devices=("/dev/dri",),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-metal-native",
            display_name="llama.cpp Metal Worker",
            engine="llama.cpp",
            backend="metal",
            description=(
                "Native Apple Silicon worker. Metal execution "
                "does not belong inside the Linux control-plane image."
            ),
            image=None,
            install_mode="native_worker",
            release_stage="planned",
            supported_model_formats=("gguf",),
            supported_vendors=("apple",),
            supported_platforms=("macos",),
            supported_architectures=("arm64",),
        ),
        RuntimePackDefinition(
            pack_id="vllm-metal-native",
            display_name="vLLM Metal Worker",
            engine="vllm",
            backend="metal",
            description=(
                "Native Apple Silicon worker for Transformers "
                "models through the vLLM Metal plugin."
            ),
            image=None,
            install_mode="native_worker",
            release_stage="experimental",
            supported_model_formats=(
                "safetensors",
                "transformers",
            ),
            supported_vendors=("apple",),
            supported_platforms=("macos",),
            supported_architectures=("arm64",),
        ),
    )


def require_definition(
    pack_id: str,
) -> RuntimePackDefinition:
    for definition in runtime_pack_catalog():
        if definition.pack_id == pack_id:
            return definition

    raise KeyError(pack_id)
