from __future__ import annotations

# CAPABILITY_INTELLIGENCE_V2_4A1_TESTS

from backend.launch.capability_bridge import (
    build_planner_capability_context,
)
from backend.launch.models import (
    GPUDevice,
    GPUInventory,
)
from backend.runtime_packs.models import (
    RuntimeHostProfile,
    RuntimePackListResponse,
    RuntimePackView,
)


def host(
    *vendors: str,
) -> RuntimeHostProfile:
    return RuntimeHostProfile(
        host_platform="linux",
        operating_system="linux",
        architecture="amd64",
        vendors=list(vendors),
        accelerators=[],
        docker_available=True,
        docker_operating_system="linux",
        docker_architecture="amd64",
        platform_source="test",
    )


def pack(
    pack_id: str,
    *,
    vendor: str,
    backend: str,
    compatible: bool = True,
    installed: bool = False,
    installable: bool = True,
    status: str = "not_installed",
    model_formats: (
        list[str] | None
    ) = None,
    auto_install: bool = False,
) -> RuntimePackView:
    return RuntimePackView(
        pack_id=pack_id,
        display_name=pack_id,
        engine=(
            "vllm"
            if pack_id.startswith("vllm")
            else "llama.cpp"
        ),
        backend=backend,
        description="test",
        image=(
            f"example/{pack_id}:test"
        ),
        install_mode="docker_image",
        release_stage="stable",
        supported_model_formats=(
            model_formats
            or ["gguf"]
        ),
        supported_vendors=[vendor],
        supported_platforms=["linux"],
        supported_architectures=[
            "amd64"
        ],
        required_devices=[],
        compatible=compatible,
        compatibility_reason=(
            "Compatible."
            if compatible
            else "Blocked by Runtime Packs."
        ),
        recommended=False,
        recommendation_reason=None,
        installable=installable,
        installed=installed,
        installed_size_bytes=(
            1024
            if installed
            else None
        ),
        image_id=(
            "sha256:test"
            if installed
            else None
        ),
        status=status,
        auto_install=auto_install,
    )


def gpu(
    device_id: str,
    vendor: str,
) -> GPUDevice:
    return GPUDevice(
        device_id=device_id,
        name=f"{vendor} test GPU",
        total_vram_mb=8192,
        free_vram_mb=7000,
        used_vram_mb=1192,
        performance_score=1.0,
        vendor=vendor,
    )


def test_bridge_separates_ready_installable_and_incompatible(
) -> None:
    inventory = GPUInventory(
        devices=[
            gpu(
                "GPU-NVIDIA",
                "nvidia",
            )
        ]
    )

    cuda = pack(
        "llamacpp-cuda",
        vendor="nvidia",
        backend="cuda",
        installed=True,
        status="ready",
    )

    vllm = pack(
        "vllm-cuda",
        vendor="nvidia",
        backend="cuda",
        model_formats=[
            "safetensors",
            "transformers",
        ],
    )

    vulkan = pack(
        "llamacpp-vulkan",
        vendor="nvidia",
        backend="vulkan",
        compatible=False,
        installable=False,
        status="incompatible",
    )

    cpu = pack(
        "llamacpp-cpu",
        vendor="cpu",
        backend="cpu",
        installed=True,
        status="ready",
    )

    context = (
        build_planner_capability_context(
            inventory=inventory,
            runtime_packs=(
                RuntimePackListResponse(
                    host=host("nvidia"),
                    packs=[
                        cuda,
                        vllm,
                        vulkan,
                        cpu,
                    ],
                )
            ),
        )
    )

    device = context.devices[0]

    assert (
        device.compatible_runtime_ids
        == [
            "llamacpp-cuda",
            "vllm-cuda",
        ]
    )

    assert (
        device.ready_runtime_ids
        == [
            "llamacpp-cuda",
        ]
    )

    assert (
        device.installable_runtime_ids
        == [
            "vllm-cuda",
        ]
    )

    # CPU does not attach to a GPU.
    assert (
        "llamacpp-cpu"
        not in device.compatible_runtime_ids
    )

    # Vendor support alone is insufficient.
    # Runtime Packs said Vulkan is incompatible,
    # so the bridge must not resurrect it.
    assert (
        "llamacpp-vulkan"
        not in device.compatible_runtime_ids
    )


def test_bridge_is_provider_neutral_for_amd_and_intel(
) -> None:
    inventory = GPUInventory(
        devices=[
            gpu(
                "GPU-AMD",
                "amd",
            ),
            gpu(
                "GPU-INTEL",
                "intel",
            ),
        ]
    )

    rocm = pack(
        "llamacpp-rocm",
        vendor="amd",
        backend="rocm",
        installed=True,
        status="ready",
    )

    sycl = pack(
        "llamacpp-intel",
        vendor="intel",
        backend="sycl",
        installed=True,
        status="ready",
    )

    vulkan = RuntimePackView(
        **pack(
            "llamacpp-vulkan",
            vendor="amd",
            backend="vulkan",
        ).model_dump(
            exclude={
                "supported_vendors"
            }
        ),
        supported_vendors=[
            "nvidia",
            "amd",
            "intel",
        ],
    )

    context = (
        build_planner_capability_context(
            inventory=inventory,
            runtime_packs=(
                RuntimePackListResponse(
                    host=host(
                        "amd",
                        "intel",
                    ),
                    packs=[
                        rocm,
                        sycl,
                        vulkan,
                    ],
                )
            ),
        )
    )

    by_device = {
        item.device_id: item
        for item in context.devices
    }

    assert (
        by_device[
            "GPU-AMD"
        ].compatible_runtime_ids
        == [
            "llamacpp-rocm",
            "llamacpp-vulkan",
        ]
    )

    assert (
        by_device[
            "GPU-INTEL"
        ].compatible_runtime_ids
        == [
            "llamacpp-intel",
            "llamacpp-vulkan",
        ]
    )


def test_bridge_preserves_runtime_pack_truth(
) -> None:
    blocked = pack(
        "llamacpp-cuda",
        vendor="nvidia",
        backend="cuda",
        compatible=False,
        installed=True,
        installable=False,
        status="incompatible",
        auto_install=False,
    )

    context = (
        build_planner_capability_context(
            inventory=GPUInventory(
                devices=[
                    gpu(
                        "GPU-NVIDIA",
                        "nvidia",
                    )
                ]
            ),
            runtime_packs=(
                RuntimePackListResponse(
                    host=host("nvidia"),
                    packs=[blocked],
                )
            ),
        )
    )

    candidate = context.runtimes[0]

    assert candidate.compatible is False
    assert (
        candidate.compatibility_reason
        == "Blocked by Runtime Packs."
    )
    assert candidate.auto_install is False

    assert (
        context.devices[
            0
        ].compatible_runtime_ids
        == []
    )

    assert (
        context.source
        == "runtime_packs_v2_4a1"
    )
