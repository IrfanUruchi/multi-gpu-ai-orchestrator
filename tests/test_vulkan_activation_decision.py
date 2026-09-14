from __future__ import annotations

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
from backend.runtime_binding.vulkan_activation import (
    derive_vulkan_activation_decision,
)
from backend.runtime_packs.models import (
    RuntimePackView,
)


# VULKAN_ACTIVATION_DECISION_V2_4D4D4A3A1_TESTS


IMAGE = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server-vulkan"
)

PHYSICAL_ID = (
    "amd-pci-0000:03:00.0"
)

PATH = (
    "/dev/dri/renderD199"
)


def _pack(
    *,
    pack_id: str = "llamacpp-vulkan",
    backend: str = "vulkan",
    compatible: bool = True,
    installed: bool = True,
    status: str = "ready",
    image: str | None = IMAGE,
) -> RuntimePackView:
    return RuntimePackView(
        pack_id=pack_id,
        display_name="llama.cpp Vulkan",
        engine="llama.cpp",
        backend=backend,
        description="test",
        image=image,
        install_mode="docker_image",
        release_stage="preview",
        supported_model_formats=[
            "gguf",
        ],
        supported_vendors=[
            "nvidia",
            "amd",
            "intel",
        ],
        supported_platforms=[
            "linux",
        ],
        supported_architectures=[
            "amd64",
        ],
        required_devices=[
            "/dev/dri",
        ],
        compatible=compatible,
        compatibility_reason=(
            "Compatible."
            if compatible
            else "Incompatible."
        ),
        recommended=False,
        recommendation_reason=None,
        installable=compatible,
        installed=installed,
        installed_size_bytes=(
            1234
            if installed
            else None
        ),
        image_id=(
            "sha256:test"
            if installed
            else None
        ),
        status=status,
        auto_install=False,
    )


def _correlation(
    *,
    physical_id: str = PHYSICAL_ID,
    image: str = IMAGE,
    output: str = (
        "Available devices:\n"
        "Vulkan7: Synthetic GPU\n"
    ),
):
    access = PhysicalDeviceAccessEvidence(
        physical_device_id=physical_id,
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="resolved",
        candidate_device_paths=[
            PATH,
        ],
        container_device_paths=[
            PATH,
        ],
    )

    request = (
        build_isolated_runtime_probe_request(
            access=access,
            runtime_id="llamacpp-vulkan",
            backend="vulkan",
            image=image,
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


def test_ready_pack_and_proven_correlation_authorize(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=_correlation(),
        )
    )

    assert decision.authorized is True
    assert decision.code == "authorized"


def test_incompatible_pack_denied_even_when_installed_and_ready(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(
                compatible=False,
                installed=True,
                status="ready",
            ),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=_correlation(),
        )
    )

    assert decision.authorized is False
    assert decision.code == (
        "pack_incompatible"
    )


def test_not_installed_pack_is_denied(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(
                installed=False,
                status="not_installed",
            ),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=_correlation(),
        )
    )

    assert decision.code == (
        "pack_not_installed"
    )


def test_nonready_pack_is_denied(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(
                installed=True,
                status="updating",
            ),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=_correlation(),
        )
    )

    assert decision.code == (
        "pack_not_ready"
    )


def test_wrong_pack_identity_is_denied(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(
                pack_id="llamacpp-cuda",
            ),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=_correlation(),
        )
    )

    assert decision.code == (
        "pack_identity_mismatch"
    )


def test_wrong_pack_backend_is_denied(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(
                backend="cuda",
            ),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=_correlation(),
        )
    )

    assert decision.code == (
        "pack_backend_mismatch"
    )


def test_missing_correlation_is_denied(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=None,
        )
    )

    assert decision.code == (
        "correlation_missing"
    )


def test_uncorrelated_observation_is_denied(
) -> None:
    correlation = _correlation(
        output="Available devices:\n",
    )

    assert correlation.status == (
        "uncorrelated"
    )

    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=correlation,
        )
    )

    assert decision.code == (
        "correlation_not_proven"
    )


def test_physical_identity_mismatch_is_denied(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(),
            physical_device_ids=[
                "amd-pci-0000:04:00.0",
            ],
            correlation=_correlation(),
        )
    )

    assert decision.code == (
        "correlation_physical_mismatch"
    )


def test_probe_image_must_match_current_pack_image(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(),
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=_correlation(
                image=(
                    "ghcr.io/ggml-org/"
                    "llama.cpp:old-vulkan"
                ),
            ),
        )
    )

    assert decision.code == (
        "correlation_image_mismatch"
    )


def test_multi_gpu_scope_is_denied_before_activation(
) -> None:
    decision = (
        derive_vulkan_activation_decision(
            pack=_pack(),
            physical_device_ids=[
                PHYSICAL_ID,
                "intel-pci-0000:04:00.0",
            ],
            correlation=_correlation(),
        )
    )

    assert decision.code == (
        "invalid_physical_scope"
    )


def test_authorized_decision_preserves_authority_evidence(
) -> None:
    pack = _pack()
    correlation = _correlation()

    decision = (
        derive_vulkan_activation_decision(
            pack=pack,
            physical_device_ids=[
                PHYSICAL_ID,
            ],
            correlation=correlation,
        )
    )

    assert decision.authorized

    assert decision.pack == pack

    assert (
        decision.correlation
        == correlation
    )

    assert decision.physical_device_ids == [
        PHYSICAL_ID,
    ]
