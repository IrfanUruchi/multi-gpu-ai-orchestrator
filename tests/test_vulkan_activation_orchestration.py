from __future__ import annotations

import subprocess

from backend.runtime_binding.isolated_probe_executor import (
    IsolatedVulkanProbeExecutor,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.vulkan_orchestration import (
    VulkanActivationOrchestrator,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
)
from backend.runtime_packs.models import (
    RuntimePackView,
)


# FRESH_VULKAN_ACTIVATION_ORCHESTRATION_V2_4D4D4A3C1_TESTS


IMAGE = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server-vulkan"
)

IMAGE_ID = (
    "sha256:vulkan-image-a"
)

PHYSICAL = (
    "amd-pci-0000:03:00.0"
)

PATH = (
    "/dev/dri/renderD199"
)


def _pack(
    *,
    compatible: bool = True,
    installed: bool = True,
    status: str = "ready",
    image: str = IMAGE,
    image_id: str | None = IMAGE_ID,
    vendors: list[str] | None = None,
) -> RuntimePackView:
    return RuntimePackView(
        pack_id="llamacpp-vulkan",
        display_name="llama.cpp Vulkan",
        engine="llama.cpp",
        backend="vulkan",
        description="synthetic",
        image=image,
        install_mode="docker_image",
        release_stage="preview",
        supported_model_formats=[
            "gguf",
        ],
        supported_vendors=(
            vendors
            if vendors is not None
            else [
                "nvidia",
                "amd",
                "intel",
            ]
        ),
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
            image_id
            if installed
            else None
        ),
        status=status,
        auto_install=False,
    )


def _resolved(
    *,
    physical_id: str = PHYSICAL,
    vendor: str = "amd",
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id=physical_id,
        vendor=vendor,
        pci_bus_id="0000:03:00.0",
        status="resolved",
        candidate_device_paths=[
            PATH,
        ],
        container_device_paths=[
            PATH,
        ],
    )


def _unavailable(
) -> PhysicalDeviceAccessEvidence:
    return PhysicalDeviceAccessEvidence(
        physical_device_id=PHYSICAL,
        vendor="amd",
        pci_bus_id="0000:03:00.0",
        status="unavailable",
        candidate_device_paths=[],
        container_device_paths=[],
        reason=(
            "No render node."
        ),
    )


def _instance(
) -> RuntimeInstance:
    return RuntimeInstance.model_construct(
        instance_id="inst-a3c1",
        runtime_id="llamacpp-vulkan",
        model_path="/models/test.gguf",
        model_name="test.gguf",
        container_name="mgai-a3c1",
        host_port=8099,
        gpu_devices=[
            PHYSICAL,
        ],
        tensor_split=[
            1.0,
        ],
        context_size=4096,
        fit_target_mb=[],
        placement_authority=(
            RuntimePlacementAuthority.RUNTIME_FIT
        ),
        gpu_layers=None,
        offload_units=None,
        image=None,
        planner_id="synthetic",
    )


class FakePacks:
    def __init__(
        self,
        *packs: RuntimePackView,
    ) -> None:
        self.packs = list(
            packs
        )

        self.calls: list[
            str
        ] = []

        self._index = 0

    def get_pack(
        self,
        pack_id: str,
    ) -> RuntimePackView:
        self.calls.append(
            pack_id
        )

        index = min(
            self._index,
            len(
                self.packs
            )
            - 1,
        )

        self._index += 1

        return self.packs[
            index
        ]


class AccessRecorder:
    def __init__(
        self,
        evidence: PhysicalDeviceAccessEvidence,
    ) -> None:
        self.evidence = evidence

        self.calls: list[
            str
        ] = []

    def __call__(
        self,
        physical_device_id: str,
    ) -> PhysicalDeviceAccessEvidence:
        self.calls.append(
            physical_device_id
        )

        return self.evidence


class FakeRunner:
    def __init__(
        self,
        output: str,
    ) -> None:
        self.output = output

        self.calls: list[
            list[str]
        ] = []

    def __call__(
        self,
        command,
        **kwargs,
    ):
        del kwargs

        command = list(
            command
        )

        self.calls.append(
            command
        )

        if command[
            1:3
        ] == [
            "rm",
            "-f",
        ]:
            return subprocess.CompletedProcess(
                command,
                0,
                "",
                "",
            )

        return subprocess.CompletedProcess(
            command,
            0,
            self.output,
            "",
        )


def _probe(
    runner: FakeRunner,
) -> IsolatedVulkanProbeExecutor:
    return IsolatedVulkanProbeExecutor(
        runner=runner,
        name_factory=lambda: (
            "mgai-probe-a3c1"
        ),
    )


def test_full_fresh_chain_returns_authorized_spec(
    tmp_path,
) -> None:
    packs = FakePacks(
        _pack(),
    )

    access = AccessRecorder(
        _resolved()
    )

    runner = FakeRunner(
        (
            "Available devices:\n"
            "Vulkan7: Synthetic GPU\n"
        )
    )

    result = VulkanActivationOrchestrator(
        access_resolver=access,
        runtime_packs=packs,
        probe_executor=_probe(
            runner
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert result.authorized
    assert result.code == (
        "authorized_spec"
    )

    assert packs.calls == [
        "llamacpp-vulkan",
        "llamacpp-vulkan",
    ]

    assert access.calls == [
        PHYSICAL,
    ]

    assert result.spec is not None

    assert result.spec.image == IMAGE

    assert result.spec.gpu_devices == ()

    assert (
        result.spec.container_device_paths
        == (
            PATH,
        )
    )

    index = (
        result.spec.command.index(
            "--device"
        )
    )

    assert (
        result.spec.command[
            index + 1
        ]
        == "Vulkan7"
    )


def test_incompatible_pack_stops_before_access_and_probe(
    tmp_path,
) -> None:
    packs = FakePacks(
        _pack(
            compatible=False,
            installed=True,
            status="ready",
        ),
    )

    access = AccessRecorder(
        _resolved()
    )

    runner = FakeRunner(
        "SHOULD NOT RUN"
    )

    result = VulkanActivationOrchestrator(
        access_resolver=access,
        runtime_packs=packs,
        probe_executor=_probe(
            runner
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert not result.authorized
    assert result.code == "pack_denied"

    assert access.calls == []
    assert runner.calls == []


def test_not_installed_pack_stops_before_access_and_probe(
    tmp_path,
) -> None:
    packs = FakePacks(
        _pack(
            installed=False,
            status="not_installed",
        ),
    )

    access = AccessRecorder(
        _resolved()
    )

    runner = FakeRunner(
        "SHOULD NOT RUN"
    )

    result = VulkanActivationOrchestrator(
        access_resolver=access,
        runtime_packs=packs,
        probe_executor=_probe(
            runner
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert result.code == "pack_denied"
    assert access.calls == []
    assert runner.calls == []


def test_ready_pack_requires_immutable_image_identity(
    tmp_path,
) -> None:
    packs = FakePacks(
        _pack(
            image_id=None,
        ),
    )

    access = AccessRecorder(
        _resolved()
    )

    runner = FakeRunner(
        "SHOULD NOT RUN"
    )

    result = VulkanActivationOrchestrator(
        access_resolver=access,
        runtime_packs=packs,
        probe_executor=_probe(
            runner
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert result.code == (
        "pack_image_identity_missing"
    )

    assert access.calls == []
    assert runner.calls == []


def test_unresolved_physical_access_stops_before_probe(
    tmp_path,
) -> None:
    access = AccessRecorder(
        _unavailable()
    )

    runner = FakeRunner(
        "SHOULD NOT RUN"
    )

    result = VulkanActivationOrchestrator(
        access_resolver=access,
        runtime_packs=FakePacks(
            _pack(),
        ),
        probe_executor=_probe(
            runner
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert result.code == (
        "physical_access_unresolved"
    )

    assert access.calls == [
        PHYSICAL,
    ]

    assert runner.calls == []


def test_physical_access_identity_must_match_request(
    tmp_path,
) -> None:
    access = AccessRecorder(
        _resolved(
            physical_id=(
                "amd-pci-0000:04:00.0"
            )
        )
    )

    runner = FakeRunner(
        "SHOULD NOT RUN"
    )

    result = VulkanActivationOrchestrator(
        access_resolver=access,
        runtime_packs=FakePacks(
            _pack(),
        ),
        probe_executor=_probe(
            runner
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert result.code == (
        "physical_access_mismatch"
    )

    assert runner.calls == []


def test_physical_vendor_must_be_supported_by_pack(
    tmp_path,
) -> None:
    access = AccessRecorder(
        _resolved(
            vendor="amd",
        )
    )

    runner = FakeRunner(
        "SHOULD NOT RUN"
    )

    result = VulkanActivationOrchestrator(
        access_resolver=access,
        runtime_packs=FakePacks(
            _pack(
                vendors=[
                    "intel",
                ],
            ),
        ),
        probe_executor=_probe(
            runner
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert result.code == (
        "physical_vendor_unsupported"
    )

    assert runner.calls == []


def test_zero_runtime_devices_cannot_authorize_spec(
    tmp_path,
) -> None:
    result = VulkanActivationOrchestrator(
        access_resolver=AccessRecorder(
            _resolved()
        ),
        runtime_packs=FakePacks(
            _pack(),
        ),
        probe_executor=_probe(
            FakeRunner(
                "Available devices:\n"
            )
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert not result.authorized
    assert result.code == (
        "correlation_denied"
    )

    assert result.spec is None


def test_multiple_runtime_devices_cannot_authorize_spec(
    tmp_path,
) -> None:
    result = VulkanActivationOrchestrator(
        access_resolver=AccessRecorder(
            _resolved()
        ),
        runtime_packs=FakePacks(
            _pack(),
        ),
        probe_executor=_probe(
            FakeRunner(
                (
                    "Available devices:\n"
                    "Vulkan0: GPU A\n"
                    "Vulkan1: GPU B\n"
                )
            )
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert not result.authorized
    assert result.code == (
        "correlation_denied"
    )

    assert result.spec is None


def test_runtime_pack_image_id_drift_during_probe_denies(
    tmp_path,
) -> None:
    before = _pack(
        image_id="sha256:image-a",
    )

    after = _pack(
        image_id="sha256:image-b",
    )

    result = VulkanActivationOrchestrator(
        access_resolver=AccessRecorder(
            _resolved()
        ),
        runtime_packs=FakePacks(
            before,
            after,
        ),
        probe_executor=_probe(
            FakeRunner(
                (
                    "Available devices:\n"
                    "Vulkan7: GPU\n"
                )
            )
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert not result.authorized

    assert result.code == (
        "runtime_pack_changed_during_probe"
    )

    assert result.spec is None


def test_current_runtime_pack_image_is_used_for_probe_and_spec(
    tmp_path,
) -> None:
    custom_image = (
        "example.invalid/"
        "llama-vulkan:trusted"
    )

    packs = FakePacks(
        _pack(
            image=custom_image,
            image_id=(
                "sha256:custom"
            ),
        ),
    )

    runner = FakeRunner(
        (
            "Available devices:\n"
            "Vulkan42: GPU\n"
        )
    )

    result = VulkanActivationOrchestrator(
        access_resolver=AccessRecorder(
            _resolved()
        ),
        runtime_packs=packs,
        probe_executor=_probe(
            runner
        ),
    ).prepare(
        instance=_instance(),
        host_models_directory=str(
            tmp_path
        ),
    )

    assert result.authorized
    assert result.spec is not None

    probe_command = runner.calls[
        0
    ]

    assert custom_image in (
        probe_command
    )

    assert result.spec.image == (
        custom_image
    )

    index = (
        result.spec.command.index(
            "--device"
        )
    )

    assert (
        result.spec.command[
            index + 1
        ]
        == "Vulkan42"
    )
