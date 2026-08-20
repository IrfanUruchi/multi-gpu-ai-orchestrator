from __future__ import annotations

from collections.abc import (
    Callable,
)
from dataclasses import dataclass
from typing import Literal

from backend.runtime_binding.isolated_probe import (
    IsolatedRuntimeProbeObservation,
    build_isolated_runtime_probe_request,
)
from backend.runtime_binding.isolated_probe_executor import (
    IsolatedVulkanProbeExecutor,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.physical_runtime_correlation import (
    PhysicalRuntimeCorrelationEvidence,
    derive_physical_runtime_correlation,
)
from backend.runtime_binding.vulkan_activation import (
    VulkanActivationDecision,
    derive_vulkan_activation_decision,
)
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
)
from backend.runtime_instances.llamacpp import (
    build_llamacpp_container_spec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
)
from backend.runtime_packs.models import (
    RuntimePackView,
)
from backend.runtime_packs.service import (
    RuntimePackService,
)


# FRESH_VULKAN_ACTIVATION_ORCHESTRATION_V2_4D4D4A3C1
#
# This is an assembly boundary, not an execution boundary.
#
# It obtains fresh authority/evidence and produces an
# authorized ManagedContainerSpec.
#
# It NEVER executes that final inference spec.


AccessResolver = Callable[
    [str],
    PhysicalDeviceAccessEvidence,
]


VulkanPreparationCode = Literal[
    "authorized_spec",
    "pack_denied",
    "pack_image_identity_missing",
    "physical_access_unresolved",
    "physical_access_mismatch",
    "physical_vendor_unsupported",
    "runtime_pack_changed_during_probe",
    "correlation_denied",
]


@dataclass(
    frozen=True,
    slots=True,
)
class VulkanActivationPreparation:
    authorized: bool
    code: VulkanPreparationCode
    reason: str

    physical_device_ids: tuple[
        str,
        ...
    ]

    pack_before: RuntimePackView

    pack_after: (
        RuntimePackView
        | None
    ) = None

    physical_access: (
        PhysicalDeviceAccessEvidence
        | None
    ) = None

    probe: (
        IsolatedRuntimeProbeObservation
        | None
    ) = None

    correlation: (
        PhysicalRuntimeCorrelationEvidence
        | None
    ) = None

    decision: (
        VulkanActivationDecision
        | None
    ) = None

    spec: (
        ManagedContainerSpec
        | None
    ) = None


class VulkanActivationOrchestrator:
    def __init__(
        self,
        *,
        access_resolver: AccessResolver,
        runtime_packs: (
            RuntimePackService
            | None
        ) = None,
        probe_executor: (
            IsolatedVulkanProbeExecutor
            | None
        ) = None,
    ) -> None:
        self._access_resolver = (
            access_resolver
        )

        self._runtime_packs = (
            runtime_packs
            or RuntimePackService()
        )

        self._probe_executor = (
            probe_executor
            or IsolatedVulkanProbeExecutor()
        )

    def prepare(
        self,
        *,
        instance: RuntimeInstance,
        host_models_directory: str,
        container_model_path: (
            str
            | None
        ) = None,
        context_size: (
            int
            | None
        ) = None,
        parallel: int = 1,
    ) -> VulkanActivationPreparation:
        if (
            instance.runtime_id
            != "llamacpp-vulkan"
        ):
            raise ValueError(
                "A3C1 Vulkan orchestration requires "
                "runtime_id='llamacpp-vulkan'."
            )

        requested_devices = list(
            instance.gpu_devices
        )

        # Fresh authority read #1.
        pack_before = (
            self._runtime_packs.get_pack(
                "llamacpp-vulkan"
            )
        )

        # Run the pure A3A1 contract WITHOUT correlation.
        #
        # The only acceptable pre-probe denial is
        # correlation_missing: it means all pack/scope
        # prerequisites are satisfied and a probe is now
        # justified.
        pre_decision = (
            derive_vulkan_activation_decision(
                pack=pack_before,
                physical_device_ids=(
                    requested_devices
                ),
                correlation=None,
            )
        )

        if (
            pre_decision.code
            != "correlation_missing"
        ):
            return VulkanActivationPreparation(
                authorized=False,
                code="pack_denied",
                reason=pre_decision.reason,
                physical_device_ids=tuple(
                    pre_decision
                    .physical_device_ids
                ),
                pack_before=pack_before,
                decision=pre_decision,
            )

        physical_device_ids = tuple(
            pre_decision
            .physical_device_ids
        )

        assert (
            len(
                physical_device_ids
            )
            == 1
        )

        pack_image = str(
            pack_before.image
            or ""
        ).strip()

        pack_image_id = str(
            pack_before.image_id
            or ""
        ).strip()

        # Installed Docker images should expose immutable
        # Docker image identity. We need it to detect a pack
        # update/re-tag while the isolated probe is running.
        if not pack_image_id:
            return VulkanActivationPreparation(
                authorized=False,
                code=(
                    "pack_image_identity_missing"
                ),
                reason=(
                    "Ready Vulkan Runtime Pack has no "
                    "Docker image identity."
                ),
                physical_device_ids=(
                    physical_device_ids
                ),
                pack_before=pack_before,
                decision=pre_decision,
            )

        physical_device_id = (
            physical_device_ids[0]
        )

        # Fresh physical-access evidence.
        #
        # No render node or runtime-local identity is read
        # from RuntimeInstance persistence.
        access = self._access_resolver(
            physical_device_id
        )

        if (
            access.physical_device_id
            != physical_device_id
        ):
            return VulkanActivationPreparation(
                authorized=False,
                code="physical_access_mismatch",
                reason=(
                    "Fresh physical access evidence "
                    "belongs to another accelerator."
                ),
                physical_device_ids=(
                    physical_device_ids
                ),
                pack_before=pack_before,
                physical_access=access,
                decision=pre_decision,
            )

        if access.status != "resolved":
            return VulkanActivationPreparation(
                authorized=False,
                code=(
                    "physical_access_unresolved"
                ),
                reason=(
                    access.reason
                    or (
                        "Physical Vulkan access "
                        "could not be resolved."
                    )
                ),
                physical_device_ids=(
                    physical_device_ids
                ),
                pack_before=pack_before,
                physical_access=access,
                decision=pre_decision,
            )

        if (
            access.vendor
            not in (
                pack_before
                .supported_vendors
            )
        ):
            return VulkanActivationPreparation(
                authorized=False,
                code=(
                    "physical_vendor_unsupported"
                ),
                reason=(
                    "Selected physical accelerator "
                    "vendor is not supported by the "
                    "current Vulkan Runtime Pack."
                ),
                physical_device_ids=(
                    physical_device_ids
                ),
                pack_before=pack_before,
                physical_access=access,
                decision=pre_decision,
            )

        # Build B2 request using the exact current
        # Runtime Pack image.
        probe_request = (
            build_isolated_runtime_probe_request(
                access=access,
                runtime_id=(
                    pack_before.pack_id
                ),
                backend=(
                    pack_before.backend
                ),
                image=pack_image,
            )
        )

        # A3B1 is the ONLY Docker operation in A3C1.
        probe = (
            self._probe_executor.execute(
                request=probe_request,
            )
        )

        correlation = (
            derive_physical_runtime_correlation(
                access=access,
                observation=probe,
            )
        )

        # Fresh authority read #2.
        #
        # Detect updates/removals/re-tags occurring while
        # the isolated device probe was running.
        pack_after = (
            self._runtime_packs.get_pack(
                "llamacpp-vulkan"
            )
        )

        after_image = str(
            pack_after.image
            or ""
        ).strip()

        after_image_id = str(
            pack_after.image_id
            or ""
        ).strip()

        if (
            after_image
            != pack_image
            or after_image_id
            != pack_image_id
        ):
            return VulkanActivationPreparation(
                authorized=False,
                code=(
                    "runtime_pack_changed_during_probe"
                ),
                reason=(
                    "Vulkan Runtime Pack image identity "
                    "changed during isolated probing."
                ),
                physical_device_ids=(
                    physical_device_ids
                ),
                pack_before=pack_before,
                pack_after=pack_after,
                physical_access=access,
                probe=probe,
                correlation=correlation,
            )

        # A3A1 runs again against the fresh post-probe pack.
        decision = (
            derive_vulkan_activation_decision(
                pack=pack_after,
                physical_device_ids=list(
                    physical_device_ids
                ),
                correlation=correlation,
            )
        )

        if not decision.authorized:
            return VulkanActivationPreparation(
                authorized=False,
                code="correlation_denied",
                reason=decision.reason,
                physical_device_ids=(
                    physical_device_ids
                ),
                pack_before=pack_before,
                pack_after=pack_after,
                physical_access=access,
                probe=probe,
                correlation=correlation,
                decision=decision,
            )

        assert (
            decision.correlation
            is not None
        )

        # Runtime Pack image remains authoritative.
        #
        # Use a temporary in-memory copy only.
        # Do NOT persist correlation/access identity into
        # RuntimeInstance.
        trusted_instance = (
            instance.model_copy(
                update={
                    "image": after_image,
                }
            )
        )

        spec = build_llamacpp_container_spec(
            trusted_instance,
            host_models_directory=(
                host_models_directory
            ),
            container_model_path=(
                container_model_path
            ),
            context_size=context_size,
            parallel=parallel,
            vulkan_correlation=(
                decision.correlation
            ),
        )

        # Final assembly invariants.
        #
        # These are intentionally redundant with A1/A2.
        # The orchestration boundary must never weaken them.
        if spec.image != after_image:
            raise RuntimeError(
                "Managed Vulkan spec changed Runtime Pack "
                "image authority."
            )

        if spec.gpu_devices:
            raise RuntimeError(
                "Managed Vulkan spec unexpectedly created "
                "a Docker NVIDIA GPU request."
            )

        if (
            spec.container_device_paths
            != tuple(
                access.container_device_paths
            )
        ):
            raise RuntimeError(
                "Managed Vulkan spec changed physical "
                "device-path authority."
            )

        runtime_name = str(
            correlation.runtime_device_name
            or ""
        )

        try:
            device_index = (
                spec.command.index(
                    "--device"
                )
            )
        except ValueError as error:
            raise RuntimeError(
                "Managed Vulkan spec omitted runtime-local "
                "device selection."
            ) from error

        if (
            spec.command[
                device_index + 1
            ]
            != runtime_name
        ):
            raise RuntimeError(
                "Managed Vulkan spec changed runtime-local "
                "device authority."
            )

        return VulkanActivationPreparation(
            authorized=True,
            code="authorized_spec",
            reason=(
                "Fresh Runtime Pack, physical access, "
                "isolated runtime evidence, correlation, "
                "and managed-spec authority all agree."
            ),
            physical_device_ids=(
                physical_device_ids
            ),
            pack_before=pack_before,
            pack_after=pack_after,
            physical_access=access,
            probe=probe,
            correlation=correlation,
            decision=decision,
            spec=spec,
        )
