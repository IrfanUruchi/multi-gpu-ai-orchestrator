from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    model_validator,
)

from backend.runtime_binding.physical_runtime_correlation import (
    PhysicalRuntimeCorrelationEvidence,
)
from backend.runtime_packs.models import (
    RuntimePackView,
)


# VULKAN_ACTIVATION_DECISION_V2_4D4D4A3A1
#
# Pure fail-closed activation policy.
#
# This module does NOT:
#
# - inspect hardware
# - inspect Docker
# - run an isolated probe
# - persist correlation evidence
# - build a runtime binding
# - build a container spec
# - execute a container
#
# RuntimePackService remains the source of RuntimePackView.
#
# A later activation service must obtain a FRESH RuntimePackView
# and FRESH correlation evidence, then call this contract.


VulkanActivationCode = Literal[
    "authorized",
    "invalid_physical_scope",
    "pack_identity_mismatch",
    "pack_backend_mismatch",
    "pack_incompatible",
    "pack_not_installed",
    "pack_not_ready",
    "pack_image_missing",
    "correlation_missing",
    "correlation_not_proven",
    "correlation_runtime_mismatch",
    "correlation_backend_mismatch",
    "correlation_physical_mismatch",
    "correlation_image_mismatch",
]


class VulkanActivationDecision(
    BaseModel
):
    authorized: bool

    code: VulkanActivationCode

    reason: str = Field(
        min_length=1,
    )

    runtime_id: str = (
        "llamacpp-vulkan"
    )

    backend: Literal[
        "vulkan"
    ] = "vulkan"

    physical_device_ids: list[str]

    # Preserve the exact authority inputs used to make
    # this decision. This object is intentionally ephemeral.
    pack: RuntimePackView

    correlation: (
        PhysicalRuntimeCorrelationEvidence
        | None
    ) = None

    @model_validator(
        mode="after"
    )
    def validate_decision_contract(
        self,
    ) -> "VulkanActivationDecision":
        if self.authorized:
            if self.code != "authorized":
                raise ValueError(
                    "authorized Vulkan decision must "
                    "use code='authorized'"
                )

            if self.correlation is None:
                raise ValueError(
                    "authorized Vulkan decision requires "
                    "correlation evidence"
                )

            if len(
                self.physical_device_ids
            ) != 1:
                raise ValueError(
                    "authorized Vulkan decision requires "
                    "exactly one physical device"
                )

            return self

        if self.code == "authorized":
            raise ValueError(
                "denied Vulkan decision cannot use "
                "code='authorized'"
            )

        return self


def _deny(
    *,
    code: VulkanActivationCode,
    reason: str,
    physical_device_ids: list[str],
    pack: RuntimePackView,
    correlation: (
        PhysicalRuntimeCorrelationEvidence
        | None
    ),
) -> VulkanActivationDecision:
    return VulkanActivationDecision(
        authorized=False,
        code=code,
        reason=reason,
        physical_device_ids=(
            physical_device_ids
        ),
        pack=pack,
        correlation=correlation,
    )


def derive_vulkan_activation_decision(
    *,
    pack: RuntimePackView,
    physical_device_ids: list[str],
    correlation: (
        PhysicalRuntimeCorrelationEvidence
        | None
    ),
) -> VulkanActivationDecision:
    """
    Decide whether one Vulkan accelerator has enough trusted
    evidence to proceed to the existing A2 managed builder.

    IMPORTANT:

    This function does NOT establish freshness by itself.

    Its caller must supply:

    - a freshly evaluated RuntimePackView
    - correlation produced by the same activation attempt

    A later milestone owns that orchestration.
    """

    normalized_devices: list[str] = []

    for device_id in physical_device_ids:
        value = str(
            device_id
        ).strip()

        if (
            value
            and value
            not in normalized_devices
        ):
            normalized_devices.append(
                value
            )

    # Fail before looking at runtime correlation when the
    # physical execution scope itself is unsupported.
    if len(normalized_devices) != 1:
        return _deny(
            code="invalid_physical_scope",
            reason=(
                "Initial managed Vulkan activation "
                "requires exactly one physical device."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    # Runtime Pack identity is authoritative.
    if (
        pack.pack_id
        != "llamacpp-vulkan"
    ):
        return _deny(
            code="pack_identity_mismatch",
            reason=(
                "Activation requires Runtime Pack "
                "'llamacpp-vulkan'."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    if pack.backend != "vulkan":
        return _deny(
            code="pack_backend_mismatch",
            reason=(
                "The Vulkan Runtime Pack must declare "
                "backend='vulkan'."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    # IMPORTANT:
    #
    # Do not collapse these into:
    #
    #   installed and status == ready
    #
    # Runtime Pack compatibility is an independent authority.
    if not pack.compatible:
        return _deny(
            code="pack_incompatible",
            reason=(
                "The Vulkan Runtime Pack is incompatible "
                "with the detected host."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    if not pack.installed:
        return _deny(
            code="pack_not_installed",
            reason=(
                "The Vulkan Runtime Pack is not installed."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    if pack.status != "ready":
        return _deny(
            code="pack_not_ready",
            reason=(
                "The Vulkan Runtime Pack is not ready."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    pack_image = str(
        pack.image
        or ""
    ).strip()

    if not pack_image:
        return _deny(
            code="pack_image_missing",
            reason=(
                "The Vulkan Runtime Pack has no executable "
                "Docker image."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    # Runtime Pack gates are checked first.
    #
    # Therefore an incompatible/unready host never needs to
    # execute a Vulkan correlation probe merely to discover
    # that activation was impossible anyway.
    if correlation is None:
        return _deny(
            code="correlation_missing",
            reason=(
                "Vulkan activation requires fresh "
                "physical/runtime correlation evidence."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=None,
        )

    if correlation.status != "correlated":
        return _deny(
            code="correlation_not_proven",
            reason=(
                "Physical/runtime Vulkan correlation "
                "was not proven."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    if (
        correlation.runtime_id
        != pack.pack_id
    ):
        return _deny(
            code="correlation_runtime_mismatch",
            reason=(
                "Correlation evidence belongs to a "
                "different runtime."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    if (
        correlation.backend
        != pack.backend
    ):
        return _deny(
            code="correlation_backend_mismatch",
            reason=(
                "Correlation evidence belongs to a "
                "different execution backend."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    if (
        correlation.physical_device_id
        != normalized_devices[0]
    ):
        return _deny(
            code="correlation_physical_mismatch",
            reason=(
                "Correlation evidence identifies a "
                "different physical accelerator."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    probe_image = (
        correlation
        .isolated_probe
        .request
        .image
        .strip()
    )

    if probe_image != pack_image:
        return _deny(
            code="correlation_image_mismatch",
            reason=(
                "Correlation evidence was produced using "
                "a different runtime image."
            ),
            physical_device_ids=(
                normalized_devices
            ),
            pack=pack,
            correlation=correlation,
        )

    return VulkanActivationDecision(
        authorized=True,
        code="authorized",
        reason=(
            "Runtime Pack authority and trusted Vulkan "
            "correlation permit activation."
        ),
        physical_device_ids=(
            normalized_devices
        ),
        pack=pack,
        correlation=correlation,
    )
