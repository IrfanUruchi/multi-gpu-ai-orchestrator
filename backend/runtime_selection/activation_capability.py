from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


# RUNTIME_ACTIVATION_CAPABILITY_V2_5B4A1
#
# Static code-surface capability only.
#
# This contract answers:
#
#   "What activation machinery is currently implemented for
#    this runtime, and can the generic planner-driven
#    RuntimeInstance projection safely reach it today?"
#
# It does NOT answer:
#
# - whether a Runtime Pack is installed
# - whether a Runtime Pack is compatible
# - whether a Runtime Pack is ready
# - whether physical access currently exists
# - whether runtime correlation currently succeeds
# - whether a runtime is selected by B1
# - whether a runtime should be installed
#
# Runtime Packs remain lifecycle/compatibility authority.
# B1 remains production-domain authorization authority.
# LaunchGate/ExecutionBarrier remain execution authority.


RuntimeActivationPath = Literal[
    "legacy_provision",
    "fresh_evidence_reprovision",
    "unsupported",
]


@dataclass(
    frozen=True,
    slots=True,
)
class RuntimeActivationCapability:
    runtime_id: str

    activation_path: RuntimeActivationPath

    # Whether /runtime-instances/{id}/start has a current
    # managed activation route for this runtime.
    managed_start_supported: bool

    # Whether the CURRENT generic planner -> RuntimeInstance
    # projection is already compatible with that managed
    # activation route without runtime-specific reshaping.
    planner_projection_supported: bool

    # Whether every start must obtain fresh ephemeral evidence
    # instead of trusting persisted backend-local identity.
    fresh_evidence_required: bool

    supports_multiple_accelerators: bool

    supports_runtime_fit: bool

    supports_mgai_explicit: bool

    supports_fit_target_mb: bool

    reasons: tuple[
        str,
        ...
    ]

    @property
    def production_activation_ready(
        self,
    ) -> bool:
        """
        Static execution-surface readiness only.

        This MUST NOT be confused with:

        - Runtime Pack readiness
        - host compatibility
        - B1 production authorization
        """

        return (
            self.managed_start_supported
            and self.planner_projection_supported
        )


def derive_runtime_activation_capability(
    runtime_id: str,
) -> RuntimeActivationCapability:
    runtime = str(
        runtime_id
        or ""
    ).strip()

    if runtime == "llamacpp-cuda":
        return RuntimeActivationCapability(
            runtime_id=runtime,
            activation_path=(
                "legacy_provision"
            ),
            managed_start_supported=True,
            planner_projection_supported=True,
            fresh_evidence_required=False,
            supports_multiple_accelerators=True,
            supports_runtime_fit=True,
            supports_mgai_explicit=True,
            supports_fit_target_mb=True,
            reasons=(
                "Frozen CUDA planner projection, runtime "
                "binding, launch gate and lifecycle path "
                "are already production-proven.",
            ),
        )

    if runtime == "llamacpp-cpu":
        return RuntimeActivationCapability(
            runtime_id=runtime,
            activation_path=(
                "legacy_provision"
            ),
            managed_start_supported=True,
            planner_projection_supported=True,
            fresh_evidence_required=False,
            supports_multiple_accelerators=False,
            supports_runtime_fit=True,
            supports_mgai_explicit=False,
            supports_fit_target_mb=False,
            reasons=(
                "Frozen CPU managed-start path is "
                "production-proven and carries no "
                "accelerator binding.",
            ),
        )

    if runtime == "llamacpp-vulkan":
        return RuntimeActivationCapability(
            runtime_id=runtime,
            activation_path=(
                "fresh_evidence_reprovision"
            ),
            managed_start_supported=True,

            # V2.5B4A4 STATIC READINESS BOUNDARY:
            #
            # The managed Vulkan /start path already exists
            # behind fresh-evidence execution gates.
            #
            # B4A2C now projects the supported initial Vulkan
            # geometry without forwarding fit_target_mb:
            #
            #   one physical accelerator
            #   runtime_fit
            #   runtime-neutral scheduler_reserve_mb
            #
            # Host compatibility and fresh evidence remain
            # dynamic activation-time requirements.
            planner_projection_supported=True,

            fresh_evidence_required=True,
            supports_multiple_accelerators=False,
            supports_runtime_fit=True,
            supports_mgai_explicit=True,
            supports_fit_target_mb=False,
            reasons=(
                "Fresh Vulkan activation machinery exists "
                "behind LaunchGate and ExecutionBarrier.",

                "Initial managed Vulkan supports exactly "
                "one physical accelerator.",

                "Initial managed Vulkan requires fresh "
                "physical access, isolated runtime probe, "
                "physical/runtime correlation and immutable "
                "image identity.",

                "The current planner projection preserves "
                "runtime-neutral scheduler reserve without "
                "forwarding fit_target_mb.",

                "Single-device MGAI_EXPLICIT placement "
                "selects one validated physical Vulkan device "
                "without enabling CUDA-style layer geometry.",

                "Vulkan static activation surfaces are "
                "ready; B1 production authorization remains "
                "a separate closed boundary.",
            ),
        )

    return RuntimeActivationCapability(
        runtime_id=runtime,
        activation_path="unsupported",
        managed_start_supported=False,
        planner_projection_supported=False,
        fresh_evidence_required=False,
        supports_multiple_accelerators=False,
        supports_runtime_fit=False,
        supports_mgai_explicit=False,
        supports_fit_target_mb=False,
        reasons=(
            "No currently frozen managed activation path "
            "exists for this runtime.",
        ),
    )
