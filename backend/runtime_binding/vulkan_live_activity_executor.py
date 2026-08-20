from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

from backend.runtime_binding.amd_vulkan_activity import (
    derive_amd_vulkan_physical_activity_evidence,
)
from backend.runtime_binding.drm_fdinfo_activity import (
    DrmProcessActivityWindow,
    DrmProcessFdinfoSnapshot,
    derive_drm_process_activity_window,
    read_process_drm_fdinfo,
)
from backend.runtime_binding.physical_access import (
    PhysicalDeviceAccessEvidence,
)
from backend.runtime_binding.vulkan_activity_evidence import (
    VulkanMultiDevicePhysicalActivityEvidence,
    derive_vulkan_multi_device_physical_activity_evidence,
)
from backend.runtime_binding.vulkan_execution_evidence import (
    VulkanMultiDeviceExecutionObservation,
    VulkanMultiDeviceExecutionRequest,
)
from backend.runtime_binding.vulkan_execution_executor import (
    HealthProbe,
    InferenceProbe,
    VulkanExecutionLifecycleExecutor,
    _verify_started_container,
    minimal_vulkan_inference,
    wait_for_vulkan_inference_health,
)
from backend.runtime_instances.docker import (
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)


# VULKAN_LIVE_ACTIVITY_EXECUTOR_V2_5C2D2B3
#
# Wrap frozen C2D2A inference with DRM fdinfo sampling.
#
# C2D2B3 does NOT:
#
# - modify C2D2A
# - map physical GPUs to VulkanN
# - unlock production multi-GPU Vulkan


SnapshotReader = Callable[
    ...,
    DrmProcessFdinfoSnapshot,
]


class VulkanLiveActivityError(
    RuntimeError
):
    pass


@dataclass(
    frozen=True,
)
class VulkanLiveActivityExecutionResult:
    lifecycle_observation: (
        VulkanMultiDeviceExecutionObservation
    )

    host_pid: int

    drm_activity_window: (
        DrmProcessActivityWindow
    )

    physical_activity: (
        VulkanMultiDevicePhysicalActivityEvidence
    )


def _extract_container_host_pid(
    inspection,
) -> int:
    raw = inspection.raw

    if not isinstance(
        raw,
        dict,
    ):
        raise VulkanLiveActivityError(
            "B3 Docker inspection omitted raw "
            "container evidence."
        )

    state = raw.get(
        "State"
    )

    if not isinstance(
        state,
        dict,
    ):
        raise VulkanLiveActivityError(
            "B3 Docker inspection omitted "
            "raw State evidence."
        )

    pid = state.get(
        "Pid"
    )

    if (
        not isinstance(
            pid,
            int,
        )
        or isinstance(
            pid,
            bool,
        )
        or pid <= 0
    ):
        raise VulkanLiveActivityError(
            "B3 running container has no "
            "authoritative positive host PID."
        )

    return pid


def _validate_amd_physical_domain(
    *,
    request: VulkanMultiDeviceExecutionRequest,
    physical_access: list[
        PhysicalDeviceAccessEvidence
    ],
) -> tuple[
    PhysicalDeviceAccessEvidence,
    ...,
]:
    selected_ids = list(
        request.physical_device_ids
    )

    selected_paths = list(
        request.container_device_paths
    )

    expected_path_by_id = dict(
        zip(
            selected_ids,
            selected_paths,
            strict=True,
        )
    )

    if len(
        physical_access
    ) != len(
        selected_ids
    ):
        raise ValueError(
            "B3 requires exactly one physical access "
            "record for every selected device."
        )

    access_by_id: dict[
        str,
        PhysicalDeviceAccessEvidence,
    ] = {}

    for access in physical_access:
        physical_id = (
            access.physical_device_id
        )

        if physical_id in access_by_id:
            raise ValueError(
                "B3 physical access contains a "
                "duplicate physical device."
            )

        if physical_id not in expected_path_by_id:
            raise ValueError(
                "B3 physical access contains an "
                "unselected physical device."
            )

        if access.vendor != "amd":
            raise ValueError(
                "B3 AMD live activity integration "
                "currently requires an all-AMD "
                "selected physical domain."
            )

        if access.status != "resolved":
            raise ValueError(
                "B3 requires resolved physical "
                "device access evidence."
            )

        if access.pci_bus_id is None:
            raise ValueError(
                "B3 requires authoritative PCI "
                "identity for every AMD device."
            )

        expected_path = (
            expected_path_by_id[
                physical_id
            ]
        )

        if (
            access.container_device_paths
            != [
                expected_path
            ]
        ):
            raise ValueError(
                "B3 physical access changed the "
                "selected physical/render-path binding."
            )

        access_by_id[
            physical_id
        ] = access

    return tuple(
        access_by_id[
            physical_id
        ]
        for physical_id
        in selected_ids
    )


class VulkanLiveActivityExecutor:
    def __init__(
        self,
        *,
        docker_manager: (
            RuntimeInstanceDockerManager
            | None
        ) = None,
        health_probe: (
            HealthProbe
            | None
        ) = None,
        inference_probe: (
            InferenceProbe
            | None
        ) = None,
        snapshot_reader: (
            SnapshotReader
            | None
        ) = None,
    ) -> None:
        self.docker_manager = (
            docker_manager
            or RuntimeInstanceDockerManager()
        )

        self.health_probe = (
            health_probe
            or wait_for_vulkan_inference_health
        )

        self.inference_probe = (
            inference_probe
            or minimal_vulkan_inference
        )

        self.snapshot_reader = (
            snapshot_reader
            or read_process_drm_fdinfo
        )

    def execute(
        self,
        *,
        request: VulkanMultiDeviceExecutionRequest,
        spec: ManagedContainerSpec,
        physical_access: list[
            PhysicalDeviceAccessEvidence
        ],
        window_id: str,
    ) -> VulkanLiveActivityExecutionResult:
        window_id = (
            window_id.strip()
        )

        if not window_id:
            raise ValueError(
                "B3 live activity requires a "
                "non-empty inference window ID."
            )

        ordered_access = (
            _validate_amd_physical_domain(
                request=request,
                physical_access=physical_access,
            )
        )

        captured_pid: int | None = None

        before_snapshot: (
            DrmProcessFdinfoSnapshot
            | None
        ) = None

        after_snapshot: (
            DrmProcessFdinfoSnapshot
            | None
        ) = None

        def instrumented_inference_probe(
            *,
            host_port: int,
        ):
            nonlocal captured_pid
            nonlocal before_snapshot
            nonlocal after_snapshot

            # Re-inspect at the exact inference boundary.
            #
            # C2D2A already verified the container after startup.
            # B3 performs another verification so the PID and
            # fdinfo samples belong to the same still-authorized
            # running container geometry.
            inspection = (
                self.docker_manager
                .inspect_container(
                    spec.container_name
                )
            )

            _verify_started_container(
                request=request,
                spec=spec,
                inspection=inspection,
            )

            captured_pid = (
                _extract_container_host_pid(
                    inspection
                )
            )

            before_snapshot = (
                self.snapshot_reader(
                    pid=captured_pid
                )
            )

            inference = (
                self.inference_probe(
                    host_port=host_port
                )
            )

            after_snapshot = (
                self.snapshot_reader(
                    pid=captured_pid
                )
            )

            return inference

        lifecycle = (
            VulkanExecutionLifecycleExecutor(
                docker_manager=(
                    self.docker_manager
                ),
                health_probe=(
                    self.health_probe
                ),
                inference_probe=(
                    instrumented_inference_probe
                ),
            )
            .execute(
                request=request,
                spec=spec,
            )
        )

        # Successful C2D2A execution necessarily means its
        # inference probe returned valid generated content.
        # Therefore all three captures must exist here.
        if (
            captured_pid is None
            or before_snapshot is None
            or after_snapshot is None
        ):
            raise VulkanLiveActivityError(
                "B3 lifecycle succeeded without "
                "a complete fdinfo inference window."
            )

        drm_window = (
            derive_drm_process_activity_window(
                before=before_snapshot,
                after=after_snapshot,
            )
        )

        device_evidence = [
            derive_amd_vulkan_physical_activity_evidence(
                access=access,
                window=drm_window,
                window_id=window_id,
            )
            for access in ordered_access
        ]

        physical_activity = (
            derive_vulkan_multi_device_physical_activity_evidence(
                request=request,
                window_id=window_id,
                device_evidence=device_evidence,
            )
        )

        return VulkanLiveActivityExecutionResult(
            lifecycle_observation=(
                lifecycle
            ),
            host_pid=captured_pid,
            drm_activity_window=(
                drm_window
            ),
            physical_activity=(
                physical_activity
            ),
        )
