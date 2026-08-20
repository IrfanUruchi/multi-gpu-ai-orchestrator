from __future__ import annotations

import re

from dataclasses import dataclass
from pathlib import Path


# DRM_FDINFO_ACTIVITY_READER_V2_5C2D2B2
#
# Provider-neutral Linux DRM-client activity reader.
#
# This module does NOT:
#
# - execute inference
# - execute Docker
# - choose a GPU
# - infer Vulkan runtime ordinals
# - map physical devices to VulkanN
# - use global device utilization as execution proof
#
# It reads Linux /proc/<pid>/fdinfo and preserves DRM-client
# engine counters for later inference-window delta evaluation.
#
# Vendor-specific proof policy is layered above this reader.


_PCI_ADDRESS = re.compile(
    r"^[0-9a-fA-F]{4}:"
    r"[0-9a-fA-F]{2}:"
    r"[0-9a-fA-F]{2}\."
    r"[0-7]$"
)


# drm-engine-capacity-<keystr> is a distinct standard key.
# It must never be parsed as a busy-time counter.
_ENGINE_KEY = re.compile(
    r"^drm-engine-(?!capacity-)(.+)$"
)


_ENGINE_VALUE = re.compile(
    r"^([0-9]+)\s+ns$"
)


@dataclass(
    frozen=True,
)
class DrmClientEngineUsage:
    driver: str
    pci_bus_id: str
    client_id: int

    # Sorted tuples keep the observation immutable and make
    # duplicate-client merging deterministic.
    engine_busy_ns: tuple[
        tuple[
            str,
            int,
        ],
        ...,
    ]

    def engine_map(
        self,
    ) -> dict[
        str,
        int,
    ]:
        return dict(
            self.engine_busy_ns
        )


@dataclass(
    frozen=True,
)
class DrmProcessFdinfoSnapshot:
    pid: int

    clients: tuple[
        DrmClientEngineUsage,
        ...,
    ]

    # Any read/parse error makes later proof fail closed.
    read_errors: tuple[
        str,
        ...,
    ] = ()


def parse_drm_fdinfo(
    text: str,
) -> DrmClientEngineUsage | None:
    fields: dict[
        str,
        str,
    ] = {}

    engines: dict[
        str,
        int,
    ] = {}

    for raw_line in text.splitlines():
        key, separator, value = (
            raw_line.partition(":")
        )

        if not separator:
            continue

        key = key.strip()
        value = value.strip()

        if not key:
            continue

        match = _ENGINE_KEY.fullmatch(
            key
        )

        if match is not None:
            engine_name = (
                match.group(1)
                .strip()
            )

            if not engine_name:
                raise ValueError(
                    "DRM fdinfo contains an empty "
                    "engine identifier"
                )

            value_match = (
                _ENGINE_VALUE.fullmatch(
                    value
                )
            )

            if value_match is None:
                raise ValueError(
                    "DRM engine busy counter must "
                    "use an unsigned integer in ns"
                )

            engines[
                engine_name
            ] = int(
                value_match.group(1)
            )

            continue

        fields[key] = value

    # Most /proc/<pid>/fdinfo entries are not DRM clients.
    if "drm-driver" not in fields:
        return None

    driver = (
        fields["drm-driver"]
        .strip()
        .lower()
    )

    if not driver:
        raise ValueError(
            "DRM fdinfo contains an empty driver"
        )

    # C2D2B2 physical GPU proof is PCI anchored.
    #
    # Non-PCI DRM clients are simply not eligible for this
    # evidence path.
    raw_pdev = fields.get(
        "drm-pdev"
    )

    if raw_pdev is None:
        return None

    pci_bus_id = (
        raw_pdev
        .strip()
        .lower()
    )

    if not _PCI_ADDRESS.fullmatch(
        pci_bus_id
    ):
        raise ValueError(
            "DRM fdinfo pci identity is not "
            "canonical dddd:bb:ss.f"
        )

    raw_client_id = fields.get(
        "drm-client-id"
    )

    if raw_client_id is None:
        return None

    raw_client_id = (
        raw_client_id.strip()
    )

    if not raw_client_id.isdigit():
        raise ValueError(
            "DRM fdinfo client ID must be "
            "an unsigned integer"
        )

    return DrmClientEngineUsage(
        driver=driver,
        pci_bus_id=pci_bus_id,
        client_id=int(
            raw_client_id
        ),
        engine_busy_ns=tuple(
            sorted(
                engines.items()
            )
        ),
    )


def _merge_client_usage(
    first: DrmClientEngineUsage,
    second: DrmClientEngineUsage,
) -> DrmClientEngineUsage:
    if (
        first.driver
        != second.driver
        or first.pci_bus_id
        != second.pci_bus_id
        or first.client_id
        != second.client_id
    ):
        raise ValueError(
            "cannot merge different DRM clients"
        )

    merged = first.engine_map()

    for engine, value in (
        second.engine_busy_ns
    ):
        previous = merged.get(
            engine
        )

        if (
            previous is None
            or value > previous
        ):
            merged[
                engine
            ] = value

    return DrmClientEngineUsage(
        driver=first.driver,
        pci_bus_id=(
            first.pci_bus_id
        ),
        client_id=(
            first.client_id
        ),
        engine_busy_ns=tuple(
            sorted(
                merged.items()
            )
        ),
    )


def read_process_drm_fdinfo(
    *,
    pid: int,
    proc_root: Path = Path(
        "/proc"
    ),
) -> DrmProcessFdinfoSnapshot:
    pid = int(
        pid
    )

    if pid <= 0:
        raise ValueError(
            "DRM fdinfo observation requires "
            "a positive host PID"
        )

    fdinfo_root = (
        proc_root
        / str(pid)
        / "fdinfo"
    )

    if not fdinfo_root.is_dir():
        return DrmProcessFdinfoSnapshot(
            pid=pid,
            clients=(),
            read_errors=(
                "Process fdinfo directory is unavailable.",
            ),
        )

    clients: dict[
        tuple[
            str,
            str,
            int,
        ],
        DrmClientEngineUsage,
    ] = {}

    errors: list[
        str
    ] = []

    try:
        entries = sorted(
            fdinfo_root.iterdir(),
            key=lambda path: (
                path.name
            ),
        )

    except OSError as error:
        return DrmProcessFdinfoSnapshot(
            pid=pid,
            clients=(),
            read_errors=(
                "Unable to enumerate process fdinfo: "
                + str(error),
            ),
        )

    for entry in entries:
        if not entry.is_file():
            continue

        try:
            text = entry.read_text(
                encoding="utf-8",
                errors="replace",
            )

        except OSError as error:
            errors.append(
                f"{entry.name}: {error}"
            )
            continue

        try:
            usage = parse_drm_fdinfo(
                text
            )

        except ValueError as error:
            errors.append(
                f"{entry.name}: {error}"
            )
            continue

        if usage is None:
            continue

        key = (
            usage.driver,
            usage.pci_bus_id,
            usage.client_id,
        )

        previous = clients.get(
            key
        )

        if previous is None:
            clients[
                key
            ] = usage

        else:
            clients[
                key
            ] = (
                _merge_client_usage(
                    previous,
                    usage,
                )
            )

    return DrmProcessFdinfoSnapshot(
        pid=pid,
        clients=tuple(
            clients[
                key
            ]
            for key in sorted(
                clients
            )
        ),
        read_errors=tuple(
            errors
        ),
    )


@dataclass(
    frozen=True,
)
class DrmPhysicalDeviceActivityDelta:
    driver: str
    pci_bus_id: str

    # Only client IDs present in BOTH snapshots are comparable.
    matched_client_ids: tuple[
        int,
        ...,
    ]

    # Aggregated positive deltas by engine name.
    engine_busy_delta_ns: tuple[
        tuple[
            str,
            int,
        ],
        ...,
    ]

    # Counter regressions are device-local proof failures.
    errors: tuple[
        str,
        ...,
    ] = ()

    @property
    def total_busy_delta_ns(
        self,
    ) -> int:
        return sum(
            value
            for _, value
            in self.engine_busy_delta_ns
        )

    @property
    def active(
        self,
    ) -> bool:
        return (
            not self.errors
            and self.total_busy_delta_ns > 0
        )


@dataclass(
    frozen=True,
)
class DrmProcessActivityWindow:
    pid: int

    devices: tuple[
        DrmPhysicalDeviceActivityDelta,
        ...,
    ]

    # Snapshot-level errors are global because an unreadable
    # fdinfo entry could contain a relevant DRM client.
    errors: tuple[
        str,
        ...,
    ] = ()

    @property
    def valid(
        self,
    ) -> bool:
        return not self.errors

    def device(
        self,
        *,
        driver: str,
        pci_bus_id: str,
    ) -> DrmPhysicalDeviceActivityDelta | None:
        driver = (
            driver
            .strip()
            .lower()
        )

        pci_bus_id = (
            pci_bus_id
            .strip()
            .lower()
        )

        for value in self.devices:
            if (
                value.driver == driver
                and value.pci_bus_id == pci_bus_id
            ):
                return value

        return None


def derive_drm_process_activity_window(
    *,
    before: DrmProcessFdinfoSnapshot,
    after: DrmProcessFdinfoSnapshot,
) -> DrmProcessActivityWindow:
    if before.pid != after.pid:
        raise ValueError(
            "DRM activity window requires the same "
            "host PID before and after inference"
        )

    snapshot_errors = tuple(
        [
            "before: " + value
            for value in before.read_errors
        ]
        + [
            "after: " + value
            for value in after.read_errors
        ]
    )

    if snapshot_errors:
        return DrmProcessActivityWindow(
            pid=before.pid,
            devices=(),
            errors=snapshot_errors,
        )

    before_clients = {
        (
            client.driver,
            client.pci_bus_id,
            client.client_id,
        ): client
        for client in before.clients
    }

    after_clients = {
        (
            client.driver,
            client.pci_bus_id,
            client.client_id,
        ): client
        for client in after.clients
    }

    common_keys = sorted(
        set(before_clients)
        & set(after_clients)
    )

    matched_clients: dict[
        tuple[
            str,
            str,
        ],
        set[int],
    ] = {}

    engine_deltas: dict[
        tuple[
            str,
            str,
        ],
        dict[
            str,
            int,
        ],
    ] = {}

    device_errors: dict[
        tuple[
            str,
            str,
        ],
        list[str],
    ] = {}

    for key in common_keys:
        driver, pci_bus_id, client_id = key

        device_key = (
            driver,
            pci_bus_id,
        )

        matched_clients.setdefault(
            device_key,
            set(),
        ).add(
            client_id
        )

        before_engines = (
            before_clients[
                key
            ].engine_map()
        )

        after_engines = (
            after_clients[
                key
            ].engine_map()
        )

        shared_engines = sorted(
            set(before_engines)
            & set(after_engines)
        )

        for engine in shared_engines:
            before_value = (
                before_engines[
                    engine
                ]
            )

            after_value = (
                after_engines[
                    engine
                ]
            )

            if after_value < before_value:
                device_errors.setdefault(
                    device_key,
                    [],
                ).append(
                    "DRM engine counter regressed for "
                    f"client {client_id}, engine {engine}: "
                    f"{before_value} -> {after_value}"
                )

                # Never reinterpret a decrease as wraparound
                # or positive execution activity.
                continue

            delta = (
                after_value
                - before_value
            )

            if delta <= 0:
                continue

            by_engine = (
                engine_deltas.setdefault(
                    device_key,
                    {},
                )
            )

            by_engine[
                engine
            ] = (
                by_engine.get(
                    engine,
                    0,
                )
                + delta
            )

    device_keys = sorted(
        set(matched_clients)
        | set(engine_deltas)
        | set(device_errors)
    )

    devices: list[
        DrmPhysicalDeviceActivityDelta
    ] = []

    for driver, pci_bus_id in device_keys:
        device_key = (
            driver,
            pci_bus_id,
        )

        devices.append(
            DrmPhysicalDeviceActivityDelta(
                driver=driver,
                pci_bus_id=pci_bus_id,
                matched_client_ids=tuple(
                    sorted(
                        matched_clients.get(
                            device_key,
                            set(),
                        )
                    )
                ),
                engine_busy_delta_ns=tuple(
                    sorted(
                        engine_deltas.get(
                            device_key,
                            {},
                        ).items()
                    )
                ),
                errors=tuple(
                    device_errors.get(
                        device_key,
                        []
                    )
                ),
            )
        )

    return DrmProcessActivityWindow(
        pid=before.pid,
        devices=tuple(
            devices
        ),
    )
