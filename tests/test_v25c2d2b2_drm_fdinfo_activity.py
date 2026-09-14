from __future__ import annotations

from pathlib import Path

import pytest

from backend.runtime_binding.drm_fdinfo_activity import (
    DrmClientEngineUsage,
    DrmProcessFdinfoSnapshot,
    derive_drm_process_activity_window,
    parse_drm_fdinfo,
    read_process_drm_fdinfo,
)


def _fdinfo(
    *,
    engine_ns: int = 100,
) -> str:
    return f"""pos: 0
flags: 0100002
drm-driver: amdgpu
drm-pdev: 0000:03:00.0
drm-client-id: 17
drm-engine-gfx: {engine_ns} ns
"""


def test_parses_standard_drm_engine_activity(
) -> None:
    usage = parse_drm_fdinfo(
        _fdinfo(
            engine_ns=123456,
        )
    )

    assert usage is not None
    assert usage.driver == "amdgpu"
    assert usage.pci_bus_id == "0000:03:00.0"
    assert usage.client_id == 17
    assert usage.engine_map() == {
        "gfx": 123456,
    }


def test_engine_capacity_is_not_busy_time(
) -> None:
    usage = parse_drm_fdinfo(
        """drm-driver: amdgpu
drm-pdev: 0000:03:00.0
drm-client-id: 17
drm-engine-gfx: 100 ns
drm-engine-capacity-gfx: 2
drm-cycles-gfx: 500
drm-total-cycles-gfx: 1000
"""
    )

    assert usage is not None

    assert usage.engine_map() == {
        "gfx": 100,
    }


def test_non_drm_fdinfo_is_ignored(
) -> None:
    assert (
        parse_drm_fdinfo(
            """pos: 0
flags: 0100002
"""
        )
        is None
    )


def test_missing_pci_identity_is_not_eligible(
) -> None:
    assert (
        parse_drm_fdinfo(
            """drm-driver: amdgpu
drm-client-id: 17
drm-engine-gfx: 100 ns
"""
        )
        is None
    )


def test_missing_client_id_is_not_eligible(
) -> None:
    assert (
        parse_drm_fdinfo(
            """drm-driver: amdgpu
drm-pdev: 0000:03:00.0
drm-engine-gfx: 100 ns
"""
        )
        is None
    )


def test_bad_engine_unit_is_rejected(
) -> None:
    with pytest.raises(
        ValueError,
        match="unsigned integer in ns",
    ):
        parse_drm_fdinfo(
            """drm-driver: amdgpu
drm-pdev: 0000:03:00.0
drm-client-id: 17
drm-engine-gfx: 100 us
"""
        )


def test_bad_pci_identity_is_rejected(
) -> None:
    with pytest.raises(
        ValueError,
        match="pci identity",
    ):
        parse_drm_fdinfo(
            """drm-driver: amdgpu
drm-pdev: not-a-pci-address
drm-client-id: 17
drm-engine-gfx: 100 ns
"""
        )


def test_duplicate_fds_for_same_client_are_deduplicated(
    tmp_path: Path,
) -> None:
    root = (
        tmp_path
        / "123"
        / "fdinfo"
    )

    root.mkdir(
        parents=True
    )

    (
        root
        / "3"
    ).write_text(
        _fdinfo(
            engine_ns=100,
        ),
        encoding="utf-8",
    )

    (
        root
        / "4"
    ).write_text(
        _fdinfo(
            engine_ns=150,
        ),
        encoding="utf-8",
    )

    snapshot = (
        read_process_drm_fdinfo(
            pid=123,
            proc_root=tmp_path,
        )
    )

    assert snapshot.pid == 123
    assert snapshot.read_errors == ()
    assert len(snapshot.clients) == 1

    client = snapshot.clients[0]

    assert client.client_id == 17
    assert client.engine_map() == {
        "gfx": 150,
    }


def test_missing_process_fdinfo_fails_closed(
    tmp_path: Path,
) -> None:
    snapshot = (
        read_process_drm_fdinfo(
            pid=123,
            proc_root=tmp_path,
        )
    )

    assert snapshot.clients == ()
    assert snapshot.read_errors


def test_pid_must_be_positive(
    tmp_path: Path,
) -> None:
    with pytest.raises(
        ValueError,
        match="positive host PID",
    ):
        read_process_drm_fdinfo(
            pid=0,
            proc_root=tmp_path,
        )


def _client(
    *,
    driver: str = "amdgpu",
    pci_bus_id: str = "0000:03:00.0",
    client_id: int = 17,
    engines: dict[str, int] | None = None,
) -> DrmClientEngineUsage:
    return DrmClientEngineUsage(
        driver=driver,
        pci_bus_id=pci_bus_id,
        client_id=client_id,
        engine_busy_ns=tuple(
            sorted(
                (
                    engines
                    or {
                        "gfx": 100,
                    }
                ).items()
            )
        ),
    )


def _snapshot(
    *,
    pid: int = 123,
    clients: tuple[
        DrmClientEngineUsage,
        ...,
    ] = (),
    errors: tuple[str, ...] = (),
) -> DrmProcessFdinfoSnapshot:
    return DrmProcessFdinfoSnapshot(
        pid=pid,
        clients=clients,
        read_errors=errors,
    )


def test_positive_same_client_engine_delta_is_active(
) -> None:
    before = _snapshot(
        clients=(
            _client(
                engines={
                    "gfx": 100,
                },
            ),
        ),
    )

    after = _snapshot(
        clients=(
            _client(
                engines={
                    "gfx": 180,
                },
            ),
        ),
    )

    window = (
        derive_drm_process_activity_window(
            before=before,
            after=after,
        )
    )

    assert window.valid

    device = window.device(
        driver="amdgpu",
        pci_bus_id="0000:03:00.0",
    )

    assert device is not None
    assert device.active
    assert device.total_busy_delta_ns == 80
    assert device.matched_client_ids == (17,)


def test_equal_counter_is_not_active(
) -> None:
    client = _client(
        engines={
            "gfx": 100,
        },
    )

    window = (
        derive_drm_process_activity_window(
            before=_snapshot(
                clients=(client,),
            ),
            after=_snapshot(
                clients=(client,),
            ),
        )
    )

    device = window.devices[0]

    assert not device.active
    assert device.total_busy_delta_ns == 0
    assert device.errors == ()


def test_counter_regression_fails_device_closed(
) -> None:
    window = (
        derive_drm_process_activity_window(
            before=_snapshot(
                clients=(
                    _client(
                        engines={
                            "gfx": 200,
                        },
                    ),
                ),
            ),
            after=_snapshot(
                clients=(
                    _client(
                        engines={
                            "gfx": 150,
                        },
                    ),
                ),
            ),
        )
    )

    device = window.devices[0]

    assert not device.active
    assert device.total_busy_delta_ns == 0
    assert device.errors
    assert "regressed" in device.errors[0]


def test_changed_client_id_is_not_process_delta_proof(
) -> None:
    window = (
        derive_drm_process_activity_window(
            before=_snapshot(
                clients=(
                    _client(
                        client_id=17,
                        engines={
                            "gfx": 100,
                        },
                    ),
                ),
            ),
            after=_snapshot(
                clients=(
                    _client(
                        client_id=18,
                        engines={
                            "gfx": 1000,
                        },
                    ),
                ),
            ),
        )
    )

    assert window.devices == ()


def test_engine_appearing_only_after_has_no_baseline(
) -> None:
    window = (
        derive_drm_process_activity_window(
            before=_snapshot(
                clients=(
                    _client(
                        engines={
                            "gfx": 100,
                        },
                    ),
                ),
            ),
            after=_snapshot(
                clients=(
                    _client(
                        engines={
                            "gfx": 100,
                            "compute": 900,
                        },
                    ),
                ),
            ),
        )
    )

    device = window.devices[0]

    assert not device.active
    assert device.total_busy_delta_ns == 0


def test_multiple_clients_on_same_device_aggregate_deltas(
) -> None:
    before = _snapshot(
        clients=(
            _client(
                client_id=17,
                engines={
                    "gfx": 100,
                },
            ),
            _client(
                client_id=18,
                engines={
                    "compute": 200,
                },
            ),
        ),
    )

    after = _snapshot(
        clients=(
            _client(
                client_id=17,
                engines={
                    "gfx": 130,
                },
            ),
            _client(
                client_id=18,
                engines={
                    "compute": 270,
                },
            ),
        ),
    )

    window = (
        derive_drm_process_activity_window(
            before=before,
            after=after,
        )
    )

    device = window.devices[0]

    assert device.active
    assert device.matched_client_ids == (
        17,
        18,
    )
    assert device.total_busy_delta_ns == 100
    assert dict(
        device.engine_busy_delta_ns
    ) == {
        "compute": 70,
        "gfx": 30,
    }


def test_two_physical_devices_remain_independent(
) -> None:
    before = _snapshot(
        clients=(
            _client(
                pci_bus_id="0000:03:00.0",
                client_id=17,
                engines={
                    "gfx": 100,
                },
            ),
            _client(
                pci_bus_id="0000:04:00.0",
                client_id=21,
                engines={
                    "compute": 500,
                },
            ),
        ),
    )

    after = _snapshot(
        clients=(
            _client(
                pci_bus_id="0000:03:00.0",
                client_id=17,
                engines={
                    "gfx": 140,
                },
            ),
            _client(
                pci_bus_id="0000:04:00.0",
                client_id=21,
                engines={
                    "compute": 500,
                },
            ),
        ),
    )

    window = (
        derive_drm_process_activity_window(
            before=before,
            after=after,
        )
    )

    first = window.device(
        driver="amdgpu",
        pci_bus_id="0000:03:00.0",
    )

    second = window.device(
        driver="amdgpu",
        pci_bus_id="0000:04:00.0",
    )

    assert first is not None
    assert second is not None

    assert first.active
    assert not second.active


def test_snapshot_read_error_invalidates_window(
) -> None:
    window = (
        derive_drm_process_activity_window(
            before=_snapshot(
                errors=(
                    "fd 7 unreadable",
                ),
            ),
            after=_snapshot(),
        )
    )

    assert not window.valid
    assert window.devices == ()
    assert window.errors == (
        "before: fd 7 unreadable",
    )


def test_before_and_after_pid_must_match(
) -> None:
    with pytest.raises(
        ValueError,
        match="same host PID",
    ):
        derive_drm_process_activity_window(
            before=_snapshot(
                pid=123,
            ),
            after=_snapshot(
                pid=456,
            ),
        )
