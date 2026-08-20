from __future__ import annotations

import json
import os
import tempfile

from collections.abc import Callable
from datetime import (
    datetime,
    timezone,
)
from pathlib import Path
from threading import (
    Lock,
    RLock,
)
from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    model_validator,
)

from backend.native_worker import (
    NativeWorkerIdentity,
    NativeWorkerInventory,
)
from backend.native_worker_protocol import (
    NativeWorkerHeartbeat,
    NativeWorkerRegistration,
)


# NATIVE_WORKER_REGISTRATION_LIVENESS_V2_6A3
#
# Persistent provider-neutral registry for native workers.
#
# A3 owns:
#
# - registration state
# - heartbeat sequence authority
# - current inventory
# - last-seen timestamps
# - derived liveness
#
# A3 deliberately does NOT:
#
# - expose HTTP
# - authenticate workers
# - install runtimes
# - execute processes
# - queue commands
# - alter Runtime Packs
# - activate Metal


NativeWorkerLiveness = Literal[
    "online",
    "stale",
    "offline",
]


Clock = Callable[
    [],
    datetime,
]


def utc_now() -> datetime:
    return datetime.now(
        timezone.utc
    )


class NativeWorkerRegistryError(
    RuntimeError
):
    pass


class NativeWorkerUnknownError(
    NativeWorkerRegistryError
):
    pass


class NativeWorkerIdentityConflictError(
    NativeWorkerRegistryError
):
    pass


class NativeWorkerHeartbeatSequenceError(
    NativeWorkerRegistryError
):
    pass


class NativeWorkerRecord(BaseModel):
    identity: NativeWorkerIdentity

    inventory: NativeWorkerInventory

    registered_at: datetime

    last_heartbeat_at: datetime

    last_sequence: int | None = Field(
        default=None,
        ge=0,
    )

    @model_validator(
        mode="after"
    )
    def validate_record_identity(
        self,
    ) -> "NativeWorkerRecord":
        if (
            self.inventory.identity
            != self.identity
        ):
            raise ValueError(
                "native-worker record inventory "
                "identity mismatch"
            )

        if (
            self.last_heartbeat_at
            < self.registered_at
        ):
            raise ValueError(
                "native-worker heartbeat timestamp "
                "precedes registration"
            )

        return self


_STORE_LOCKS_GUARD = Lock()

_STORE_LOCKS: dict[
    Path,
    RLock,
] = {}


def _shared_store_lock(
    path: Path,
) -> RLock:
    canonical_path = (
        path.expanduser().resolve()
    )

    with _STORE_LOCKS_GUARD:
        lock = _STORE_LOCKS.get(
            canonical_path
        )

        if lock is None:
            lock = RLock()

            _STORE_LOCKS[
                canonical_path
            ] = lock

        return lock


class NativeWorkerStore:
    def __init__(
        self,
        path: str | Path = (
            "data/native_workers.json"
        ),
    ) -> None:
        self.path = Path(
            path
        )

        self._lock = (
            _shared_store_lock(
                self.path
            )
        )

    def list_workers(
        self,
    ) -> list[
        NativeWorkerRecord
    ]:
        with self._lock:
            return self._load_unlocked()

    def get_worker(
        self,
        worker_id: str,
    ) -> NativeWorkerRecord | None:
        normalized = (
            str(worker_id)
            .strip()
        )

        with self._lock:
            for record in (
                self._load_unlocked()
            ):
                if (
                    record.identity.worker_id
                    == normalized
                ):
                    return record

        return None

    def save_worker(
        self,
        record: NativeWorkerRecord,
    ) -> NativeWorkerRecord:
        with self._lock:
            records = (
                self._load_unlocked()
            )

            replaced = False

            for index, existing in enumerate(
                records
            ):
                if (
                    existing.identity.worker_id
                    == record.identity.worker_id
                ):
                    records[
                        index
                    ] = record

                    replaced = True
                    break

            if not replaced:
                records.append(
                    record
                )

            self._write_unlocked(
                records
            )

        return record

    def _load_unlocked(
        self,
    ) -> list[
        NativeWorkerRecord
    ]:
        if not self.path.exists():
            return []

        try:
            raw = self.path.read_text(
                encoding="utf-8"
            )
        except OSError as error:
            raise NativeWorkerRegistryError(
                f"Could not read native-worker store: {error}"
            ) from error

        if not raw.strip():
            return []

        try:
            payload = json.loads(
                raw
            )
        except json.JSONDecodeError as error:
            raise NativeWorkerRegistryError(
                "Native-worker store contains invalid JSON."
            ) from error

        if not isinstance(
            payload,
            list,
        ):
            raise NativeWorkerRegistryError(
                "Native-worker store must contain "
                "a JSON list."
            )

        try:
            return [
                NativeWorkerRecord.model_validate(
                    item
                )
                for item in payload
            ]
        except Exception as error:
            raise NativeWorkerRegistryError(
                "Native-worker store contains "
                "an invalid worker record."
            ) from error

    def _write_unlocked(
        self,
        records: list[
            NativeWorkerRecord
        ],
    ) -> None:
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        payload = [
            record.model_dump(
                mode="json"
            )
            for record in records
        ]

        serialized = json.dumps(
            payload,
            indent=2,
            sort_keys=True,
        )

        temporary_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=self.path.parent,
                prefix=(
                    f".{self.path.name}."
                ),
                suffix=".tmp",
                delete=False,
            ) as handle:
                temporary_path = Path(
                    handle.name
                )

                handle.write(
                    serialized
                )

                handle.flush()

                os.fsync(
                    handle.fileno()
                )

            os.replace(
                temporary_path,
                self.path,
            )

            temporary_path = None

        except OSError as error:
            raise NativeWorkerRegistryError(
                f"Could not write native-worker store: {error}"
            ) from error

        finally:
            if (
                temporary_path
                is not None
            ):
                try:
                    temporary_path.unlink(
                        missing_ok=True
                    )
                except OSError:
                    pass


class NativeWorkerRegistryService:
    def __init__(
        self,
        *,
        store: NativeWorkerStore | None = None,
        clock: Clock = utc_now,
        stale_after_seconds: float = 15.0,
        offline_after_seconds: float = 60.0,
    ) -> None:
        if stale_after_seconds <= 0:
            raise ValueError(
                "stale_after_seconds must be positive"
            )

        if (
            offline_after_seconds
            <= stale_after_seconds
        ):
            raise ValueError(
                "offline_after_seconds must be greater "
                "than stale_after_seconds"
            )

        self.store = (
            store
            or NativeWorkerStore()
        )

        self.clock = clock

        self.stale_after_seconds = float(
            stale_after_seconds
        )

        self.offline_after_seconds = float(
            offline_after_seconds
        )

    def register(
        self,
        registration: NativeWorkerRegistration,
    ) -> NativeWorkerRecord:
        now = self.clock()

        existing = self.store.get_worker(
            registration.worker_id
        )

        if existing is not None:
            if (
                existing.identity
                != registration.inventory.identity
            ):
                raise NativeWorkerIdentityConflictError(
                    "native-worker registration "
                    "identity conflict"
                )

            if (
                existing.inventory
                != registration.inventory
            ):
                raise NativeWorkerIdentityConflictError(
                    "duplicate native-worker registration "
                    "changed inventory"
                )

            return existing

        record = NativeWorkerRecord(
            identity=(
                registration.inventory.identity
            ),
            inventory=registration.inventory,
            registered_at=now,
            last_heartbeat_at=now,
            last_sequence=None,
        )

        return self.store.save_worker(
            record
        )

    def heartbeat(
        self,
        heartbeat: NativeWorkerHeartbeat,
    ) -> NativeWorkerRecord:
        existing = self.store.get_worker(
            heartbeat.worker_id
        )

        if existing is None:
            raise NativeWorkerUnknownError(
                "heartbeat received for "
                "unknown native worker"
            )

        if (
            heartbeat.inventory.identity
            != existing.identity
        ):
            raise NativeWorkerIdentityConflictError(
                "native-worker heartbeat "
                "identity changed"
            )

        if (
            existing.last_sequence
            is not None
            and heartbeat.sequence
            <= existing.last_sequence
        ):
            raise NativeWorkerHeartbeatSequenceError(
                "native-worker heartbeat sequence "
                "must increase strictly"
            )

        observed_at = self.clock()

        if (
            observed_at
            < existing.last_heartbeat_at
        ):
            raise NativeWorkerRegistryError(
                "native-worker heartbeat clock "
                "moved backwards"
            )

        updated = NativeWorkerRecord(
            identity=existing.identity,
            inventory=heartbeat.inventory,
            registered_at=existing.registered_at,
            last_heartbeat_at=observed_at,
            last_sequence=heartbeat.sequence,
        )

        return self.store.save_worker(
            updated
        )

    def get_worker(
        self,
        worker_id: str,
    ) -> NativeWorkerRecord | None:
        return self.store.get_worker(
            worker_id
        )

    def list_workers(
        self,
    ) -> list[
        NativeWorkerRecord
    ]:
        return self.store.list_workers()

    def liveness(
        self,
        worker_id: str,
        *,
        now: datetime | None = None,
    ) -> NativeWorkerLiveness:
        record = self.store.get_worker(
            worker_id
        )

        if record is None:
            raise NativeWorkerUnknownError(
                "native worker is not registered"
            )

        observed_at = (
            now
            if now is not None
            else self.clock()
        )

        age_seconds = (
            observed_at
            - record.last_heartbeat_at
        ).total_seconds()

        if age_seconds < 0:
            raise NativeWorkerRegistryError(
                "liveness observation precedes "
                "last heartbeat"
            )

        if (
            age_seconds
            <= self.stale_after_seconds
        ):
            return "online"

        if (
            age_seconds
            <= self.offline_after_seconds
        ):
            return "stale"

        return "offline"
