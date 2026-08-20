from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from threading import Lock, RLock

from backend.runtime_instances.models import (
    RuntimeInstance,
)


class RuntimeInstanceStoreError(Exception):
    pass


_STORE_LOCKS_GUARD = Lock()
_STORE_LOCKS: dict[Path, RLock] = {}


def _shared_store_lock(
    path: Path,
) -> RLock:
    """
    Serialize read-modify-write transactions across every
    RuntimeInstanceStore object targeting the same file.

    Multiple application service graphs may construct their
    own store objects, so an instance-local lock is not enough.
    """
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


class RuntimeInstanceStore:
    def __init__(
        self,
        path: str | Path = (
            "data/runtime_instances.json"
        ),
    ) -> None:
        self.path = Path(path)
        self._lock = _shared_store_lock(
            self.path
        )

    def list_instances(
        self,
    ) -> list[RuntimeInstance]:
        with self._lock:
            return self._load_unlocked()

    def get_instance(
        self,
        instance_id: str,
    ) -> RuntimeInstance | None:
        with self._lock:
            for instance in self._load_unlocked():
                if instance.instance_id == instance_id:
                    return instance

        return None

    def save_instance(
        self,
        instance: RuntimeInstance,
    ) -> RuntimeInstance:
        with self._lock:
            instances = self._load_unlocked()

            replaced = False

            for index, existing in enumerate(instances):
                if (
                    existing.instance_id
                    == instance.instance_id
                ):
                    instances[index] = instance
                    replaced = True
                    break

            if not replaced:
                instances.append(instance)

            self._write_unlocked(instances)

        return instance

    def delete_instance(
        self,
        instance_id: str,
    ) -> bool:
        with self._lock:
            instances = self._load_unlocked()

            remaining = [
                instance
                for instance in instances
                if instance.instance_id
                != instance_id
            ]

            if len(remaining) == len(instances):
                return False

            self._write_unlocked(remaining)

        return True

    def replace_all(
        self,
        instances: list[RuntimeInstance],
    ) -> None:
        with self._lock:
            self._write_unlocked(instances)

    def _load_unlocked(
        self,
    ) -> list[RuntimeInstance]:
        if not self.path.exists():
            return []

        try:
            raw = self.path.read_text(
                encoding="utf-8"
            )
        except OSError as exc:
            raise RuntimeInstanceStoreError(
                f"Could not read instance store: {exc}"
            ) from exc

        if not raw.strip():
            return []

        try:
            payload = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuntimeInstanceStoreError(
                "Runtime instance store contains "
                "invalid JSON."
            ) from exc

        if not isinstance(payload, list):
            raise RuntimeInstanceStoreError(
                "Runtime instance store must contain "
                "a JSON list."
            )

        try:
            return [
                RuntimeInstance.model_validate(item)
                for item in payload
            ]
        except Exception as exc:
            raise RuntimeInstanceStoreError(
                "Runtime instance store contains "
                "an invalid instance record."
            ) from exc

    def _write_unlocked(
        self,
        instances: list[RuntimeInstance],
    ) -> None:
        self.path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        # EXCLUDE_OBSERVATIONAL_TOPOLOGY_V2_4C2
        #
        # execution_topology is a computed observational view
        # derived from runtime_id/gpu_devices/tensor_split.
        #
        # It is intentionally exposed by normal model/API
        # serialization but must not become a second persisted
        # execution truth in runtime_instances.json.
        payload = [
            instance.model_dump(
                mode="json",
                exclude={
                    "execution_topology",
                },
            )
            for instance in instances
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

                handle.write(serialized)
                handle.write("\n")
                handle.flush()
                os.fsync(handle.fileno())

            os.replace(
                temporary_path,
                self.path,
            )

        except OSError as exc:
            if temporary_path is not None:
                try:
                    temporary_path.unlink(
                        missing_ok=True
                    )
                except OSError:
                    pass

            raise RuntimeInstanceStoreError(
                f"Could not write instance store: {exc}"
            ) from exc
