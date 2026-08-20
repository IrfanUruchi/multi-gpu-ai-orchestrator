from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path
from typing import Any


def payload_checksum(payload: dict[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(encoded).hexdigest()


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )

    temporary = Path(temporary_name)

    try:
        with os.fdopen(
            fd,
            "w",
            encoding="utf-8",
        ) as handle:
            json.dump(
                payload,
                handle,
                indent=2,
            )
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())

        temporary.replace(path)

    except Exception:
        temporary.unlink(
            missing_ok=True,
        )
        raise


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(
        path.read_text(
            encoding="utf-8",
        )
    )

    if not isinstance(
        payload,
        dict,
    ):
        raise ValueError(
            "Cache document must contain a JSON object."
        )

    return payload


def quarantine(
    path: Path,
    reason: str,
) -> Path:
    target = path.with_suffix(
        path.suffix + ".corrupt"
    )

    counter = 1

    while target.exists():
        target = path.with_suffix(
            path.suffix
            + f".corrupt.{counter}"
        )
        counter += 1

    path.replace(target)

    reason_path = target.with_suffix(
        target.suffix
        + ".reason.txt"
    )

    reason_path.write_text(
        reason + "\n",
        encoding="utf-8",
    )

    return target
