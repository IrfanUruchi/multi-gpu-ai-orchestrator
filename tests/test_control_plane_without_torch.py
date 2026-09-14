from __future__ import annotations

import subprocess
import sys
from pathlib import Path


def test_complete_app_imports_without_torch(
) -> None:
    root = Path(__file__).resolve().parents[1]

    script = r'''
import builtins

real_import = builtins.__import__


def blocked_import(
    name,
    globals=None,
    locals=None,
    fromlist=(),
    level=0,
):
    if name == "torch" or name.startswith("torch."):
        raise ModuleNotFoundError(
            "Torch intentionally blocked "
            "for control-plane test."
        )

    return real_import(
        name,
        globals,
        locals,
        fromlist,
        level,
    )


builtins.__import__ = blocked_import

from backend.main import app

paths = set(
    app.openapi().get("paths", {})
)

required = {
    "/health",
    "/api/v1/models",
    "/api/v1/models/scan",
    "/api/v1/runtime-instances",
    "/api/v1/ui/config",
    "/api/v1/chat/completions",
    "/api/v1/chat/models",
    "/api/v1/runtime-reconciliation/status",
    "/v1/models",
    "/v1/chat/completions",
}

missing = required - paths

if missing:
    raise RuntimeError(
        "Missing paths without Torch: "
        + ", ".join(sorted(missing))
    )

print("Control plane imports without Torch")
'''

    result = subprocess.run(
        [
            sys.executable,
            "-c",
            script,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, (
        result.stdout
        + "\n"
        + result.stderr
    )
