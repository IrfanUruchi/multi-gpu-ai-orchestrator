import os
import platform
import socket
from pathlib import Path

import psutil

from backend.schemas.hardware import SystemInfo


def _read_cpu_model() -> str:
    cpuinfo = Path("/proc/cpuinfo")

    if cpuinfo.exists():
        try:
            for line in cpuinfo.read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", maxsplit=1)[1].strip()
        except OSError:
            pass

    return platform.processor() or platform.machine() or "Unknown CPU"


def _is_wsl() -> bool:
    release = platform.release().lower()

    return (
        "microsoft" in release
        or "wsl" in release
        or "WSL_DISTRO_NAME" in os.environ
    )


def detect_system() -> SystemInfo:
    memory = psutil.virtual_memory()

    return SystemInfo(
        hostname=socket.gethostname(),
        operating_system=platform.system(),
        kernel=platform.release(),
        architecture=platform.machine(),
        cpu_model=_read_cpu_model(),
        physical_cpu_cores=psutil.cpu_count(logical=False),
        logical_cpu_cores=psutil.cpu_count(logical=True) or 1,
        ram_total_mb=round(memory.total / 1024**2),
        ram_available_mb=round(memory.available / 1024**2),
        is_wsl=_is_wsl(),
        wsl_distribution=os.environ.get("WSL_DISTRO_NAME"),
    )
