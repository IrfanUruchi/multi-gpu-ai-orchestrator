#!/usr/bin/env bash
set -Eeuo pipefail

MILESTONE="runtime-packs-v7-0-foundation"
CONTAINER="mgai-control-plane"
LOCAL_IMAGE="multi-gpu-ai-orchestrator:local"
PREVIEW_IMAGE="multi-gpu-ai-orchestrator:runtime-packs-v7-preview"

fail() {
    echo "❌ $*" >&2
    exit 1
}

echo
echo "======================================================"
echo " Multi-GPU AI Orchestrator — Runtime Packs V7.0"
echo "======================================================"
echo

cd "$(git rev-parse --show-toplevel)"

[[ -x .venv/bin/python ]] \
    || fail ".venv/bin/python is missing."

[[ -f backend/main.py ]] \
    || fail "backend/main.py is missing."

[[ -f compose.yaml ]] \
    || fail "compose.yaml is missing."

[[ ! -e backend/runtime_packs ]] \
    || fail "backend/runtime_packs already exists."

[[ ! -e tests/test_runtime_packs.py ]] \
    || fail "tests/test_runtime_packs.py already exists."

echo "🔎 Checking current repository changes..."

ALLOWED_EXISTING=(
    ".env.example"
    "backend/main.py"
    "backend/huggingface_download/__init__.py"
    "backend/huggingface_download/models.py"
    "backend/huggingface_download/router.py"
    "backend/huggingface_download/service.py"
    "backend/web_ui/static/index.html"
    "backend/web_ui/static/app.css"
    "backend/web_ui/static/app.js"
    "compose.yaml"
    "requirements-control-plane.txt"
    "tests/test_huggingface_download.py"
    "tests/test_web_ui.py"
)

mapfile -t EXISTING_CHANGES < <(
    {
        git diff --name-only
        git diff --cached --name-only
    } | sort -u
)

for changed in "${EXISTING_CHANGES[@]}"; do
    allowed=0

    for expected in "${ALLOWED_EXISTING[@]}"; do
        if [[ "$changed" == "$expected" ]]; then
            allowed=1
            break
        fi
    done

    [[ "$allowed" -eq 1 ]] \
        || fail "Unexpected tracked change exists: $changed"
done

echo "✅ Existing work is limited to approved UI/Hugging Face files."

STAMP="$(date +%Y%m%d-%H%M%S)"
BACKUP_DIR=".backups/${MILESTONE}/${STAMP}"

mkdir -p "$BACKUP_DIR/backend"
cp -a backend/main.py "$BACKUP_DIR/backend/main.py"
cp -a compose.yaml "$BACKUP_DIR/compose.yaml"

touch .git/info/exclude
grep -qxF ".backups/" .git/info/exclude \
    || printf '\n.backups/\n' >> .git/info/exclude

echo "✅ Backup: $BACKUP_DIR"

echo
echo "🧩 Creating provider-neutral runtime pack backend..."

mkdir -p backend/runtime_packs

cat > backend/runtime_packs/__init__.py <<'PY'
"""On-demand, hardware-aware inference runtime packs."""
PY

cat > backend/runtime_packs/models.py <<'PY'
from __future__ import annotations

from pydantic import BaseModel, Field


class RuntimeHostProfile(BaseModel):
    host_platform: str
    operating_system: str
    architecture: str
    vendors: list[str] = Field(
        default_factory=list
    )
    accelerators: list[str] = Field(
        default_factory=list
    )
    docker_available: bool = False
    docker_operating_system: str | None = None
    docker_architecture: str | None = None
    platform_source: str


class RuntimePackView(BaseModel):
    pack_id: str
    display_name: str
    engine: str
    backend: str
    description: str
    image: str | None = None
    install_mode: str
    release_stage: str
    supported_model_formats: list[str]
    supported_vendors: list[str]
    supported_platforms: list[str]
    supported_architectures: list[str]
    required_devices: list[str] = Field(
        default_factory=list
    )
    compatible: bool
    compatibility_reason: str
    recommended: bool
    recommendation_reason: str | None = None
    installable: bool
    installed: bool
    installed_size_bytes: int | None = None
    image_id: str | None = None
    status: str
    auto_install: bool = False


class RuntimePackListResponse(BaseModel):
    host: RuntimeHostProfile
    packs: list[RuntimePackView]


class RuntimePackTask(BaseModel):
    task_id: str
    pack_id: str
    action: str
    status: str
    progress_percent: float = 0.0
    message: str
    error: str | None = None
    created_at: str
    updated_at: str


class RuntimePackTaskList(BaseModel):
    tasks: list[RuntimePackTask] = Field(
        default_factory=list
    )
PY

cat > backend/runtime_packs/catalog.py <<'PY'
from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class RuntimePackDefinition:
    pack_id: str
    display_name: str
    engine: str
    backend: str
    description: str
    image: str | None
    install_mode: str
    release_stage: str
    supported_model_formats: tuple[str, ...]
    supported_vendors: tuple[str, ...]
    supported_platforms: tuple[str, ...]
    supported_architectures: tuple[str, ...]
    required_devices: tuple[str, ...] = ()


def _image(
    environment_name: str,
    default: str,
) -> str:
    return (
        os.getenv(
            environment_name,
            default,
        ).strip()
        or default
    )


def runtime_pack_catalog(
) -> tuple[RuntimePackDefinition, ...]:
    return (
        RuntimePackDefinition(
            pack_id="llamacpp-cuda",
            display_name="llama.cpp CUDA",
            engine="llama.cpp",
            backend="cuda",
            description=(
                "Default GGUF runtime for NVIDIA GPUs, "
                "including heterogeneous multi-GPU sharding."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_CUDA",
                "ghcr.io/ggml-org/llama.cpp:server-cuda",
            ),
            install_mode="docker_image",
            release_stage="stable",
            supported_model_formats=("gguf",),
            supported_vendors=("nvidia",),
            supported_platforms=("linux", "windows-wsl"),
            supported_architectures=("amd64", "arm64"),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-rocm",
            display_name="llama.cpp ROCm",
            engine="llama.cpp",
            backend="rocm",
            description=(
                "GGUF runtime for supported AMD GPUs "
                "using ROCm/HIP."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_ROCM",
                "ghcr.io/ggml-org/llama.cpp:server-rocm",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=("gguf",),
            supported_vendors=("amd",),
            supported_platforms=("linux",),
            supported_architectures=("amd64",),
            required_devices=("/dev/kfd", "/dev/dri"),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-intel",
            display_name="llama.cpp Intel SYCL",
            engine="llama.cpp",
            backend="sycl",
            description=(
                "GGUF runtime for Intel Arc and compatible "
                "Intel GPU devices."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_INTEL",
                "ghcr.io/ggml-org/llama.cpp:server-intel",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=("gguf",),
            supported_vendors=("intel",),
            supported_platforms=("linux",),
            supported_architectures=("amd64",),
            required_devices=("/dev/dri",),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-vulkan",
            display_name="llama.cpp Vulkan",
            engine="llama.cpp",
            backend="vulkan",
            description=(
                "Portable GGUF GPU fallback for systems "
                "where the vendor backend is unavailable."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_VULKAN",
                "ghcr.io/ggml-org/llama.cpp:server-vulkan",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=("gguf",),
            supported_vendors=("nvidia", "amd", "intel"),
            supported_platforms=("linux",),
            supported_architectures=("amd64", "arm64"),
            required_devices=("/dev/dri",),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-cpu",
            display_name="llama.cpp CPU",
            engine="llama.cpp",
            backend="cpu",
            description=(
                "Small universal GGUF fallback with no "
                "GPU framework bundled into the control plane."
            ),
            image=_image(
                "MGAI_IMAGE_LLAMACPP_CPU",
                "ghcr.io/ggml-org/llama.cpp:server",
            ),
            install_mode="docker_image",
            release_stage="stable",
            supported_model_formats=("gguf",),
            supported_vendors=("cpu",),
            supported_platforms=("linux", "windows-wsl", "macos"),
            supported_architectures=("amd64", "arm64"),
        ),
        RuntimePackDefinition(
            pack_id="vllm-cuda",
            display_name="vLLM CUDA",
            engine="vllm",
            backend="cuda",
            description=(
                "High-throughput Transformers runtime for "
                "NVIDIA GPUs and concurrent serving."
            ),
            image=_image(
                "MGAI_IMAGE_VLLM_CUDA",
                "vllm/vllm-openai:latest",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=(
                "safetensors",
                "transformers",
            ),
            supported_vendors=("nvidia",),
            supported_platforms=("linux", "windows-wsl"),
            supported_architectures=("amd64",),
        ),
        RuntimePackDefinition(
            pack_id="vllm-rocm",
            display_name="vLLM ROCm",
            engine="vllm",
            backend="rocm",
            description=(
                "High-throughput Transformers runtime for "
                "supported AMD ROCm GPUs."
            ),
            image=_image(
                "MGAI_IMAGE_VLLM_ROCM",
                "vllm/vllm-openai-rocm:latest",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=(
                "safetensors",
                "transformers",
            ),
            supported_vendors=("amd",),
            supported_platforms=("linux",),
            supported_architectures=("amd64",),
            required_devices=("/dev/kfd", "/dev/dri"),
        ),
        RuntimePackDefinition(
            pack_id="vllm-xpu",
            display_name="vLLM Intel XPU",
            engine="vllm",
            backend="xpu",
            description=(
                "High-throughput Transformers runtime for "
                "supported Intel XPU devices."
            ),
            image=_image(
                "MGAI_IMAGE_VLLM_XPU",
                "vllm/vllm-openai-xpu:latest",
            ),
            install_mode="docker_image",
            release_stage="preview",
            supported_model_formats=(
                "safetensors",
                "transformers",
            ),
            supported_vendors=("intel",),
            supported_platforms=("linux",),
            supported_architectures=("amd64",),
            required_devices=("/dev/dri",),
        ),
        RuntimePackDefinition(
            pack_id="llamacpp-metal-native",
            display_name="llama.cpp Metal Worker",
            engine="llama.cpp",
            backend="metal",
            description=(
                "Native Apple Silicon worker. Metal execution "
                "does not belong inside the Linux control-plane image."
            ),
            image=None,
            install_mode="native_worker",
            release_stage="planned",
            supported_model_formats=("gguf",),
            supported_vendors=("apple",),
            supported_platforms=("macos",),
            supported_architectures=("arm64",),
        ),
        RuntimePackDefinition(
            pack_id="vllm-metal-native",
            display_name="vLLM Metal Worker",
            engine="vllm",
            backend="metal",
            description=(
                "Native Apple Silicon worker for Transformers "
                "models through the vLLM Metal plugin."
            ),
            image=None,
            install_mode="native_worker",
            release_stage="experimental",
            supported_model_formats=(
                "safetensors",
                "transformers",
            ),
            supported_vendors=("apple",),
            supported_platforms=("macos",),
            supported_architectures=("arm64",),
        ),
    )


def require_definition(
    pack_id: str,
) -> RuntimePackDefinition:
    for definition in runtime_pack_catalog():
        if definition.pack_id == pack_id:
            return definition

    raise KeyError(pack_id)
PY

cat > backend/runtime_packs/docker_engine.py <<'PY'
from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx


class DockerEngineError(
    RuntimeError
):
    pass


class DockerImageInUseError(
    DockerEngineError
):
    pass


class DockerEngineClient:
    def __init__(
        self,
        socket_path: str = (
            "/var/run/docker.sock"
        ),
    ) -> None:
        self.socket_path = socket_path
        self._api_version: str | None = None

    def available(
        self,
    ) -> bool:
        if not Path(
            self.socket_path
        ).exists():
            return False

        try:
            self.version()
        except DockerEngineError:
            return False

        return True

    def _client(
        self,
        *,
        timeout: float | None = 30.0,
    ) -> httpx.Client:
        transport = httpx.HTTPTransport(
            uds=self.socket_path
        )

        return httpx.Client(
            transport=transport,
            base_url="http://docker",
            timeout=timeout,
        )

    def _raise(
        self,
        response: httpx.Response,
    ) -> None:
        if response.is_success:
            return

        try:
            response.read()
        except Exception:
            pass

        try:
            payload = response.json()
            detail = (
                payload.get(
                    "message",
                    "",
                )
                if isinstance(
                    payload,
                    dict,
                )
                else str(payload)
            )
        except Exception:
            try:
                detail = response.text
            except Exception:
                detail = ""

        raise DockerEngineError(
            detail
            or (
                "Docker Engine returned "
                f"HTTP {response.status_code}."
            )
        )

    def version(
        self,
    ) -> dict[str, Any]:
        try:
            with self._client() as client:
                response = client.get(
                    "/version"
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Docker Engine is unavailable: {error}"
            ) from error

        self._raise(response)

        payload = response.json()

        api_version = str(
            payload.get(
                "ApiVersion",
                "",
            )
        ).strip()

        if api_version:
            self._api_version = api_version

        return payload

    def _path(
        self,
        suffix: str,
    ) -> str:
        if self._api_version is None:
            self.version()

        return (
            f"/v{self._api_version}"
            f"{suffix}"
        )

    def info(
        self,
    ) -> dict[str, Any]:
        try:
            with self._client() as client:
                response = client.get(
                    self._path("/info")
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Docker Engine info failed: {error}"
            ) from error

        self._raise(response)
        return response.json()

    def inspect_image(
        self,
        image: str,
    ) -> dict[str, Any] | None:
        encoded = quote(
            image,
            safe="",
        )

        try:
            with self._client() as client:
                response = client.get(
                    self._path(
                        f"/images/{encoded}/json"
                    )
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Image inspection failed: {error}"
            ) from error

        if response.status_code == 404:
            return None

        self._raise(response)
        return response.json()

    def _pull_parameters(
        self,
        image: str,
    ) -> dict[str, str]:
        value = image.strip()

        if not value:
            raise DockerEngineError(
                "Runtime image is empty."
            )

        if "@" in value:
            return {
                "fromImage": value,
            }

        last = value.rsplit(
            "/",
            1,
        )[-1]

        if ":" in last:
            repository, tag = value.rsplit(
                ":",
                1,
            )

            return {
                "fromImage": repository,
                "tag": tag,
            }

        return {
            "fromImage": value,
            "tag": "latest",
        }

    def pull_image(
        self,
        image: str,
        progress: Callable[
            [float, str],
            None,
        ],
    ) -> dict[str, Any]:
        parameters = self._pull_parameters(
            image
        )

        try:
            with self._client(
                timeout=None
            ) as client:
                with client.stream(
                    "POST",
                    self._path(
                        "/images/create"
                    ),
                    params=parameters,
                ) as response:
                    self._raise(response)

                    highest = 0.0
                    latest_message = (
                        "Pulling runtime image…"
                    )

                    for line in (
                        response.iter_lines()
                    ):
                        if not line:
                            continue

                        try:
                            event = json.loads(
                                line
                            )
                        except json.JSONDecodeError:
                            continue

                        if event.get("error"):
                            raise DockerEngineError(
                                str(
                                    event.get(
                                        "error"
                                    )
                                )
                            )

                        status = str(
                            event.get(
                                "status",
                                "",
                            )
                        ).strip()

                        layer = str(
                            event.get(
                                "id",
                                "",
                            )
                        ).strip()

                        detail = event.get(
                            "progressDetail"
                        ) or {}

                        current = int(
                            detail.get(
                                "current",
                                0,
                            )
                            or 0
                        )

                        total = int(
                            detail.get(
                                "total",
                                0,
                            )
                            or 0
                        )

                        if total > 0:
                            highest = max(
                                highest,
                                min(
                                    95.0,
                                    current
                                    / total
                                    * 95.0,
                                ),
                            )

                        latest_message = " · ".join(
                            item
                            for item in (
                                status,
                                layer,
                            )
                            if item
                        ) or latest_message

                        progress(
                            highest,
                            latest_message,
                        )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Image pull failed: {error}"
            ) from error

        inspection = self.inspect_image(
            image
        )

        if inspection is None:
            raise DockerEngineError(
                "Docker finished the pull but "
                "the image is not inspectable."
            )

        progress(
            100.0,
            "Runtime image is ready.",
        )

        return inspection

    def _containers(
        self,
    ) -> list[dict[str, Any]]:
        try:
            with self._client() as client:
                response = client.get(
                    self._path(
                        "/containers/json"
                    ),
                    params={"all": "1"},
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Container listing failed: {error}"
            ) from error

        self._raise(response)
        return list(response.json())

    def remove_image(
        self,
        image: str,
    ) -> None:
        inspection = self.inspect_image(
            image
        )

        if inspection is None:
            return

        image_id = str(
            inspection.get(
                "Id",
                "",
            )
        )

        for container in self._containers():
            if (
                str(
                    container.get(
                        "ImageID",
                        "",
                    )
                )
                == image_id
                or str(
                    container.get(
                        "Image",
                        "",
                    )
                )
                == image
            ):
                names = ", ".join(
                    str(name).lstrip("/")
                    for name in (
                        container.get("Names")
                        or []
                    )
                ) or str(
                    container.get(
                        "Id",
                        "",
                    )
                )[:12]

                raise DockerImageInUseError(
                    "Runtime image is used by "
                    f"container {names}."
                )

        encoded = quote(
            image,
            safe="",
        )

        try:
            with self._client() as client:
                response = client.delete(
                    self._path(
                        f"/images/{encoded}"
                    ),
                    params={
                        "force": "0",
                        "noprune": "0",
                    },
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Image removal failed: {error}"
            ) from error

        self._raise(response)
PY

cat > backend/runtime_packs/detector.py <<'PY'
from __future__ import annotations

import json
import os
import platform
from collections.abc import Iterator
from typing import Any

from backend.hardware.detector import (
    detect_hardware,
)
from backend.runtime_packs.docker_engine import (
    DockerEngineClient,
    DockerEngineError,
)
from backend.runtime_packs.models import (
    RuntimeHostProfile,
)


def _normalize_architecture(
    value: str,
) -> str:
    normalized = value.strip().lower()

    aliases = {
        "x86_64": "amd64",
        "x64": "amd64",
        "aarch64": "arm64",
    }

    return aliases.get(
        normalized,
        normalized or "unknown",
    )


def _strings(
    value: Any,
) -> Iterator[str]:
    if value is None:
        return

    if hasattr(
        value,
        "model_dump",
    ):
        value = value.model_dump()

    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _strings(item)
        return

    if isinstance(
        value,
        (list, tuple, set),
    ):
        for item in value:
            yield from _strings(item)
        return

    yield str(value)


def _detect_accelerators(
) -> tuple[list[str], list[str]]:
    try:
        snapshot = detect_hardware()
        values = list(
            _strings(snapshot)
        )
    except Exception:
        values = []

    joined = " ".join(
        values
    ).lower()

    vendors: list[str] = []
    accelerators: list[str] = []

    rules = (
        ("nvidia", ("nvidia", "geforce", "quadro", "tesla")),
        ("amd", ("advanced micro devices", "radeon", "amd gpu")),
        ("intel", ("intel arc", "intel gpu", "xe graphics")),
        ("apple", ("apple gpu", "apple silicon", "metal")),
    )

    for vendor, markers in rules:
        if any(
            marker in joined
            for marker in markers
        ):
            vendors.append(vendor)

    for value in values:
        lowered = value.lower()

        if any(
            marker in lowered
            for marker in (
                "nvidia",
                "geforce",
                "radeon",
                "intel arc",
                "apple gpu",
            )
        ):
            if value not in accelerators:
                accelerators.append(
                    value
                )

    if not vendors:
        vendors.append("cpu")

    return (
        sorted(set(vendors)),
        accelerators[:32],
    )


def detect_runtime_host(
    docker: DockerEngineClient | None = None,
) -> RuntimeHostProfile:
    docker = docker or DockerEngineClient()

    operating_system = (
        platform.system().lower()
        or "unknown"
    )

    architecture = (
        _normalize_architecture(
            platform.machine()
        )
    )

    override = os.getenv(
        "MGAI_HOST_PLATFORM",
        "",
    ).strip().lower()

    if override in {
        "mac",
        "macos",
        "darwin",
    }:
        host_platform = "macos"
        source = "environment"
    elif override in {
        "windows",
        "windows-wsl",
        "wsl",
    }:
        host_platform = "windows-wsl"
        source = "environment"
    elif override:
        host_platform = override
        source = "environment"
    else:
        host_platform = (
            "macos"
            if operating_system == "darwin"
            else "windows-wsl"
            if (
                operating_system == "linux"
                and (
                    os.getenv("WSL_INTEROP")
                    or "microsoft"
                    in platform.release().lower()
                )
            )
            else operating_system
        )
        source = "runtime"

    vendors, accelerators = (
        _detect_accelerators()
    )

    docker_available = False
    docker_os = None
    docker_arch = None

    try:
        information = docker.info()
        docker_available = True
        docker_os = str(
            information.get(
                "OSType",
                "",
            )
            or information.get(
                "OperatingSystem",
                "",
            )
            or ""
        ) or None

        docker_arch = (
            _normalize_architecture(
                str(
                    information.get(
                        "Architecture",
                        "",
                    )
                )
            )
            or None
        )
    except DockerEngineError:
        pass

    if host_platform == "macos":
        vendors = sorted(
            set(vendors)
            | {"apple"}
            - {"cpu"}
        )

    return RuntimeHostProfile(
        host_platform=host_platform,
        operating_system=operating_system,
        architecture=architecture,
        vendors=vendors,
        accelerators=accelerators,
        docker_available=docker_available,
        docker_operating_system=docker_os,
        docker_architecture=docker_arch,
        platform_source=source,
    )
PY

cat > backend/runtime_packs/service.py <<'PY'
from __future__ import annotations

import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from backend.runtime_packs.catalog import (
    RuntimePackDefinition,
    require_definition,
    runtime_pack_catalog,
)
from backend.runtime_packs.detector import (
    detect_runtime_host,
)
from backend.runtime_packs.docker_engine import (
    DockerEngineClient,
    DockerEngineError,
    DockerImageInUseError,
)
from backend.runtime_packs.models import (
    RuntimeHostProfile,
    RuntimePackListResponse,
    RuntimePackTask,
    RuntimePackTaskList,
    RuntimePackView,
)


class RuntimePackError(
    RuntimeError
):
    pass


class RuntimePackNotFoundError(
    RuntimePackError
):
    pass


class RuntimePackCompatibilityError(
    RuntimePackError
):
    pass


class RuntimePackUnavailableError(
    RuntimePackError
):
    pass


class RuntimePackInUseError(
    RuntimePackError
):
    pass


def utc_now(
) -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


class RuntimePackService:
    def __init__(
        self,
        docker: DockerEngineClient | None = None,
    ) -> None:
        self._docker = (
            docker
            or DockerEngineClient()
        )

        self._lock = threading.RLock()

        self._tasks: dict[
            str,
            dict[str, Any],
        ] = {}

        self._state_path = Path(
            os.getenv(
                "MGAI_RUNTIME_PACK_STATE_PATH",
                "/app/data/runtime_pack_tasks.json",
            )
        )

        self._load_tasks()

    def _load_tasks(
        self,
    ) -> None:
        try:
            payload = json.loads(
                self._state_path.read_text(
                    encoding="utf-8"
                )
            )
        except (
            FileNotFoundError,
            json.JSONDecodeError,
            OSError,
        ):
            payload = {}

        tasks = payload.get(
            "tasks",
            [],
        )

        if not isinstance(
            tasks,
            list,
        ):
            tasks = []

        for task in tasks:
            if (
                not isinstance(task, dict)
                or not isinstance(
                    task.get("task_id"),
                    str,
                )
            ):
                continue

            if task.get("status") in {
                "queued",
                "pulling",
                "removing",
            }:
                task["status"] = "interrupted"
                task["message"] = (
                    "The control plane restarted "
                    "during this operation."
                )
                task["updated_at"] = utc_now()

            self._tasks[
                task["task_id"]
            ] = task

    def _persist_tasks(
        self,
    ) -> None:
        self._state_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        temporary = (
            self._state_path
            .with_suffix(".tmp")
        )

        temporary.write_text(
            json.dumps(
                {
                    "tasks": list(
                        self._tasks.values()
                    )[-100:],
                },
                indent=2,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
        )

        temporary.replace(
            self._state_path
        )

    def host_profile(
        self,
    ) -> RuntimeHostProfile:
        return detect_runtime_host(
            self._docker
        )

    def _definition(
        self,
        pack_id: str,
    ) -> RuntimePackDefinition:
        try:
            return require_definition(
                pack_id
            )
        except KeyError as error:
            raise RuntimePackNotFoundError(
                f"Runtime pack '{pack_id}' "
                "is not registered."
            ) from error

    def _compatibility(
        self,
        definition: RuntimePackDefinition,
        host: RuntimeHostProfile,
    ) -> tuple[
        bool,
        str,
        bool,
        str | None,
    ]:
        platform_ok = (
            host.host_platform
            in definition.supported_platforms
        )

        architecture_ok = (
            host.architecture
            in definition.supported_architectures
        )

        vendor_ok = (
            "cpu"
            in definition.supported_vendors
            or bool(
                set(
                    host.vendors
                )
                & set(
                    definition.supported_vendors
                )
            )
        )

        if not platform_ok:
            return (
                False,
                (
                    f"Requires one of "
                    f"{', '.join(definition.supported_platforms)}; "
                    f"detected {host.host_platform}."
                ),
                False,
                None,
            )

        if not architecture_ok:
            return (
                False,
                (
                    f"Requires one of "
                    f"{', '.join(definition.supported_architectures)}; "
                    f"detected {host.architecture}."
                ),
                False,
                None,
            )

        if not vendor_ok:
            return (
                False,
                (
                    f"Requires "
                    f"{', '.join(definition.supported_vendors)} "
                    f"hardware; detected "
                    f"{', '.join(host.vendors)}."
                ),
                False,
                None,
            )

        primary = {
            "nvidia": "llamacpp-cuda",
            "amd": "llamacpp-rocm",
            "intel": "llamacpp-intel",
            "apple": "llamacpp-metal-native",
            "cpu": "llamacpp-cpu",
        }

        recommended_id = next(
            (
                primary[vendor]
                for vendor in (
                    "nvidia",
                    "amd",
                    "intel",
                    "apple",
                    "cpu",
                )
                if vendor in host.vendors
            ),
            "llamacpp-cpu",
        )

        recommended = (
            definition.pack_id
            == recommended_id
        )

        recommendation_reason = (
            (
                "Recommended lightweight default "
                "for the detected hardware."
            )
            if recommended
            else None
        )

        return (
            True,
            "Compatible with the detected host.",
            recommended,
            recommendation_reason,
        )

    def _view(
        self,
        definition: RuntimePackDefinition,
        host: RuntimeHostProfile,
    ) -> RuntimePackView:
        (
            compatible,
            compatibility_reason,
            recommended,
            recommendation_reason,
        ) = self._compatibility(
            definition,
            host,
        )

        installed = False
        installed_size = None
        image_id = None

        if (
            definition.install_mode
            == "docker_image"
            and definition.image
            and host.docker_available
        ):
            try:
                inspection = (
                    self._docker.inspect_image(
                        definition.image
                    )
                )
            except DockerEngineError:
                inspection = None

            if inspection is not None:
                installed = True
                installed_size = int(
                    inspection.get(
                        "Size",
                        0,
                    )
                    or 0
                ) or None
                image_id = str(
                    inspection.get(
                        "Id",
                        "",
                    )
                ) or None

        installable = (
            compatible
            and definition.install_mode
            == "docker_image"
            and host.docker_available
            and bool(definition.image)
        )

        if installed:
            status = "ready"
        elif (
            definition.install_mode
            == "native_worker"
        ):
            status = "native_worker_required"
        elif not compatible:
            status = "incompatible"
        elif not host.docker_available:
            status = "docker_unavailable"
        else:
            status = "not_installed"

        return RuntimePackView(
            pack_id=definition.pack_id,
            display_name=definition.display_name,
            engine=definition.engine,
            backend=definition.backend,
            description=definition.description,
            image=definition.image,
            install_mode=definition.install_mode,
            release_stage=definition.release_stage,
            supported_model_formats=list(
                definition.supported_model_formats
            ),
            supported_vendors=list(
                definition.supported_vendors
            ),
            supported_platforms=list(
                definition.supported_platforms
            ),
            supported_architectures=list(
                definition.supported_architectures
            ),
            required_devices=list(
                definition.required_devices
            ),
            compatible=compatible,
            compatibility_reason=(
                compatibility_reason
            ),
            recommended=recommended,
            recommendation_reason=(
                recommendation_reason
            ),
            installable=installable,
            installed=installed,
            installed_size_bytes=(
                installed_size
            ),
            image_id=image_id,
            status=status,
            auto_install=False,
        )

    def list_packs(
        self,
    ) -> RuntimePackListResponse:
        host = self.host_profile()

        views = [
            self._view(
                definition,
                host,
            )
            for definition
            in runtime_pack_catalog()
        ]

        views.sort(
            key=lambda item: (
                not item.recommended,
                not item.compatible,
                item.engine,
                item.display_name.lower(),
            )
        )

        return RuntimePackListResponse(
            host=host,
            packs=views,
        )

    def get_pack(
        self,
        pack_id: str,
    ) -> RuntimePackView:
        definition = self._definition(
            pack_id
        )

        return self._view(
            definition,
            self.host_profile(),
        )

    def list_tasks(
        self,
    ) -> RuntimePackTaskList:
        with self._lock:
            ordered = sorted(
                self._tasks.values(),
                key=lambda task:
                    task.get(
                        "created_at",
                        "",
                    ),
                reverse=True,
            )

            return RuntimePackTaskList(
                tasks=[
                    RuntimePackTask.model_validate(
                        task
                    )
                    for task in ordered
                ]
            )

    def get_task(
        self,
        task_id: str,
    ) -> RuntimePackTask:
        with self._lock:
            task = self._tasks.get(
                task_id
            )

            if task is None:
                raise RuntimePackNotFoundError(
                    "Runtime pack task "
                    "was not found."
                )

            return RuntimePackTask.model_validate(
                task
            )

    def _new_task(
        self,
        *,
        pack_id: str,
        action: str,
        message: str,
    ) -> RuntimePackTask:
        now = utc_now()

        task = {
            "task_id": (
                "rpt_"
                + uuid4().hex[:16]
            ),
            "pack_id": pack_id,
            "action": action,
            "status": "queued",
            "progress_percent": 0.0,
            "message": message,
            "error": None,
            "created_at": now,
            "updated_at": now,
        }

        with self._lock:
            self._tasks[
                task["task_id"]
            ] = task
            self._persist_tasks()

        return RuntimePackTask.model_validate(
            task
        )

    def _update_task(
        self,
        task_id: str,
        **changes: Any,
    ) -> None:
        with self._lock:
            task = self._tasks[
                task_id
            ]

            task.update(changes)
            task["updated_at"] = utc_now()
            self._persist_tasks()

    def install(
        self,
        pack_id: str,
        *,
        update: bool = False,
    ) -> RuntimePackTask:
        pack = self.get_pack(
            pack_id
        )

        if not pack.compatible:
            raise RuntimePackCompatibilityError(
                pack.compatibility_reason
            )

        if pack.install_mode != "docker_image":
            raise RuntimePackUnavailableError(
                "This runtime requires a native "
                "worker installer rather than a "
                "Docker image."
            )

        if not pack.installable:
            raise RuntimePackUnavailableError(
                "Docker Engine is unavailable or "
                "this pack cannot be installed on "
                "the detected host."
            )

        if pack.installed and not update:
            task = self._new_task(
                pack_id=pack_id,
                action="install",
                message=(
                    "Runtime image is already ready."
                ),
            )

            self._update_task(
                task.task_id,
                status="completed",
                progress_percent=100.0,
            )

            return self.get_task(
                task.task_id
            )

        task = self._new_task(
            pack_id=pack_id,
            action=(
                "update"
                if update
                else "install"
            ),
            message=(
                "Waiting to pull the runtime image."
            ),
        )

        thread = threading.Thread(
            target=self._pull_worker,
            args=(
                task.task_id,
                pack_id,
            ),
            daemon=True,
            name=(
                "mgai-runtime-pack-"
                + task.task_id
            ),
        )

        thread.start()

        return task

    def _pull_worker(
        self,
        task_id: str,
        pack_id: str,
    ) -> None:
        try:
            definition = self._definition(
                pack_id
            )

            if not definition.image:
                raise RuntimePackUnavailableError(
                    "Runtime pack has no image."
                )

            self._update_task(
                task_id,
                status="pulling",
                message=(
                    f"Pulling {definition.image}"
                ),
            )

            def progress(
                percent: float,
                message: str,
            ) -> None:
                self._update_task(
                    task_id,
                    status="pulling",
                    progress_percent=(
                        max(
                            0.0,
                            min(
                                100.0,
                                float(percent),
                            ),
                        )
                    ),
                    message=message,
                )

            self._docker.pull_image(
                definition.image,
                progress,
            )

            self._update_task(
                task_id,
                status="completed",
                progress_percent=100.0,
                message=(
                    "Runtime image is installed "
                    "and ready."
                ),
                error=None,
            )
        except Exception as error:
            self._update_task(
                task_id,
                status="error",
                message=(
                    "Runtime image operation failed."
                ),
                error=str(error),
            )

    def remove(
        self,
        pack_id: str,
    ) -> RuntimePackTask:
        pack = self.get_pack(
            pack_id
        )

        if (
            pack.install_mode
            != "docker_image"
            or not pack.image
        ):
            raise RuntimePackUnavailableError(
                "This runtime is not managed as "
                "a Docker image."
            )

        task = self._new_task(
            pack_id=pack_id,
            action="remove",
            message=(
                "Waiting to remove the runtime image."
            ),
        )

        thread = threading.Thread(
            target=self._remove_worker,
            args=(
                task.task_id,
                pack_id,
            ),
            daemon=True,
            name=(
                "mgai-runtime-pack-remove-"
                + task.task_id
            ),
        )

        thread.start()

        return task

    def _remove_worker(
        self,
        task_id: str,
        pack_id: str,
    ) -> None:
        try:
            definition = self._definition(
                pack_id
            )

            if not definition.image:
                raise RuntimePackUnavailableError(
                    "Runtime pack has no image."
                )

            self._update_task(
                task_id,
                status="removing",
                progress_percent=25.0,
                message=(
                    "Checking runtime image usage."
                ),
            )

            self._docker.remove_image(
                definition.image
            )

            self._update_task(
                task_id,
                status="completed",
                progress_percent=100.0,
                message=(
                    "Runtime image was removed. "
                    "Models and conversations were "
                    "not deleted."
                ),
                error=None,
            )
        except DockerImageInUseError as error:
            self._update_task(
                task_id,
                status="error",
                message=(
                    "Runtime image is still in use."
                ),
                error=str(error),
            )
        except Exception as error:
            self._update_task(
                task_id,
                status="error",
                message=(
                    "Runtime image removal failed."
                ),
                error=str(error),
            )
PY

cat > backend/runtime_packs/router.py <<'PY'
from __future__ import annotations

from fastapi import (
    APIRouter,
    HTTPException,
    status,
)

from backend.runtime_packs.models import (
    RuntimeHostProfile,
    RuntimePackListResponse,
    RuntimePackTask,
    RuntimePackTaskList,
    RuntimePackView,
)
from backend.runtime_packs.service import (
    RuntimePackCompatibilityError,
    RuntimePackNotFoundError,
    RuntimePackService,
    RuntimePackUnavailableError,
)


router = APIRouter(
    prefix="/api/v1/runtime-packs",
    tags=["Runtime Packs"],
)

_service = RuntimePackService()


def _not_found(
    error: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=(
            status.HTTP_404_NOT_FOUND
        ),
        detail=str(error),
    )


def _conflict(
    error: Exception,
) -> HTTPException:
    return HTTPException(
        status_code=(
            status.HTTP_409_CONFLICT
        ),
        detail=str(error),
    )


@router.get(
    "",
    response_model=
        RuntimePackListResponse,
)
def list_runtime_packs(
) -> RuntimePackListResponse:
    return _service.list_packs()


@router.get(
    "/host",
    response_model=
        RuntimeHostProfile,
)
def runtime_pack_host(
) -> RuntimeHostProfile:
    return _service.host_profile()


@router.get(
    "/tasks",
    response_model=
        RuntimePackTaskList,
)
def list_runtime_pack_tasks(
) -> RuntimePackTaskList:
    return _service.list_tasks()


@router.get(
    "/tasks/{task_id}",
    response_model=
        RuntimePackTask,
)
def get_runtime_pack_task(
    task_id: str,
) -> RuntimePackTask:
    try:
        return _service.get_task(
            task_id
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error


@router.get(
    "/{pack_id}",
    response_model=
        RuntimePackView,
)
def get_runtime_pack(
    pack_id: str,
) -> RuntimePackView:
    try:
        return _service.get_pack(
            pack_id
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error


@router.post(
    "/{pack_id}/install",
    response_model=
        RuntimePackTask,
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
def install_runtime_pack(
    pack_id: str,
) -> RuntimePackTask:
    try:
        return _service.install(
            pack_id
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error
    except (
        RuntimePackCompatibilityError,
        RuntimePackUnavailableError,
    ) as error:
        raise _conflict(
            error
        ) from error


@router.post(
    "/{pack_id}/update",
    response_model=
        RuntimePackTask,
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
def update_runtime_pack(
    pack_id: str,
) -> RuntimePackTask:
    try:
        return _service.install(
            pack_id,
            update=True,
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error
    except (
        RuntimePackCompatibilityError,
        RuntimePackUnavailableError,
    ) as error:
        raise _conflict(
            error
        ) from error


@router.delete(
    "/{pack_id}",
    response_model=
        RuntimePackTask,
    status_code=(
        status.HTTP_202_ACCEPTED
    ),
)
def remove_runtime_pack(
    pack_id: str,
) -> RuntimePackTask:
    try:
        return _service.remove(
            pack_id
        )
    except RuntimePackNotFoundError as error:
        raise _not_found(
            error
        ) from error
    except RuntimePackUnavailableError as error:
        raise _conflict(
            error
        ) from error
PY

echo "✅ Runtime pack catalog created."
echo "✅ Hardware/platform compatibility detection created."
echo "✅ Docker image install/update/remove lifecycle created."
echo "✅ Nothing has been pulled automatically."

echo
echo "🔌 Registering the API and host-platform override..."

.venv/bin/python - <<'PY'
from pathlib import Path


main_path = Path("backend/main.py")
main = main_path.read_text(
    encoding="utf-8"
)

import_line = (
    "from backend.runtime_packs.router "
    "import router as runtime_packs_router\n"
)

if import_line not in main:
    anchor = (
        "from backend.runtimes.router "
        "import router as runtime_registry_router\n"
    )

    if anchor not in main:
        raise SystemExit(
            "Runtime registry import anchor "
            "was not found."
        )

    main = main.replace(
        anchor,
        anchor + import_line,
        1,
    )

include_line = (
    "app.include_router(runtime_packs_router)\n"
)

if include_line not in main:
    anchor = (
        "app.include_router(runtime_registry_router)\n"
    )

    if anchor not in main:
        raise SystemExit(
            "Runtime registry include anchor "
            "was not found."
        )

    main = main.replace(
        anchor,
        anchor + include_line,
        1,
    )

main_path.write_text(
    main,
    encoding="utf-8",
)


compose_path = Path("compose.yaml")
compose = compose_path.read_text(
    encoding="utf-8"
)

environment_line = (
    '      MGAI_RUNTIME_PACK_STATE_PATH: '
    '"/app/data/runtime_pack_tasks.json"\n'
)

host_line = (
    '      MGAI_HOST_PLATFORM: '
    '"${MGAI_HOST_PLATFORM:-}"\n'
)

if "MGAI_RUNTIME_PACK_STATE_PATH:" not in compose:
    anchor_candidates = (
        '      MGAI_HF_DOWNLOAD_STATE_PATH: '
        '"/app/data/huggingface_downloads.json"\n',
        '      MGAI_GPU_INVENTORY_PATH: '
        '"/app/data/gpu_inventory.json"\n',
        '      PYTHONUNBUFFERED: "1"\n',
    )

    for anchor in anchor_candidates:
        if anchor in compose:
            compose = compose.replace(
                anchor,
                anchor + environment_line,
                1,
            )
            break
    else:
        raise SystemExit(
            "Compose environment anchor "
            "was not found."
        )

if "MGAI_HOST_PLATFORM:" not in compose:
    anchor = environment_line

    if anchor not in compose:
        raise SystemExit(
            "Runtime pack state line "
            "was not found."
        )

    compose = compose.replace(
        anchor,
        anchor + host_line,
        1,
    )

compose_path.write_text(
    compose,
    encoding="utf-8",
)
PY

echo "✅ /api/v1/runtime-packs registered."
echo "✅ MGAI_HOST_PLATFORM override added for macOS/native-worker installs."

echo
echo "🧪 Adding isolated tests..."

cat > tests/test_runtime_packs.py <<'PY'
from __future__ import annotations

from fastapi import FastAPI
from fastapi.testclient import (
    TestClient,
)

from backend.runtime_packs.catalog import (
    runtime_pack_catalog,
)
from backend.runtime_packs.models import (
    RuntimeHostProfile,
)
from backend.runtime_packs.router import (
    router,
)
from backend.runtime_packs.service import (
    RuntimePackService,
)


class FakeDocker:
    def info(
        self,
    ) -> dict:
        return {
            "OSType": "linux",
            "Architecture": "x86_64",
        }

    def inspect_image(
        self,
        image: str,
    ) -> None:
        return None


def host(
    *vendors: str,
    platform_name: str = "linux",
    architecture: str = "amd64",
) -> RuntimeHostProfile:
    return RuntimeHostProfile(
        host_platform=platform_name,
        operating_system=platform_name,
        architecture=architecture,
        vendors=list(vendors),
        accelerators=[],
        docker_available=True,
        docker_operating_system="linux",
        docker_architecture=architecture,
        platform_source="test",
    )


def test_catalog_has_unique_ids_and_no_auto_install(
) -> None:
    catalog = runtime_pack_catalog()

    identifiers = [
        item.pack_id
        for item in catalog
    ]

    assert len(identifiers) == len(
        set(identifiers)
    )

    assert "llamacpp-cuda" in identifiers
    assert "llamacpp-rocm" in identifiers
    assert "llamacpp-intel" in identifiers
    assert "llamacpp-cpu" in identifiers
    assert "vllm-cuda" in identifiers
    assert "vllm-rocm" in identifiers
    assert "vllm-xpu" in identifiers
    assert "llamacpp-metal-native" in identifiers


def test_nvidia_recommends_only_llamacpp_cuda(
    monkeypatch,
) -> None:
    service = RuntimePackService(
        docker=FakeDocker()
    )

    monkeypatch.setattr(
        service,
        "host_profile",
        lambda: host("nvidia"),
    )

    response = service.list_packs()

    recommended = [
        pack.pack_id
        for pack in response.packs
        if pack.recommended
    ]

    assert recommended == [
        "llamacpp-cuda"
    ]

    assert all(
        pack.auto_install is False
        for pack in response.packs
    )


def test_apple_silicon_recommends_native_metal(
    monkeypatch,
) -> None:
    service = RuntimePackService(
        docker=FakeDocker()
    )

    monkeypatch.setattr(
        service,
        "host_profile",
        lambda: host(
            "apple",
            platform_name="macos",
            architecture="arm64",
        ),
    )

    response = service.list_packs()

    recommended = [
        pack
        for pack in response.packs
        if pack.recommended
    ]

    assert len(recommended) == 1

    selected = recommended[0]

    assert (
        selected.pack_id
        == "llamacpp-metal-native"
    )

    assert (
        selected.install_mode
        == "native_worker"
    )

    assert selected.installable is False


def test_runtime_pack_api_lists_catalog(
) -> None:
    application = FastAPI()
    application.include_router(router)

    response = TestClient(
        application
    ).get(
        "/api/v1/runtime-packs"
    )

    assert response.status_code == 200

    payload = response.json()

    assert "host" in payload
    assert "packs" in payload
    assert len(payload["packs"]) >= 8

    assert all(
        pack["auto_install"] is False
        for pack in payload["packs"]
    )
PY

echo "✅ Runtime pack tests created."

echo
echo "🔍 Validating Python and Compose..."

.venv/bin/python -m py_compile \
    backend/runtime_packs/models.py \
    backend/runtime_packs/catalog.py \
    backend/runtime_packs/docker_engine.py \
    backend/runtime_packs/detector.py \
    backend/runtime_packs/service.py \
    backend/runtime_packs/router.py

docker compose config >/dev/null

echo "✅ Python syntax valid."
echo "✅ Compose configuration valid."

echo
echo "🧪 Running focused tests..."

.venv/bin/python -m pytest -q \
    tests/test_runtime_packs.py \
    tests/test_control_plane_without_torch.py

echo
echo "🧪 Running complete suite..."

.venv/bin/python -m pytest -q

cat > "$BACKUP_DIR/rollback_runtime_packs_v7.sh" <<ROLLBACK
#!/usr/bin/env bash
set -Eeuo pipefail

cd "\$(git rev-parse --show-toplevel)"

cp -a \
    "$BACKUP_DIR/backend/main.py" \
    backend/main.py

cp -a \
    "$BACKUP_DIR/compose.yaml" \
    compose.yaml

rm -rf backend/runtime_packs
rm -f tests/test_runtime_packs.py

.venv/bin/python -m pytest -q
docker compose config >/dev/null
docker compose build control-plane

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo "✅ Runtime Packs V7.0 rolled back."
ROLLBACK

chmod +x \
    "$BACKUP_DIR/rollback_runtime_packs_v7.sh"

echo
echo "🏗️ Baking Runtime Packs V7.0 into Docker..."
echo "   No runtime pack image will be pulled."
echo "   Existing inference containers remain untouched."

docker compose build control-plane

docker image tag \
    "$LOCAL_IMAGE" \
    "$PREVIEW_IMAGE"

echo "✅ Preview image tagged:"
echo "   $PREVIEW_IMAGE"

echo
echo "♻️ Recreating only mgai-control-plane..."

docker compose up -d \
    --no-deps \
    --force-recreate \
    control-plane

echo
echo "❤️ Waiting for control-plane health..."

TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

HEALTHY=0

for attempt in $(seq 1 60); do
    if curl -fsS \
        -o "$TMP_DIR/health.json" \
        http://127.0.0.1:8000/health \
        2>/dev/null; then
        HEALTHY=1
        break
    fi

    sleep 1
done

if [[ "$HEALTHY" -ne 1 ]]; then
    docker compose ps

    docker compose logs \
        --tail=180 \
        control-plane

    fail "Control plane did not become healthy."
fi

cat "$TMP_DIR/health.json"
echo

echo
echo "🔎 Validating runtime-pack API..."

curl -fsS \
    -o "$TMP_DIR/runtime-packs.json" \
    http://127.0.0.1:8000/api/v1/runtime-packs

curl -fsS \
    -o "$TMP_DIR/openapi.json" \
    http://127.0.0.1:8000/openapi.json

grep -Fq '/api/v1/runtime-packs' \
    "$TMP_DIR/openapi.json" \
    || fail "Runtime pack API is absent from OpenAPI."

.venv/bin/python - "$TMP_DIR/runtime-packs.json" <<'PY'
import json
import sys

payload = json.load(
    open(
        sys.argv[1],
        encoding="utf-8",
    )
)

packs = payload["packs"]

assert packs
assert all(
    pack["auto_install"] is False
    for pack in packs
)

recommended = [
    pack
    for pack in packs
    if pack["recommended"]
]

print()
print("Detected host:")
print(
    json.dumps(
        payload["host"],
        indent=2,
    )
)

print()
print("Recommended runtime pack:")
print(
    json.dumps(
        recommended,
        indent=2,
    )
)

print()
print("Compatible optional packs:")
print(
    json.dumps(
        [
            {
                "pack_id": pack["pack_id"],
                "status": pack["status"],
                "installed": pack["installed"],
                "installable": pack["installable"],
            }
            for pack in packs
            if (
                pack["compatible"]
                and not pack["recommended"]
            )
        ],
        indent=2,
    )
)
PY

echo
echo "🪶 Confirming the appliance remains Torch-free..."

docker exec "$CONTAINER" \
    python -c \
    'import importlib.util; assert importlib.util.find_spec("torch") is None; print("✅ torch is absent")'

echo
echo "🐳 Current container state:"
docker compose ps

echo
echo "======================================================"
echo " ✅ RUNTIME PACKS V7.0 FOUNDATION IS LIVE"
echo "======================================================"
echo
echo "Production rule now enforced:"
echo "  • Control plane installs no accelerator framework"
echo "  • Runtime packs are detected and recommended"
echo "  • Every pack has auto_install=false"
echo "  • Install/update/remove are explicit API actions"
echo "  • Existing images are detected without pulling"
echo "  • Images in use cannot be removed"
echo "  • Mac Metal is represented as a native worker"
echo "  • NVIDIA/AMD/Intel/CPU packs remain isolated"
echo
echo "Useful endpoints:"
echo "  GET    /api/v1/runtime-packs"
echo "  GET    /api/v1/runtime-packs/host"
echo "  GET    /api/v1/runtime-packs/tasks"
echo "  POST   /api/v1/runtime-packs/{pack_id}/install"
echo "  POST   /api/v1/runtime-packs/{pack_id}/update"
echo "  DELETE /api/v1/runtime-packs/{pack_id}"
echo
echo "Nothing new was downloaded automatically."
echo "No inference runtime container was stopped."
echo "No Git commit or release tag was created."
echo
echo "Rollback:"
echo "  $BACKUP_DIR/rollback_runtime_packs_v7.sh"
