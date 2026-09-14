#!/usr/bin/env bash
set -Eeuo pipefail

echo "🔥 Installing runtime instance auto-provisioning..."

if [[ ! -f backend/runtime_instances/docker.py ]]; then
    echo "❌ Missing backend/runtime_instances/docker.py"
    exit 1
fi

if [[ ! -f backend/runtime_instances/lifecycle.py ]]; then
    echo "❌ Missing backend/runtime_instances/lifecycle.py"
    exit 1
fi

mkdir -p .backups/runtime-instances-batch-2b
mkdir -p backend/runtime_instances
mkdir -p tests

cp backend/runtime_instances/docker.py \
   .backups/runtime-instances-batch-2b/docker.py

cp backend/runtime_instances/lifecycle.py \
   .backups/runtime-instances-batch-2b/lifecycle.py

python <<'PY'
from pathlib import Path


docker_path = Path(
    "backend/runtime_instances/docker.py"
)

docker_text = docker_path.read_text(
    encoding="utf-8"
)


managed_spec_block = '''

@dataclass(frozen=True)
class ManagedContainerSpec:
    image: str
    container_name: str

    host_port: int
    container_port: int = 8080

    command: tuple[str, ...] = ()
    gpu_devices: tuple[str, ...] = ()
    volumes: tuple[str, ...] = ()
    environment: tuple[str, ...] = ()
    labels: tuple[str, ...] = ()

    ipc_host: bool = True
    shm_size: str | None = "8g"


class RuntimeImagePullError(Exception):
    pass


class RuntimeContainerCreateError(Exception):
    pass
'''


if "class ManagedContainerSpec:" not in docker_text:
    marker = (
        "class RuntimeInstanceDockerManager:"
    )

    if marker not in docker_text:
        raise RuntimeError(
            "Could not locate "
            "RuntimeInstanceDockerManager."
        )

    docker_text = docker_text.replace(
        marker,
        managed_spec_block
        + "\n\n"
        + marker,
        1,
    )


docker_methods = '''
    def image_exists(
        self,
        image: str,
    ) -> bool:
        try:
            result = self._run(
                [
                    "docker",
                    "image",
                    "inspect",
                    image,
                ]
            )
        except (
            FileNotFoundError,
            subprocess.TimeoutExpired,
            OSError,
        ):
            return False

        return result.returncode == 0

    def pull_image(
        self,
        image: str,
    ) -> ContainerOperationResult:
        try:
            result = self._run(
                [
                    "docker",
                    "pull",
                    image,
                ],
                timeout=1800,
            )
        except FileNotFoundError:
            return ContainerOperationResult(
                success=False,
                error=(
                    "Docker CLI is not installed "
                    "or unavailable in PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return ContainerOperationResult(
                success=False,
                error=(
                    f"Pulling Docker image "
                    f"'{image}' timed out."
                ),
            )
        except OSError as exc:
            return ContainerOperationResult(
                success=False,
                error=str(exc),
            )

        output = "\\n".join(
            part.strip()
            for part in (
                result.stdout,
                result.stderr,
            )
            if part.strip()
        )

        if result.returncode != 0:
            return ContainerOperationResult(
                success=False,
                output=output,
                error=(
                    result.stderr.strip()
                    or (
                        f"Could not pull image "
                        f"'{image}'."
                    )
                ),
            )

        return ContainerOperationResult(
            success=True,
            output=output,
        )

    def ensure_image(
        self,
        image: str,
    ) -> ContainerOperationResult:
        if self.image_exists(image):
            return ContainerOperationResult(
                success=True,
                output=(
                    "Image already installed."
                ),
            )

        return self.pull_image(image)

    def create_container(
        self,
        spec: ManagedContainerSpec,
    ) -> ContainerOperationResult:
        command = [
            "docker",
            "create",
            "--name",
            spec.container_name,
        ]

        command.extend(
            [
                "--label",
                "mgai.managed=true",
            ]
        )

        for label in spec.labels:
            command.extend(
                [
                    "--label",
                    label,
                ]
            )

        command.extend(
            [
                "-p",
                (
                    f"{spec.host_port}:"
                    f"{spec.container_port}"
                ),
            ]
        )

        if spec.gpu_devices:
            command.extend(
                [
                    "--gpus",
                    (
                        "device="
                        + ",".join(
                            spec.gpu_devices
                        )
                    ),
                ]
            )

        if spec.ipc_host:
            command.append("--ipc=host")

        if spec.shm_size:
            command.extend(
                [
                    "--shm-size",
                    spec.shm_size,
                ]
            )

        for volume in spec.volumes:
            command.extend(
                [
                    "--volume",
                    volume,
                ]
            )

        for variable in spec.environment:
            command.extend(
                [
                    "--env",
                    variable,
                ]
            )

        command.append(spec.image)
        command.extend(spec.command)

        try:
            result = self._run(
                command,
                timeout=120,
            )
        except FileNotFoundError:
            return ContainerOperationResult(
                success=False,
                error=(
                    "Docker CLI is not installed "
                    "or unavailable in PATH."
                ),
            )
        except subprocess.TimeoutExpired:
            return ContainerOperationResult(
                success=False,
                error=(
                    "Docker container creation "
                    "timed out."
                ),
            )
        except OSError as exc:
            return ContainerOperationResult(
                success=False,
                error=str(exc),
            )

        output = "\\n".join(
            part.strip()
            for part in (
                result.stdout,
                result.stderr,
            )
            if part.strip()
        )

        if result.returncode != 0:
            return ContainerOperationResult(
                success=False,
                output=output,
                error=(
                    result.stderr.strip()
                    or (
                        "Docker container creation "
                        "failed."
                    )
                ),
            )

        container_id = result.stdout.strip()

        if not container_id:
            return ContainerOperationResult(
                success=False,
                output=output,
                error=(
                    "Docker created the container "
                    "but did not return a "
                    "container ID."
                ),
            )

        return ContainerOperationResult(
            success=True,
            output=container_id,
        )

'''


if "    def ensure_image(" not in docker_text:
    marker = "    def _simple_operation("

    if marker not in docker_text:
        raise RuntimeError(
            "Could not locate "
            "_simple_operation in docker.py."
        )

    docker_text = docker_text.replace(
        marker,
        docker_methods + marker,
        1,
    )


docker_path.write_text(
    docker_text,
    encoding="utf-8",
)


lifecycle_path = Path(
    "backend/runtime_instances/lifecycle.py"
)

lifecycle_text = lifecycle_path.read_text(
    encoding="utf-8"
)


old_import = '''from backend.runtime_instances.docker import (
    ContainerInspection,
    RuntimeInstanceDockerManager,
)'''

new_import = '''from backend.runtime_instances.docker import (
    ContainerInspection,
    ManagedContainerSpec,
    RuntimeInstanceDockerManager,
)'''


if "ManagedContainerSpec," not in lifecycle_text:
    if old_import not in lifecycle_text:
        raise RuntimeError(
            "Could not locate Docker imports "
            "in lifecycle.py."
        )

    lifecycle_text = lifecycle_text.replace(
        old_import,
        new_import,
        1,
    )


provision_method = '''
    def provision_and_start(
        self,
        instance_id: str,
        *,
        spec: ManagedContainerSpec,
    ) -> RuntimeInstance:
        instance = (
            self.instance_service.require_instance(
                instance_id
            )
        )

        if (
            spec.container_name
            != instance.container_name
        ):
            raise RuntimeInstanceValidationError(
                "Container specification name must "
                "match the managed instance name."
            )

        existing_reference = (
            instance.container_id
            or instance.container_name
        )

        existing = (
            self.docker_manager.inspect_container(
                existing_reference
            )
        )

        if existing.error:
            self.instance_service.mark_error(
                instance_id,
                error=existing.error,
            )

            raise RuntimeInstanceDockerError(
                existing.error
            )

        if existing.exists:
            if existing.container_id:
                self.instance_service.update_instance(
                    instance_id,
                    RuntimeInstanceUpdate(
                        container_id=(
                            existing.container_id
                        ),
                        container_name=(
                            existing.container_name
                            or instance.container_name
                        ),
                        image=(
                            existing.image
                            or spec.image
                        ),
                        image_id=(
                            existing.image_id
                        ),
                        error=None,
                    ),
                )

            if existing.running:
                return self.reconcile_instance(
                    instance_id
                )

            return self.start_instance(
                instance_id
            )

        image_result = (
            self.docker_manager.ensure_image(
                spec.image
            )
        )

        if not image_result.success:
            error = (
                image_result.error
                or (
                    "Could not install runtime "
                    f"image '{spec.image}'."
                )
            )

            self.instance_service.mark_error(
                instance_id,
                error=error,
            )

            raise RuntimeInstanceDockerError(
                error
            )

        create_result = (
            self.docker_manager.create_container(
                spec
            )
        )

        if not create_result.success:
            error = (
                create_result.error
                or (
                    "Docker container creation "
                    "failed."
                )
            )

            self.instance_service.mark_error(
                instance_id,
                error=error,
            )

            raise RuntimeInstanceDockerError(
                error
            )

        container_id = (
            create_result.output.strip()
        )

        self.instance_service.update_instance(
            instance_id,
            RuntimeInstanceUpdate(
                container_id=container_id,
                container_name=(
                    spec.container_name
                ),
                image=spec.image,
                status=(
                    RuntimeInstanceStatus.CREATED
                ),
                health=(
                    RuntimeInstanceHealth.UNKNOWN
                ),
                error=None,
            ),
        )

        return self.start_instance(
            instance_id
        )

'''


if "    def provision_and_start(" not in lifecycle_text:
    marker = "    def get_logs("

    if marker not in lifecycle_text:
        raise RuntimeError(
            "Could not locate get_logs "
            "in lifecycle.py."
        )

    lifecycle_text = lifecycle_text.replace(
        marker,
        provision_method + marker,
        1,
    )


lifecycle_path.write_text(
    lifecycle_text,
    encoding="utf-8",
)

print("✅ Patched docker.py")
print("✅ Patched lifecycle.py")
PY


cat > backend/runtime_instances/llamacpp.py <<'PY'
from __future__ import annotations

from pathlib import Path

from backend.runtime_instances.docker import (
    ManagedContainerSpec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
)


DEFAULT_LLAMACPP_IMAGE = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server-cuda"
)


def build_llamacpp_container_spec(
    instance: RuntimeInstance,
    *,
    host_models_directory: str,
    container_model_path: str | None = None,
    context_size: int = 8192,
    parallel: int = 1,
) -> ManagedContainerSpec:
    if context_size < 1:
        raise ValueError(
            "context_size must be positive"
        )

    if parallel < 1:
        raise ValueError(
            "parallel must be positive"
        )

    host_models = Path(
        host_models_directory
    ).expanduser().resolve()

    if not host_models.exists():
        raise ValueError(
            "Host models directory does not "
            f"exist: {host_models}"
        )

    if not host_models.is_dir():
        raise ValueError(
            "Host models path is not a "
            f"directory: {host_models}"
        )

    model_path = (
        container_model_path
        or instance.model_path
    )

    command: list[str] = [
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--model",
        model_path,
        "--ctx-size",
        str(context_size),
        "--parallel",
        str(parallel),
        "--n-gpu-layers",
        "all",
    ]

    if instance.gpu_devices:
        command.extend(
            [
                "--device",
                ",".join(
                    f"CUDA{index}"
                    for index, _
                    in enumerate(
                        instance.gpu_devices
                    )
                ),
            ]
        )

    if len(instance.gpu_devices) > 1:
        command.extend(
            [
                "--split-mode",
                "layer",
            ]
        )

        if instance.tensor_split:
            command.extend(
                [
                    "--tensor-split",
                    ",".join(
                        str(value)
                        for value
                        in instance.tensor_split
                    ),
                ]
            )

    return ManagedContainerSpec(
        image=(
            instance.image
            or DEFAULT_LLAMACPP_IMAGE
        ),
        container_name=(
            instance.container_name
        ),
        host_port=instance.host_port,
        container_port=8080,
        gpu_devices=tuple(
            instance.gpu_devices
        ),
        volumes=(
            f"{host_models}:/models:ro",
        ),
        command=tuple(command),
        labels=(
            (
                "mgai.instance_id="
                f"{instance.instance_id}"
            ),
            (
                "mgai.runtime_id="
                f"{instance.runtime_id}"
            ),
            (
                "mgai.model_name="
                f"{instance.model_name}"
            ),
        ),
    )
PY


cat > tests/test_runtime_instance_provisioning.py <<'PY'
from __future__ import annotations

from backend.runtime_instances.docker import (
    ContainerInspection,
    ContainerOperationResult,
    ManagedContainerSpec,
)
from backend.runtime_instances.lifecycle import (
    RuntimeInstanceLifecycleService,
)
from backend.runtime_instances.models import (
    RuntimeInstanceCreate,
    RuntimeInstanceStatus,
)
from backend.runtime_instances.service import (
    RuntimeInstanceService,
)
from backend.runtime_instances.store import (
    RuntimeInstanceStore,
)


class FakeProvisioningDocker:
    def __init__(self) -> None:
        self.image_installed = False
        self.container_exists = False
        self.running = False

        self.pull_count = 0
        self.create_count = 0
        self.start_count = 0

        self.container_name = "mgai-test"
        self.image = "test-image"

    def inspect_container(
        self,
        container_reference: str,
    ) -> ContainerInspection:
        if not self.container_exists:
            return ContainerInspection(
                exists=False
            )

        return ContainerInspection(
            exists=True,
            container_id="container-123",
            container_name=self.container_name,
            image=self.image,
            image_id="sha256:test",
            state=(
                "running"
                if self.running
                else "created"
            ),
            running=self.running,
            health=(
                "healthy"
                if self.running
                else None
            ),
            exit_code=0,
        )

    def image_exists(
        self,
        image: str,
    ) -> bool:
        return self.image_installed

    def pull_image(
        self,
        image: str,
    ) -> ContainerOperationResult:
        self.pull_count += 1
        self.image_installed = True

        return ContainerOperationResult(
            success=True,
            output="pulled",
        )

    def ensure_image(
        self,
        image: str,
    ) -> ContainerOperationResult:
        if self.image_exists(image):
            return ContainerOperationResult(
                success=True,
                output="already installed",
            )

        return self.pull_image(image)

    def create_container(
        self,
        spec: ManagedContainerSpec,
    ) -> ContainerOperationResult:
        self.create_count += 1
        self.container_exists = True
        self.container_name = (
            spec.container_name
        )
        self.image = spec.image

        return ContainerOperationResult(
            success=True,
            output="container-123",
        )

    def start_container(
        self,
        container_reference: str,
    ) -> ContainerOperationResult:
        self.start_count += 1
        self.running = True

        return ContainerOperationResult(
            success=True,
            output="started",
        )


def build_services(tmp_path):
    instance_service = RuntimeInstanceService(
        store=RuntimeInstanceStore(
            tmp_path / "instances.json"
        )
    )

    docker = FakeProvisioningDocker()

    lifecycle = RuntimeInstanceLifecycleService(
        instance_service=instance_service,
        docker_manager=docker,
    )

    instance = instance_service.create_instance(
        RuntimeInstanceCreate(
            runtime_id="llamacpp-cuda",
            model_path="/models/test.gguf",
            model_name="test",
            host_port=8090,
        )
    )

    spec = ManagedContainerSpec(
        image="test-image",
        container_name=(
            instance.container_name
        ),
        host_port=8090,
        command=(
            "--model",
            "/models/test.gguf",
        ),
    )

    return (
        lifecycle,
        docker,
        instance,
        spec,
    )


def test_first_launch_pulls_creates_and_starts(
    tmp_path,
) -> None:
    (
        lifecycle,
        docker,
        instance,
        spec,
    ) = build_services(tmp_path)

    running = lifecycle.provision_and_start(
        instance.instance_id,
        spec=spec,
    )

    assert docker.pull_count == 1
    assert docker.create_count == 1
    assert docker.start_count == 1
    assert running.status == (
        RuntimeInstanceStatus.RUNNING
    )
    assert running.container_id == (
        "container-123"
    )


def test_second_launch_reuses_container(
    tmp_path,
) -> None:
    (
        lifecycle,
        docker,
        instance,
        spec,
    ) = build_services(tmp_path)

    lifecycle.provision_and_start(
        instance.instance_id,
        spec=spec,
    )

    lifecycle.provision_and_start(
        instance.instance_id,
        spec=spec,
    )

    assert docker.pull_count == 1
    assert docker.create_count == 1
    assert docker.start_count == 1


def test_installed_image_is_not_pulled(
    tmp_path,
) -> None:
    (
        lifecycle,
        docker,
        instance,
        spec,
    ) = build_services(tmp_path)

    docker.image_installed = True

    lifecycle.provision_and_start(
        instance.instance_id,
        spec=spec,
    )

    assert docker.pull_count == 0
    assert docker.create_count == 1
    assert docker.start_count == 1
PY


echo
echo "🔍 Compiling..."
python -m compileall \
    backend/runtime_instances \
    tests/test_runtime_instance_provisioning.py

echo
echo "🧪 Running provisioning tests..."
pytest -q \
    tests/test_runtime_instance_provisioning.py

echo
echo "🧪 Running complete test suite..."
pytest -q

echo
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo "✅ Runtime auto-provisioning installed"
echo "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"
echo
echo "First launch:"
echo "  pull image → create container → start"
echo
echo "Later launches:"
echo "  reuse container → start automatically"
echo
echo "Backups:"
echo "  .backups/runtime-instances-batch-2b/"
