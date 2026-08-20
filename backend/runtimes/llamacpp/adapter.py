import shlex
from pathlib import Path

from backend.cache.tuning import (
    resolve_image_digest,
    restore_tuning_profile,
)
from backend.hardware.capabilities import (
    build_capability_snapshot,
)
from backend.planner.heterogeneous import (
    plan_heterogeneous_split,
)
from backend.runtime_binding.observational import (
    derive_current_runtime_binding,
)
from backend.schemas.capabilities import (
    HardwareCapabilitySnapshot,
)
from backend.schemas.planner import (
    HeterogeneousSplitRequest,
)
from backend.schemas.runtime import (
    LlamaCppLaunchSpec,
    LlamaCppLaunchSpecRequest,
)


ADAPTER_VERSION = "llamacpp-docker-v1"
CONTAINER_MODEL_DIRECTORY = "/models"
CONTAINER_PORT = 8080


def _validate_model_path(
    raw_path: str,
) -> Path:
    model_path = Path(
        raw_path
    ).expanduser()

    if not model_path.is_absolute():
        raise ValueError(
            "model_path must be an absolute host path."
        )

    model_path = model_path.resolve()

    if not model_path.exists():
        raise ValueError(
            f"Model file does not exist: {model_path}"
        )

    if not model_path.is_file():
        raise ValueError(
            f"Model path is not a regular file: {model_path}"
        )

    if (
        model_path.suffix.lower()
        != ".gguf"
    ):
        raise ValueError(
            "The llama.cpp adapter accepts only GGUF model files."
        )

    return model_path


def _replace_flag(
    arguments: list[str],
    flag: str,
    value: str,
) -> None:
    try:
        index = arguments.index(
            flag
        )

    except ValueError:
        return

    if index + 1 < len(arguments):
        arguments[
            index + 1
        ] = value


def _apply_restored_profile(
    spec: LlamaCppLaunchSpec,
) -> LlamaCppLaunchSpec:
    if spec.status != "ready":
        return spec

    payload = spec.model_dump(
        mode="json"
    )

    decision = (
        restore_tuning_profile(
            payload,
            image_digest=
                resolve_image_digest(
                    spec.image
                ),
        )
    )

    if (
        decision.get("status")
        != "restored"
    ):
        return spec

    winner = (
        decision
        .get("profile", {})
        .get("winner")
        or {}
    )

    tensor_split = winner.get(
        "tensor_split"
    )

    if not tensor_split:
        return spec

    _replace_flag(
        spec.server_arguments,
        "--tensor-split",
        tensor_split,
    )

    _replace_flag(
        spec.command,
        "--tensor-split",
        tensor_split,
    )

    spec.shell_command = shlex.join(
        spec.command
    )

    spec.profile_source = (
        "restored_cache"
    )

    spec.tuning_required = False

    spec.tuning_fingerprint = (
        decision.get("fingerprint")
    )

    spec.warnings.append(
        "Restored validated tensor split "
        f"{tensor_split} from cache."
    )

    values = [
        float(item)
        for item
        in tensor_split.split(",")
    ]

    if (
        len(values)
        == len(
            spec.plan.assignments
        )
    ):
        for (
            assignment,
            value,
        ) in zip(
            spec.plan.assignments,
            values,
        ):
            assignment.split_fraction = (
                round(
                    value,
                    6,
                )
            )

            assignment.split_percent = (
                round(
                    value * 100,
                    2,
                )
            )

        spec.plan.tensor_split = (
            tensor_split
        )

    return spec


def build_llamacpp_launch_spec(
    request: LlamaCppLaunchSpecRequest,
    capabilities:
        HardwareCapabilitySnapshot
        | None = None,
) -> LlamaCppLaunchSpec:
    model_path = (
        _validate_model_path(
            request.model_path
        )
    )

    snapshot = (
        capabilities
        or build_capability_snapshot()
    )

    plan = (
        plan_heterogeneous_split(
            HeterogeneousSplitRequest(
                model_vram_mb=
                    request.model_vram_mb,
                goal=request.goal,
            ),
            snapshot,
        )
    )

    warnings = list(
        plan.warnings
    )

    if request.split_mode == "row":
        warnings.append(
            "Row split mode may be sensitive to PCIe communication "
            "overhead on heterogeneous GPUs."
        )

    if request.split_mode == "tensor":
        warnings.append(
            "Tensor split mode is experimental and may not be stable "
            "for every model and GPU combination."
        )

    if plan.status != "ready":
        return LlamaCppLaunchSpec(
            adapter_version=
                ADAPTER_VERSION,
            status="planning_failed",
            image=request.image,
            container_name=
                request.container_name,
            host_model_path=
                str(model_path),
            host_port=
                request.host_port,
            environment={},
            docker_arguments=[],
            server_arguments=[],
            command=[],
            plan=plan,
            warnings=warnings,
        )

    if (
        not plan
        .cuda_visible_devices
    ):
        raise RuntimeError(
            "Ready planner result has no GPU UUID ordering."
        )

    if not plan.tensor_split:
        raise RuntimeError(
            "Ready planner result has no tensor split."
        )

    gpu_count = len(
        plan.assignments
    )

    if gpu_count == 0:
        raise RuntimeError(
            "Ready planner result has no GPU assignments."
        )

    # RUNTIME_BINDING_INTEGRATION_V2_4D4C
    #
    # Placement remains planner-owned.
    #
    # D4C routes the already-frozen CUDA physical->runtime
    # mapping through RuntimeBindingPlan without changing
    # device order, Docker GPU requests, or CUDA ordinals.
    physical_device_ids = [
        assignment.gpu_id
        for assignment
        in plan.assignments
    ]

    binding = derive_current_runtime_binding(
        runtime_id="llamacpp-cuda",
        backend="cuda",
        physical_device_ids=(
            physical_device_ids
        ),
    )

    if binding is None:
        raise RuntimeError(
            "No runtime binding exists for "
            "llamacpp-cuda."
        )

    visible_devices = (
        binding.environment.get(
            "CUDA_VISIBLE_DEVICES"
        )
    )

    if not visible_devices:
        raise RuntimeError(
            "CUDA runtime binding has no "
            "CUDA_VISIBLE_DEVICES."
        )

    # Preserve the frozen planner/binding positional
    # invariant while the planner still carries its legacy
    # CUDA-visible field.
    if (
        visible_devices
        != plan.cuda_visible_devices
    ):
        raise RuntimeError(
            "CUDA runtime binding order does not "
            "match planner GPU ordering."
        )

    runtime_devices = ",".join(
        binding.runtime_device_names
    )

    container_model_path = (
        f"{CONTAINER_MODEL_DIRECTORY}/"
        f"{model_path.name}"
    )

    environment = dict(
        binding.environment
    )

    docker_gpu_devices = ",".join(
        binding.docker_gpu_device_ids
    )

    docker_arguments = [
        "run",
        "--name",
        request.container_name,
        "--gpus",
        (
            '"device='
            f"{docker_gpu_devices}"
            '"'
        ),
        "--ipc=host",
        "-p",
        (
            f"{request.host_port}:"
            f"{CONTAINER_PORT}"
        ),
        "-e",
        (
            "CUDA_VISIBLE_DEVICES="
            f"{visible_devices}"
        ),
        "--mount",
        (
            "type=bind,"
            f"src={model_path.parent},"
            f"dst={CONTAINER_MODEL_DIRECTORY},"
            "readonly"
        ),
        request.image,
    ]

    server_arguments = [
        "--model",
        container_model_path,
        "--host",
        "0.0.0.0",
        "--port",
        str(CONTAINER_PORT),
        "--ctx-size",
        str(
            request.context_size
        ),
        "--parallel",
        str(
            request.parallel_slots
        ),
        "--n-gpu-layers",
        "all",
        "--device",
        runtime_devices,
        "--split-mode",
        request.split_mode,
        "--tensor-split",
        plan.tensor_split,
        "--fit",
        request.fit,
    ]

    command = [
        "docker",
        *docker_arguments,
        *server_arguments,
    ]

    spec = LlamaCppLaunchSpec(
        adapter_version=
            ADAPTER_VERSION,
        status="ready",
        image=request.image,
        container_name=
            request.container_name,
        host_model_path=
            str(model_path),
        container_model_path=
            container_model_path,
        host_port=
            request.host_port,
        container_port=
            CONTAINER_PORT,
        environment=
            environment,
        docker_arguments=
            docker_arguments,
        server_arguments=
            server_arguments,
        command=
            command,
        shell_command=
            shlex.join(command),
        plan=
            plan,
        warnings=
            warnings,
    )

    return _apply_restored_profile(
        spec
    )
