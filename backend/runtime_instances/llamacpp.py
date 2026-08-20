from __future__ import annotations

from pathlib import Path

from backend.runtime_instances.docker import (
    ManagedContainerSpec,
)
from backend.runtime_instances.models import (
    RuntimeInstance,
    RuntimePlacementAuthority,
)
from backend.runtime_binding.observational import (
    derive_current_runtime_binding,
)
from backend.runtime_binding.physical_runtime_correlation import (
    PhysicalRuntimeCorrelationEvidence,
)
from backend.runtime_binding.vulkan import (
    derive_vulkan_runtime_binding_from_correlation,
)
from backend.runtime_binding.vulkan_domain_binding import (
    derive_vulkan_runtime_binding_from_domain_membership,
)
from backend.runtime_binding.vulkan_domain_membership import (
    VulkanDomainMembershipEvidence,
)
from backend.runtime_binding.vulkan_layer_semantics import (
    VulkanRuntimeManagedLayerSemantics,
)


DEFAULT_LLAMACPP_IMAGE = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server-cuda"
)

DEFAULT_LLAMACPP_CPU_IMAGE = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server"
)

DEFAULT_LLAMACPP_VULKAN_IMAGE = (
    "ghcr.io/ggml-org/"
    "llama.cpp:server-vulkan"
)

LLAMACPP_RUNTIME_IMAGES = {
    "llamacpp-cuda": DEFAULT_LLAMACPP_IMAGE,
    "llamacpp-cpu": DEFAULT_LLAMACPP_CPU_IMAGE,
    "llamacpp-vulkan": DEFAULT_LLAMACPP_VULKAN_IMAGE,
}


def build_llamacpp_container_spec(
    instance: RuntimeInstance,
    *,
    host_models_directory: str,
    container_model_path: str | None = None,
    context_size: int | None = None,
    parallel: int = 1,
    vulkan_correlation: (
        PhysicalRuntimeCorrelationEvidence
        | None
    ) = None,
    vulkan_domain_membership: (
        VulkanDomainMembershipEvidence
        | None
    ) = None,
    vulkan_layer_semantics: (
        VulkanRuntimeManagedLayerSemantics
        | None
    ) = None,
) -> ManagedContainerSpec:
    # RUNTIME_EXECUTION_CONTRACT_V2_2A
    effective_context_size = (
        instance.context_size
        if context_size is None
        else context_size
    )

    if effective_context_size < 1:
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

    if (
        instance.runtime_id
        not in LLAMACPP_RUNTIME_IMAGES
    ):
        raise ValueError(
            "Unsupported managed llama.cpp runtime: "
            f"{instance.runtime_id}"
        )

    # VULKAN_MANAGED_BUILDER_CONSUMPTION_V2_4D4D4A2
    #
    # A Vulkan RuntimeInstance is not executable merely
    # because it contains a physical GPU ID.
    #
    # The managed builder requires the independently proven
    # D4D3 physical/runtime correlation evidence and routes
    # that evidence through the frozen A1 Vulkan binding
    # derivation.
    if instance.runtime_id == "llamacpp-vulkan":
        vulkan_evidence_count = sum(
            evidence is not None
            for evidence in (
                vulkan_correlation,
                vulkan_domain_membership,
                vulkan_layer_semantics,
            )
        )

        if vulkan_evidence_count > 1:
            raise ValueError(
                "Managed llama.cpp Vulkan evidence modes are "
                "mutually exclusive; not both or multiple "
                "may be supplied."
            )

        if vulkan_evidence_count == 0:
            raise ValueError(
                "Managed llama.cpp Vulkan requires "
                "physical/runtime correlation evidence, "
                "confirmed domain membership evidence, or "
                "runtime-managed layer semantics."
            )

        multi_device_evidence = (
            vulkan_domain_membership is not None
            or vulkan_layer_semantics is not None
        )

        if multi_device_evidence:
            if len(instance.gpu_devices) < 2:
                raise ValueError(
                    "Multi-device Vulkan evidence requires "
                    "at least two physical GPUs."
                )

            if (
                instance.placement_authority
                != RuntimePlacementAuthority.RUNTIME_FIT
            ):
                raise ValueError(
                    "Multi-device Vulkan is runtime_fit only."
                )

            if instance.tensor_split:
                raise ValueError(
                    "Multi-device Vulkan does not accept "
                    "tensor_split yet."
                )

        elif len(instance.gpu_devices) != 1:
            raise ValueError(
                "V2.4D4D4A2 managed Vulkan supports "
                "exactly one physical GPU."
            )

        if instance.fit_target_mb:
            raise ValueError(
                "Managed Vulkan does not accept "
                "fit_target_mb yet."
            )

    elif (
        vulkan_correlation is not None
        or vulkan_domain_membership is not None
        or vulkan_layer_semantics is not None
    ):
        raise ValueError(
            "Vulkan evidence may only be supplied for "
            "llamacpp-vulkan."
        )

    if (
        instance.runtime_id == "llamacpp-cpu"
        and instance.gpu_devices
    ):
        raise ValueError(
            "llamacpp-cpu instances must not "
            "request GPU devices."
        )

    if (
        instance.runtime_id == "llamacpp-cpu"
        and instance.fit_target_mb
    ):
        raise ValueError(
            "llamacpp-cpu instances must not "
            "request GPU fit targets."
        )

    if (
        instance.fit_target_mb
        and len(instance.fit_target_mb)
        != len(instance.gpu_devices)
    ):
        raise ValueError(
            "fit_target_mb must contain exactly "
            "one margin for each GPU device."
        )

    explicit_placement = (
        instance.placement_authority
        == RuntimePlacementAuthority.MGAI_EXPLICIT
    )

    if explicit_placement:
        if instance.runtime_id == "llamacpp-cpu":
            raise ValueError(
                "CPU llama.cpp instances cannot use "
                "MGAI explicit GPU placement."
            )

        if not instance.gpu_devices:
            raise ValueError(
                "MGAI explicit placement requires "
                "at least one GPU device."
            )

        if instance.runtime_id == "llamacpp-vulkan":
            if instance.gpu_layers is not None:
                raise ValueError(
                    "Vulkan MGAI explicit placement selects "
                    "the physical device only and does not "
                    "accept gpu_layers."
                )

        elif instance.gpu_layers is None:
            raise ValueError(
                "MGAI explicit placement requires "
                "gpu_layers."
            )

    elif instance.gpu_layers is not None:
        raise ValueError(
            "gpu_layers requires placement_authority="
            "'mgai_explicit'."
        )

    # RUNTIME_BINDING_INTEGRATION_V2_4D4C
    #
    # RuntimeInstance continues to persist physical placement.
    # RuntimeBindingPlan owns translation of that placement
    # into backend-local Docker/environment/device binding.
    if instance.runtime_id == "llamacpp-vulkan":
        binding_backend = "vulkan"

        if vulkan_layer_semantics is not None:
            binding = (
                derive_vulkan_runtime_binding_from_domain_membership(
                    membership=(
                        vulkan_layer_semantics.membership
                    ),
                )
            )
        elif vulkan_domain_membership is not None:
            binding = (
                derive_vulkan_runtime_binding_from_domain_membership(
                    membership=vulkan_domain_membership,
                )
            )
        else:
            assert vulkan_correlation is not None

            binding = (
                derive_vulkan_runtime_binding_from_correlation(
                    correlation=vulkan_correlation,
                )
            )

    else:
        binding_backend = (
            "cpu"
            if instance.runtime_id
            == "llamacpp-cpu"
            else "cuda"
        )

        binding = derive_current_runtime_binding(
            runtime_id=instance.runtime_id,
            backend=binding_backend,
            physical_device_ids=list(
                instance.gpu_devices
            ),
        )

    if binding is None:
        raise ValueError(
            "No managed runtime binding exists for "
            f"{instance.runtime_id}."
        )

    if binding.runtime_id != instance.runtime_id:
        raise RuntimeError(
            "Runtime binding changed runtime identity."
        )

    if binding.backend != binding_backend:
        raise RuntimeError(
            "Runtime binding changed backend identity."
        )

    if (
        binding.physical_device_ids
        != list(
            instance.gpu_devices
        )
    ):
        raise RuntimeError(
            "Runtime binding changed physical "
            "device ordering."
        )

    command: list[str] = [
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--model",
        model_path,
        "--alias",
        instance.model_name,
        "--ctx-size",
        str(effective_context_size),
        "--parallel",
        str(parallel),
    ]

    if explicit_placement:
        if instance.runtime_id == "llamacpp-vulkan":
            command.extend(
                [
                    "--fit",
                    "on",
                ]
            )
        else:
            command.extend(
                [
                    "--gpu-layers",
                    str(instance.gpu_layers),
                    "--fit",
                    "off",
                ]
            )
    else:
        command.extend(
            [
                "--fit",
                "on",
            ]
        )

    if binding.runtime_device_names:
        command.extend(
            [
                "--device",
                ",".join(
                    binding.runtime_device_names
                ),
            ]
        )

        # llama.cpp --fit-target is a target free-memory
        # margin per selected device. These values are the
        # same scheduler reserves used to calculate safe
        # allocatable VRAM.
        if (
            not explicit_placement
            and instance.fit_target_mb
        ):
            command.extend(
                [
                    "--fit-target",
                    ",".join(
                        str(value)
                        for value
                        in instance.fit_target_mb
                    ),
                ]
            )

    # C2C2 explicitly consumes the frozen C2C1 semantics.
    #
    # C2B2 domain-membership consumption remains geometry-free.
    # Only an explicit C2C1 semantics object may authorize
    # --split-mode layer for multi-device Vulkan.
    if vulkan_layer_semantics is not None:
        command.extend(
            [
                "--split-mode",
                vulkan_layer_semantics.split_mode,
            ]
        )

    elif (
        len(instance.gpu_devices) > 1
        and instance.runtime_id != "llamacpp-vulkan"
    ):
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
            or LLAMACPP_RUNTIME_IMAGES[
                instance.runtime_id
            ]
        ),
        container_name=(
            instance.container_name
        ),
        host_port=instance.host_port,
        container_port=8080,
        # CUDA_BINDING_V2_3A5_1
        #
        # Docker DeviceRequests remain container-level GPU
        # authority. D4C obtains the exact ordered IDs from
        # the frozen runtime-binding contract.
        gpu_devices=tuple(
            binding.docker_gpu_device_ids
        ),

        # BINDING_DEVICE_PATH_THREADING_V2_4D4D2
        #
        # RuntimeBindingPlan owns backend-local device
        # passthrough intent.
        #
        # The generic Docker layer introduced by D4D1 owns
        # conversion of these paths into repeated:
        #
        #   --device /dev/...
        #
        # Current CUDA and CPU bindings both provide an empty
        # path list, so this is behavior-neutral today.
        container_device_paths=tuple(
            binding.container_device_paths
        ),

        # RuntimeBindingPlan owns backend-local environment.
        #
        # For CUDA this remains exactly:
        #
        #   CUDA_VISIBLE_DEVICES=<ordered physical UUIDs>
        #
        # CPU produces an empty environment.
        environment=tuple(
            f"{key}={value}"
            for key, value
            in binding.environment.items()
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
