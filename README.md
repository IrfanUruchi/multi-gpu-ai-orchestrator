# Multi-GPU AI Orchestrator

Multi-GPU AI Orchestrator is a Docker-native control plane for local AI inference.

It keeps the shipped control plane lightweight while heavyweight inference engines are installed and managed separately through explicit Runtime Packs.

The control plane provides hardware discovery, model discovery, automatic execution planning, RuntimeInstance lifecycle management, a built-in management UI, and an OpenAI-compatible chat surface.

## v1.0 architecture

    Docker image
        |
        v
    MGAI control plane + UI
        |
        v
    local hardware + model discovery
        |
        v
    automatic planner
        |
        v
    explicit Runtime Packs
        |
        v
    managed inference containers

The base control-plane image does not bundle PyTorch, TensorFlow, Transformers, vLLM, CUDA inference libraries, ROCm inference stacks, or other heavyweight model runtimes.

## Requirements

All installations require:

- Docker Engine or Docker Desktop
- Docker Compose v2
- access to the local Docker socket
- an absolute host directory containing models
- a separate writable host directory for managed downloads

NVIDIA acceleration additionally requires working Docker GPU support.

CPU-only systems do not require NVIDIA support.

## Configure

Create the local environment file:

    cp .env.example .env

Edit at least:

    MGAI_MODEL_DIR=/absolute/path/to/models
    MGAI_MODEL_DOWNLOAD_DIR=/absolute/path/to/mgai-downloads

Create the download directory before starting MGAI.

Both paths must be absolute host paths.

MGAI mounts model paths at the same absolute path inside the control-plane container. Runtime Packs are created through the host Docker daemon, so host/container path agreement is required.

## Start on a CPU-only host

Run:

    docker compose up -d

The base Compose file does not request GPU devices.

When no accelerator is detected, normal automatic planning can select the CPU Runtime Pack.

## Start on an NVIDIA host

Run:

    docker compose -f compose.yaml -f compose.nvidia.yaml up -d

The NVIDIA overlay gives the lightweight control plane NVIDIA GPU visibility for hardware discovery and telemetry.

Heavy CUDA inference remains outside the control-plane image and is supplied through Runtime Packs.

## Open MGAI

By default:

    http://127.0.0.1:8000

The service binds to localhost by default.

Change MGAI_PORT in .env if another local port is required.

## Registry image

The Compose file reads its image reference from MGAI_IMAGE.

For a published registry image set:

    MGAI_IMAGE=REGISTRY/OWNER/multi-gpu-ai-orchestrator:v1.0.0

No registry namespace is hard-coded by the public packaging.

## Persistent state

MGAI stores control-plane state in the Docker named volume:

    mgai-data

This includes persistent orchestration records such as model registry state, RuntimeInstance state, Runtime Pack task state, Hugging Face state, and hardware inventory.

Replacing the control-plane container does not require deleting this volume.

## Runtime Packs

Runtime Packs are explicit and on-demand.

MGAI does not silently install heavyweight inference runtimes.

Typical lifecycle states include:

- not_installed
- installing
- ready
- running
- stopped
- updating
- error

The stable v1.0 execution focus is:

- llama.cpp CUDA for compatible NVIDIA systems
- llama.cpp CPU for CPU execution and fallback

Other backend paths may appear as preview, experimental, planned, incompatible, or native-worker-required.

Their presence in the Runtime Registry is not a production-support claim.

## Validated v1.0 execution paths

The v1.0 release process includes physical end-to-end validation for:

- NVIDIA CUDA single-GPU inference
- NVIDIA CUDA heterogeneous multi-GPU model sharding
- explicit CPU inference
- CPU inference with zero GPUs visible to the control plane
- automatic CPU fallback when zero GPUs are detected
- first-run hardware inventory bootstrap
- persistent state across control-plane recreation
- RuntimeInstance lifecycle and recovery
- source-independent Docker deployment

Heterogeneous NVIDIA validation demonstrates explicit weighted placement of one model across mismatched compatible NVIDIA GPUs.

It does not claim that every model requires multiple GPUs or that unrelated accelerator backends can share memory.

## Model directories

MGAI_MODEL_DIR is mounted read-only.

MGAI_MODEL_DOWNLOAD_DIR is mounted writable for managed downloads.

The two directories should normally be different host paths.

## Docker socket security

MGAI manages Runtime Pack and inference containers through:

    /var/run/docker.sock

Docker socket access is highly privileged.

Only run the control plane from an image you trust, and do not directly expose the Docker-management API to untrusted networks.

## Network exposure

The default Compose file binds MGAI only to:

    127.0.0.1

If remote access is required, place MGAI behind a trusted reverse proxy or another appropriate access-control layer.

## Optional authentication

MGAI_API_KEY can be configured for API compatibility/access control.

HF_TOKEN can be supplied for private or gated Hugging Face models.

Do not commit real credentials into source control.

## Stop

CPU/base deployment:

    docker compose down

NVIDIA deployment:

    docker compose -f compose.yaml -f compose.nvidia.yaml down

Normal docker compose down preserves the mgai-data named volume.

## Remove persistent state

Only when permanent state deletion is intended:

    docker volume rm mgai-data

This is not required during routine control-plane recreation.

## Release-image philosophy

The v1.0 control plane is intentionally lightweight.

Hardware-specific and inference-specific dependencies belong to Runtime Packs rather than the shipped control-plane image.

This avoids forcing users to download heavyweight accelerator stacks they may never use.

## License

Multi-GPU AI Orchestrator is licensed under the Apache License 2.0.

See LICENSE for the full license text.

Third-party libraries, base images, model files, and Runtime Pack images retain their own licenses. The Apache-2.0 license for this project does not relicense those third-party components.
