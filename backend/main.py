from backend.runtimes.router import router as runtime_registry_router
from backend.runtime_packs.router import router as runtime_packs_router
from backend.runtime_selection.router import router as runtime_selection_router
from backend.model_discovery.router import router as model_discovery_router
from backend.runtime_instances.router import router as runtime_instances_router
from backend.runtime_instances.reconciliation_router import router as runtime_reconciliation_router
from backend.model_registry.router import router as model_registry_router
from backend.huggingface_download.router import router as huggingface_download_router
from backend.launch.router import router as launch_router
from backend.web_ui.router import router as web_ui_router
from backend.chat.router import router as chat_router
from backend.native_worker_router import router as native_worker_router
from backend.compatibility.router import (
    configure_compatibility_cors,
    router as compatibility_router,
)
from fastapi import (
    FastAPI,
    HTTPException,
)
from pydantic import BaseModel

from backend.benchmarking.store import (
    load_benchmark_suite,
)
from backend.cache.fingerprints import (
    hardware_fingerprint,
    hardware_identity,
)
from backend.cache.service import (
    cache_status,
    restore_benchmark_cache,
)
from backend.cache.tuning import (
    list_tuning_profiles,
    resolve_image_digest,
    restore_tuning_profile,
)
from backend.hardware.capabilities import (
    build_capability_snapshot,
)
from backend.hardware.detector import (
    detect_hardware,
)
from backend.planner.heterogeneous import (
    plan_heterogeneous_split,
)
from backend.runtimes.llamacpp.adapter import (
    build_llamacpp_launch_spec,
)
from backend.schemas.benchmark import (
    GpuBenchmarkSuite,
)
from backend.schemas.capabilities import (
    HardwareCapabilitySnapshot,
)
from backend.schemas.hardware import (
    HardwareSnapshot,
)
from backend.schemas.planner import (
    HeterogeneousSplitPlan,
    HeterogeneousSplitRequest,
)
from backend.schemas.runtime import (
    LlamaCppLaunchSpec,
    LlamaCppLaunchSpecRequest,
)


class TuningRestoreRequest(
    BaseModel
):
    spec: dict
    resolve_runtime_digest: bool = True


app = FastAPI(
    title=(
        "Multi-GPU AI Orchestrator"
    ),
    description=(
        "Hardware-aware control plane "
        "for local AI inference."
    ),
    version="0.1.0",
)

configure_compatibility_cors(app)

app.include_router(runtime_registry_router)
app.include_router(runtime_packs_router)
app.include_router(runtime_selection_router)
app.include_router(model_discovery_router)
app.include_router(runtime_instances_router)
app.include_router(runtime_reconciliation_router)
app.include_router(model_registry_router)
app.include_router(huggingface_download_router)
app.include_router(launch_router)
app.include_router(web_ui_router)
app.include_router(chat_router)
app.include_router(native_worker_router)
app.include_router(compatibility_router)


@app.get("/")
def root() -> dict[
    str,
    str,
]:
    return {
        "name":
            "Multi-GPU AI Orchestrator",
        "status":
            "online",
        "version":
            "0.1.0",
    }


@app.get("/health")
def health() -> dict[
    str,
    str,
]:
    return {
        "status": "healthy"
    }


@app.get(
    "/api/v1/hardware",
    response_model=
        HardwareSnapshot,
)
def hardware(
) -> HardwareSnapshot:
    return detect_hardware()


@app.get(
    "/api/v1/hardware/capabilities",
    response_model=
        HardwareCapabilitySnapshot,
)
def hardware_capabilities(
) -> HardwareCapabilitySnapshot:
    return (
        build_capability_snapshot()
    )


@app.get(
    "/api/v1/benchmarks/gpus",
    response_model=
        GpuBenchmarkSuite,
)
def gpu_benchmarks(
) -> GpuBenchmarkSuite:
    suite = (
        load_benchmark_suite()
    )

    if suite is None:
        raise HTTPException(
            status_code=404,
            detail=(
                "No saved GPU benchmark "
                "results are available."
            ),
        )

    return suite


@app.post(
    "/api/v1/planner/heterogeneous-split",
    response_model=
        HeterogeneousSplitPlan,
)
def heterogeneous_split(
    request:
        HeterogeneousSplitRequest,
) -> HeterogeneousSplitPlan:
    return (
        plan_heterogeneous_split(
            request
        )
    )


@app.post(
    "/api/v1/runtimes/llamacpp/launch-spec",
    response_model=
        LlamaCppLaunchSpec,
)
def llamacpp_launch_spec(
    request:
        LlamaCppLaunchSpecRequest,
) -> LlamaCppLaunchSpec:
    try:
        return (
            build_llamacpp_launch_spec(
                request
            )
        )

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error),
        ) from error


@app.get(
    "/api/v1/system/fingerprint"
)
def system_fingerprint(
) -> dict:
    snapshot = (
        detect_hardware()
    )

    return {
        "fingerprint":
            hardware_fingerprint(
                snapshot
            ),
        "identity":
            hardware_identity(
                snapshot
            ),
    }


@app.get(
    "/api/v1/cache/status"
)
def get_cache_status(
    live_safety_checks:
        bool = False,
) -> dict:
    return cache_status(
        run_safety_checks=
            live_safety_checks
    )


@app.post(
    "/api/v1/cache/restore"
)
def restore_cache(
    live_safety_checks:
        bool = True,
) -> dict:
    decision = (
        restore_benchmark_cache(
            run_safety_checks=
                live_safety_checks
        )
    )

    return {
        key: value
        for key, value
        in decision.items()
        if key != "suite"
    }


@app.get(
    "/api/v1/cache/tuning-profiles"
)
def tuning_profiles(
) -> list[dict]:
    return (
        list_tuning_profiles()
    )


@app.post(
    "/api/v1/cache/tuning-profiles/restore"
)
def restore_model_tuning(
    request:
        TuningRestoreRequest,
) -> dict:
    image_digest = None

    if (
        request
        .resolve_runtime_digest
    ):
        image = (
            request.spec.get(
                "image"
            )
        )

        if image:
            image_digest = (
                resolve_image_digest(
                    image
                )
            )

    return restore_tuning_profile(
        request.spec,
        image_digest=
            image_digest,
    )
