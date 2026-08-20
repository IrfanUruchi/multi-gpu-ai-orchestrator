from __future__ import annotations

from pathlib import Path
from typing import Any

from backend.model_registry.service import ModelRegistryService
from backend.runtime_packs.models import RuntimePackView
from backend.runtime_packs.service import RuntimePackService
from backend.runtime_selection.authority import (
    normalize_model_format,
    select_host_runtime,
)
from backend.runtime_selection.models import (
    RuntimeFormatCatalog,
    RuntimeRecommendation,
    RuntimeRecommendationPack,
    RuntimeRecommendationRequest,
)


class RuntimeSelectionError(RuntimeError):
    pass


def detect_model_format(model: Any) -> str:
    for candidate in (
        getattr(model, "file_name", None),
        getattr(model, "path", None),
        getattr(model, "runtime_model_path", None),
    ):
        suffix = Path(str(candidate or "")).suffix.lower()
        if suffix == ".gguf":
            return "gguf"
        if suffix == ".safetensors":
            return "safetensors"

    explicit = normalize_model_format(
        getattr(model, "model_format", None)
        or getattr(model, "format", None)
    )
    return explicit


def _model_name(model: Any) -> str | None:
    for name in ("name", "file_name", "model_id"):
        value = str(getattr(model, name, "") or "").strip()
        if value:
            return value
    return None


def _pack_summary(pack: RuntimePackView) -> RuntimeRecommendationPack:
    return RuntimeRecommendationPack(
        pack_id=pack.pack_id,
        display_name=pack.display_name,
        engine=pack.engine,
        backend=pack.backend,
        release_stage=pack.release_stage,
        image=pack.image,
        install_mode=pack.install_mode,
        compatible=pack.compatible,
        installable=pack.installable,
        installed=pack.installed,
        status=pack.status,
        installed_size_bytes=pack.installed_size_bytes,
        auto_install=False,
    )


class RuntimeSelectionService:
    def __init__(
        self,
        *,
        runtime_packs: RuntimePackService | None = None,
        models: ModelRegistryService | None = None,
    ) -> None:
        self._runtime_packs = runtime_packs or RuntimePackService()
        self._models = models or ModelRegistryService()

    def formats(self) -> RuntimeFormatCatalog:
        return RuntimeFormatCatalog(
            formats={
                "gguf": [
                    "llama.cpp CUDA",
                    "llama.cpp ROCm",
                    "llama.cpp Intel SYCL",
                    "llama.cpp CPU",
                    "llama.cpp Metal Worker",
                ],
                "safetensors": [
                    "vLLM CUDA",
                    "vLLM ROCm",
                    "vLLM Intel XPU",
                    "vLLM Metal Worker",
                ],
                "transformers": [
                    "vLLM CUDA",
                    "vLLM ROCm",
                    "vLLM Intel XPU",
                    "vLLM Metal Worker",
                ],
            }
        )

    def recommend(
        self,
        request: RuntimeRecommendationRequest,
    ) -> RuntimeRecommendation:
        model_id = str(request.model_id or "").strip() or None
        model = self._models.require_model(model_id) if model_id else None

        model_format = (
            detect_model_format(model)
            if model is not None
            else normalize_model_format(request.model_format)
        )

        reasons: list[str] = []
        if model is not None:
            reasons.append(
                "Model format was detected from the registered model file."
            )

        if model_format == "unknown":
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="unknown_model_format",
                ready=False,
                install_required=False,
                launch_supported=False,
                reasons=reasons + [
                    "The model format could not be mapped to a provider."
                ],
                warning=(
                    "Choose a supported GGUF, Safetensors, "
                    "or Transformers model."
                ),
                auto_install=False,
            )

        catalog = self._runtime_packs.list_packs()
        vendors = list(catalog.host.vendors) or ["cpu"]

        # CENTRAL_RUNTIME_AUTHORITY_V2_4B2
        #
        # Recommendation/UI policy consumes the same pure
        # format/provider/runtime authority as fresh launch.
        # Compatibility and installation truth still come
        # exclusively from Runtime Packs.
        authority = select_host_runtime(
            model_format=model_format,
            vendors=vendors,
        )

        pack_id = (
            authority.runtime_id
            if authority is not None
            else None
        )

        selected_vendor = (
            authority.provider
            if authority is not None
            else None
        )

        if pack_id is None:
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="no_compatible_provider",
                ready=False,
                install_required=False,
                launch_supported=False,
                reasons=reasons + [
                    "No provider matches this model format and host."
                ],
                warning="This model cannot run on the detected host yet.",
                auto_install=False,
            )

        pack = next(
            (item for item in catalog.packs if item.pack_id == pack_id),
            None,
        )
        if pack is None:
            raise RuntimeSelectionError(
                "The selected runtime pack is missing from the catalog."
            )

        reasons.extend(
            [
                f"{model_format.upper()} maps to {pack.engine}.",
                f"{selected_vendor.upper()} hardware was detected.",
                f"{pack.display_name} is the best matching pack.",
            ]
        )

        launch_supported = bool(
            authority
            and authority.launch_supported
        )

        if not pack.compatible:
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="incompatible",
                ready=False,
                install_required=False,
                launch_supported=launch_supported,
                pack=_pack_summary(pack),
                reasons=reasons + [pack.compatibility_reason],
                warning="The matching runtime is incompatible with this host.",
                auto_install=False,
            )

        if not launch_supported:
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="provider_adapter_required",
                ready=False,
                install_required=False,
                launch_supported=False,
                pack=_pack_summary(pack),
                reasons=reasons + [
                    "The pack is known, but its launch adapter "
                    "is not production-enabled yet."
                ],
                warning=(
                    f"{pack.display_name} is staged, but orchestrated "
                    "launch is not enabled in this milestone."
                ),
                auto_install=False,
            )

        if not pack.installed:
            return RuntimeRecommendation(
                model_id=model_id,
                model_name=_model_name(model),
                model_format=model_format,
                goal=request.goal,
                action="install_required",
                ready=False,
                install_required=True,
                launch_supported=True,
                pack=_pack_summary(pack),
                reasons=reasons + ["The required runtime is not installed."],
                warning=(
                    "Installation requires a separate explicit confirmation. "
                    "Nothing is pulled automatically."
                ),
                auto_install=False,
            )

        return RuntimeRecommendation(
            model_id=model_id,
            model_name=_model_name(model),
            model_format=model_format,
            goal=request.goal,
            action="ready",
            ready=True,
            install_required=False,
            launch_supported=True,
            pack=_pack_summary(pack),
            reasons=reasons + ["The required runtime is installed and ready."],
            auto_install=False,
        )
