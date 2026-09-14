from __future__ import annotations

from dataclasses import dataclass

from fastapi import FastAPI
from fastapi.testclient import TestClient

from backend.runtime_packs.models import (
    RuntimeHostProfile,
    RuntimePackListResponse,
    RuntimePackView,
)
from backend.runtime_selection.models import RuntimeRecommendationRequest
from backend.runtime_selection.router import router
from backend.runtime_selection.service import (
    RuntimeSelectionService,
    detect_model_format,
)


@dataclass
class FakeModel:
    model_id: str
    name: str
    file_name: str
    path: str


class FakeModels:
    def __init__(self, item: FakeModel) -> None:
        self.item = item

    def require_model(self, model_id: str) -> FakeModel:
        assert model_id == self.item.model_id
        return self.item


class FakePacks:
    def __init__(
        self,
        vendor: str,
        pack_id: str,
        installed: bool,
    ) -> None:
        self.vendor = vendor
        self.pack_id = pack_id
        self.installed = installed

    def list_packs(self) -> RuntimePackListResponse:
        engine = "llama.cpp" if self.pack_id.startswith("llamacpp") else "vllm"
        pack = RuntimePackView(
            pack_id=self.pack_id,
            display_name=self.pack_id,
            engine=engine,
            backend=self.pack_id.rsplit("-", 1)[-1],
            description="test",
            image="example/runtime:test",
            install_mode="docker_image",
            release_stage="stable",
            supported_model_formats=["gguf", "safetensors", "transformers"],
            supported_vendors=[self.vendor],
            supported_platforms=["linux"],
            supported_architectures=["amd64"],
            required_devices=[],
            compatible=True,
            compatibility_reason="Compatible.",
            recommended=True,
            recommendation_reason="test",
            installable=True,
            installed=self.installed,
            installed_size_bytes=1024 if self.installed else None,
            image_id="sha256:test" if self.installed else None,
            status="ready" if self.installed else "not_installed",
            auto_install=False,
        )
        return RuntimePackListResponse(
            host=RuntimeHostProfile(
                host_platform="linux",
                operating_system="linux",
                architecture="amd64",
                vendors=[self.vendor],
                accelerators=[],
                docker_available=True,
                docker_operating_system="linux",
                docker_architecture="amd64",
                platform_source="test",
            ),
            packs=[pack],
        )


def fake_model(suffix: str) -> FakeModel:
    return FakeModel(
        model_id="mdl_test",
        name="Test model",
        file_name=f"model{suffix}",
        path=f"/models/model{suffix}",
    )


def test_detects_gguf() -> None:
    assert detect_model_format(fake_model(".gguf")) == "gguf"


def test_installed_cuda_gguf_is_ready() -> None:
    service = RuntimeSelectionService(
        runtime_packs=FakePacks("nvidia", "llamacpp-cuda", True),
        models=FakeModels(fake_model(".gguf")),
    )
    value = service.recommend(
        RuntimeRecommendationRequest(model_id="mdl_test")
    )
    assert value.ready is True
    assert value.action == "ready"
    assert value.pack.pack_id == "llamacpp-cuda"
    assert value.launch_supported is True
    assert value.auto_install is False


def test_missing_cuda_requires_explicit_install() -> None:
    service = RuntimeSelectionService(
        runtime_packs=FakePacks("nvidia", "llamacpp-cuda", False),
        models=FakeModels(fake_model(".gguf")),
    )
    value = service.recommend(
        RuntimeRecommendationRequest(model_id="mdl_test")
    )
    assert value.install_required is True
    assert value.action == "install_required"
    assert value.auto_install is False


def test_vllm_is_staged_not_falsely_launchable() -> None:
    service = RuntimeSelectionService(
        runtime_packs=FakePacks("nvidia", "vllm-cuda", False),
        models=FakeModels(fake_model(".safetensors")),
    )
    value = service.recommend(
        RuntimeRecommendationRequest(model_id="mdl_test")
    )
    assert value.pack.pack_id == "vllm-cuda"
    assert value.action == "provider_adapter_required"
    assert value.launch_supported is False
    assert value.install_required is False


def test_formats_route() -> None:
    app = FastAPI()
    app.include_router(router)
    response = TestClient(app).get("/api/v1/runtime-selection/formats")
    assert response.status_code == 200
    assert "gguf" in response.json()["formats"]



# CPU_RUNTIME_SELECTION_V2_0B_TEST


def test_installed_cpu_gguf_is_launchable(
) -> None:
    service = RuntimeSelectionService(
        runtime_packs=FakePacks(
            "cpu",
            "llamacpp-cpu",
            True,
        ),
        models=FakeModels(
            fake_model(".gguf")
        ),
    )

    value = service.recommend(
        RuntimeRecommendationRequest(
            model_id="mdl_test"
        )
    )

    assert value.ready is True
    assert value.action == "ready"
    assert value.pack.pack_id == "llamacpp-cpu"
    assert value.launch_supported is True
