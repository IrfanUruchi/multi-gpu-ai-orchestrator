from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

import backend.launch.router as router_module
from backend.launch.models import LaunchRequest
from backend.launch.service import (
    PlannerLaunchService,
    RuntimePackRequiredError,
)
from backend.runtime_packs.models import (
    RuntimePackView,
)


def pack(
    *,
    installed: bool,
) -> RuntimePackView:
    return RuntimePackView(
        pack_id="llamacpp-cpu",
        display_name="llama.cpp CPU",
        engine="llama.cpp",
        backend="cpu",
        description="test",
        image=(
            "ghcr.io/ggml-org/"
            "llama.cpp:server"
        ),
        install_mode="docker_image",
        release_stage="stable",
        supported_model_formats=[
            "gguf"
        ],
        supported_vendors=[
            "cpu"
        ],
        supported_platforms=[
            "linux",
            "windows-wsl",
        ],
        supported_architectures=[
            "amd64"
        ],
        required_devices=[],
        compatible=True,
        compatibility_reason=(
            "Compatible."
        ),
        recommended=False,
        recommendation_reason=None,
        installable=True,
        installed=installed,
        installed_size_bytes=(
            1234
            if installed
            else None
        ),
        image_id=(
            "sha256:test"
            if installed
            else None
        ),
        status=(
            "ready"
            if installed
            else "not_installed"
        ),
        auto_install=False,
    )


class FakePacks:
    def __init__(
        self,
        *,
        installed: bool,
    ) -> None:
        self.value = pack(
            installed=installed
        )
        self.calls: list[str] = []

    def get_pack(
        self,
        pack_id: str,
    ) -> RuntimePackView:
        self.calls.append(
            pack_id
        )
        return self.value


def fake_plan(
    *,
    reusable: bool = False,
):
    return SimpleNamespace(
        runtime_id="llamacpp-cpu",
        reusable_instance_id=(
            "inst_existing"
            if reusable
            else None
        ),
    )


def test_missing_runtime_requires_explicit_install(
) -> None:
    packs = FakePacks(
        installed=False
    )

    service = PlannerLaunchService(
        runtime_packs=packs,
    )

    with pytest.raises(
        RuntimePackRequiredError
    ) as caught:
        service._require_runtime_ready(
            fake_plan()
        )

    detail = caught.value.as_detail()

    assert (
        detail["code"]
        == "runtime_pack_required"
    )
    assert (
        detail["pack_id"]
        == "llamacpp-cpu"
    )
    assert detail["installed"] is False
    assert detail["installable"] is True
    assert detail["auto_install"] is False

    assert detail[
        "install_endpoint"
    ] == (
        "/api/v1/runtime-packs/"
        "llamacpp-cpu/install"
    )

    assert packs.calls == [
        "llamacpp-cpu"
    ]


def test_installed_runtime_is_launch_ready(
) -> None:
    packs = FakePacks(
        installed=True
    )

    service = PlannerLaunchService(
        runtime_packs=packs,
    )

    service._require_runtime_ready(
        fake_plan()
    )

    assert packs.calls == [
        "llamacpp-cpu"
    ]


def test_reusable_instance_needs_no_new_pull(
) -> None:
    packs = FakePacks(
        installed=False
    )

    service = PlannerLaunchService(
        runtime_packs=packs,
    )

    service._require_runtime_ready(
        fake_plan(
            reusable=True
        )
    )

    # Existing managed container is reused;
    # Runtime Pack installation is not invoked.
    assert packs.calls == []


def test_launch_api_returns_actionable_409(
    monkeypatch,
) -> None:
    runtime_pack = pack(
        installed=False
    )

    class FakeLaunchService:
        async def launch(
            self,
            request: LaunchRequest,
        ):
            raise RuntimePackRequiredError(
                runtime_pack
            )

    monkeypatch.setattr(
        router_module,
        "_service",
        FakeLaunchService(),
    )

    application = FastAPI()

    application.include_router(
        router_module.router
    )

    response = TestClient(
        application
    ).post(
        "/api/v1/launch",
        json={
            "model_id": "mdl_test"
        },
    )

    assert response.status_code == 409

    detail = response.json()[
        "detail"
    ]

    assert (
        detail["code"]
        == "runtime_pack_required"
    )

    assert (
        detail["pack_id"]
        == "llamacpp-cpu"
    )

    assert (
        detail["install_endpoint"]
        == (
            "/api/v1/runtime-packs/"
            "llamacpp-cpu/install"
        )
    )

    assert (
        detail["auto_install"]
        is False
    )
