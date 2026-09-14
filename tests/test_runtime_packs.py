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
