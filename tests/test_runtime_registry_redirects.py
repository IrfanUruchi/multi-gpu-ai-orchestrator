from __future__ import annotations

import pytest
from fastapi import FastAPI
from fastapi.testclient import (
    TestClient,
)

from backend.runtimes.router import (
    router,
)


@pytest.mark.parametrize(
    (
        "method",
        "legacy_path",
        "canonical_path",
    ),
    [
        (
            "POST",
            (
                "/api/v1/runtimes/"
                "llamacpp-cuda/install"
            ),
            (
                "/api/v1/runtime-packs/"
                "llamacpp-cuda/install"
            ),
        ),
        (
            "POST",
            (
                "/api/v1/runtimes/"
                "llamacpp-cuda/update"
            ),
            (
                "/api/v1/runtime-packs/"
                "llamacpp-cuda/update"
            ),
        ),
        (
            "DELETE",
            (
                "/api/v1/runtimes/"
                "llamacpp-cuda"
            ),
            (
                "/api/v1/runtime-packs/"
                "llamacpp-cuda"
            ),
        ),
    ],
)
def test_legacy_mutations_redirect_to_runtime_packs(
    method: str,
    legacy_path: str,
    canonical_path: str,
) -> None:
    app = FastAPI()

    app.include_router(
        router
    )

    client = TestClient(
        app,
        follow_redirects=False,
    )

    response = client.request(
        method,
        legacy_path,
    )

    assert response.status_code == 307

    assert (
        response.headers["location"]
        == canonical_path
    )
