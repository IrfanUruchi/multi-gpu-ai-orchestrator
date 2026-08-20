from __future__ import annotations

import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx


class DockerEngineError(
    RuntimeError
):
    pass


class DockerImageInUseError(
    DockerEngineError
):
    pass


class DockerEngineClient:
    def __init__(
        self,
        socket_path: str = (
            "/var/run/docker.sock"
        ),
    ) -> None:
        self.socket_path = socket_path
        self._api_version: str | None = None

    def available(
        self,
    ) -> bool:
        if not Path(
            self.socket_path
        ).exists():
            return False

        try:
            self.version()
        except DockerEngineError:
            return False

        return True

    def _client(
        self,
        *,
        timeout: float | None = 30.0,
    ) -> httpx.Client:
        transport = httpx.HTTPTransport(
            uds=self.socket_path
        )

        return httpx.Client(
            transport=transport,
            base_url="http://docker",
            timeout=timeout,
        )

    def _raise(
        self,
        response: httpx.Response,
    ) -> None:
        if response.is_success:
            return

        try:
            response.read()
        except Exception:
            pass

        try:
            payload = response.json()
            detail = (
                payload.get(
                    "message",
                    "",
                )
                if isinstance(
                    payload,
                    dict,
                )
                else str(payload)
            )
        except Exception:
            try:
                detail = response.text
            except Exception:
                detail = ""

        raise DockerEngineError(
            detail
            or (
                "Docker Engine returned "
                f"HTTP {response.status_code}."
            )
        )

    def version(
        self,
    ) -> dict[str, Any]:
        try:
            with self._client() as client:
                response = client.get(
                    "/version"
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Docker Engine is unavailable: {error}"
            ) from error

        self._raise(response)

        payload = response.json()

        api_version = str(
            payload.get(
                "ApiVersion",
                "",
            )
        ).strip()

        if api_version:
            self._api_version = api_version

        return payload

    def _path(
        self,
        suffix: str,
    ) -> str:
        if self._api_version is None:
            self.version()

        return (
            f"/v{self._api_version}"
            f"{suffix}"
        )

    def info(
        self,
    ) -> dict[str, Any]:
        try:
            with self._client() as client:
                response = client.get(
                    self._path("/info")
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Docker Engine info failed: {error}"
            ) from error

        self._raise(response)
        return response.json()

    def inspect_image(
        self,
        image: str,
    ) -> dict[str, Any] | None:
        encoded = quote(
            image,
            safe="",
        )

        try:
            with self._client() as client:
                response = client.get(
                    self._path(
                        f"/images/{encoded}/json"
                    )
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Image inspection failed: {error}"
            ) from error

        if response.status_code == 404:
            return None

        self._raise(response)
        return response.json()

    def _pull_parameters(
        self,
        image: str,
    ) -> dict[str, str]:
        value = image.strip()

        if not value:
            raise DockerEngineError(
                "Runtime image is empty."
            )

        if "@" in value:
            return {
                "fromImage": value,
            }

        last = value.rsplit(
            "/",
            1,
        )[-1]

        if ":" in last:
            repository, tag = value.rsplit(
                ":",
                1,
            )

            return {
                "fromImage": repository,
                "tag": tag,
            }

        return {
            "fromImage": value,
            "tag": "latest",
        }

    def pull_image(
        self,
        image: str,
        progress: Callable[
            [float, str],
            None,
        ],
    ) -> dict[str, Any]:
        parameters = self._pull_parameters(
            image
        )

        try:
            with self._client(
                timeout=None
            ) as client:
                with client.stream(
                    "POST",
                    self._path(
                        "/images/create"
                    ),
                    params=parameters,
                ) as response:
                    self._raise(response)

                    highest = 0.0
                    latest_message = (
                        "Pulling runtime image…"
                    )

                    for line in (
                        response.iter_lines()
                    ):
                        if not line:
                            continue

                        try:
                            event = json.loads(
                                line
                            )
                        except json.JSONDecodeError:
                            continue

                        if event.get("error"):
                            raise DockerEngineError(
                                str(
                                    event.get(
                                        "error"
                                    )
                                )
                            )

                        status = str(
                            event.get(
                                "status",
                                "",
                            )
                        ).strip()

                        layer = str(
                            event.get(
                                "id",
                                "",
                            )
                        ).strip()

                        detail = event.get(
                            "progressDetail"
                        ) or {}

                        current = int(
                            detail.get(
                                "current",
                                0,
                            )
                            or 0
                        )

                        total = int(
                            detail.get(
                                "total",
                                0,
                            )
                            or 0
                        )

                        if total > 0:
                            highest = max(
                                highest,
                                min(
                                    95.0,
                                    current
                                    / total
                                    * 95.0,
                                ),
                            )

                        latest_message = " · ".join(
                            item
                            for item in (
                                status,
                                layer,
                            )
                            if item
                        ) or latest_message

                        progress(
                            highest,
                            latest_message,
                        )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Image pull failed: {error}"
            ) from error

        inspection = self.inspect_image(
            image
        )

        if inspection is None:
            raise DockerEngineError(
                "Docker finished the pull but "
                "the image is not inspectable."
            )

        progress(
            100.0,
            "Runtime image is ready.",
        )

        return inspection

    def _containers(
        self,
    ) -> list[dict[str, Any]]:
        try:
            with self._client() as client:
                response = client.get(
                    self._path(
                        "/containers/json"
                    ),
                    params={"all": "1"},
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Container listing failed: {error}"
            ) from error

        self._raise(response)
        return list(response.json())

    def remove_image(
        self,
        image: str,
    ) -> None:
        inspection = self.inspect_image(
            image
        )

        if inspection is None:
            return

        image_id = str(
            inspection.get(
                "Id",
                "",
            )
        )

        for container in self._containers():
            if (
                str(
                    container.get(
                        "ImageID",
                        "",
                    )
                )
                == image_id
                or str(
                    container.get(
                        "Image",
                        "",
                    )
                )
                == image
            ):
                names = ", ".join(
                    str(name).lstrip("/")
                    for name in (
                        container.get("Names")
                        or []
                    )
                ) or str(
                    container.get(
                        "Id",
                        "",
                    )
                )[:12]

                raise DockerImageInUseError(
                    "Runtime image is used by "
                    f"container {names}."
                )

        encoded = quote(
            image,
            safe="",
        )

        try:
            with self._client() as client:
                response = client.delete(
                    self._path(
                        f"/images/{encoded}"
                    ),
                    params={
                        "force": "0",
                        "noprune": "0",
                    },
                )
        except httpx.HTTPError as error:
            raise DockerEngineError(
                f"Image removal failed: {error}"
            ) from error

        self._raise(response)
