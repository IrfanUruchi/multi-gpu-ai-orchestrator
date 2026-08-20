from __future__ import annotations

import asyncio
import json
import os
import time
import uuid
from typing import Any

import httpx
from fastapi.responses import (
    JSONResponse,
    StreamingResponse,
)

from backend.chat.models import (
    ChatMessage,
    ChatRequest,
)


CONTROL_TOKENS = (
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|assistant|>",
    "<|user|>",
    "<|system|>",
)


class ChatCompatibilityError(Exception):
    pass


class ChatCompatibilityService:
    def __init__(
        self,
        *,
        base_url: str | None = None,
    ) -> None:
        self.base_url = (
            base_url
            or os.getenv(
                "MGAI_INTERNAL_BASE_URL",
                "http://127.0.0.1:8000",
            )
        ).rstrip("/")

    async def list_models(
        self,
    ) -> dict[str, Any]:
        gateway_payload, registry_payload, instances_payload = (
            await asyncio.gather(
                self._get_json("/v1/models"),
                self._get_json(
                    "/api/v1/models"
                ),
                self._get_json(
                    "/api/v1/runtime-instances"
                ),
            )
        )

        gateway_models = self._list(
            gateway_payload,
            ("data", "models", "items"),
        )

        registry_models = self._list(
            registry_payload,
            ("models", "items", "data"),
        )

        instances = self._list(
            instances_payload,
            (
                "instances",
                "runtime_instances",
                "items",
                "data",
            ),
        )

        enriched = []

        for gateway_model in gateway_models:
            mgai = gateway_model.get(
                "mgai",
                {},
            )

            instance = self._find_instance(
                instances,
                mgai.get("instance_id"),
            )

            registry = self._find_registry(
                gateway_model=gateway_model,
                instance=instance,
                registry_models=registry_models,
            )

            profile, reason = (
                self._prompt_profile(
                    registry
                )
            )

            enriched.append(
                {
                    "id": gateway_model.get(
                        "id"
                    ),
                    "object": "model",
                    "root": gateway_model.get(
                        "root"
                    ),
                    "prompt_profile": profile,
                    "profile_reason": reason,
                    "native_chat_template": bool(
                        registry
                        and registry.get(
                            "chat_template_present"
                        )
                    ),
                    "registry_model_id": (
                        registry.get("model_id")
                        if registry
                        else None
                    ),
                    "architecture": (
                        registry.get(
                            "architecture"
                        )
                        if registry
                        else None
                    ),
                    "quantization": (
                        registry.get(
                            "quantization"
                        )
                        if registry
                        else None
                    ),
                    "context_length": (
                        registry.get(
                            "context_length"
                        )
                        if registry
                        else None
                    ),
                    "size_bytes": (
                        registry.get(
                            "size_bytes"
                        )
                        if registry
                        else None
                    ),
                    "chat_template_present": (
                        registry.get(
                            "chat_template_present"
                        )
                        if registry
                        else False
                    ),
                    "mgai": mgai,
                }
            )

        return {
            "object": "list",
            "data": enriched,
        }

    async def complete(
        self,
        request: ChatRequest,
    ):
        model_info = await self._resolve_model(
            request.model
        )

        profile = model_info[
            "prompt_profile"
        ]

        if profile == "native_chat":
            path = "/v1/chat/completions"

            payload = request.model_dump(
                exclude_none=True
            )
        else:
            path = "/v1/completions"

            payload = request.model_dump(
                exclude_none=True
            )

            payload.pop("messages", None)

            payload["prompt"] = (
                self._build_prompt(
                    profile=profile,
                    messages=request.messages,
                )
            )

            payload["stop"] = (
                self._completion_stops(
                    profile=profile,
                    requested=request.stop,
                )
            )

        if request.stream:
            return await self._stream(
                path=path,
                payload=payload,
                model=request.model,
                completion_mode=(
                    profile != "native_chat"
                ),
            )

        upstream = await self._post_json(
            path,
            payload,
        )

        if profile == "native_chat":
            return JSONResponse(
                self._clean_native_response(
                    upstream
                )
            )

        return JSONResponse(
            self._completion_to_chat(
                upstream=upstream,
                model=request.model,
            )
        )

    async def _resolve_model(
        self,
        model_id: str,
    ) -> dict[str, Any]:
        payload = await self.list_models()

        for model in payload["data"]:
            if model.get("id") == model_id:
                return model

        raise ChatCompatibilityError(
            f"Active model '{model_id}' "
            "was not found."
        )

    @staticmethod
    def _prompt_profile(
        registry: dict[str, Any] | None,
    ) -> tuple[str, str]:
        if (
            registry
            and registry.get(
                "chat_template_present"
            )
        ):
            return (
                "native_chat",
                "The GGUF contains a native "
                "tokenizer chat template.",
            )

        searchable = ""

        if registry:
            searchable = " ".join(
                str(
                    registry.get(
                        key,
                        "",
                    )
                )
                for key in (
                    "name",
                    "file_name",
                    "path",
                    "finetune",
                )
            ).lower()

        if "alpaca" in searchable:
            return (
                "alpaca",
                "The GGUF has no native chat "
                "template and is recognized as "
                "an Alpaca-style instruction model.",
            )

        return (
            "generic_completion",
            "The GGUF has no native chat template. "
            "A conservative text-completion prompt "
            "will be used.",
        )

    @staticmethod
    def _build_prompt(
        *,
        profile: str,
        messages: list[ChatMessage],
    ) -> str:
        system_parts = [
            message.content.strip()
            for message in messages
            if (
                message.role == "system"
                and message.content.strip()
            )
        ]

        conversation = [
            message
            for message in messages
            if message.role != "system"
        ]

        if profile == "alpaca":
            blocks = [
                "Below is an instruction that "
                "describes a task. Write a response "
                "that appropriately completes the "
                "request."
            ]

            system = "\n\n".join(
                system_parts
            )

            pending_user: str | None = None

            for message in conversation:
                if message.role == "user":
                    pending_user = (
                        message.content.strip()
                    )

                    continue

                if (
                    message.role == "assistant"
                    and pending_user is not None
                ):
                    instruction = pending_user

                    if system:
                        instruction = (
                            f"Context:\n{system}\n\n"
                            f"Task:\n{instruction}"
                        )

                    blocks.append(
                        "### Instruction:\n"
                        f"{instruction}\n\n"
                        "### Response:\n"
                        f"{message.content.strip()}"
                    )

                    pending_user = None

            if pending_user is None:
                pending_user = (
                    "Continue the conversation "
                    "helpfully."
                )

            instruction = pending_user

            if system:
                instruction = (
                    f"Context:\n{system}\n\n"
                    f"Task:\n{instruction}"
                )

            blocks.append(
                "### Instruction:\n"
                f"{instruction}\n\n"
                "### Response:\n"
            )

            return "\n\n".join(blocks)

        lines = []

        if system_parts:
            lines.append(
                "System: "
                + "\n".join(system_parts)
            )

        for message in conversation:
            role = (
                "User"
                if message.role == "user"
                else "Assistant"
            )

            lines.append(
                f"{role}: {message.content.strip()}"
            )

        lines.append("Assistant:")

        return "\n\n".join(lines)

    @staticmethod
    def _completion_stops(
        *,
        profile: str,
        requested: str | list[str] | None,
    ) -> list[str]:
        if requested is None:
            stops: list[str] = []
        elif isinstance(requested, str):
            stops = [requested]
        else:
            stops = list(requested)

        if profile == "alpaca":
            defaults = [
                "### Instruction:",
                "<|im_start|>",
                "<|im_end|>",
            ]
        else:
            defaults = [
                "\nUser:",
                "<|im_start|>",
                "<|im_end|>",
            ]

        for value in defaults:
            if value not in stops:
                stops.append(value)

        return stops

    async def _stream(
        self,
        *,
        path: str,
        payload: dict[str, Any],
        model: str,
        completion_mode: bool,
    ) -> StreamingResponse:
        client = httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=10,
                read=600,
                write=30,
                pool=10,
            ),
        )

        request = client.build_request(
            "POST",
            path,
            json=payload,
        )

        response = await client.send(
            request,
            stream=True,
        )

        if response.status_code >= 400:
            body = await response.aread()

            await response.aclose()
            await client.aclose()

            raise ChatCompatibilityError(
                f"Upstream returned "
                f"{response.status_code}: "
                + body.decode(
                    "utf-8",
                    errors="replace",
                )[:3000]
            )

        async def iterator():
            try:
                async for line in response.aiter_lines():
                    if not line:
                        continue

                    if not line.startswith("data:"):
                        continue

                    data = line[5:].strip()

                    if data == "[DONE]":
                        yield b"data: [DONE]\n\n"
                        break

                    if not data:
                        continue

                    try:
                        upstream = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    if completion_mode:
                        chunk = self._completion_chunk_to_chat(
                            upstream=upstream,
                            model=model,
                        )
                    else:
                        chunk = (
                            self._clean_native_response(
                                upstream
                            )
                        )

                    yield (
                        "data: "
                        + json.dumps(
                            chunk,
                            separators=(",", ":"),
                        )
                        + "\n\n"
                    ).encode("utf-8")

            finally:
                await response.aclose()
                await client.aclose()

        return StreamingResponse(
            iterator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "X-Accel-Buffering": "no",
            },
        )

    @classmethod
    def _completion_chunk_to_chat(
        cls,
        *,
        upstream: dict[str, Any],
        model: str,
    ) -> dict[str, Any]:
        choice = (
            upstream.get("choices", [{}])[0]
            if upstream.get("choices")
            else {}
        )

        text = cls._clean_text(
            choice.get("text", "")
        )

        result = {
            "id": upstream.get(
                "id",
                f"chatcmpl-{uuid.uuid4().hex}",
            ),
            "object": "chat.completion.chunk",
            "created": upstream.get(
                "created",
                int(time.time()),
            ),
            "model": model,
            "choices": [
                {
                    "index": choice.get(
                        "index",
                        0,
                    ),
                    "delta": {
                        "content": text,
                    },
                    "finish_reason": choice.get(
                        "finish_reason"
                    ),
                }
            ],
        }

        for key in (
            "usage",
            "timings",
        ):
            if key in upstream:
                result[key] = upstream[key]

        return result

    @classmethod
    def _completion_to_chat(
        cls,
        *,
        upstream: dict[str, Any],
        model: str,
    ) -> dict[str, Any]:
        choice = (
            upstream.get("choices", [{}])[0]
            if upstream.get("choices")
            else {}
        )

        return {
            "id": upstream.get(
                "id",
                f"chatcmpl-{uuid.uuid4().hex}",
            ),
            "object": "chat.completion",
            "created": upstream.get(
                "created",
                int(time.time()),
            ),
            "model": model,
            "choices": [
                {
                    "index": choice.get(
                        "index",
                        0,
                    ),
                    "message": {
                        "role": "assistant",
                        "content": cls._clean_text(
                            choice.get(
                                "text",
                                "",
                            )
                        ),
                    },
                    "finish_reason": choice.get(
                        "finish_reason"
                    ),
                }
            ],
            "usage": upstream.get(
                "usage",
                {},
            ),
            "timings": upstream.get(
                "timings",
                {},
            ),
        }

    @classmethod
    def _clean_native_response(
        cls,
        payload: Any,
    ) -> Any:
        if isinstance(payload, str):
            return cls._clean_text(payload)

        if isinstance(payload, list):
            return [
                cls._clean_native_response(
                    value
                )
                for value in payload
            ]

        if isinstance(payload, dict):
            return {
                key: (
                    cls._clean_text(value)
                    if (
                        key
                        in {
                            "content",
                            "text",
                        }
                        and isinstance(
                            value,
                            str,
                        )
                    )
                    else cls._clean_native_response(
                        value
                    )
                )
                for key, value in payload.items()
            }

        return payload

    @staticmethod
    def _clean_text(
        value: str,
    ) -> str:
        result = value

        for token in CONTROL_TOKENS:
            result = result.replace(
                token,
                "",
            )

        return result

    @staticmethod
    def _find_instance(
        instances: list[dict[str, Any]],
        instance_id: Any,
    ) -> dict[str, Any] | None:
        if not isinstance(
            instance_id,
            str,
        ):
            return None

        for instance in instances:
            if (
                instance.get("instance_id")
                == instance_id
                or instance.get("id")
                == instance_id
            ):
                return instance

        return None

    @classmethod
    def _find_registry(
        cls,
        *,
        gateway_model: dict[str, Any],
        instance: dict[str, Any] | None,
        registry_models: list[dict[str, Any]],
    ) -> dict[str, Any] | None:
        registry_id = None

        if instance:
            metadata = instance.get(
                "metadata",
                {},
            )

            if isinstance(metadata, dict):
                registry_id = metadata.get(
                    "registry_model_id"
                )

        if registry_id:
            for model in registry_models:
                if (
                    model.get("model_id")
                    == registry_id
                ):
                    return model

        candidates = {
            cls._normalize(
                gateway_model.get("id")
            ),
            cls._normalize(
                gateway_model.get("root")
            ),
        }

        if instance:
            candidates.update(
                {
                    cls._normalize(
                        instance.get(
                            "model_name"
                        )
                    ),
                    cls._normalize(
                        instance.get(
                            "model_path"
                        )
                    ),
                }
            )

        candidates.discard("")

        for model in registry_models:
            model_candidates = {
                cls._normalize(
                    model.get("file_name")
                ),
                cls._normalize(
                    model.get("name")
                ),
                cls._normalize(
                    model.get(
                        "runtime_model_path"
                    )
                ),
                cls._normalize(
                    model.get("path")
                ),
            }

            if candidates & model_candidates:
                return model

        return None

    @staticmethod
    def _normalize(
        value: Any,
    ) -> str:
        if not isinstance(value, str):
            return ""

        normalized = (
            value.replace("\\", "/")
            .split("/")[-1]
            .strip()
            .lower()
        )

        if normalized.endswith(".gguf"):
            normalized = normalized[:-5]

        return normalized

    async def _get_json(
        self,
        path: str,
    ) -> Any:
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=30,
        ) as client:
            response = await client.get(path)

        if response.status_code >= 400:
            raise ChatCompatibilityError(
                f"GET {path} returned "
                f"{response.status_code}: "
                f"{response.text[:2000]}"
            )

        return response.json()

    async def _post_json(
        self,
        path: str,
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        async with httpx.AsyncClient(
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=10,
                read=600,
                write=30,
                pool=10,
            ),
        ) as client:
            response = await client.post(
                path,
                json=payload,
            )

        if response.status_code >= 400:
            raise ChatCompatibilityError(
                f"POST {path} returned "
                f"{response.status_code}: "
                f"{response.text[:3000]}"
            )

        return response.json()

    @staticmethod
    def _list(
        payload: Any,
        keys: tuple[str, ...],
    ) -> list[dict[str, Any]]:
        if isinstance(payload, list):
            return [
                item
                for item in payload
                if isinstance(item, dict)
            ]

        if isinstance(payload, dict):
            for key in keys:
                value = payload.get(key)

                if isinstance(value, list):
                    return [
                        item
                        for item in value
                        if isinstance(
                            item,
                            dict,
                        )
                    ]

        return []
