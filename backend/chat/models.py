from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)


class ChatMessage(BaseModel):
    role: Literal[
        "system",
        "user",
        "assistant",
    ]

    content: str


class ChatRequest(BaseModel):
    model_config = ConfigDict(
        extra="allow"
    )

    model: str
    messages: list[ChatMessage]

    temperature: float | None = Field(
        default=0.7,
        ge=0,
        le=2,
    )

    top_p: float | None = Field(
        default=None,
        gt=0,
        le=1,
    )

    max_tokens: int | None = Field(
        default=512,
        ge=1,
        le=32768,
    )

    stop: str | list[str] | None = None
    stream: bool = False
