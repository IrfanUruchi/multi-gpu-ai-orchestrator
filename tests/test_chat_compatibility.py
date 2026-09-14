from __future__ import annotations

from backend.chat.models import (
    ChatMessage,
)
from backend.chat.service import (
    ChatCompatibilityService,
)


def test_alpaca_profile_detection(
) -> None:
    profile, reason = (
        ChatCompatibilityService.
        _prompt_profile(
            {
                "file_name": (
                    "claude2-alpaca-13b.gguf"
                ),
                "chat_template_present": False,
            }
        )
    )

    assert profile == "alpaca"
    assert "Alpaca" in reason


def test_native_template_profile(
) -> None:
    profile, _ = (
        ChatCompatibilityService.
        _prompt_profile(
            {
                "file_name": "gemma.gguf",
                "chat_template_present": True,
            }
        )
    )

    assert profile == "native_chat"


def test_alpaca_prompt_format(
) -> None:
    prompt = (
        ChatCompatibilityService.
        _build_prompt(
            profile="alpaca",
            messages=[
                ChatMessage(
                    role="system",
                    content=(
                        "Be concise."
                    ),
                ),
                ChatMessage(
                    role="user",
                    content="Say hello.",
                ),
            ],
        )
    )

    assert (
        "Below is an instruction"
        in prompt
    )

    assert (
        "### Instruction:"
        in prompt
    )

    assert (
        "Context:\nBe concise."
        in prompt
    )

    assert prompt.endswith(
        "### Response:\n"
    )


def test_registry_matching_ignores_gguf_suffix(
) -> None:
    model = (
        ChatCompatibilityService.
        _find_registry(
            gateway_model={
                "id": (
                    "claude2-alpaca-13b.Q4_K_S"
                )
            },
            instance=None,
            registry_models=[
                {
                    "model_id": "mdl_test",
                    "file_name": (
                        "claude2-alpaca-13b."
                        "Q4_K_S.gguf"
                    ),
                }
            ],
        )
    )

    assert model is not None
    assert model["model_id"] == "mdl_test"


def test_control_token_cleanup(
) -> None:
    cleaned = (
        ChatCompatibilityService.
        _clean_text(
            "hello<|im_end|>"
            "<|im_start|>user"
        )
    )

    assert cleaned == "hellouser"
