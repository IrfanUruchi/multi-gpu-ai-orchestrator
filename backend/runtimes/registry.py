from __future__ import annotations

from backend.schemas.runtime_registry import (
    RuntimeCapabilities,
    RuntimeDefinition,
)


class RuntimeRegistry:
    def __init__(self) -> None:
        definitions = [
            RuntimeDefinition(
                runtime_id="llamacpp-cuda",
                display_name="llama.cpp CUDA",
                backend="llamacpp",
                image=(
                    "ghcr.io/ggml-org/"
                    "llama.cpp:server-cuda"
                ),
                description=(
                    "CUDA-enabled llama.cpp server "
                    "with NVIDIA and heterogeneous "
                    "multi-GPU support."
                ),
                capabilities=RuntimeCapabilities(
                    nvidia=True,
                    cpu=True,
                    multi_gpu=True,
                    heterogeneous_gpu=True,
                    openai_compatible_api=True,
                ),
                default_container_name=(
                    "multi-gpu-ai-llamacpp-cuda"
                ),
            ),
        ]

        self._definitions = {
            definition.runtime_id: definition
            for definition in definitions
        }

    def list_definitions(
        self,
    ) -> list[RuntimeDefinition]:
        return sorted(
            self._definitions.values(),
            key=lambda item: item.runtime_id,
        )

    def get_definition(
        self,
        runtime_id: str,
    ) -> RuntimeDefinition | None:
        return self._definitions.get(runtime_id)

    def require_definition(
        self,
        runtime_id: str,
    ) -> RuntimeDefinition:
        definition = self.get_definition(runtime_id)

        if definition is None:
            raise KeyError(runtime_id)

        return definition
