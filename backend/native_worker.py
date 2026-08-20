from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    Field,
    field_validator,
    model_validator,
)

from backend.execution.models import (
    ExecutionBackend,
    ExecutionProvider,
)


# NATIVE_WORKER_RUNTIME_CONTRACT_V2_6A1
#
# Provider-neutral contract for runtimes that execute natively
# on the host rather than inside the control-plane container.
#
# This contract deliberately does NOT:
#
# - install a native worker
# - execute a native worker
# - select a runtime
# - select physical devices
# - alter ExecutionDomain
# - alter Runtime Pack compatibility
# - make Metal production-launchable
#
# Runtime Selection remains runtime-family authority.
# Runtime Packs remain host compatibility/release-stage authority.
# Native-worker lifecycle and transport are later milestones.


NativeWorkerPlatform = Literal[
    "macos",
    "linux",
    "windows",
]


NativeWorkerLifecycleStatus = Literal[
    "not_installed",
    "installing",
    "ready",
    "running",
    "stopped",
    "updating",
    "removing",
    "error",
]


class NativeWorkerIdentity(BaseModel):
    worker_id: str = Field(
        min_length=1,
    )

    platform: NativeWorkerPlatform

    architecture: str = Field(
        min_length=1,
    )

    @field_validator(
        "worker_id",
        "architecture",
    )
    @classmethod
    def normalize_nonempty_text(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "native worker identity fields "
                "must not be empty"
            )

        return value


class NativeWorkerRuntimeCapability(BaseModel):
    runtime_id: str = Field(
        min_length=1,
    )

    provider: ExecutionProvider

    backend: ExecutionBackend

    supported_model_formats: list[
        str
    ] = Field(
        min_length=1,
    )

    @field_validator(
        "runtime_id"
    )
    @classmethod
    def normalize_runtime_id(
        cls,
        value: str,
    ) -> str:
        value = value.strip()

        if not value:
            raise ValueError(
                "native worker runtime_id "
                "must not be empty"
            )

        return value

    @field_validator(
        "supported_model_formats"
    )
    @classmethod
    def normalize_formats(
        cls,
        values: list[str],
    ) -> list[str]:
        normalized: list[str] = []

        for value in values:
            item = (
                str(value)
                .strip()
                .lower()
            )

            if (
                item
                and item
                not in normalized
            ):
                normalized.append(
                    item
                )

        if not normalized:
            raise ValueError(
                "native worker capability requires "
                "at least one model format"
            )

        return normalized


class NativeWorkerRuntimeState(BaseModel):
    capability: NativeWorkerRuntimeCapability

    status: NativeWorkerLifecycleStatus

    executable_path: str | None = None

    version: str | None = None

    error: str | None = None

    @field_validator(
        "executable_path",
        "version",
        "error",
    )
    @classmethod
    def normalize_optional_text(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        normalized = value.strip()

        return normalized or None

    @model_validator(
        mode="after"
    )
    def validate_runtime_state(
        self,
    ) -> "NativeWorkerRuntimeState":
        if self.status == "not_installed":
            if self.executable_path is not None:
                raise ValueError(
                    "not_installed native runtime "
                    "must not expose an executable"
                )

        if self.status in {
            "ready",
            "running",
            "stopped",
        }:
            if self.executable_path is None:
                raise ValueError(
                    "installed native runtime state "
                    "requires executable_path"
                )

        if self.status == "error":
            if self.error is None:
                raise ValueError(
                    "error native runtime state "
                    "requires an error message"
                )
        elif self.error is not None:
            raise ValueError(
                "native runtime error text is only "
                "valid when status=error"
            )

        return self


class NativeWorkerInventory(BaseModel):
    identity: NativeWorkerIdentity

    runtimes: list[
        NativeWorkerRuntimeState
    ] = Field(
        default_factory=list,
    )

    @model_validator(
        mode="after"
    )
    def validate_unique_runtimes(
        self,
    ) -> "NativeWorkerInventory":
        runtime_ids = [
            state.capability.runtime_id
            for state in self.runtimes
        ]

        if len(
            runtime_ids
        ) != len(
            set(runtime_ids)
        ):
            raise ValueError(
                "native worker inventory contains "
                "duplicate runtime IDs"
            )

        return self
