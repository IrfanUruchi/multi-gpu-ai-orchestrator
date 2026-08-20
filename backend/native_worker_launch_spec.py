from __future__ import annotations

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

from backend.execution.models import (
    AcceleratorVendor,
    ExecutionBackend,
    ExecutionDomain,
)

from backend.native_worker_processes import (
    NativeWorkerProcessLaunchRequest,
)


# NATIVE_WORKER_LAUNCH_SPECIFICATION_V2_6C1
#
# Canonical provider-neutral native launch geometry.
#
# Upstream provider-specific builders may produce this model.
#
# Downstream:
#
#   C1 specification
#       -> NativeWorkerProcessLaunchRequest
#       -> B3 command executor
#       -> B1 process lifecycle
#       -> B2 host subprocess
#
# This layer does NOT:
# - select a provider
# - select physical devices
# - construct provider-specific flags
# - execute a process
# - mutate Runtime Packs
# - authorize inference


class NativeWorkerExecutionDomainDeviceSnapshot(
    BaseModel
):
    """
    Immutable launch-time snapshot of one already validated
    execution-domain device.

    This model preserves physical device identity only. It does
    not perform provider-local device translation.
    """

    model_config = ConfigDict(
        frozen=True,
    )

    device_id: str = Field(
        min_length=1,
    )

    vendor: AcceleratorVendor

    @field_validator(
        "device_id"
    )
    @classmethod
    def normalize_device_id(
        cls,
        value: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native-worker execution-domain "
                "device_id must not be empty"
            )

        return normalized


class NativeWorkerExecutionDomainSnapshot(
    BaseModel
):
    """
    Deeply immutable launch-time snapshot of ExecutionDomain.

    ExecutionDomain remains upstream execution-domain authority.
    This model does not select a backend, provider, or device.

    It only freezes already validated domain truth so external
    mutation cannot change native launch geometry after C1
    validation.
    """

    model_config = ConfigDict(
        frozen=True,
    )

    runtime_id: str = Field(
        min_length=1,
    )

    backend: ExecutionBackend

    devices: tuple[
        NativeWorkerExecutionDomainDeviceSnapshot,
        ...,
    ] = ()

    tensor_split: tuple[
        float,
        ...,
    ] = ()

    @field_validator(
        "runtime_id"
    )
    @classmethod
    def normalize_runtime_id(
        cls,
        value: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native-worker execution-domain "
                "runtime_id must not be empty"
            )

        return normalized

    @field_validator(
        "tensor_split"
    )
    @classmethod
    def validate_tensor_split(
        cls,
        values: tuple[
            float,
            ...,
        ],
    ) -> tuple[
        float,
        ...,
    ]:
        normalized = tuple(
            float(value)
            for value in values
        )

        if any(
            value <= 0
            for value in normalized
        ):
            raise ValueError(
                "native-worker execution-domain "
                "tensor_split values must be positive"
            )

        return normalized

    @model_validator(
        mode="after"
    )
    def validate_snapshot_shape(
        self,
    ) -> "NativeWorkerExecutionDomainSnapshot":
        if self.backend == "cpu":
            if self.devices:
                raise ValueError(
                    "native-worker CPU execution-domain "
                    "snapshot must not contain devices"
                )

            if self.tensor_split:
                raise ValueError(
                    "native-worker CPU execution-domain "
                    "snapshot must not contain tensor_split"
                )

            return self

        if not self.devices:
            raise ValueError(
                "native-worker accelerator execution-domain "
                "snapshot requires at least one device"
            )

        device_ids = [
            device.device_id
            for device in self.devices
        ]

        if (
            len(device_ids)
            != len(set(device_ids))
        ):
            raise ValueError(
                "native-worker execution-domain snapshot "
                "device IDs must be unique"
            )

        if (
            self.tensor_split
            and len(self.tensor_split)
            != len(self.devices)
        ):
            raise ValueError(
                "native-worker execution-domain snapshot "
                "tensor_split length must match device count"
            )

        return self

    @classmethod
    def from_execution_domain(
        cls,
        domain: ExecutionDomain,
    ) -> "NativeWorkerExecutionDomainSnapshot":
        """
        Snapshot one already validated ExecutionDomain without
        retaining mutable list or nested-model aliases.
        """

        if not isinstance(
            domain,
            ExecutionDomain,
        ):
            raise TypeError(
                "native-worker launch execution_domain "
                "must be an ExecutionDomain"
            )

        return cls(
            runtime_id=domain.runtime_id,
            backend=domain.backend,
            devices=tuple(
                NativeWorkerExecutionDomainDeviceSnapshot(
                    device_id=device.device_id,
                    vendor=device.vendor,
                )
                for device in domain.devices
            ),
            tensor_split=tuple(
                domain.tensor_split
            ),
        )


class NativeWorkerEnvironmentVariable(
    BaseModel
):
    model_config = ConfigDict(
        frozen=True,
    )

    name: str = Field(
        min_length=1,
    )

    value: str

    @field_validator(
        "name"
    )
    @classmethod
    def normalize_name(
        cls,
        value: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native-worker environment "
                "variable name must not be empty"
            )

        if "=" in normalized:
            raise ValueError(
                "native-worker environment "
                "variable name must not contain '='"
            )

        if "\x00" in normalized:
            raise ValueError(
                "native-worker environment "
                "variable name must not contain NUL"
            )

        return normalized

    @field_validator(
        "value"
    )
    @classmethod
    def validate_value(
        cls,
        value: str,
    ) -> str:
        value = str(value)

        if "\x00" in value:
            raise ValueError(
                "native-worker environment "
                "variable value must not contain NUL"
            )

        return value


class NativeWorkerLaunchSpecification(
    BaseModel
):
    model_config = ConfigDict(
        frozen=True,
    )

    process_id: str = Field(
        min_length=1,
    )

    runtime_id: str = Field(
        min_length=1,
    )

    execution_domain: NativeWorkerExecutionDomainSnapshot

    executable: str = Field(
        min_length=1,
    )

    arguments: tuple[
        str,
        ...,
    ] = ()

    cwd: str | None = None

    # None:
    #   inherit the native worker environment.
    #
    # ():
    #   launch with an explicitly empty environment.
    environment: (
        tuple[
            NativeWorkerEnvironmentVariable,
            ...,
        ]
        | None
    ) = None

    @field_validator(
        "process_id",
        "runtime_id",
    )
    @classmethod
    def normalize_identity(
        cls,
        value: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native-worker launch identity "
                "must not be empty"
            )

        return normalized

    @field_validator(
        "execution_domain",
        mode="before",
    )
    @classmethod
    def snapshot_execution_domain(
        cls,
        value: object,
    ) -> object:
        if isinstance(
            value,
            ExecutionDomain,
        ):
            return (
                NativeWorkerExecutionDomainSnapshot
                .from_execution_domain(
                    value
                )
            )

        return value

    @field_validator(
        "executable"
    )
    @classmethod
    def normalize_executable(
        cls,
        value: str,
    ) -> str:
        normalized = str(
            value
        ).strip()

        if not normalized:
            raise ValueError(
                "native-worker launch executable "
                "must not be empty"
            )

        if "\x00" in normalized:
            raise ValueError(
                "native-worker launch executable "
                "must not contain NUL"
            )

        return normalized

    @field_validator(
        "arguments"
    )
    @classmethod
    def validate_arguments(
        cls,
        values: tuple[
            str,
            ...,
        ],
    ) -> tuple[
        str,
        ...,
    ]:
        normalized = tuple(
            str(value)
            for value in values
        )

        for argument in normalized:
            if not argument:
                raise ValueError(
                    "native-worker launch arguments "
                    "must not contain empty entries"
                )

            if "\x00" in argument:
                raise ValueError(
                    "native-worker launch arguments "
                    "must not contain NUL"
                )

        return normalized

    @field_validator(
        "cwd"
    )
    @classmethod
    def validate_cwd(
        cls,
        value: str | None,
    ) -> str | None:
        if value is None:
            return None

        value = str(value)

        if not value.strip():
            raise ValueError(
                "native-worker launch cwd "
                "must not be empty"
            )

        if "\x00" in value:
            raise ValueError(
                "native-worker launch cwd "
                "must not contain NUL"
            )

        return value

    @model_validator(
        mode="after"
    )
    def validate_launch_truth(
        self,
    ) -> "NativeWorkerLaunchSpecification":
        if (
            self.execution_domain.runtime_id
            != self.runtime_id
        ):
            raise ValueError(
                "native-worker launch runtime_id "
                "must match execution domain runtime_id"
            )

        environment = (
            self.environment
        )

        if environment is not None:
            names = [
                item.name
                for item in environment
            ]

            if (
                len(names)
                != len(set(names))
            ):
                raise ValueError(
                    "native-worker launch environment "
                    "variable names must be unique"
                )

        return self

    def to_process_launch_request(
        self,
    ) -> NativeWorkerProcessLaunchRequest:
        environment = (
            self.environment
        )

        env: dict[
            str,
            str,
        ] | None

        if environment is None:
            env = None
        else:
            env = {
                item.name:
                    item.value
                for item in environment
            }

        return (
            NativeWorkerProcessLaunchRequest(
                process_id=self.process_id,
                runtime_id=self.runtime_id,
                argv=[
                    self.executable,
                    *self.arguments,
                ],
                cwd=self.cwd,
                env=env,
            )
        )
