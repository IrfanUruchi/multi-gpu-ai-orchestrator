from __future__ import annotations

import hmac
import os


# NATIVE_WORKER_AUTHENTICATED_TRANSPORT_V2_6A4
#
# Transport/authentication boundary for host-native workers.
#
# A4 deliberately does NOT:
#
# - execute commands
# - launch native processes
# - install runtimes
# - alter Runtime Packs
# - alter runtime selection
# - activate Metal


NATIVE_WORKER_TOKEN_ENV = (
    "MGAI_NATIVE_WORKER_TOKEN"
)


class NativeWorkerTransportError(
    RuntimeError
):
    pass


class NativeWorkerTransportNotFoundError(
    NativeWorkerTransportError
):
    pass


class NativeWorkerTransportConflictError(
    NativeWorkerTransportError
):
    pass


class NativeWorkerAuthenticationError(
    NativeWorkerTransportError
):
    pass


class NativeWorkerTransportConfigurationError(
    NativeWorkerTransportError
):
    pass


def configured_native_worker_token() -> str:
    token = os.environ.get(
        NATIVE_WORKER_TOKEN_ENV,
        "",
    ).strip()

    if not token:
        raise NativeWorkerTransportConfigurationError(
            "native-worker authentication token "
            "is not configured"
        )

    return token


def authenticate_native_worker(
    authorization: str | None,
) -> None:
    if authorization is None:
        raise NativeWorkerAuthenticationError(
            "native-worker authorization "
            "header is required"
        )

    prefix = "Bearer "

    if not authorization.startswith(
        prefix
    ):
        raise NativeWorkerAuthenticationError(
            "native-worker authorization "
            "must use Bearer authentication"
        )

    supplied = authorization[
        len(prefix):
    ].strip()

    if not supplied:
        raise NativeWorkerAuthenticationError(
            "native-worker bearer token "
            "must not be empty"
        )

    expected = (
        configured_native_worker_token()
    )

    if not hmac.compare_digest(
        supplied,
        expected,
    ):
        raise NativeWorkerAuthenticationError(
            "native-worker authentication "
            "failed"
        )


from pydantic import BaseModel

from backend.native_worker_commands import (
    NativeWorkerCommandStore,
    NativeWorkerQueuedCommand,
)
from backend.native_worker_commands import (
    NativeWorkerCommandStore,
    NativeWorkerQueuedCommand,
)
from backend.native_worker_protocol import (
    NativeWorkerCommand,
    NativeWorkerCommandResult,
    NativeWorkerHeartbeat,
    NativeWorkerRegistration,
)
from backend.native_worker_registry import (
    NativeWorkerLiveness,
    NativeWorkerRecord,
    NativeWorkerRegistryService,
)


class NativeWorkerTransportState(
    BaseModel
):
    record: NativeWorkerRecord
    liveness: NativeWorkerLiveness


class NativeWorkerTransportService:
    def __init__(
        self,
        *,
        registry: NativeWorkerRegistryService | None = None,
        command_store: NativeWorkerCommandStore | None = None,
    ) -> None:
        self.registry = (
            registry
            or NativeWorkerRegistryService()
        )

        self.command_store = (
            command_store
            or NativeWorkerCommandStore()
        )


    def register(
        self,
        *,
        authorization: str | None,
        registration: NativeWorkerRegistration,
    ) -> NativeWorkerTransportState:
        authenticate_native_worker(
            authorization
        )

        record = self.registry.register(
            registration
        )

        return NativeWorkerTransportState(
            record=record,
            liveness=self.registry.liveness(
                record.identity.worker_id
            ),
        )

    def heartbeat(
        self,
        *,
        authorization: str | None,
        heartbeat: NativeWorkerHeartbeat,
    ) -> NativeWorkerTransportState:
        authenticate_native_worker(
            authorization
        )

        record = self.registry.heartbeat(
            heartbeat
        )

        return NativeWorkerTransportState(
            record=record,
            liveness=self.registry.liveness(
                record.identity.worker_id
            ),
        )

    def worker_state(
        self,
        *,
        authorization: str | None,
        worker_id: str,
    ) -> NativeWorkerTransportState:
        authenticate_native_worker(
            authorization
        )

        record = self.registry.get_worker(
            worker_id
        )

        if record is None:
            raise NativeWorkerTransportNotFoundError(
                "native worker is not registered"
            )

        return NativeWorkerTransportState(
            record=record,
            liveness=self.registry.liveness(
                record.identity.worker_id
            ),
        )

    def enqueue_command(
        self,
        *,
        authorization: str | None,
        command: NativeWorkerCommand,
    ) -> NativeWorkerQueuedCommand:
        authenticate_native_worker(
            authorization
        )

        record = self.registry.get_worker(
            command.worker_id
        )

        if record is None:
            raise NativeWorkerTransportNotFoundError(
                "native worker is not registered"
            )

        return self.command_store.enqueue(
            command
        )

    def claim_command(
        self,
        *,
        authorization: str | None,
        worker_id: str,
    ) -> NativeWorkerQueuedCommand | None:
        authenticate_native_worker(
            authorization
        )

        record = self.registry.get_worker(
            worker_id
        )

        if record is None:
            raise NativeWorkerTransportNotFoundError(
                "native worker is not registered"
            )

        liveness = self.registry.liveness(
            worker_id
        )

        if liveness != "online":
            raise NativeWorkerTransportConflictError(
                "native worker is not online"
            )

        return self.command_store.claim_next(
            worker_id
        )

    def submit_command_result(
        self,
        *,
        authorization: str | None,
        result: NativeWorkerCommandResult,
    ) -> NativeWorkerQueuedCommand:
        authenticate_native_worker(
            authorization
        )

        record = self.registry.get_worker(
            result.worker_id
        )

        if record is None:
            raise NativeWorkerTransportNotFoundError(
                "native worker is not registered"
            )

        return self.command_store.submit_result(
            result
        )
