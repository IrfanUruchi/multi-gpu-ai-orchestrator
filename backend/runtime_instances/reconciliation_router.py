from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import APIRouter

from backend.runtime_instances.reconciler import (
    RuntimeInstanceReconciler,
    RuntimeInstanceReconciliationWorker,
)


_reconciler = RuntimeInstanceReconciler()

_worker = RuntimeInstanceReconciliationWorker(
    _reconciler
)


@asynccontextmanager
async def reconciliation_lifespan(
    _: object,
) -> AsyncIterator[None]:
    await _worker.start()

    try:
        yield

    finally:
        await _worker.stop()


router = APIRouter(
    prefix="/api/v1/runtime-reconciliation",
    tags=["Runtime Reconciliation"],
    lifespan=reconciliation_lifespan,
)


@router.get(
    "/status",
)
def reconciliation_status(
) -> dict[str, Any]:
    return _worker.status()


@router.post(
    "/run",
)
async def run_reconciliation(
) -> dict[str, Any]:
    summary = await _worker.run_once()

    return {
        "status": "completed",
        "summary": summary.to_dict(),
    }
