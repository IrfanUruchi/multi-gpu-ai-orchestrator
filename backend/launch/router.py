from __future__ import annotations

from fastapi import (
    APIRouter,
    HTTPException,
    status,
)

from backend.launch.admission import (
    TransitionalResourceBusyError,
)
from backend.launch.inventory import (
    GPUInventoryError,
)
from backend.launch.models import (
    GPUInventoryResponse,
    LaunchGoalsResponse,
    LaunchPlan,
    LaunchRequest,
    LaunchResponse,
)
from backend.launch.planner import (
    LaunchPlannerError,
)
from backend.launch.runtime_api import (
    RuntimeAPIError,
)
from backend.launch.service import (
    PlannerLaunchService,
    RuntimePackRequiredError,
)
from backend.model_registry.service import (
    ModelNotFoundError,
)


_service = PlannerLaunchService()


router = APIRouter(
    prefix="/api/v1/launch",
    tags=["Planner-Driven Launch"],
)


@router.get(
    "/goals",
    response_model=LaunchGoalsResponse,
)
def launch_goals(
) -> LaunchGoalsResponse:
    return _service.goals()


@router.get(
    "/inventory",
    response_model=GPUInventoryResponse,
)
def launch_inventory(
) -> GPUInventoryResponse:
    try:
        return _service.inventory()

    except GPUInventoryError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_503_SERVICE_UNAVAILABLE
            ),
            detail=str(error),
        ) from error


@router.post(
    "/plan",
    response_model=LaunchPlan,
)
async def create_launch_plan(
    request: LaunchRequest,
) -> LaunchPlan:
    try:
        return await _service.plan(
            request
        )

    except ModelNotFoundError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(error),
        ) from error

    except TransitionalResourceBusyError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=error.as_detail(),
        ) from error

    except (
        GPUInventoryError,
        LaunchPlannerError,
    ) as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error

    except RuntimeAPIError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_502_BAD_GATEWAY
            ),
            detail=str(error),
        ) from error


@router.post(
    "",
    response_model=LaunchResponse,
)
async def launch_model(
    request: LaunchRequest,
) -> LaunchResponse:
    try:
        return await _service.launch(
            request
        )

    except ModelNotFoundError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_404_NOT_FOUND
            ),
            detail=str(error),
        ) from error

    except TransitionalResourceBusyError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=error.as_detail(),
        ) from error

    except (
        GPUInventoryError,
        LaunchPlannerError,
    ) as error:
        raise HTTPException(
            status_code=(
                status.HTTP_400_BAD_REQUEST
            ),
            detail=str(error),
        ) from error

    except RuntimePackRequiredError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_409_CONFLICT
            ),
            detail=error.as_detail(),
        ) from error

    except RuntimeAPIError as error:
        raise HTTPException(
            status_code=(
                status.HTTP_502_BAD_GATEWAY
            ),
            detail=str(error),
        ) from error
