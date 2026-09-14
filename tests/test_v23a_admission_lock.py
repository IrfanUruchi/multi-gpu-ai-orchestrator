from __future__ import annotations

import asyncio

from backend.launch.models import (
    LaunchPlan,
    LaunchRequest,
)
from backend.launch.service import (
    PlannerLaunchService,
)


# V2_3A3_TESTS


def test_concurrent_launches_serialize_initial_admission(
) -> None:
    async def exercise() -> None:
        service = PlannerLaunchService(
            registry=object(),
            planner=object(),
            runtime_api=object(),
            runtime_packs=object(),
            calibrator=object(),
        )

        first_entered = asyncio.Event()
        release_first = asyncio.Event()
        second_entered = asyncio.Event()

        active = 0
        maximum_active = 0

        async def fake_initial(
            request: LaunchRequest,
        ):
            nonlocal active
            nonlocal maximum_active

            active += 1

            maximum_active = max(
                maximum_active,
                active,
            )

            if request.model_id == "mdl_first":
                first_entered.set()

                await release_first.wait()
            else:
                second_entered.set()

            await asyncio.sleep(0)

            active -= 1

            plan = LaunchPlan.model_construct(
                model_id=request.model_id,
            )

            return (
                plan,
                {
                    "instance_id":
                        f"inst_{request.model_id}"
                },
                False,
                False,
            )

        service._admit_and_execute_initial = (
            fake_initial
        )

        first = asyncio.create_task(
            service.launch(
                LaunchRequest(
                    model_id="mdl_first"
                )
            )
        )

        await asyncio.wait_for(
            first_entered.wait(),
            timeout=1.0,
        )

        second = asyncio.create_task(
            service.launch(
                LaunchRequest(
                    model_id="mdl_second"
                )
            )
        )

        # Give the second coroutine an opportunity to run.
        # It must remain outside the critical section.
        await asyncio.sleep(0.05)

        assert maximum_active == 1
        assert not second_entered.is_set()

        release_first.set()

        await asyncio.wait_for(
            asyncio.gather(
                first,
                second,
            ),
            timeout=2.0,
        )

        assert second_entered.is_set()
        assert maximum_active == 1

    asyncio.run(
        exercise()
    )
