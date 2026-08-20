from pydantic import ValidationError

from backend.execution.models import (
    ExecutionGroup,
    ExecutionTopology,
)
from backend.runtime_selection.authority import (
    provider_for_runtime,
)


# EXECUTION_TOPOLOGY_OBSERVATIONAL_V2_4C2
#
# This is an observational compatibility bridge.
#
# The shipped execution contract is STILL:
#
#   runtime_id
#   gpu_devices
#   tensor_split
#
# C2 derives a provider-separated view from those fields.
#
# It MUST NOT:
#
# - select a runtime
# - select a device
# - alter device ordering
# - alter tensor geometry
# - affect placement
# - affect adapter binding
#
# When an older/manual record cannot be represented truthfully,
# return None rather than inventing topology.


def derive_observational_topology(
    *,
    runtime_id: str,
    device_ids: list[str],
    tensor_split: list[float],
) -> ExecutionTopology | None:
    runtime = (
        str(runtime_id or "")
        .strip()
    )

    if not runtime:
        return None

    provider = (
        provider_for_runtime(
            runtime
        )
    )

    if provider is None:
        return None

    normalized_devices = [
        str(device_id).strip()
        for device_id
        in device_ids
        if str(device_id).strip()
    ]

    try:
        normalized_split = [
            float(value)
            for value
            in tensor_split
        ]

    except (
        TypeError,
        ValueError,
    ):
        return None


    # CPU remains a zero-accelerator execution domain.
    if provider == "cpu":
        if (
            normalized_devices
            or normalized_split
        ):
            return None

        return ExecutionTopology(
            groups=[
                ExecutionGroup(
                    provider="cpu",
                    runtime_id=runtime,
                )
            ]
        )


    # Accelerator topology without a physical device list is
    # not sufficiently grounded to describe truthfully.
    if not normalized_devices:
        return None


    # An empty split is valid for one or more devices because
    # runtime-native fitting may own geometry.
    #
    # A non-empty split must preserve the current positional
    # contract exactly.
    if (
        normalized_split
        and len(normalized_split)
        != len(normalized_devices)
    ):
        return None


    try:
        group = ExecutionGroup(
            provider=provider,
            runtime_id=runtime,
            device_ids=(
                normalized_devices
            ),
            tensor_split=(
                normalized_split
            ),
        )

        return ExecutionTopology(
            groups=[
                group
            ]
        )

    except (
        ValidationError,
        ValueError,
    ):
        return None
