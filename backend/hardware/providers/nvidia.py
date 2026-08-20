from collections.abc import Callable
from typing import Any, TypeVar

import pynvml as nvml

from backend.schemas.hardware import GpuDevice


T = TypeVar("T")


def _decode(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")

    return str(value)


def _megabytes(value: int) -> int:
    return round(value / 1024**2)


def _read_metric(
    name: str,
    function: Callable[..., T],
    unavailable: dict[str, str],
    *args: Any,
) -> T | None:
    try:
        return function(*args)
    except nvml.NVMLError as error:
        unavailable[name] = f"{type(error).__name__}: {error}"
        return None
    except Exception as error:
        unavailable[name] = f"{type(error).__name__}: {error}"
        return None


def _read_compute_capability(
    handle: Any,
    unavailable: dict[str, str],
) -> str | None:
    function = getattr(nvml, "nvmlDeviceGetCudaComputeCapability", None)

    if function is None:
        unavailable["cuda_compute_capability"] = (
            "The installed NVML binding does not expose this function."
        )
        return None

    result = _read_metric(
        "cuda_compute_capability",
        function,
        unavailable,
        handle,
    )

    if result is None:
        return None

    major, minor = result
    return f"{major}.{minor}"


def detect_nvidia_gpus() -> tuple[list[GpuDevice], str | None, list[str]]:
    devices: list[GpuDevice] = []
    warnings: list[str] = []
    driver_version: str | None = None
    initialized = False

    try:
        nvml.nvmlInit()
        initialized = True
    except nvml.NVMLError as error:
        warnings.append(f"NVML initialization failed: {error}")
        return devices, driver_version, warnings

    try:
        try:
            driver_version = _decode(nvml.nvmlSystemGetDriverVersion())
        except nvml.NVMLError as error:
            warnings.append(f"Could not read NVIDIA driver version: {error}")

        try:
            device_count = nvml.nvmlDeviceGetCount()
        except nvml.NVMLError as error:
            warnings.append(f"Could not read NVIDIA GPU count: {error}")
            return devices, driver_version, warnings

        for index in range(device_count):
            unavailable: dict[str, str] = {}

            try:
                handle = nvml.nvmlDeviceGetHandleByIndex(index)
            except nvml.NVMLError as error:
                warnings.append(f"Could not access NVIDIA GPU {index}: {error}")
                continue

            name_value = _read_metric(
                "name",
                nvml.nvmlDeviceGetName,
                unavailable,
                handle,
            )
            uuid_value = _read_metric(
                "uuid",
                nvml.nvmlDeviceGetUUID,
                unavailable,
                handle,
            )
            memory = _read_metric(
                "memory",
                nvml.nvmlDeviceGetMemoryInfo,
                unavailable,
                handle,
            )
            utilization = _read_metric(
                "utilization",
                nvml.nvmlDeviceGetUtilizationRates,
                unavailable,
                handle,
            )
            temperature = _read_metric(
                "temperature",
                nvml.nvmlDeviceGetTemperature,
                unavailable,
                handle,
                nvml.NVML_TEMPERATURE_GPU,
            )
            power_usage = _read_metric(
                "power_draw",
                nvml.nvmlDeviceGetPowerUsage,
                unavailable,
                handle,
            )
            power_limit = _read_metric(
                "power_limit",
                nvml.nvmlDeviceGetPowerManagementLimit,
                unavailable,
                handle,
            )
            pci_info = _read_metric(
                "pcie_bus_id",
                nvml.nvmlDeviceGetPciInfo,
                unavailable,
                handle,
            )
            pcie_generation_current = _read_metric(
                "pcie_generation_current",
                nvml.nvmlDeviceGetCurrPcieLinkGeneration,
                unavailable,
                handle,
            )
            pcie_generation_max = _read_metric(
                "pcie_generation_max",
                nvml.nvmlDeviceGetMaxPcieLinkGeneration,
                unavailable,
                handle,
            )
            pcie_width_current = _read_metric(
                "pcie_width_current",
                nvml.nvmlDeviceGetCurrPcieLinkWidth,
                unavailable,
                handle,
            )
            pcie_width_max = _read_metric(
                "pcie_width_max",
                nvml.nvmlDeviceGetMaxPcieLinkWidth,
                unavailable,
                handle,
            )

            uuid = _decode(uuid_value) if uuid_value is not None else None
            name = (
                _decode(name_value)
                if name_value is not None
                else f"Unknown NVIDIA GPU {index}"
            )

            bus_id: str | None = None
            if pci_info is not None:
                bus_id_value = getattr(pci_info, "busId", None)
                if bus_id_value is not None:
                    bus_id = _decode(bus_id_value)

            devices.append(
                GpuDevice(
                    id=uuid or f"nvidia-index-{index}",
                    provider_index=index,
                    vendor="nvidia",
                    name=name,
                    uuid=uuid,
                    vram_total_mb=(
                        _megabytes(memory.total)
                        if memory is not None
                        else None
                    ),
                    vram_used_mb=(
                        _megabytes(memory.used)
                        if memory is not None
                        else None
                    ),
                    vram_free_mb=(
                        _megabytes(memory.free)
                        if memory is not None
                        else None
                    ),
                    gpu_utilization_percent=(
                        utilization.gpu
                        if utilization is not None
                        else None
                    ),
                    memory_utilization_percent=(
                        utilization.memory
                        if utilization is not None
                        else None
                    ),
                    temperature_c=temperature,
                    power_draw_w=(
                        round(power_usage / 1000, 2)
                        if power_usage is not None
                        else None
                    ),
                    power_limit_w=(
                        round(power_limit / 1000, 2)
                        if power_limit is not None
                        else None
                    ),
                    pcie_bus_id=bus_id,
                    pcie_generation_current=pcie_generation_current,
                    pcie_generation_max=pcie_generation_max,
                    pcie_width_current=pcie_width_current,
                    pcie_width_max=pcie_width_max,
                    cuda_compute_capability=_read_compute_capability(
                        handle,
                        unavailable,
                    ),
                    unavailable_metrics=unavailable,
                )
            )

    finally:
        if initialized:
            try:
                nvml.nvmlShutdown()
            except nvml.NVMLError as error:
                warnings.append(f"NVML shutdown failed: {error}")

    return devices, driver_version, warnings
