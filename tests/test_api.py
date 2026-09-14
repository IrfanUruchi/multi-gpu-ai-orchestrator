from datetime import datetime, timezone

from fastapi.testclient import TestClient

import backend.main
from backend.main import app
from backend.schemas.hardware import HardwareSnapshot, SystemInfo


client = TestClient(app)


def test_root_endpoint() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert response.json() == {
        "name": "Multi-GPU AI Orchestrator",
        "status": "online",
        "version": "0.1.0",
    }


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "healthy"}


def test_hardware_endpoint(monkeypatch) -> None:
    snapshot = HardwareSnapshot(
        generated_at=datetime.now(timezone.utc),
        nvidia_driver_version="test-driver",
        system=SystemInfo(
            hostname="test-host",
            operating_system="Linux",
            kernel="test-kernel",
            architecture="x86_64",
            cpu_model="Test CPU",
            physical_cpu_cores=6,
            logical_cpu_cores=12,
            ram_total_mb=32768,
            ram_available_mb=24576,
            is_wsl=True,
            wsl_distribution="Ubuntu-24.04",
        ),
        gpus=[],
        warnings=[],
    )

    monkeypatch.setattr(
        backend.main,
        "detect_hardware",
        lambda: snapshot,
    )

    response = client.get("/api/v1/hardware")
    body = response.json()

    assert response.status_code == 200
    assert body["nvidia_driver_version"] == "test-driver"
    assert body["system"]["hostname"] == "test-host"
    assert body["system"]["is_wsl"] is True
    assert body["gpus"] == []
    assert body["warnings"] == []
