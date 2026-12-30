from fastapi import status
from fastapi.testclient import TestClient

from relife_forecasting.main import app

client = TestClient(app)


def test_health_check():
    """Test the basic health check endpoint."""

    response = client.get("/health")

    assert response.status_code == 200

    data = response.json()

    assert "status" in data
    assert "timestamp" in data
    assert data["status"] == "healthy"
    assert isinstance(data["timestamp"], int)


def test_pvgis_outage_is_reported_to_clients(monkeypatch):
    """Without a connection to PVGIS, the health check and simulations must both say so."""

    monkeypatch.setenv("https_proxy", "http://unreachable.invalid")
    archetype = client.get("/building/available").json()[0]

    [service] = client.get("/health/external").json()["services"]
    simulation = client.post(
        "/simulate",
        params={
            "archetype": True,
            **{key: archetype[key] for key in ("category", "country", "name")},
        },
    )

    assert not service["available"]
    assert simulation.status_code == status.HTTP_503_SERVICE_UNAVAILABLE
    assert simulation.json()["service"] == service["service"]
