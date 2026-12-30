"""Outage reporting for the external services the API depends on (e.g., PVGIS)."""

import time
from typing import Any

import httpx

from relife_forecasting.catalogue.locations import COUNTRY_WEATHER_LOCATIONS
from relife_forecasting.catalogue.spec import Country

PVGIS = "pvgis"
PVGIS_TMY_URL = "https://re.jrc.ec.europa.eu/api/tmy"
CHECK_TIMEOUT_SECONDS = 10
CHECK_CACHE_SECONDS = 5 * 60

_status_cache: dict[str, dict[str, Any]] = {}


class ExternalServiceError(ConnectionError):
    """An external service failed. A ``ConnectionError``, so it is retried as transient."""

    code = "external_service_unavailable"

    def __init__(self, service: str) -> None:
        super().__init__(f"{service.upper()} is unavailable. Try again later.")
        self.service = service


async def _is_pvgis_available() -> bool:
    """Request the weather data simulations use; an outage may redirect to an HTML page."""
    location = COUNTRY_WEATHER_LOCATIONS[Country.BELGIUM]
    params = {"lat": location.latitude, "lon": location.longitude, "outputformat": "json"}
    try:
        async with httpx.AsyncClient(timeout=CHECK_TIMEOUT_SECONDS) as client:
            response = await client.get(PVGIS_TMY_URL, params=params)
        return response.is_success and "outputs" in response.json()
    except (httpx.HTTPError, ValueError):
        return False


async def get_pvgis_status() -> dict[str, Any]:
    """PVGIS availability, checked at most once per cache period in each worker."""
    cached = _status_cache.get(PVGIS)
    if cached is None or time.time() - cached["checked_at"] >= CHECK_CACHE_SECONDS:
        available = await _is_pvgis_available()
        cached = {"service": PVGIS, "available": available, "checked_at": int(time.time())}
        _status_cache[PVGIS] = cached
    return cached
