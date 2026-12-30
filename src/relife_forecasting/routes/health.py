import time

from fastapi import APIRouter

from relife_forecasting.config.logging import get_logger
from relife_forecasting.utils.external_services import get_pvgis_status

router = APIRouter(tags=["health"])

logger = get_logger(__name__)


@router.get("/health")
async def health_check():
    """Basic health check endpoint that returns service status and current timestamp."""

    return {"status": "healthy", "timestamp": int(time.time())}


@router.get("/health/external")
async def external_services_health():
    """Availability of the external services that simulations depend on."""

    return {"services": [await get_pvgis_status()]}
