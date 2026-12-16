"""Router for the public HTTP API."""

from fastapi import APIRouter

from app.api.endpoints.system.router import router as system_router

router = APIRouter()
router.include_router(system_router)
