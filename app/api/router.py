"""Router for the public HTTP API."""

from fastapi import APIRouter

from app.api.endpoints.auth.router import router as auth_router
from app.api.endpoints.experiments.router import router as experiments_router
from app.api.endpoints.inference.router import router as inference_router
from app.api.endpoints.models.router import router as models_router
from app.api.endpoints.system.router import router as system_router

router = APIRouter()
router.include_router(system_router)
router.include_router(auth_router)
router.include_router(experiments_router)
router.include_router(models_router)
router.include_router(inference_router)
