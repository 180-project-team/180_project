"""ASGI entry point for the Project 180 API."""

import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool

from app.api import SERVICE_DESCRIPTION, SERVICE_NAME, SERVICE_VERSION
from app.api.dependencies.providers import get_jwt_secret, load_question_count
from app.api.router import router


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    if os.environ.get("APP_MODE") == "api" and get_jwt_secret() is None:
        raise RuntimeError("JWT_SECRET is required in API mode")
    application.state.available_questions = await run_in_threadpool(load_question_count)
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title=SERVICE_NAME,
        description=SERVICE_DESCRIPTION,
        version=SERVICE_VERSION,
        lifespan=lifespan,
    )
    application.include_router(router)
    return application


app = create_app()
