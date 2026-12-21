"""ASGI entry point for the Project 180 API."""

import logging
import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from functools import partial

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from sqlalchemy.orm import sessionmaker

from app.api import SERVICE_DESCRIPTION, SERVICE_NAME, SERVICE_VERSION
from app.api.dependencies.providers import create_experiment_store, get_jwt_secret
from app.api.router import router
from app.db.session import create_database_engine
from app.modules.experiments.config import get_data_root
from app.modules.experiments.entities import ExperimentStore, ExperimentUnavailable
from app.modules.experiments.executor import ExperimentExecutor

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(
    application: FastAPI,
    *,
    experiment_store_factory: Callable[[], ExperimentStore | None] | None,
) -> AsyncIterator[None]:
    if os.environ.get("APP_MODE") == "api" and get_jwt_secret() is None:
        raise RuntimeError("JWT_SECRET is required in API mode")
    engine = create_database_engine()
    application.state.db_engine = engine
    sessions = sessionmaker(bind=engine) if engine is not None else None
    application.state.session_factory = sessions
    application.state.data_root = get_data_root()
    application.state.experiment_store = None
    application.state.experiment_executor = None
    executor = None
    try:
        try:
            store = (
                await run_in_threadpool(create_experiment_store, sessions)
                if experiment_store_factory is None
                else await run_in_threadpool(experiment_store_factory)
            )
            application.state.experiment_store = store
            if store is not None:
                await run_in_threadpool(store.fail_interrupted)
                executor = ExperimentExecutor()
        except ExperimentUnavailable:
            logger.warning(
                "Experiment state recovery failed; heavy execution is unavailable"
            )
        application.state.experiment_executor = executor
        yield
    finally:
        try:
            if executor is not None:
                executor.stop_accepting()
                await run_in_threadpool(executor.shutdown)
        finally:
            if engine is not None:
                await run_in_threadpool(engine.dispose)


def create_app(
    *,
    experiment_store_factory: Callable[[], ExperimentStore | None] | None = None,
) -> FastAPI:
    application = FastAPI(
        title=SERVICE_NAME,
        description=SERVICE_DESCRIPTION,
        version=SERVICE_VERSION,
        lifespan=partial(lifespan, experiment_store_factory=experiment_store_factory),
    )
    application.include_router(router)
    return application


app = create_app()
