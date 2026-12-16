"""Assemble the experiment service from HTTP application dependencies."""

from typing import Annotated

from fastapi import Depends, Request

from app.api.dependencies.providers import get_experiment_store
from app.modules.experiments.entities import ExperimentStore
from app.modules.experiments.service import ExperimentService


def get_experiment_service(
    request: Request,
    store: Annotated[ExperimentStore | None, Depends(get_experiment_store)],
) -> ExperimentService:
    return ExperimentService(
        store=store,
        executor=getattr(request.app.state, "experiment_executor", None),
        data_root=getattr(request.app.state, "data_root", None),
    )
