"""Authenticated submission and listing of optimization experiments."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, status

from app.api.dependencies.auth import get_current_user
from app.api.dependencies.pagination import Pagination, get_pagination
from app.api.dependencies.services import get_experiment_service
from app.api.endpoints.experiments.schemas import (
    ExperimentAccepted,
    ExperimentCreate,
    ExperimentPage,
    ExperimentSummary,
    TargetMetric,
)
from app.api.validation import PublicValidationRoute
from app.modules.auth.service import CurrentUser
from app.modules.experiments.entities import (
    ExperimentBusy,
    ExperimentParameters,
    ExperimentStatus,
    ExperimentUnavailable,
    SampleSizeExceeded,
)
from app.modules.experiments.service import ExperimentService

router = APIRouter(
    prefix="/experiments", tags=["Эксперименты"], route_class=PublicValidationRoute
)

_UNAVAILABLE = "Experiment service unavailable"


@router.post(
    "",
    response_model=ExperimentAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Запуск эксперимента",
    responses={
        401: {"description": "Требуется действующий токен."},
        409: {"description": "Другой эксперимент уже занимает исполнитель."},
        503: {"description": "Датасет, хранилище или исполнитель недоступны."},
    },
)
def create_experiment(
    request: ExperimentCreate,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
) -> ExperimentAccepted:
    """Принимает параметры оптимизации и возвращает ID фонового эксперимента."""
    try:
        experiment_id = service.start(
            user.id, ExperimentParameters(**request.model_dump())
        )
    except SampleSizeExceeded as exc:
        raise HTTPException(
            status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=[
                {
                    "type": "less_than_equal",
                    "loc": ["body", "sample_size"],
                    "msg": f"Sample size must be at most {exc.available}",
                }
            ],
        ) from None
    except ExperimentBusy:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Experiment executor is busy"
        ) from None
    except ExperimentUnavailable:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, _UNAVAILABLE) from None
    return ExperimentAccepted(experiment_id=experiment_id)


@router.get(
    "",
    response_model=ExperimentPage,
    summary="Список экспериментов",
    responses={
        401: {"description": "Требуется действующий токен."},
        503: {"description": "Хранилище экспериментов недоступно."},
    },
)
def list_experiments(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
    page: Annotated[Pagination, Depends(get_pagination)],
    experiment_id: Annotated[str | None, Query(alias="id", min_length=1)] = None,
    experiment_status: Annotated[ExperimentStatus | None, Query(alias="status")] = None,
    target_metric: Annotated[TargetMetric | None, Query()] = None,
) -> ExperimentPage:
    """Возвращает только эксперименты текущего пользователя, от новых к старым."""
    try:
        items, total = service.list_experiments(
            user.id,
            experiment_id=experiment_id,
            status=experiment_status,
            target_metric=target_metric,
            skip=page.skip,
            limit=page.limit,
        )
    except ExperimentUnavailable:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, _UNAVAILABLE) from None
    return ExperimentPage(
        items=[ExperimentSummary.model_validate(item) for item in items],
        total=total,
        skip=page.skip,
        limit=page.limit,
    )
