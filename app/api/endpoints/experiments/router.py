"""Authenticated submission and listing of optimization experiments."""

import logging
import re
from pathlib import Path as FilePath
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Query, status
from fastapi.responses import FileResponse
from starlette.types import Receive, Scope, Send

from app.api import AVAILABLE_STOPPING_MODES
from app.api.dependencies.auth import get_current_user
from app.api.dependencies.pagination import Pagination, get_pagination
from app.api.dependencies.services import get_experiment_service
from app.api.endpoints.experiments.errors import (
    PUBLISHED_RESULT_RESPONSES,
    PublishedResultError,
    published_result_error,
)
from app.api.endpoints.experiments.schemas import (
    ArtifactId,
    ExperimentAccepted,
    ExperimentCreate,
    ExperimentMetrics,
    ExperimentPage,
    ExperimentSummary,
    IterationMetrics,
    TargetMetric,
    VersionMetrics,
)
from app.api.validation import PublicValidationRoute
from app.modules.auth.service import CurrentUser
from app.modules.experiments.entities import (
    ExperimentBusy,
    ExperimentParameters,
    ExperimentStatus,
    ExperimentUnavailable,
    SampleSizeExceeded,
    VersionStatus,
)
from app.modules.experiments.service import ExperimentService

router = APIRouter(
    prefix="/experiments", tags=["Эксперименты"], route_class=PublicValidationRoute
)

_UNAVAILABLE = "Experiment service unavailable"
logger = logging.getLogger(__name__)


class TemporaryArchiveResponse(FileResponse):
    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # Consume the file in FileResponse itself so deletion also works with pathsend servers.
        extensions = {
            name: value
            for name, value in scope.get("extensions", {}).items()
            if name != "http.response.pathsend"
        }
        try:
            await super().__call__({**scope, "extensions": extensions}, receive, send)
        finally:
            try:
                FilePath(self.path).unlink(missing_ok=True)
            except OSError:
                logger.exception("Could not remove temporary agent archive")


@router.post(
    "",
    response_model=ExperimentAccepted,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Запуск эксперимента",
    responses={
        401: {"description": "Требуется действующий токен."},
        409: {"description": "Другой эксперимент уже занимает исполнитель."},
        503: {
            "description": (
                "Датасет, хранилище или исполнитель недоступны. "
                "Режим auto временно недоступен до введения серверного лимита итераций."
            )
        },
    },
)
def create_experiment(
    request: ExperimentCreate,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
) -> ExperimentAccepted:
    """Принимает параметры оптимизации и возвращает ID фонового эксперимента."""
    if request.stopping_mode not in AVAILABLE_STOPPING_MODES:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Automatic optimization is temporarily unavailable until a server iteration limit is enabled",
        )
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
            skip=page.offset,
            limit=page.limit,
        )
    except ExperimentUnavailable:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, _UNAVAILABLE) from None
    return ExperimentPage(
        items=[ExperimentSummary.model_validate(item) for item in items],
        total=total,
        offset=page.offset,
        limit=page.limit,
    )


@router.get(
    "/{id}/metrics",
    response_model=ExperimentMetrics,
    summary="Опубликованные метрики и итерации",
    responses=PUBLISHED_RESULT_RESPONSES,
)
def get_experiment_metrics(
    id: Annotated[ArtifactId, Path(description="ID эксперимента.")],
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
    version_id: Annotated[
        ArtifactId | None, Query(description="ID версии этого эксперимента.")
    ] = None,
    version_status: VersionStatus | None = None,
) -> ExperimentMetrics:
    """Возвращает только опубликованные оценки, включая результаты неудавшегося эксперимента."""
    try:
        result = service.get_metrics(
            user.id, id, version_id=version_id, version_status=version_status
        )
    except PublishedResultError as exc:
        raise published_result_error(exc) from None
    return ExperimentMetrics(
        experiment_id=result.experiment.experiment_id,
        status=result.experiment.status,
        target_metric=result.experiment.configuration.target_metric,
        final_version_id=result.experiment.final_version_id,
        versions=[VersionMetrics.from_evaluation(item) for item in result.versions],
        iterations=[
            IterationMetrics.model_validate(item) for item in result.iterations
        ],
    )


@router.get(
    "/{id}/final",
    response_class=TemporaryArchiveResponse,
    summary="Скачать итогового агента",
    responses={
        **PUBLISHED_RESULT_RESPONSES,
        200: {
            "description": "ZIP-архив итогового агента.",
            "content": {
                "application/zip": {"schema": {"type": "string", "format": "binary"}}
            },
        },
    },
)
def download_final_agent(
    id: Annotated[ArtifactId, Path(description="ID завершённого эксперимента.")],
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
) -> TemporaryArchiveResponse:
    """Упаковывает сохранённый экспорт принятой версии агента."""
    try:
        archive = service.export_agent(user.id, id)
    except PublishedResultError as exc:
        raise published_result_error(exc) from None
    filename_id = re.sub(r"[^a-zA-Z0-9_-]", "-", id[:80])
    return TemporaryArchiveResponse(
        archive, media_type="application/zip", filename=f"agent-{filename_id}.zip"
    )
