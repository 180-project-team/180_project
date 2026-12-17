"""Public endpoints for service information and database readiness."""

from typing import Annotated

from fastapi import APIRouter, Depends, Response, status

from app.api import AVAILABLE_STOPPING_MODES, SERVICE_DESCRIPTION, SERVICE_NAME
from app.api.dependencies.providers import (
    check_database_health,
    get_available_questions,
)
from app.api.endpoints.system.schemas import (
    DatasetInfo,
    HealthResponse,
    HealthStatus,
    IntegerBounds,
    OptimizationInfo,
    ServiceInfo,
    ThresholdBounds,
)
from app.common.metrics import METRIC_NAMES
from app.modules.experiments.entities import MAX_ITERATIONS, MIN_ITERATIONS

router = APIRouter(tags=["Система"])


@router.get(
    "/info",
    response_model=ServiceInfo,
    summary="Описание сервиса",
)
def get_info(
    available_questions: Annotated[int | None, Depends(get_available_questions)],
) -> ServiceInfo:
    """Возвращает сведения об агенте, датасете и параметрах оптимизации."""
    return ServiceInfo(
        name=SERVICE_NAME,
        description=SERVICE_DESCRIPTION,
        agent="SkimSearchAgent",
        dataset=DatasetInfo(
            name="2WikiMultiHopQA",
            description="Подготовленный набор многошаговых вопросов и корпус документов.",
            available_questions=available_questions,
        ),
        optimization=OptimizationInfo(
            metrics=METRIC_NAMES,
            stopping_modes=AVAILABLE_STOPPING_MODES,
            max_iterations=IntegerBounds(
                minimum=MIN_ITERATIONS, maximum=MAX_ITERATIONS
            ),
            improvement_threshold=ThresholdBounds(),
            sample_size=IntegerBounds(minimum=1, maximum=available_questions),
        ),
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Готовность приложения и БД",
    responses={
        status.HTTP_503_SERVICE_UNAVAILABLE: {
            "model": HealthResponse,
            "description": "База данных недоступна.",
        },
    },
)
def get_health(
    response: Response,
    database_available: Annotated[bool, Depends(check_database_health)],
) -> HealthResponse:
    """Возвращает состояние приложения и его подключения к базе данных."""
    database: HealthStatus = "ok" if database_available else "unavailable"
    if not database_available:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    return HealthResponse(status=database, database=database)
