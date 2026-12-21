"""Authenticated agent execution and call history."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status

from app.api.dependencies.auth import get_current_user
from app.api.dependencies.pagination import Pagination, get_pagination
from app.api.dependencies.services import get_inference_service
from app.api.endpoints.experiments.errors import (
    PUBLISHED_RESULT_RESPONSES,
    PublishedResultError,
    published_result_error,
)
from app.api.endpoints.experiments.schemas import ArtifactId
from app.api.endpoints.inference.schemas import (
    ForwardHistoryItem,
    ForwardHistoryResponse,
    ForwardRequest,
    ForwardResponse,
    ForwardStatsResponse,
)
from app.api.validation import PublicValidationRoute
from app.modules.auth.service import CurrentUser
from app.modules.experiments.entities import ExperimentBusy, ExperimentUnavailable
from app.modules.inference.entities import (
    AgentExecutionFailed,
    AgentTimedOut,
    ForwardStatus,
    IncompatibleVersion,
)
from app.modules.inference.service import InferenceService

router = APIRouter(tags=["Запуск агента"], route_class=PublicValidationRoute)

_HISTORY_ERRORS = {
    401: PUBLISHED_RESULT_RESPONSES[401],
    503: {"description": "Хранилище истории недоступно."},
}


@router.post(
    "/forward",
    response_model=ForwardResponse,
    summary="Задать вопрос сохранённой версии агента",
    responses={
        **PUBLISHED_RESULT_RESPONSES,
        409: {"description": "Версия не готова к запуску или исполнитель занят."},
        502: {"description": "Агент не завершил вызов успешно."},
        503: {"description": "Хранилище или инфраструктура запуска недоступны."},
        504: {"description": "Подтверждённый таймаут адаптера агента."},
    },
)
def forward(
    request: ForwardRequest,
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InferenceService, Depends(get_inference_service)],
) -> ForwardResponse:
    """Запускает выбранную физическую версию SkimSearchAgent и сохраняет результат вызова."""
    try:
        result = service.forward(user.id, request.version_id, request.question)
    except ExperimentBusy:
        raise HTTPException(
            status.HTTP_409_CONFLICT, "Agent executor is busy"
        ) from None
    except IncompatibleVersion:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "Saved version has no compatible launch profile",
        ) from None
    except AgentExecutionFailed:
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY, "Agent execution failed"
        ) from None
    except AgentTimedOut:
        raise HTTPException(
            status.HTTP_504_GATEWAY_TIMEOUT, "Agent execution timed out"
        ) from None
    except PublishedResultError as exc:
        raise published_result_error(exc) from None
    return ForwardResponse.model_validate(result)


@router.get(
    "/history",
    response_model=ForwardHistoryResponse,
    summary="История вызовов агента",
    responses=_HISTORY_ERRORS,
)
def list_history(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InferenceService, Depends(get_inference_service)],
    page: Annotated[Pagination, Depends(get_pagination)],
    version_id: Annotated[
        ArtifactId | None, Query(description="Публичный ID физической версии агента.")
    ] = None,
    call_status: Annotated[
        ForwardStatus | None, Query(alias="status", description="Статус вызова.")
    ] = None,
) -> ForwardHistoryResponse:
    """Возвращает вызовы текущего пользователя в порядке created_at DESC, call_id DESC.

    При отсутствии совпадений возвращает пустой список и total равный нулю.
    """
    try:
        result = service.list_calls(
            user.id,
            version_id=version_id,
            status=call_status,
            skip=page.offset,
            limit=page.limit,
        )
    except ExperimentUnavailable as exc:
        raise published_result_error(exc) from None
    return ForwardHistoryResponse(
        items=[ForwardHistoryItem.model_validate(call) for call in result.items],
        total=result.total,
        offset=page.offset,
        limit=page.limit,
    )


@router.get(
    "/stats",
    response_model=ForwardStatsResponse,
    summary="Статистика вызовов агента",
    responses=_HISTORY_ERRORS,
)
def get_stats(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InferenceService, Depends(get_inference_service)],
) -> ForwardStatsResponse:
    """Считает все вызовы текущего пользователя.

    Среднее и квантили используют сохранённые длительности успешных вызовов
    в миллисекундах. Квантили вычисляются линейной интерполяцией
    по правилу PostgreSQL percentile_cont. Если успешных вызовов нет,
    среднее и все квантили равны null.
    """
    try:
        result = service.get_stats(user.id)
    except ExperimentUnavailable as exc:
        raise published_result_error(exc) from None
    return ForwardStatsResponse.model_validate(result)


@router.delete(
    "/history",
    status_code=status.HTTP_204_NO_CONTENT,
    response_class=Response,
    summary="Удалить историю вызовов агента",
    responses=_HISTORY_ERRORS,
)
def delete_history(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[InferenceService, Depends(get_inference_service)],
) -> Response:
    """Удаляет записи истории текущего пользователя, существующие на момент операции.

    Пустая история также даёт 204. Активный forward продолжает выполняться.
    Сохранённый после очистки результат может появиться в истории как новый вызов.
    """
    try:
        service.delete_history(user.id)
    except ExperimentUnavailable as exc:
        raise published_result_error(exc) from None
    return Response(status_code=status.HTTP_204_NO_CONTENT)
