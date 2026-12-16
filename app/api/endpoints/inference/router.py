"""Run an authenticated question on an owned physical agent version."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, status

from app.api.dependencies.auth import get_current_user
from app.api.dependencies.services import get_inference_service
from app.api.endpoints.experiments.errors import (
    PUBLISHED_RESULT_RESPONSES,
    PublishedResultError,
    published_result_error,
)
from app.api.endpoints.inference.schemas import ForwardRequest, ForwardResponse
from app.api.validation import PublicValidationRoute
from app.modules.auth.service import CurrentUser
from app.modules.experiments.entities import ExperimentBusy
from app.modules.inference.entities import (
    AgentExecutionFailed,
    AgentTimedOut,
    IncompatibleVersion,
)
from app.modules.inference.service import InferenceService

router = APIRouter(tags=["Запуск агента"], route_class=PublicValidationRoute)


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
