"""Compare saved model versions belonging to the current user."""

from typing import Annotated

from fastapi import APIRouter, Depends, Query

from app.api.dependencies.auth import get_current_user
from app.api.dependencies.services import get_experiment_service
from app.api.endpoints.experiments.errors import (
    PUBLISHED_RESULT_RESPONSES,
    PublishedResultError,
    published_result_error,
)
from app.api.endpoints.experiments.schemas import (
    ArtifactId,
    TargetMetric,
    VersionMetrics,
)
from app.api.endpoints.models.schemas import ModelComparison, PromptChange
from app.api.validation import PublicValidationRoute
from app.modules.auth.service import CurrentUser
from app.modules.experiments.service import ExperimentService
from app.modules.optimizer.skim import SKIM_PROMPT

router = APIRouter(prefix="/models", tags=["Модели"], route_class=PublicValidationRoute)


@router.get(
    "/compare",
    response_model=ModelComparison,
    summary="Сравнить сохранённые версии",
    responses=PUBLISHED_RESULT_RESPONSES,
)
def compare_models(
    user: Annotated[CurrentUser, Depends(get_current_user)],
    service: Annotated[ExperimentService, Depends(get_experiment_service)],
    version_a: Annotated[ArtifactId, Query(description="ID исходной версии.")],
    version_b: Annotated[ArtifactId, Query(description="ID сравниваемой версии.")],
    metric: TargetMetric = "fact_recall",
) -> ModelComparison:
    """Сравнивает промпты и опубликованные оценки. При несопоставимости improvement равен null."""
    try:
        result = service.compare_models(user.id, version_a, version_b, metric)
    except PublishedResultError as exc:
        raise published_result_error(exc) from None

    return ModelComparison(
        version_a=VersionMetrics.from_evaluation(result.version_a),
        version_b=VersionMetrics.from_evaluation(result.version_b),
        metric=result.metric,
        comparable=result.comparable,
        reason=result.reason,
        expected_count=result.expected_count,
        paired_count=result.paired_count,
        improvement=result.improvement,
        changes=[PromptChange(path=SKIM_PROMPT.as_posix(), diff=result.diff)]
        if result.diff
        else [],
    )
