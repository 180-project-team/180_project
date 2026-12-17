"""Public output for a saved-version comparison."""

from typing import Literal

from pydantic import BaseModel, Field

from app.api.endpoints.experiments.schemas import TargetMetric, VersionMetrics


class PromptChange(BaseModel):
    path: str
    diff: str


class ModelComparison(BaseModel):
    version_a: VersionMetrics
    version_b: VersionMetrics
    metric: TargetMetric
    comparable: bool = Field(
        description="Условия сравнения подтверждены и все оценки сопоставлены."
    )
    reason: (
        Literal["different_ids", "incomplete_scores", "unknown_evaluation_context"]
        | None
    )
    expected_count: int | None
    paired_count: int | None
    improvement: float | None = Field(
        description="Версия B минус версия A. Null при несопоставимости."
    )
    changes: list[PromptChange]
