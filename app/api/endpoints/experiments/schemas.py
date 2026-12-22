"""Public request and response schemas for experiments."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from app.api.dependencies.pagination import PaginationResponse
from app.common.metrics import METRIC_NAMES
from app.modules.experiments.entities import (
    MAX_ITERATIONS,
    MIN_ITERATIONS,
    EvaluationStatus,
    ExperimentStatus,
    StoppingMode,
    VersionStatus,
)
from app.modules.experiments.artifacts import VersionEvaluation


def _validate_metric(value: str) -> str:
    if value not in METRIC_NAMES:
        raise ValueError("Unsupported quality metric")
    return value


TargetMetric = Annotated[
    str,
    AfterValidator(_validate_metric),
    Field(json_schema_extra={"enum": list(METRIC_NAMES)}),
]
ArtifactId = Annotated[str, Field(min_length=1, pattern=r"^[^\s/\\\x00-\x1f\x7f]+$")]


class ExperimentConfiguration(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    target_metric: TargetMetric
    stopping_mode: StoppingMode
    sample_size: Annotated[int, Field(strict=True, gt=0)]
    max_iterations: (
        Annotated[int, Field(strict=True, ge=MIN_ITERATIONS, le=MAX_ITERATIONS)] | None
    ) = None
    improvement_threshold: (
        Annotated[float, Field(strict=True, gt=0, allow_inf_nan=False)] | None
    ) = None


class ExperimentCreate(ExperimentConfiguration):
    model_config = ConfigDict(extra="forbid")

    @model_validator(mode="after")
    def validate_stopping_parameters(self) -> Self:
        if self.stopping_mode == "max_iterations":
            if (
                self.max_iterations is None
                or "improvement_threshold" in self.model_fields_set
            ):
                raise ValueError("max_iterations mode requires max_iterations only")
        elif (
            self.improvement_threshold is None
            or "max_iterations" in self.model_fields_set
        ):
            raise ValueError("auto mode requires improvement_threshold only")
        return self


class ExperimentAccepted(BaseModel):
    experiment_id: str
    status: Literal["pending"] = "pending"


class ExperimentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    experiment_id: str
    status: ExperimentStatus
    configuration: ExperimentConfiguration
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    iterations_count: int
    baseline_metric_value: float | None
    final_metric_value: float | None
    improvement: float | None
    final_version_id: str | None
    stop_reason: str | None
    error: str | None
    current_stage: str | None = None
    current_iteration: int = 0


class ExperimentPage(PaginationResponse):
    items: list[ExperimentSummary]


class MetricScore(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    mean: float | None = Field(description="Средняя оценка. Null, если оценок нет.")
    count: int


class VersionMetrics(BaseModel):
    version_id: str
    parent_version_id: str | None
    iteration: int
    status: VersionStatus | None
    evaluation_status: EvaluationStatus
    expected_questions: int | None = None
    evaluated_questions: int
    total_questions: int
    successful_questions: int
    failed_questions: int
    metrics: dict[TargetMetric, MetricScore]
    improvement: float | None

    @classmethod
    def from_evaluation(cls, evaluation: VersionEvaluation) -> Self:
        version, summary = evaluation.version, evaluation.summary
        return cls(
            version_id=version.version_id,
            parent_version_id=version.parent_version_id,
            iteration=version.result.iteration,
            status=version.result.status,
            evaluation_status=version.evaluation_status,
            expected_questions=version.expected_questions,
            evaluated_questions=summary.total_questions,
            total_questions=summary.total_questions,
            successful_questions=summary.successful_questions,
            failed_questions=summary.failed_questions,
            metrics={
                name: MetricScore.model_validate(value)
                for name, value in summary.metrics.items()
            },
            improvement=version.result.improvement,
        )


class IterationMetrics(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    iteration: int
    version_id: str | None
    parent_version_id: str | None
    status: Literal["completed"] = "completed"
    accepted: bool
    optimizer_status: Literal["proposed", "skipped", "rejected", "error"] | None
    improvement: float | None


class ExperimentMetrics(BaseModel):
    experiment_id: str
    status: ExperimentStatus
    target_metric: TargetMetric
    final_version_id: str | None
    versions: list[VersionMetrics]
    iterations: list[IterationMetrics]
