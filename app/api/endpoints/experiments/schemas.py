"""Public request and response schemas for experiments."""

from datetime import datetime
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, model_validator

from app.common.metrics import METRIC_NAMES
from app.modules.experiments.entities import (
    MAX_ITERATIONS,
    MIN_ITERATIONS,
    ExperimentStatus,
    StoppingMode,
)


def _validate_metric(value: str) -> str:
    if value not in METRIC_NAMES:
        raise ValueError("Unsupported quality metric")
    return value


TargetMetric = Annotated[
    str,
    AfterValidator(_validate_metric),
    Field(json_schema_extra={"enum": list(METRIC_NAMES)}),
]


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


class ExperimentPage(BaseModel):
    items: list[ExperimentSummary]
    total: int
    skip: int
    limit: int
