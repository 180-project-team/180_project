"""Response models for the public system endpoints."""

from typing import Literal

from pydantic import BaseModel, Field


class DatasetInfo(BaseModel):
    name: str
    description: str
    available_questions: int | None = Field(
        ge=1,
        description="Число вопросов в развёрнутом наборе. Null, если набор недоступен.",
    )


class IntegerBounds(BaseModel):
    minimum: int = Field(ge=1)
    maximum: int | None = Field(ge=1)


class ThresholdBounds(BaseModel):
    exclusive_minimum: Literal[0] = 0
    finite: Literal[True] = True


class OptimizationInfo(BaseModel):
    level: Literal["L1"] = "L1"
    metrics: tuple[str, ...]
    stopping_modes: tuple[Literal["max_iterations", "auto"], ...] = Field(
        description="Режимы, доступные для запуска эксперимента через API."
    )
    max_iterations: IntegerBounds = Field(
        description="Допустимое число итераций в режиме max_iterations.",
    )
    improvement_threshold: ThresholdBounds = Field(
        description="Ограничения порога прироста. Запуск в режиме auto временно недоступен.",
    )
    sample_size: IntegerBounds = Field(
        description="Размер выборки. Верхняя граница зависит от развёрнутого набора.",
    )


class ServiceInfo(BaseModel):
    name: str
    description: str
    agent: str
    dataset: DatasetInfo
    optimization: OptimizationInfo


HealthStatus = Literal["ok", "unavailable"]


class HealthResponse(BaseModel):
    status: HealthStatus
    app: Literal["ok"] = "ok"
    database: HealthStatus
