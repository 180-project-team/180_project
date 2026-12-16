"""Public inference, history, and latency schemas."""

from typing import Annotated

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints

from app.api.endpoints.experiments.schemas import ArtifactId
from app.modules.inference.entities import ForwardError, ForwardStatus

DurationMs = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: ArtifactId
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=4096, strict=True
        ),
    ]


class _CallResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    call_id: str
    version_id: str
    duration_ms: DurationMs = Field(
        description="Полное время работы Runner в миллисекундах, включая старт и завершение адаптера."
    )


class ForwardResponse(_CallResponse):
    answer: str


class ForwardHistoryItem(_CallResponse):
    question: str
    answer: str | None
    status: ForwardStatus
    error: ForwardError | None = Field(description="Безопасный код ошибки агента.")
    created_at: AwareDatetime


class ForwardHistoryResponse(BaseModel):
    items: list[ForwardHistoryItem]
    total: int = Field(
        ge=0, description="Количество записей после фильтрации, до пагинации."
    )
    skip: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)


class ForwardStatsResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    count: int = Field(ge=0, description="Все сохранённые вызовы пользователя.")
    success_count: int = Field(ge=0, description="Вызовы со статусом ok.")
    error_count: int = Field(ge=0, description="Вызовы со статусом error.")
    mean_ms: DurationMs | None = Field(
        description="Средняя длительность успешных вызовов."
    )
    p50_ms: DurationMs | None = Field(
        description="Медиана длительности успешных вызовов."
    )
    p90_ms: DurationMs | None = Field(
        description="90-й перцентиль длительности успешных вызовов."
    )
    p95_ms: DurationMs | None = Field(
        description="95-й перцентиль длительности успешных вызовов."
    )
    p99_ms: DurationMs | None = Field(
        description="99-й перцентиль длительности успешных вызовов."
    )
