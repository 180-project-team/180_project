"""Public request and response for single-question inference."""

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from app.api.endpoints.experiments.schemas import ArtifactId


class ForwardRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: ArtifactId
    question: Annotated[
        str,
        StringConstraints(
            strip_whitespace=True, min_length=1, max_length=4096, strict=True
        ),
    ]


class ForwardResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    call_id: str
    version_id: str
    answer: str
    duration_ms: float = Field(
        ge=0, description="Полное время работы Runner в миллисекундах."
    )
