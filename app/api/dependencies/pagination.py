"""Shared offset pagination parameters."""

from dataclasses import dataclass
from typing import Annotated

from fastapi import Query
from pydantic import BaseModel, Field, computed_field


@dataclass(frozen=True)
class Pagination:
    offset: int
    limit: int


class PaginationResponse(BaseModel):
    total: int = Field(
        ge=0, description="Количество записей после фильтрации, до пагинации."
    )
    offset: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)

    @computed_field(
        description="Устаревший аналог offset.", json_schema_extra={"deprecated": True}
    )
    @property
    def skip(self) -> Annotated[int, Field(ge=0)]:
        return self.offset


def get_pagination(
    offset: Annotated[
        int | None, Query(ge=0, description="Смещение страницы. По умолчанию 0.")
    ] = None,
    limit: Annotated[int, Query(ge=1, le=100)] = 10,
    skip: Annotated[
        int | None,
        Query(ge=0, deprecated=True, description="Устаревший аналог offset."),
    ] = None,
) -> Pagination:
    return Pagination(offset=offset if offset is not None else (skip or 0), limit=limit)
