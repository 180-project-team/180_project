"""HTTP responses shared by published experiment views and model comparisons."""

from fastapi import HTTPException

from app.modules.experiments.entities import (
    ArtifactIntegrityError,
    ExperimentNotFound,
    ExperimentUnavailable,
    ResultNotPublished,
)

PublishedResultError = (
    ExperimentNotFound,
    ResultNotPublished,
    ArtifactIntegrityError,
    ExperimentUnavailable,
)

PUBLISHED_RESULT_RESPONSES = {
    401: {"description": "Требуется действующий токен."},
    404: {"description": "Эксперимент или версия недоступны пользователю."},
    409: {"description": "Запрошенный результат ещё не опубликован."},
    500: {"description": "Опубликованные артефакты отсутствуют или повреждены."},
    503: {"description": "Хранилище недоступно."},
}


def published_result_error(exc: Exception) -> HTTPException:
    if isinstance(exc, ExperimentNotFound):
        return HTTPException(404, "Experiment or version not found")
    if isinstance(exc, ResultNotPublished):
        return HTTPException(409, "Result is not published")
    if isinstance(exc, ExperimentUnavailable):
        return HTTPException(503, "Experiment service unavailable")
    return HTTPException(500, "Published artifacts are invalid")
