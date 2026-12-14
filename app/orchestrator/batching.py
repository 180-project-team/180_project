"""Split the frozen evaluation sample in its original order."""

from typing import Any


def split_batches(
    questions: list[dict[str, Any]], batch_size: int | None = None,
) -> list[list[dict[str, Any]]]:
    """Return separate lists sharing the original read-only question rows."""
    if batch_size is not None and (type(batch_size) is not int or batch_size < 1):
        raise ValueError("batch_size должен быть положительным целым числом")
    if not questions:
        return []
    size = len(questions) if batch_size is None else batch_size
    return [questions[start:start + size] for start in range(0, len(questions), size)]
