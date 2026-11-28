from __future__ import annotations


def should_accept_candidate(
    *,
    stopping_mode: str,
    improvement: float,
    improvement_threshold: float | None,
) -> bool:
    if stopping_mode == "max_iterations":
        return improvement > 0

    if stopping_mode == "auto":
        if improvement_threshold is None:
            raise ValueError("Для auto не задан improvement_threshold")
        return improvement >= improvement_threshold

    raise ValueError(f"Неизвестный stopping_mode: {stopping_mode}")


def should_stop_max_iterations(*, iteration: int, max_iterations: int | None) -> bool:
    if max_iterations is None:
        raise ValueError("Не задан max_iterations")
    return iteration >= max_iterations


def should_stop_auto(*, failed_attempts: int) -> bool:
    return failed_attempts >= 2
