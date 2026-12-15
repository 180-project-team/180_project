"""Compare saved Evaluator reports from the same frozen evaluation dataset."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from app.modules.evaluator.evaluator import _read_jsonl
from app.modules.evaluator.metrics import METRIC_NAMES


@dataclass(frozen=True)
class Comparison:
    expected_count: int
    paired_count: int
    improvement: float | None
    reason: str | None = None


def _scores(path: Path, metric: str) -> dict[str, Decimal | None]:
    scores = {}
    for row in _read_jsonl(path):
        raw_id = row.get("id")
        if type(raw_id) not in (str, int) or not (key := str(raw_id).strip()):
            raise ValueError(f"Некорректный id в {path}")
        if key in scores:
            raise ValueError(f"Повторяющийся id в {path}: {key}")
        if row.get("status") not in ("ok", "error"):
            raise ValueError(f"Некорректный статус для {key} в {path}")
        value = row.get(metric) if row["status"] == "ok" else None
        if value is not None and (type(value) not in (float, int) or not 0 <= value <= 1):
            raise ValueError(f"Некорректная метрика {metric} для {key} в {path}")
        # Keep decimal thresholds exact, e.g. 0.30 - 0.28 == 0.02.
        scores[key] = None if value is None else Decimal(str(value))
    return scores


def compare_evaluations(
    parent_path: str | Path,
    candidate_path: str | Path,
    *,
    expected_ids: Iterable[str | int],
    metric: str,
) -> Comparison:
    """Require one valid score per selected question on both sides."""
    if metric not in METRIC_NAMES:
        raise ValueError(f"Неизвестная метрика качества: {metric}")
    ids = set()
    for raw_id in expected_ids:
        if type(raw_id) not in (str, int) or not (key := str(raw_id).strip()) or key in ids:
            raise ValueError("Ожидались непустые уникальные id вопросов")
        ids.add(key)
    if not ids:
        raise ValueError("Нельзя сравнить версии без вопросов")

    parent = _scores(Path(parent_path), metric)
    candidate = _scores(Path(candidate_path), metric)
    differences = []
    for key in sorted(ids):
        before, after = parent.get(key), candidate.get(key)
        if before is not None and after is not None:
            differences.append(after - before)

    if parent.keys() != ids or candidate.keys() != ids:
        return Comparison(len(ids), len(differences), None, "different_ids")
    if len(differences) != len(ids):
        return Comparison(len(ids), len(differences), None, "incomplete_scores")
    return Comparison(len(ids), len(ids), float(sum(differences) / len(ids)))
