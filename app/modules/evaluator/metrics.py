from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from typing import Any

from ragas.metrics.collections import ContextRecall

from app.modules.evaluator.patches import FactualCorrectnessPatched, FaithfulnessPatched


LOGGER = logging.getLogger(__name__)
METRIC_NAMES = (
    "fact_recall",
    "fact_precision",
    "retrieval_fact_recall",
    "faithfulness",
)


def _metric_value(result: Any) -> float | None:
    value = getattr(result, "value", result)
    if value is None:
        return None

    score = float(value)
    return score if math.isfinite(score) else None


class RagasMetrics:
    def __init__(self, llm: Any) -> None:
        self.fact_recall = FactualCorrectnessPatched(llm=llm, mode="recall")
        self.fact_precision = FactualCorrectnessPatched(llm=llm, mode="precision")
        self.retrieval_fact_recall = ContextRecall(llm=llm)
        self.faithfulness = FaithfulnessPatched(llm=llm)

    def calculate(
        self,
        *,
        question: str,
        answer: str,
        reference_answer: str,
        contexts: list[str],
        saved: dict[str, float] | None = None,
        on_result: Callable[[dict[str, float | None]], None] | None = None,
    ) -> dict[str, float | None]:
        values = {name: (saved or {}).get(name) for name in METRIC_NAMES}

        calculations = (
            (
                "fact_recall",
                lambda: self.fact_recall.score(
                    response=answer,
                    reference=reference_answer,
                ),
            ),
            (
                "fact_precision",
                lambda: self.fact_precision.score(
                    response=answer,
                    reference=reference_answer,
                ),
            ),
            (
                "retrieval_fact_recall",
                lambda: self.retrieval_fact_recall.score(
                    user_input=question,
                    retrieved_contexts=contexts,
                    reference=reference_answer,
                ),
            ),
            (
                "faithfulness",
                lambda: self.faithfulness.score(
                    user_input=question,
                    response=answer,
                    retrieved_contexts=contexts,
                ),
            ),
        )

        for name, calculation in calculations:
            if values[name] is not None:
                LOGGER.info("  %s = %s (сохранено)", name, values[name])
                continue
            LOGGER.info("  Вычисляю %s", name)
            started = time.perf_counter()
            try:
                values[name] = _metric_value(calculation())
            except Exception as exc:
                LOGGER.error("Ошибка %s (%s): %.250s", name, type(exc).__name__, exc)
                values[name] = None
            if on_result is not None:
                on_result(values)
            LOGGER.info(
                "  %s = %s (%.2f сек.)",
                name,
                values[name] if values[name] is not None else "null",
                time.perf_counter() - started,
            )

        return values
