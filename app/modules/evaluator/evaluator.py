from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from typing import Any

from app.common.llm import LLMService
from app.common.metrics import METRIC_NAMES

from app.modules.evaluator.metrics import RagasMetrics
from app.modules.evaluator.progress import EvaluationProgress
from app.modules.evaluator.ragas_llm import create_ragas_llm
from app.modules.evaluator.report import write_evaluation_report
from app.modules.evaluator.trajectory import (
    count_failed_tool_calls,
    count_successful_tool_calls,
    count_tool_calls,
    extract_tool_contexts,
    has_trajectory,
)


def _answer_as_text(answer: Any) -> str:
    if isinstance(answer, str):
        return answer.strip()
    if isinstance(answer, Sequence) and not isinstance(
        answer, (str, bytes, bytearray)
    ):
        return "\n".join(str(item) for item in answer if item is not None).strip()
    return "" if answer is None else str(answer).strip()


def index_evaluation_dataset(
    evaluation_dataset: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}

    for position, item in enumerate(evaluation_dataset, start=1):
        if not isinstance(item, Mapping):
            raise TypeError(f"Строка #{position} в evaluation dataset должна быть объектом")

        item_id = item.get("id")
        if item_id is None or not str(item_id).strip():
            raise ValueError(f"В строке #{position} нет непустого id")
        item_id = str(item_id).strip()

        if item_id in indexed:
            raise ValueError(f"Повторяющийся id в evaluation dataset: {item_id}")

        question = item.get("question")
        if not isinstance(question, str) or not question.strip():
            raise ValueError(f"У вопроса {item_id} нет непустого question")

        reference_answer = item.get("reference_answer")
        if not isinstance(reference_answer, str) or not reference_answer.strip():
            raise ValueError(f"У вопроса {item_id} нет непустого reference_answer")

        indexed[item_id] = {
            **dict(item),
            "id": item_id,
            "question": question.strip(),
            "reference_answer": reference_answer.strip(),
        }

    return indexed


def _read_jsonl(path: Path):
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Некорректный JSON в {path}, строка {line_number}"
                ) from exc

            if not isinstance(row, dict):
                raise ValueError(
                    f"Строка {line_number} в {path} должна содержать JSON-объект"
                )
            yield row


class Evaluator:
    def __init__(
        self, llm_service: LLMService, *, save_progress: bool = False, resources: ExitStack | None = None,
    ) -> None:
        self._save_progress = save_progress
        self._model = llm_service.model
        self._base_url = llm_service.base_url
        ragas_llm = create_ragas_llm(llm_service, resources=resources)
        self._metrics = RagasMetrics(ragas_llm)

    def evaluate(
        self,
        *,
        evaluation_dataset: Iterable[Mapping[str, Any]],
        run_results_path: str | Path,
        output_dir: str | Path,
    ) -> None:
        output_path = Path(output_dir)
        if not output_path.exists() or not output_path.is_dir():
            raise ValueError("output_dir должен указывать на существующую папку")

        results_path = Path(run_results_path)
        if not results_path.is_file():
            raise FileNotFoundError(results_path)

        dataset_by_id = index_evaluation_dataset(evaluation_dataset)
        progress = None
        if self._save_progress:
            progress = EvaluationProgress(
                output_path / "progress.json", results_path, dataset_by_id, self._model, self._base_url,
            )
        seen_ids: set[str] = set()
        evaluation_rows: list[dict[str, Any]] = []

        for run_result in _read_jsonl(results_path):
            result_id = run_result.get("id")
            if result_id is None or not str(result_id).strip():
                raise ValueError("В результате Runner нет непустого id")
            result_id = str(result_id).strip()

            if result_id in seen_ids:
                raise ValueError(f"Повторяющийся id в результатах Runner: {result_id}")
            seen_ids.add(result_id)

            if result_id not in dataset_by_id:
                raise ValueError(
                    f"В evaluation dataset нет разметки для результата {result_id}"
                )

            question = run_result.get("question")
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"В результате Runner {result_id} нет непустого question")
            question = question.strip()

            annotation = dataset_by_id[result_id]
            if question != annotation["question"]:
                raise ValueError(
                    f"Question для {result_id} не совпадает в evaluation dataset и результатах Runner"
                )

            answer = _answer_as_text(run_result.get("answer"))
            trajectory = run_result.get("trajectory")
            contexts = extract_tool_contexts(trajectory)

            runner_status = str(run_result.get("status") or "").strip().lower()
            can_evaluate = runner_status == "ok" and bool(answer) and has_trajectory(
                trajectory
            )
            status = "ok" if can_evaluate else "error"

            metric_values = {name: None for name in METRIC_NAMES}
            logging.getLogger(__name__).info(
                "Вопрос %d/%d (%s), статус входа %s", len(seen_ids), len(dataset_by_id), result_id, status,
            )
            if can_evaluate:
                metric_values = self._metrics.calculate(
                    question=question,
                    answer=answer,
                    reference_answer=annotation["reference_answer"],
                    contexts=contexts,
                    saved=progress.scores(result_id) if progress else None,
                    on_result=partial(progress.save, result_id) if progress else None,
                )

            evaluation_rows.append(
                {
                    "id": result_id,
                    "status": status,
                    **metric_values,
                    "duration_ms": run_result.get("duration_ms"),
                    "tool_calls_count": count_tool_calls(trajectory),
                    "successful_tool_calls_count": count_successful_tool_calls(
                        trajectory
                    ),
                    "failed_tool_calls_count": count_failed_tool_calls(trajectory),
                }
            )

        missing_ids = dataset_by_id.keys() - seen_ids
        if missing_ids:
            raise ValueError(
                f"В результатах Runner отсутствуют id: {', '.join(sorted(missing_ids))}"
            )

        write_evaluation_report(output_path, evaluation_rows)
