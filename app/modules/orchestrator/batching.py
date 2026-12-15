"""Split, execute and merge independent batches of a frozen evaluation sample."""

import json
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import ExitStack
from dataclasses import dataclass
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from app.modules.diagnostics import DiagnosisBatchResult, DiagnosisReport
from app.modules.diagnostics.aggregator import summarize
from app.modules.diagnostics.artifacts import index_artifact_rows, write_diagnosis_result
from app.modules.evaluator.evaluator import _index_evaluation_dataset
from app.modules.evaluator.metrics import METRIC_NAMES
from app.modules.evaluator.progress import EvaluationProgress
from app.modules.evaluator.report import write_evaluation_report


@dataclass(frozen=True)
class BatchResult:
    batch_id: int
    runner_results_path: Path
    evaluation_results_path: Path
    diagnosis_result: DiagnosisBatchResult | None
    elapsed_seconds: float = 0.0


@dataclass(frozen=True)
class MergedResults:
    runner_results_path: Path
    evaluation_results_path: Path
    evaluation_summary_path: Path
    diagnosis_result: DiagnosisBatchResult | None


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


def run_batches(
    batches: list[list[dict[str, Any]]],
    *,
    max_workers: int,
    process_batch: Callable[[int, list[dict[str, Any]]], BatchResult],
) -> list[BatchResult]:
    """Keep at most one batch per worker in flight, returning results in sample order."""
    if not batches:
        return []
    workers = min(max_workers, len(batches))
    tasks = enumerate(batches, start=1)
    results = []
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="batch") as pool:
        # Submit a bounded window. If a batch fails, the context manager
        # waits for active chains to finish releasing their resources.
        pending = {pool.submit(process_batch, *task) for task in islice(tasks, workers)}
        try:
            while pending:
                done, pending = wait(pending, return_when=FIRST_COMPLETED)
                results.extend(future.result() for future in done)
                pending.update(pool.submit(process_batch, *task) for task in islice(tasks, len(done)))
        finally:
            for future in pending:
                future.cancel()
    return sorted(results, key=lambda result: result.batch_id)


def _check_ids(source: str, expected: set[str], actual: set[str]) -> None:
    if expected != actual:
        raise ValueError(
            f"{source}: отсутствуют ID {sorted(expected - actual)}, "
            f"посторонние ID {sorted(actual - expected)}"
        )


def _ordered_reports(
    result: BatchResult, ids: list[str], run_id: str, version_id: str,
) -> list[DiagnosisReport]:
    source = f"batch_{result.batch_id:03d}/diagnostics"
    if result.diagnosis_result is None:
        raise ValueError(f"{source}: нет диагностики")
    reports = {}
    for report in result.diagnosis_result.reports:
        raw_id = report.case_id
        if type(raw_id) not in (str, int) or not (key := str(raw_id).strip()):
            raise ValueError(f"{source}: некорректный case_id")
        if key in reports:
            raise ValueError(f"{source}: повторяющийся case_id {key}")
        if report.run_id != run_id or report.version_id != version_id:
            raise ValueError(f"{source}: неверный run_id или version_id для {key}")
        reports[key] = report
    _check_ids(source, set(ids), set(reports))
    return [reports[key] for key in ids]


def _publish_reports(staging: Path, output_dir: Path) -> None:
    """Move complete directories into fresh experiment slots, rolling back on failure."""
    directories = list(staging.iterdir())
    for directory in directories:
        target = output_dir / directory.name
        if target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir()))):
            raise FileExistsError(f"Каталог для глобальных результатов занят: {target}")

    with ExitStack() as rollback:
        for directory in directories:
            target = output_dir / directory.name
            # Preparation may have created empty runner/ and evaluator/ directories.
            if target.exists():
                target.rmdir()
                rollback.callback(target.mkdir)
            directory.replace(target)
            rollback.callback(target.replace, directory)
        rollback.pop_all()


def merge_batch_results(
    results: list[BatchResult],
    *,
    batches: list[list[dict[str, Any]]],
    output_dir: Path,
    model: str,
    base_url: str,
    run_id: str,
    version_id: str,
    with_diagnostics: bool,
) -> MergedResults:
    """Validate all local artifacts against the frozen batches before publishing."""
    if not batches or not all(batches):
        raise ValueError("Ожидались непустые батчи зафиксированной выборки")
    dataset = _index_evaluation_dataset(chain.from_iterable(batches))
    by_batch = {}
    for result in results:
        number = result.batch_id
        if type(number) is not int or not 1 <= number <= len(batches) or number in by_batch:
            raise ValueError(f"Неизвестный или повторяющийся номер батча: {number}")
        by_batch[number] = result
    missing = set(range(1, len(batches) + 1)) - by_batch.keys()
    if missing:
        raise ValueError(f"Отсутствуют результаты батчей: {sorted(missing)}")

    runner_rows = []
    evaluation_rows = []
    reports = []
    for number, questions in enumerate(batches, start=1):
        result = by_batch[number]
        ids = [str(row["id"]).strip() for row in questions]
        runner = index_artifact_rows(result.runner_results_path, runner=True)
        evaluation = index_artifact_rows(result.evaluation_results_path, runner=False)
        _check_ids(str(result.runner_results_path), set(ids), set(runner))
        _check_ids(str(result.evaluation_results_path), set(ids), set(evaluation))
        for key in ids:
            if runner[key]["question"] != dataset[key]["question"]:
                raise ValueError(f"Текст вопроса {key} не совпадает с зафиксированной выборкой")
            if runner[key]["status"] == "error" and evaluation[key]["status"] != "error":
                raise ValueError(f"Успешная оценка для ошибки Runner: {key}")
            runner_rows.append(runner[key])
            evaluation_rows.append(evaluation[key])
        if with_diagnostics:
            reports.extend(_ordered_reports(result, ids, run_id, version_id))
        elif result.diagnosis_result is not None:
            raise ValueError(f"Неожиданная диагностика для батча {number}")

    diagnosis = DiagnosisBatchResult(reports, summarize(reports)) if with_diagnostics else None
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir, prefix=".merge-") as temporary:
        staging = Path(temporary)
        runner_path = staging / "runner/results.jsonl"
        runner_path.parent.mkdir()
        with runner_path.open("w", encoding="utf-8") as file:
            for row in runner_rows:
                file.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

        evaluator_dir = staging / "evaluator"
        evaluator_dir.mkdir()
        write_evaluation_report(evaluator_dir, evaluation_rows)
        progress = EvaluationProgress(evaluator_dir / "progress.json", runner_path, dataset, model, base_url)
        progress.save_all({
            str(row["id"]).strip(): {name: row.get(name) for name in METRIC_NAMES}
            for row in evaluation_rows if row["status"] == "ok"
        })
        if diagnosis is not None:
            write_diagnosis_result(staging / "diagnostics", diagnosis)
        _publish_reports(staging, output_dir)

    return MergedResults(
        runner_results_path=output_dir / "runner/results.jsonl",
        evaluation_results_path=output_dir / "evaluator/results.jsonl",
        evaluation_summary_path=output_dir / "evaluator/summary.json",
        diagnosis_result=diagnosis,
    )
