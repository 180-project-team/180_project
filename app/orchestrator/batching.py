"""Split a frozen sample and schedule independent batch pipelines."""

from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from itertools import islice
from pathlib import Path
from typing import Any

from app.diagnostics import DiagnosisBatchResult


@dataclass(frozen=True)
class BatchResult:
    batch_id: int
    runner_results_path: Path
    evaluation_results_path: Path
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
