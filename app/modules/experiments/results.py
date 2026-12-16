"""Project completed pipeline artifacts into persistence records."""

from __future__ import annotations

import json
from math import isfinite
from pathlib import Path
from typing import TYPE_CHECKING

from app.common.metrics import METRIC_NAMES
from app.modules.experiments.entities import (
    ExperimentResult,
    MetricSummary,
    VersionResult,
)
from app.modules.runner.questions import load_questions

if TYPE_CHECKING:
    from app.modules.orchestrator.entities import (
        BaselineState,
        ExperimentState,
        IterationState,
    )


def _artifact(
    path: Path | None, work_dir: Path, artifact_root: Path, *, directory: bool = False
) -> str:
    if path is None:
        raise ValueError("A required pipeline artifact was not published")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(work_dir) or resolved == work_dir:
        raise ValueError("Artifact is outside the experiment directory")
    if not (resolved.is_dir() if directory else resolved.is_file()):
        raise ValueError("Pipeline artifact has an unexpected file type")
    return resolved.relative_to(artifact_root).as_posix()


def _metric_summaries(path: Path) -> dict[str, MetricSummary]:
    with path.open(encoding="utf-8") as file:
        summary = json.load(file)
    metrics = {}
    for metric in METRIC_NAMES:
        value = summary[metric]
        mean, count = value["mean"], value["count"]
        if type(count) is not int or count < 0:
            raise ValueError("Invalid metric count in pipeline summary")
        if mean is not None and (type(mean) not in (int, float) or not isfinite(mean)):
            raise ValueError("Invalid metric mean in pipeline summary")
        metrics[metric] = MetricSummary(mean, count)
    return metrics


def project_result(
    state: ExperimentState, work_dir: Path, artifact_root: Path
) -> ExperimentResult:
    from app.modules.evaluator.comparison import compare_evaluations
    from app.modules.orchestrator.entities import IterationState

    if state.status != "completed" or state.baseline is None or state.final is None:
        raise ValueError("The pipeline has no completed result")

    work_dir = work_dir.resolve(strict=True)
    if not work_dir.is_relative_to(artifact_root) or work_dir == artifact_root:
        raise ValueError("Experiment directory is outside ARTIFACT_ROOT")
    metric = state.config.target_metric
    versions: dict[str, VersionResult] = {}

    def add_version(
        version: BaselineState | IterationState,
        key: str,
        iteration: int,
        parent_key: str | None,
    ) -> None:
        agent_path = _artifact(
            version.agent_path, work_dir, artifact_root, directory=True
        )
        summary_path = _artifact(
            version.evaluation_summary_path, work_dir, artifact_root
        )
        metrics = _metric_summaries(artifact_root / summary_path)
        candidate = isinstance(version, IterationState)
        patch_path = version.patch_path if candidate else None
        versions[agent_path] = VersionResult(
            key=key,
            parent_key=parent_key,
            iteration=iteration,
            status="baseline"
            if not candidate
            else ("accepted" if version.accepted else "rejected"),
            agent_path=agent_path,
            runner_results_path=_artifact(
                version.runner_results_path, work_dir, artifact_root
            ),
            evaluation_results_path=_artifact(
                version.evaluation_results_path, work_dir, artifact_root
            ),
            evaluation_summary_path=summary_path,
            patch_path=_artifact(patch_path, work_dir, artifact_root)
            if patch_path
            else None,
            metrics=metrics,
            target_metric_value=metrics[metric].mean,
            improvement=version.improvement if candidate else None,
        )

    add_version(state.baseline, "baseline", 0, None)
    baseline = next(iter(versions.values()))
    for iteration in state.iterations:
        if iteration.agent_path is None or iteration.evaluation_summary_path is None:
            continue
        parent_path = _artifact(
            iteration.parent_agent_path, work_dir, artifact_root, directory=True
        )
        add_version(
            iteration,
            f"iteration_{iteration.iteration:03d}",
            iteration.iteration,
            versions[parent_path].key,
        )

    accepted_path = _artifact(
        state.current_accepted_agent_path, work_dir, artifact_root, directory=True
    )
    final = versions[accepted_path]
    if (
        final.status == "rejected"
        or baseline.target_metric_value is None
        or final.target_metric_value is None
    ):
        raise ValueError("There is no evaluated final accepted version")

    improvement = 0.0
    if final.key != baseline.key:
        snapshot = _artifact(
            work_dir / "inputs" / "evaluation_dataset.jsonl", work_dir, artifact_root
        )
        improvement = compare_evaluations(
            artifact_root / baseline.evaluation_results_path,
            artifact_root / final.evaluation_results_path,
            expected_ids=(
                row["id"] for row in load_questions(artifact_root / snapshot)
            ),
            metric=metric,
        ).improvement

    return ExperimentResult(
        run_id=state.run_id,
        iterations_count=len(state.iterations),
        stop_reason=state.stop_reason,
        baseline_metric_value=baseline.target_metric_value,
        final_metric_value=final.target_metric_value,
        improvement=improvement,
        final_version_key=final.key,
        final_agent_path=_artifact(
            state.final.final_agent_dir, work_dir, artifact_root, directory=True
        ),
        report_path=_artifact(work_dir / "experiment.json", work_dir, artifact_root),
        versions=tuple(versions.values()),
    )
