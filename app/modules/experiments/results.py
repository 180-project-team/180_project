"""Project completed pipeline artifacts into persistence records."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from app.modules.experiments.artifacts import (
    VersionEvaluation,
    read_artifact_object,
    read_evaluation_summary,
    read_version_evaluation,
    resolve_artifact,
)
from app.modules.experiments.entities import (
    ArtifactIntegrityError,
    ExperimentNotFound,
    ExperimentRecord,
    ExperimentResult,
    ResultNotPublished,
    StoredExperiment,
    VersionResult,
    VersionStatus,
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
        metrics = read_evaluation_summary(artifact_root / summary_path).metrics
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
        assert (
            baseline.evaluation_results_path is not None
            and final.evaluation_results_path is not None
        )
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


@dataclass(frozen=True)
class PublishedIteration:
    iteration: int
    version_id: str | None
    parent_version_id: str | None
    accepted: bool
    optimizer_status: str | None
    improvement: float | None


@dataclass(frozen=True)
class PublishedMetrics:
    experiment: ExperimentRecord
    versions: tuple[VersionEvaluation, ...]
    iterations: tuple[PublishedIteration, ...]


def _report_iterations(root: Path, experiment: StoredExperiment) -> dict[int, dict]:
    if experiment.report_path is None:
        return {}
    path = resolve_artifact(root, experiment.work_dir, experiment.report_path)
    rows = read_artifact_object(path).get("iterations")
    if not isinstance(rows, list):
        raise ArtifactIntegrityError
    iterations = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ArtifactIntegrityError
        number = row.get("iteration")
        status = row.get("status")
        optimizer_status = row.get("optimizer_status")
        if (
            type(number) is not int
            or number < 1
            or number in iterations
            or status not in ("running", "completed", "failed")
            or optimizer_status
            not in (None, "proposed", "skipped", "rejected", "error")
            or "agent_path" not in row
            or (
                row["agent_path"] is not None and not isinstance(row["agent_path"], str)
            )
        ):
            raise ArtifactIntegrityError
        iterations[number] = row
    return iterations


def read_metrics(
    root: Path,
    experiment: StoredExperiment,
    *,
    version_id: str | None,
    version_status: VersionStatus | None,
) -> PublishedMetrics:
    if version_id is not None:
        requested = next(
            (item for item in experiment.versions if item.version_id == version_id),
            None,
        )
        if requested is None:
            raise ExperimentNotFound
        if requested.result.evaluation_summary_path is None:
            raise ResultNotPublished

    published = [
        item
        for item in experiment.versions
        if item.result.evaluation_summary_path is not None
    ]
    if not published:
        raise ResultNotPublished
    published.sort(key=lambda item: (item.result.iteration, item.version_id))
    selected = [
        item
        for item in published
        if (version_id is None or item.version_id == version_id)
        and (version_status is None or item.result.status == version_status)
    ]
    report = _report_iterations(root, experiment) if selected else {}
    iterations = {
        item.result.iteration: PublishedIteration(
            iteration=item.result.iteration,
            version_id=item.version_id,
            parent_version_id=item.parent_version_id,
            accepted=item.result.status == "accepted",
            optimizer_status=report.get(item.result.iteration, {}).get(
                "optimizer_status"
            ),
            improvement=item.result.improvement,
        )
        for item in selected
        if item.result.iteration != 0
    }
    if version_id is None and version_status is None:
        for number, row in report.items():
            if (
                number in iterations
                or row["status"] != "completed"
                or row.get("agent_path") is not None
            ):
                continue
            parent = next(
                (
                    item.version_id
                    for item in reversed(published)
                    if item.result.iteration < number
                    and item.result.status in ("baseline", "accepted")
                ),
                None,
            )
            iterations[number] = PublishedIteration(
                iteration=number,
                version_id=None,
                parent_version_id=parent,
                accepted=False,
                optimizer_status=row.get("optimizer_status"),
                improvement=None,
            )

    return PublishedMetrics(
        experiment=experiment.record,
        versions=tuple(
            read_version_evaluation(root, experiment.work_dir, item)
            for item in selected
        ),
        iterations=tuple(iterations[number] for number in sorted(iterations)),
    )
