"""Compare saved reports and Skim L1 prompts without re-evaluating agents."""

from dataclasses import dataclass
from pathlib import Path

from app.modules.experiments.artifacts import (
    VersionEvaluation,
    read_artifact_text,
    read_version_evaluation,
    resolve_artifact,
)
from app.modules.experiments.entities import (
    ArtifactIntegrityError,
    ExperimentUnavailable,
    ResultNotPublished,
    StoredExperiment,
    StoredVersion,
)
from app.modules.optimizer.skim import SKIM_PROMPT, prompt_diff
from app.modules.runner.questions import load_questions


@dataclass(frozen=True)
class VersionComparison:
    version_a: VersionEvaluation
    version_b: VersionEvaluation
    metric: str
    comparable: bool
    reason: str | None
    expected_count: int | None
    paired_count: int | None
    improvement: float | None
    diff: str


def compare_versions(
    root: Path,
    experiment_a: StoredExperiment,
    version_a: StoredVersion,
    experiment_b: StoredExperiment,
    version_b: StoredVersion,
    metric: str,
) -> VersionComparison:
    from app.modules.evaluator.comparison import compare_evaluations

    path_a = version_a.result.evaluation_results_path
    path_b = version_b.result.evaluation_results_path
    if path_a is None or path_b is None:
        raise ResultNotPublished
    evaluation_a = read_version_evaluation(root, experiment_a.work_dir, version_a)
    evaluation_b = read_version_evaluation(root, experiment_b.work_dir, version_b)
    scores_a = resolve_artifact(root, experiment_a.work_dir, path_a)
    scores_b = resolve_artifact(root, experiment_b.work_dir, path_b)
    prompt_a = resolve_artifact(
        root,
        experiment_a.work_dir,
        f"{version_a.result.agent_path}/{SKIM_PROMPT.as_posix()}",
    )
    prompt_b = resolve_artifact(
        root,
        experiment_b.work_dir,
        f"{version_b.result.agent_path}/{SKIM_PROMPT.as_posix()}",
    )
    diff = prompt_diff(read_artifact_text(prompt_a), read_artifact_text(prompt_b))

    if experiment_a.record.experiment_id != experiment_b.record.experiment_id:
        return VersionComparison(
            evaluation_a,
            evaluation_b,
            metric,
            False,
            "unknown_evaluation_context",
            None,
            None,
            None,
            diff,
        )
    if experiment_a.work_dir != experiment_b.work_dir:
        raise ArtifactIntegrityError
    snapshot = resolve_artifact(
        root,
        experiment_a.work_dir,
        f"{experiment_a.work_dir}/inputs/evaluation_dataset.jsonl",
    )
    try:
        comparison = compare_evaluations(
            scores_a,
            scores_b,
            expected_ids=(row["id"] for row in load_questions(snapshot)),
            metric=metric,
        )
    except (
        FileNotFoundError,
        NotADirectoryError,
        IsADirectoryError,
        KeyError,
        ValueError,
    ) as exc:
        raise ArtifactIntegrityError from exc
    except OSError as exc:
        raise ExperimentUnavailable from exc

    return VersionComparison(
        evaluation_a,
        evaluation_b,
        metric,
        comparison.reason is None,
        comparison.reason,
        comparison.expected_count,
        comparison.paired_count,
        comparison.improvement,
        diff,
    )
