"""Records exchanged by the experiment service and persistence adapter."""

from dataclasses import dataclass
from datetime import datetime
from typing import Literal, Protocol, runtime_checkable

ExperimentStatus = Literal["pending", "running", "completed", "failed"]
VersionStatus = Literal["baseline", "accepted", "rejected"]
EvaluationStatus = Literal["running", "completed", "failed"]
StoppingMode = Literal["max_iterations", "auto"]
MIN_ITERATIONS = 1
MAX_ITERATIONS = 5


class ExperimentUnavailable(Exception):
    """The experiment configuration, executor or store is unavailable."""


class ExperimentBusy(Exception):
    """The active experiment slot is already occupied."""


class ExperimentNotFound(Exception):
    """The requested experiment or version is unavailable to this owner."""


class ResultNotPublished(Exception):
    """The experiment has not published the requested result."""


class ArtifactIntegrityError(Exception):
    """A published artifact is missing, malformed, or outside its allowed location."""


class SampleSizeExceeded(Exception):
    def __init__(self, available: int) -> None:
        self.available = available


@dataclass(frozen=True)
class ExperimentParameters:
    target_metric: str
    stopping_mode: StoppingMode
    sample_size: int
    max_iterations: int | None = None
    improvement_threshold: float | None = None


@dataclass(frozen=True)
class ExperimentRecord:
    experiment_id: str
    status: ExperimentStatus
    configuration: ExperimentParameters
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    iterations_count: int = 0
    baseline_metric_value: float | None = None
    final_metric_value: float | None = None
    improvement: float | None = None
    final_version_id: str | None = None
    stop_reason: str | None = None
    error: str | None = None
    current_stage: str | None = None
    current_iteration: int = 0


@dataclass(frozen=True)
class MetricSummary:
    mean: float | None
    count: int


@dataclass(frozen=True)
class VersionResult:
    key: str
    parent_key: str | None
    iteration: int
    status: VersionStatus | None
    agent_path: str
    runner_results_path: str | None
    evaluation_results_path: str | None
    evaluation_summary_path: str | None
    patch_path: str | None
    metrics: dict[str, MetricSummary]
    target_metric_value: float | None
    improvement: float | None


@dataclass(frozen=True)
class SkimProfile:
    """Non-secret settings used to run a published Skim version."""

    model: str
    api_base: str
    max_steps: int
    question_timeout: float
    strategy: Literal["sieve_bm25"] = "sieve_bm25"
    skim_revision: str | None = None


@dataclass(frozen=True)
class ExperimentResult:
    run_id: str
    iterations_count: int
    stop_reason: str | None
    baseline_metric_value: float
    final_metric_value: float
    improvement: float | None
    final_version_key: str
    final_agent_path: str
    report_path: str
    versions: tuple[VersionResult, ...]
    skim_profile: SkimProfile | None = None


@dataclass(frozen=True)
class StoredVersion:
    version_id: str
    parent_version_id: str | None
    result: VersionResult
    evaluation_status: EvaluationStatus = "completed"
    expected_questions: int | None = None
    evaluated_questions: int = 0
    successful_questions: int = 0
    failed_questions: int = 0


@dataclass(frozen=True)
class StoredExperiment:
    owner_id: str
    record: ExperimentRecord
    work_dir: str
    versions: tuple[StoredVersion, ...] = ()
    report_path: str | None = None
    final_agent_path: str | None = None
    skim_profile: SkimProfile | None = None


class ExperimentStore(Protocol):
    """Thread-safe adapter with an independent, short-lived session per operation.

    Request operations are scoped by owner. Return canonical string IDs and raise
    ExperimentUnavailable on storage failures or ExperimentBusy on a conflicting launch.
    """

    def fail_interrupted(self) -> None:
        """Recover abandoned rows at startup of the sole API instance.

        In one transaction, conditionally transition pending/running rows to
        failed with reason "interrupted" and set finished_at. Leave terminal
        states, version metadata and files intact. Repeated recovery is safe.
        This marks interrupted work as failed without resuming the pipeline.
        """
        ...

    def create_pending(
        self, owner_id: str, configuration: ExperimentParameters, work_dir: str
    ) -> str:
        """Commit pending before returning its ID. work_dir is relative to ARTIFACT_ROOT."""
        ...

    def mark_running(self, owner_id: str, experiment_id: str) -> None:
        """Commit a transition from pending to running."""
        ...

    def complete(
        self, owner_id: str, experiment_id: str, result: ExperimentResult
    ) -> None:
        """Atomically transition running to completed and persist versions and launch profile."""
        ...

    def mark_failed(self, owner_id: str, experiment_id: str, reason: str) -> None:
        """Conditionally fail pending/running work, including after an ambiguous commit."""
        ...

    def list_experiments(
        self,
        owner_id: str,
        *,
        experiment_id: str | None,
        status: ExperimentStatus | None,
        target_metric: str | None,
        skip: int,
        limit: int,
    ) -> tuple[list[ExperimentRecord], int]:
        """Return the owner's page and total after filtering, ordered by created_at and ID descending."""
        ...

    def get_experiment(
        self, owner_id: str, experiment_id: str
    ) -> StoredExperiment | None:
        """Return owned metadata and its published versions as a detached snapshot."""
        ...

    def get_experiment_by_version(
        self, owner_id: str, version_id: str
    ) -> StoredExperiment | None:
        """Find the owned experiment containing the physical version and return its snapshot."""
        ...


@dataclass(frozen=True)
class VersionCheckpoint:
    key: str
    parent_key: str | None
    iteration: int
    status: VersionStatus | None
    agent_path: str
    runner_results_path: str | None
    evaluation_results_path: str | None
    evaluation_summary_path: str | None
    patch_path: str | None
    metrics: dict[str, MetricSummary]
    target_metric_value: float | None
    improvement: float | None
    evaluation_status: EvaluationStatus
    evaluated_questions: int
    successful_questions: int
    failed_questions: int


@dataclass(frozen=True)
class ExperimentCheckpoint:
    run_id: str
    current_stage: str
    current_iteration: int
    iterations_count: int
    report_path: str
    versions: tuple[VersionCheckpoint, ...]
    skim_profile: SkimProfile


@runtime_checkable
class CheckpointStore(Protocol):
    def save_checkpoint(
        self, owner_id: str, experiment_id: str, checkpoint: ExperimentCheckpoint
    ) -> None: ...
