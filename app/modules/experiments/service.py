"""Admit experiments, run the optimization pipeline, and persist its outcomes."""

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from app.common.llm import LLMService
from app.modules.experiments.artifacts import build_agent_archive
from app.modules.experiments.comparison import VersionComparison, compare_versions
from app.modules.experiments.config import (
    ExperimentRuntime,
    get_artifact_root,
    load_question_count,
    load_runtime,
)
from app.modules.experiments.entities import (
    ArtifactIntegrityError,
    CheckpointStore,
    ExperimentNotFound,
    ExperimentParameters,
    ExperimentRecord,
    ExperimentStatus,
    ExperimentStore,
    ExperimentUnavailable,
    ResultNotPublished,
    SampleSizeExceeded,
    StoredExperiment,
    StoredVersion,
    VersionStatus,
)
from app.modules.experiments.executor import ExperimentExecutor
from app.modules.experiments.results import (
    PublishedMetrics,
    project_checkpoint,
    project_result,
    read_metrics,
)

if TYPE_CHECKING:
    from app.modules.orchestrator.entities import ExperimentState

logger = logging.getLogger(__name__)


def _mark_failed(
    store: ExperimentStore, owner_id: str, experiment_id: str, reason: str
) -> None:
    try:
        store.mark_failed(owner_id, experiment_id, reason)
    except Exception:
        logger.exception("Could not persist failed experiment %s", experiment_id)


def _run_experiment(
    store: ExperimentStore,
    owner_id: str,
    experiment_id: str,
    runtime: ExperimentRuntime,
    work_dir: Path,
) -> None:
    reason = "start_failed"
    try:
        store.mark_running(owner_id, experiment_id)
        reason = "pipeline_failed"
        from app.modules.optimization_pipeline import run_pipeline

        with LLMService(
            model=runtime.model,
            base_url=runtime.base_url,
            api_key=runtime.api_key,
            request_timeout=runtime.request_timeout,
        ) as llm_service:
            if isinstance(store, CheckpointStore):
                checkpoint_store = store

                def checkpoint(state: "ExperimentState") -> None:
                    checkpoint_store.save_checkpoint(
                        owner_id, experiment_id,
                        project_checkpoint(state, work_dir, runtime.artifact_root, runtime.skim_profile()),
                    )

                state = run_pipeline(
                    llm_service, config=runtime.config, work_dir=work_dir,
                    on_checkpoint=checkpoint,
                )
            else:
                state = run_pipeline(llm_service, config=runtime.config, work_dir=work_dir)

        reason = "result_persistence_failed"
        result = replace(
            project_result(state, work_dir, runtime.artifact_root),
            skim_profile=runtime.skim_profile(),
        )
        store.complete(owner_id, experiment_id, result)
    except Exception:
        logger.exception("Experiment %s failed (%s)", experiment_id, reason)
        _mark_failed(store, owner_id, experiment_id, reason)


@dataclass(frozen=True)
class ExperimentService:
    store: ExperimentStore | None
    executor: ExperimentExecutor | None
    data_root: Path | None

    def start(self, owner_id: str, parameters: ExperimentParameters) -> str:
        if self.data_root is None:
            raise ExperimentUnavailable
        available = load_question_count(self.data_root)
        if available is None:
            raise ExperimentUnavailable
        if parameters.sample_size > available:
            raise SampleSizeExceeded(available)
        if self.executor is None or self.store is None:
            raise ExperimentUnavailable

        store, executor = self.store, self.executor
        runtime = load_runtime(self.data_root)
        work_dir = runtime.artifact_root / uuid4().hex
        try:
            config = replace(
                runtime.config,
                target_metric=parameters.target_metric,
                stopping_mode=parameters.stopping_mode,
                max_iterations=parameters.max_iterations,
                improvement_threshold=parameters.improvement_threshold,
                sample_size=parameters.sample_size,
                final_agent_dir=work_dir / "final_agent",
            )
        except ValueError as exc:
            raise ExperimentUnavailable from exc
        runtime = replace(runtime, config=config)

        executor.reserve()
        submitted = False
        try:
            experiment_id = store.create_pending(owner_id, parameters, work_dir.name)

            def job() -> None:
                _run_experiment(store, owner_id, experiment_id, runtime, work_dir)

            try:
                executor.submit(job)
            except Exception:
                logger.exception("Could not submit experiment %s", experiment_id)
                _mark_failed(store, owner_id, experiment_id, "submission_failed")
                raise ExperimentUnavailable from None
            submitted = True
            return experiment_id
        finally:
            if not submitted:
                executor.release()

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
        if self.store is None:
            raise ExperimentUnavailable
        return self.store.list_experiments(
            owner_id,
            experiment_id=experiment_id,
            status=status,
            target_metric=target_metric,
            skip=skip,
            limit=limit,
        )

    def _owned_experiment(self, owner_id: str, experiment_id: str) -> StoredExperiment:
        if self.store is None:
            raise ExperimentUnavailable
        experiment = self.store.get_experiment(owner_id, experiment_id)
        if (
            experiment is None
            or experiment.owner_id != owner_id
            or experiment.record.experiment_id != experiment_id
        ):
            raise ExperimentNotFound
        return experiment

    def get_metrics(
        self,
        owner_id: str,
        experiment_id: str,
        *,
        version_id: str | None,
        version_status: VersionStatus | None,
    ) -> PublishedMetrics:
        experiment = self._owned_experiment(owner_id, experiment_id)
        return read_metrics(
            get_artifact_root(),
            experiment,
            version_id=version_id,
            version_status=version_status,
        )

    def export_agent(self, owner_id: str, experiment_id: str) -> Path:
        experiment = self._owned_experiment(owner_id, experiment_id)
        final_version_id = experiment.record.final_version_id
        if (
            experiment.record.status != "completed"
            or not final_version_id
            or experiment.final_agent_path is None
        ):
            raise ResultNotPublished
        if not any(
            item.version_id == final_version_id
            and item.result.status in ("baseline", "accepted")
            for item in experiment.versions
        ):
            raise ArtifactIntegrityError
        return build_agent_archive(
            get_artifact_root(), experiment.work_dir, experiment.final_agent_path
        )

    def get_owned_version(
        self, owner_id: str, version_id: str
    ) -> tuple[StoredExperiment, StoredVersion]:
        if self.store is None:
            raise ExperimentUnavailable
        experiment = self.store.get_experiment_by_version(owner_id, version_id)
        if experiment is not None and experiment.owner_id == owner_id:
            for version in experiment.versions:
                if version.version_id == version_id:
                    if version.evaluation_status != "completed" or version.result.status is None:
                        raise ResultNotPublished
                    return experiment, version
        raise ExperimentNotFound

    def compare_models(
        self, owner_id: str, version_a: str, version_b: str, metric: str
    ) -> VersionComparison:
        left, a = self.get_owned_version(owner_id, version_a)
        right, b = (
            (left, a)
            if version_a == version_b
            else self.get_owned_version(owner_id, version_b)
        )
        return compare_versions(get_artifact_root(), left, a, right, b, metric)
