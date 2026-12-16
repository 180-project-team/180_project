"""Admit experiments, run the optimization pipeline, and persist its outcomes."""

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from uuid import uuid4

from app.common.llm import LLMService
from app.modules.experiments.config import (
    ExperimentRuntime,
    load_question_count,
    load_runtime,
)
from app.modules.experiments.entities import (
    ExperimentParameters,
    ExperimentRecord,
    ExperimentStatus,
    ExperimentStore,
    ExperimentUnavailable,
    SampleSizeExceeded,
)
from app.modules.experiments.executor import ExperimentExecutor
from app.modules.experiments.results import project_result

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
            state = run_pipeline(llm_service, config=runtime.config, work_dir=work_dir)

        reason = "result_persistence_failed"
        result = project_result(state, work_dir, runtime.artifact_root)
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
