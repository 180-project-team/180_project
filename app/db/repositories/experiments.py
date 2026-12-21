from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict
from datetime import UTC, datetime
from typing import Any, cast
from uuid import UUID, uuid4

from sqlalchemy import func, select, update
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AgentVersion, Experiment
from app.modules.experiments.entities import (
    EvaluationStatus,
    ExperimentCheckpoint,
    ExperimentParameters,
    ExperimentRecord,
    ExperimentResult,
    ExperimentStatus,
    ExperimentUnavailable,
    MetricSummary,
    SkimProfile,
    StoredExperiment,
    StoredVersion,
    VersionCheckpoint,
    VersionResult,
)


def parse_id(value: str) -> UUID | None:
    try:
        return UUID(value)
    except ValueError:
        return None


def _record(row: Experiment) -> ExperimentRecord:
    return ExperimentRecord(
        experiment_id=str(row.id),
        status=row.status,
        configuration=ExperimentParameters(**cast(dict[str, Any], row.configuration)),
        created_at=row.created_at,
        started_at=row.started_at,
        finished_at=row.finished_at,
        iterations_count=row.iterations_count,
        baseline_metric_value=row.baseline_metric_value,
        final_metric_value=row.final_metric_value,
        improvement=row.improvement,
        final_version_id=str(row.final_version_id) if row.final_version_id else None,
        stop_reason=row.stop_reason,
        error=row.error,
        current_stage=row.current_stage,
        current_iteration=row.current_iteration,
    )


def _snapshot(session: Session, row: Experiment) -> StoredExperiment:
    versions = list(session.scalars(
        select(AgentVersion)
        .where(AgentVersion.experiment_id == row.id)
        .order_by(AgentVersion.iteration, AgentVersion.id)
    ))
    keys = {version.id: version.version_key for version in versions}
    sample_size = _record(row).configuration.sample_size
    return StoredExperiment(
        owner_id=str(row.owner_id),
        record=_record(row),
        work_dir=row.work_dir,
        versions=tuple(
            StoredVersion(
                version_id=str(version.id),
                parent_version_id=str(version.parent_version_id) if version.parent_version_id else None,
                result=VersionResult(
                    key=version.version_key,
                    parent_key=keys[version.parent_version_id] if version.parent_version_id else None,
                    iteration=version.iteration,
                    status=version.status,
                    agent_path=version.agent_path,
                    runner_results_path=version.runner_results_path,
                    evaluation_results_path=version.evaluation_results_path,
                    evaluation_summary_path=version.evaluation_summary_path,
                    patch_path=version.patch_path,
                    metrics={
                        name: MetricSummary(
                            mean=float(value["mean"]) if value["mean"] is not None else None,
                            count=int(cast(int, value["count"])),
                        )
                        for name, value in version.metrics.items()
                    },
                    target_metric_value=version.target_metric_value,
                    improvement=version.improvement,
                ),
                evaluation_status=cast(EvaluationStatus, version.evaluation_status),
                expected_questions=sample_size,
                evaluated_questions=version.evaluated_questions,
                successful_questions=version.successful_questions,
                failed_questions=version.failed_questions,
            )
            for version in versions
        ),
        report_path=row.report_path,
        final_agent_path=row.final_agent_path,
        skim_profile=(
            SkimProfile(**cast(dict[str, Any], row.skim_profile)) if row.skim_profile else None
        ),
    )


class SQLAlchemyExperimentStore:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self.sessions = sessions

    @contextmanager
    def _write(self) -> Iterator[Session]:
        try:
            with self.sessions.begin() as session:
                yield session
        except SQLAlchemyError as exc:
            raise ExperimentUnavailable from exc

    @contextmanager
    def _read(self) -> Iterator[Session]:
        try:
            with self.sessions() as session:
                session.connection(execution_options={"isolation_level": "REPEATABLE READ"})
                yield session
        except SQLAlchemyError as exc:
            raise ExperimentUnavailable from exc

    def _running(self, session: Session, owner_id: str, experiment_id: str) -> Experiment:
        owner, experiment = parse_id(owner_id), parse_id(experiment_id)
        row = session.scalar(
            select(Experiment)
            .where(Experiment.owner_id == owner, Experiment.id == experiment,
                   Experiment.status == "running")
            .with_for_update()
        )
        if row is None:
            raise ExperimentUnavailable
        return row

    def create_pending(
        self, owner_id: str, configuration: ExperimentParameters, work_dir: str,
    ) -> str:
        owner = parse_id(owner_id)
        if owner is None:
            raise ExperimentUnavailable
        experiment_id = uuid4()
        with self._write() as session:
            session.add(Experiment(
                id=experiment_id, owner_id=owner, configuration=asdict(configuration),
                status="pending", work_dir=work_dir,
            ))
        return str(experiment_id)

    def mark_running(self, owner_id: str, experiment_id: str) -> None:
        with self._write() as session:
            started = session.scalar(
                update(Experiment).where(
                    Experiment.id == parse_id(experiment_id),
                    Experiment.owner_id == parse_id(owner_id),
                    Experiment.status == "pending",
                ).values(status="running", started_at=datetime.now(UTC)).returning(Experiment.id)
            )
            if started is None:
                raise ExperimentUnavailable

    def _fail_versions(self, session: Session, ids: list[UUID]) -> None:
        if ids:
            session.execute(update(AgentVersion).where(
                AgentVersion.experiment_id.in_(ids),
                AgentVersion.evaluation_status == "running",
            ).values(evaluation_status="failed"))

    def mark_failed(self, owner_id: str, experiment_id: str, reason: str) -> None:
        with self._write() as session:
            ids = list(session.scalars(
                update(Experiment).where(
                    Experiment.id == parse_id(experiment_id),
                    Experiment.owner_id == parse_id(owner_id),
                    Experiment.status.in_(("pending", "running")),
                ).values(status="failed", error=reason, finished_at=datetime.now(UTC))
                .returning(Experiment.id)
            ))
            self._fail_versions(session, ids)

    def fail_interrupted(self) -> None:
        with self._write() as session:
            ids = list(session.scalars(
                update(Experiment).where(Experiment.status.in_(("pending", "running")))
                .values(status="failed", error="interrupted", finished_at=datetime.now(UTC))
                .returning(Experiment.id)
            ))
            self._fail_versions(session, ids)

    def _save_versions(
        self, session: Session, row: Experiment,
        versions: tuple[VersionResult, ...] | tuple[VersionCheckpoint, ...],
    ) -> dict[str, AgentVersion]:
        existing = {
            version.version_key: version for version in session.scalars(
                select(AgentVersion).where(AgentVersion.experiment_id == row.id)
            )
        }
        for result in versions:
            parent = existing.get(result.parent_key) if result.parent_key else None
            if result.parent_key is not None and parent is None:
                raise ExperimentUnavailable
            version = existing.get(result.key)
            if version is None:
                version = AgentVersion(
                    id=uuid4(), experiment_id=row.id, version_key=result.key,
                )
                session.add(version)
                existing[result.key] = version
            version.parent_version_id = parent.id if parent else None
            version.iteration = result.iteration
            version.status = result.status
            version.agent_path = result.agent_path
            version.runner_results_path = result.runner_results_path
            version.evaluation_results_path = result.evaluation_results_path
            version.evaluation_summary_path = result.evaluation_summary_path
            version.patch_path = result.patch_path
            version.metrics = {
                name: {"mean": metric.mean, "count": metric.count}
                for name, metric in result.metrics.items()
            }
            version.target_metric_value = result.target_metric_value
            version.improvement = result.improvement
            if isinstance(result, VersionCheckpoint):
                version.evaluation_status = result.evaluation_status
                version.evaluated_questions = result.evaluated_questions
                version.successful_questions = result.successful_questions
                version.failed_questions = result.failed_questions
            else:
                version.evaluation_status = "completed"
            session.flush()
        return existing

    def save_checkpoint(
        self, owner_id: str, experiment_id: str, checkpoint: ExperimentCheckpoint,
    ) -> None:
        with self._write() as session:
            row = self._running(session, owner_id, experiment_id)
            versions = self._save_versions(session, row, checkpoint.versions)
            row.run_id = checkpoint.run_id
            row.current_stage = checkpoint.current_stage
            row.current_iteration = checkpoint.current_iteration
            row.iterations_count = checkpoint.iterations_count
            row.report_path = checkpoint.report_path
            row.skim_profile = asdict(checkpoint.skim_profile)
            baseline = versions.get("baseline")
            if baseline is not None and baseline.evaluation_status == "completed":
                row.baseline_metric_value = baseline.target_metric_value

    def complete(self, owner_id: str, experiment_id: str, result: ExperimentResult) -> None:
        with self._write() as session:
            row = self._running(session, owner_id, experiment_id)
            versions = self._save_versions(session, row, result.versions)
            final = versions.get(result.final_version_key)
            if final is None or final.status not in ("baseline", "accepted"):
                raise ExperimentUnavailable
            row.run_id = result.run_id
            row.status = "completed"
            row.current_stage = "completed"
            row.current_iteration = result.iterations_count
            row.finished_at = datetime.now(UTC)
            row.iterations_count = result.iterations_count
            row.stop_reason = result.stop_reason
            row.baseline_metric_value = result.baseline_metric_value
            row.final_metric_value = result.final_metric_value
            row.improvement = result.improvement
            row.final_version_id = final.id
            row.final_agent_path = result.final_agent_path
            row.report_path = result.report_path
            row.skim_profile = asdict(result.skim_profile) if result.skim_profile else None

    def list_experiments(
        self, owner_id: str, *, experiment_id: str | None,
        status: ExperimentStatus | None, target_metric: str | None, skip: int, limit: int,
    ) -> tuple[list[ExperimentRecord], int]:
        owner = parse_id(owner_id)
        if owner is None:
            return [], 0
        filters = [Experiment.owner_id == owner]
        if experiment_id is not None:
            experiment = parse_id(experiment_id)
            if experiment is None:
                return [], 0
            filters.append(Experiment.id == experiment)
        if status is not None:
            filters.append(Experiment.status == status)
        if target_metric is not None:
            filters.append(Experiment.configuration["target_metric"].as_string() == target_metric)
        with self._read() as session:
            total = session.scalar(select(func.count()).select_from(Experiment).where(*filters))
            rows = session.scalars(select(Experiment).where(*filters)
                .order_by(Experiment.created_at.desc(), Experiment.id.desc()).offset(skip).limit(limit))
            return [_record(row) for row in rows], total or 0

    def get_experiment(self, owner_id: str, experiment_id: str) -> StoredExperiment | None:
        owner, experiment = parse_id(owner_id), parse_id(experiment_id)
        if owner is None or experiment is None:
            return None
        with self._read() as session:
            row = session.scalar(select(Experiment).where(
                Experiment.owner_id == owner, Experiment.id == experiment,
            ))
            return _snapshot(session, row) if row is not None else None

    def get_experiment_by_version(self, owner_id: str, version_id: str) -> StoredExperiment | None:
        owner, version = parse_id(owner_id), parse_id(version_id)
        if owner is None or version is None:
            return None
        with self._read() as session:
            row = session.scalar(select(Experiment)
                .join(AgentVersion, AgentVersion.experiment_id == Experiment.id)
                .where(Experiment.owner_id == owner, AgentVersion.id == version))
            return _snapshot(session, row) if row is not None else None
