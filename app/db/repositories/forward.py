from math import isfinite

from sqlalchemy import delete, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.db.models import AgentVersion, Experiment, ForwardHistory
from app.db.repositories.experiments import parse_id
from app.modules.experiments.entities import ExperimentUnavailable
from app.modules.inference.entities import (
    ForwardCall,
    ForwardPage,
    ForwardStats,
    ForwardStatus,
)


def _call(row: ForwardHistory) -> ForwardCall:
    return ForwardCall(
        call_id=row.id.hex,
        owner_id=str(row.owner_id),
        version_id=str(row.version_id),
        question=row.question,
        answer=row.answer,
        duration_ms=row.duration_ms,
        status=row.status,
        error=row.error,
        created_at=row.created_at,
    )


class SQLAlchemyForwardStore:
    def __init__(self, sessions: sessionmaker[Session]) -> None:
        self.sessions = sessions

    def save_call(self, call: ForwardCall) -> None:
        call_id = parse_id(call.call_id)
        owner = parse_id(call.owner_id)
        version = parse_id(call.version_id)
        if (
            call_id is None
            or owner is None
            or version is None
            or not isfinite(call.duration_ms)
            or call.duration_ms < 0
        ):
            raise ExperimentUnavailable

        try:
            with self.sessions.begin() as session:
                owned_version = session.scalar(
                    select(AgentVersion.id)
                    .join(Experiment, Experiment.id == AgentVersion.experiment_id)
                    .where(AgentVersion.id == version, Experiment.owner_id == owner)
                )
                if owned_version is None:
                    raise ExperimentUnavailable
                session.execute(
                    insert(ForwardHistory)
                    .values(
                        id=call_id,
                        owner_id=owner,
                        version_id=version,
                        question=call.question,
                        answer=call.answer,
                        duration_ms=call.duration_ms,
                        status=call.status,
                        error=call.error,
                        created_at=call.created_at,
                    )
                    .on_conflict_do_nothing(index_elements=[ForwardHistory.id])
                )
        except SQLAlchemyError as exc:
            raise ExperimentUnavailable from exc

    def list_calls(
        self,
        owner_id: str,
        *,
        version_id: str | None,
        status: ForwardStatus | None,
        skip: int,
        limit: int,
    ) -> ForwardPage:
        owner = parse_id(owner_id)
        if owner is None:
            return ForwardPage((), 0)
        filters = [ForwardHistory.owner_id == owner]
        if version_id is not None:
            version = parse_id(version_id)
            if version is None:
                return ForwardPage((), 0)
            filters.append(ForwardHistory.version_id == version)
        if status is not None:
            filters.append(ForwardHistory.status == status)

        try:
            with self.sessions() as session:
                session.connection(
                    execution_options={"isolation_level": "REPEATABLE READ"}
                )
                total = session.scalar(
                    select(func.count()).select_from(ForwardHistory).where(*filters)
                )
                rows = session.scalars(
                    select(ForwardHistory)
                    .where(*filters)
                    .order_by(
                        ForwardHistory.created_at.desc(), ForwardHistory.id.desc()
                    )
                    .offset(skip)
                    .limit(limit)
                )
                return ForwardPage(tuple(_call(row) for row in rows), total or 0)
        except SQLAlchemyError as exc:
            raise ExperimentUnavailable from exc

    def get_stats(self, owner_id: str) -> ForwardStats:
        owner = parse_id(owner_id)
        if owner is None:
            return ForwardStats(0, 0, 0, None, None, None, None, None)
        success = ForwardHistory.status == "ok"
        duration = ForwardHistory.duration_ms
        statement = select(
            func.count(),
            func.count().filter(success),
            func.count().filter(ForwardHistory.status == "error"),
            func.avg(duration).filter(success),
            *(
                func.percentile_cont(q).within_group(duration).filter(success)
                for q in (0.50, 0.90, 0.95, 0.99)
            ),
        ).where(ForwardHistory.owner_id == owner)
        try:
            with self.sessions() as session:
                count, successes, errors, *values = session.execute(statement).one()
                durations = [
                    float(value) if value is not None else None for value in values
                ]
                if any(
                    value is not None and not isfinite(value) for value in durations
                ):
                    raise ExperimentUnavailable
                return ForwardStats(count, successes, errors, *durations)
        except SQLAlchemyError as exc:
            raise ExperimentUnavailable from exc

    def delete_calls(self, owner_id: str) -> int:
        owner = parse_id(owner_id)
        if owner is None:
            return 0
        try:
            with self.sessions.begin() as session:
                result = session.execute(
                    delete(ForwardHistory).where(ForwardHistory.owner_id == owner)
                )
                return result.rowcount
        except SQLAlchemyError as exc:
            raise ExperimentUnavailable from exc
