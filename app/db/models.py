from datetime import datetime
from uuid import UUID, uuid4

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    DateTime,
    Float,
    ForeignKey,
    ForeignKeyConstraint,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    true,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.modules.experiments.entities import ExperimentStatus, VersionStatus
from app.modules.inference.entities import ForwardError, ForwardStatus


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    username: Mapped[str] = mapped_column(Text, unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    is_active: Mapped[bool] = mapped_column(Boolean, server_default=true())


class Experiment(Base):
    __tablename__ = "experiments"
    __table_args__ = (
        CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_experiments_status",
        ),
        ForeignKeyConstraint(
            ["id", "final_version_id"],
            ["agent_versions.experiment_id", "agent_versions.id"],
            name="fk_experiments_final_version",
            use_alter=True,
        ),
        Index("ix_experiments_owner_created", "owner_id", "created_at", "id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    owner_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE")
    )
    configuration: Mapped[dict[str, object]] = mapped_column(JSONB)
    status: Mapped[ExperimentStatus] = mapped_column(String(16), default="pending")
    work_dir: Mapped[str] = mapped_column(Text, unique=True)
    run_id: Mapped[str | None] = mapped_column(Text)
    current_stage: Mapped[str | None] = mapped_column(Text)
    current_iteration: Mapped[int] = mapped_column(Integer, server_default="0")
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now()
    )
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    iterations_count: Mapped[int] = mapped_column(Integer, default=0)
    baseline_metric_value: Mapped[float | None] = mapped_column(Float)
    final_metric_value: Mapped[float | None] = mapped_column(Float)
    improvement: Mapped[float | None] = mapped_column(Float)
    final_version_id: Mapped[UUID | None] = mapped_column(Uuid)
    stop_reason: Mapped[str | None] = mapped_column(Text)
    error: Mapped[str | None] = mapped_column(Text)
    report_path: Mapped[str | None] = mapped_column(Text)
    final_agent_path: Mapped[str | None] = mapped_column(Text)
    skim_profile: Mapped[dict[str, object] | None] = mapped_column(
        JSONB(none_as_null=True)
    )


class AgentVersion(Base):
    __tablename__ = "agent_versions"
    __table_args__ = (
        CheckConstraint(
            "status IN ('baseline', 'accepted', 'rejected')",
            name="ck_agent_versions_status",
        ),
        CheckConstraint(
            "evaluation_status IN ('running', 'completed', 'failed')",
            name="ck_agent_versions_evaluation_status",
        ),
        UniqueConstraint("experiment_id", "id", name="uq_agent_versions_experiment_id"),
        UniqueConstraint(
            "experiment_id", "version_key", name="uq_agent_versions_experiment_key"
        ),
        ForeignKeyConstraint(
            ["experiment_id", "parent_version_id"],
            ["agent_versions.experiment_id", "agent_versions.id"],
            name="fk_agent_versions_parent",
        ),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    experiment_id: Mapped[UUID] = mapped_column(
        ForeignKey("experiments.id", ondelete="CASCADE")
    )
    parent_version_id: Mapped[UUID | None] = mapped_column(Uuid)
    version_key: Mapped[str] = mapped_column(Text)
    iteration: Mapped[int] = mapped_column(Integer)
    status: Mapped[VersionStatus | None] = mapped_column(String(16))
    evaluation_status: Mapped[str] = mapped_column(
        String(16), server_default="completed"
    )
    evaluated_questions: Mapped[int] = mapped_column(Integer, server_default="0")
    successful_questions: Mapped[int] = mapped_column(Integer, server_default="0")
    failed_questions: Mapped[int] = mapped_column(Integer, server_default="0")
    agent_path: Mapped[str] = mapped_column(Text)
    runner_results_path: Mapped[str | None] = mapped_column(Text)
    evaluation_results_path: Mapped[str | None] = mapped_column(Text)
    evaluation_summary_path: Mapped[str | None] = mapped_column(Text)
    patch_path: Mapped[str | None] = mapped_column(Text)
    metrics: Mapped[dict[str, dict[str, float | int | None]]] = mapped_column(JSONB)
    target_metric_value: Mapped[float | None] = mapped_column(Float)
    improvement: Mapped[float | None] = mapped_column(Float)


class ForwardHistory(Base):
    __tablename__ = "forward_history"
    __table_args__ = (
        CheckConstraint(
            "status IN ('ok', 'error')", name="ck_forward_history_status"
        ),
        CheckConstraint(
            "error IN ('agent_failed', 'agent_timeout')",
            name="ck_forward_history_error",
        ),
        Index("ix_forward_history_owner_created", "owner_id", "created_at", "id"),
    )

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True)
    owner_id: Mapped[UUID] = mapped_column(
        ForeignKey("users.id", ondelete="CASCADE")
    )
    version_id: Mapped[UUID] = mapped_column(
        ForeignKey("agent_versions.id", ondelete="CASCADE")
    )
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str | None] = mapped_column(Text)
    duration_ms: Mapped[float] = mapped_column(Float)
    status: Mapped[ForwardStatus] = mapped_column(String(16))
    error: Mapped[ForwardError | None] = mapped_column(String(32))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
