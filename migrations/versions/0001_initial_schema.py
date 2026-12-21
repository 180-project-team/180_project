"""Create the initial database schema."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("username", sa.Text(), nullable=False, unique=True),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("is_active", sa.Boolean(), server_default=sa.true(), nullable=False),
    )

    op.create_table(
        "experiments",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("configuration", postgresql.JSONB(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("work_dir", sa.Text(), nullable=False, unique=True),
        sa.Column("run_id", sa.Text()),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.func.now(),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True)),
        sa.Column("finished_at", sa.DateTime(timezone=True)),
        sa.Column("iterations_count", sa.Integer(), nullable=False),
        sa.Column("baseline_metric_value", sa.Float()),
        sa.Column("final_metric_value", sa.Float()),
        sa.Column("improvement", sa.Float()),
        sa.Column("final_version_id", sa.Uuid()),
        sa.Column("stop_reason", sa.Text()),
        sa.Column("error", sa.Text()),
        sa.Column("report_path", sa.Text()),
        sa.Column("final_agent_path", sa.Text()),
        sa.Column("skim_profile", postgresql.JSONB(none_as_null=True)),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.CheckConstraint(
            "status IN ('pending', 'running', 'completed', 'failed')",
            name="ck_experiments_status",
        ),
    )
    op.create_index(
        "ix_experiments_owner_created", "experiments", ["owner_id", "created_at", "id"]
    )

    op.create_table(
        "agent_versions",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("experiment_id", sa.Uuid(), nullable=False),
        sa.Column("parent_version_id", sa.Uuid()),
        sa.Column("version_key", sa.Text(), nullable=False),
        sa.Column("iteration", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("agent_path", sa.Text(), nullable=False),
        sa.Column("runner_results_path", sa.Text()),
        sa.Column("evaluation_results_path", sa.Text()),
        sa.Column("evaluation_summary_path", sa.Text()),
        sa.Column("patch_path", sa.Text()),
        sa.Column("metrics", postgresql.JSONB(), nullable=False),
        sa.Column("target_metric_value", sa.Float()),
        sa.Column("improvement", sa.Float()),
        sa.ForeignKeyConstraint(
            ["experiment_id"], ["experiments.id"], ondelete="CASCADE"
        ),
        sa.UniqueConstraint(
            "experiment_id", "id", name="uq_agent_versions_experiment_id"
        ),
        sa.UniqueConstraint(
            "experiment_id", "version_key", name="uq_agent_versions_experiment_key"
        ),
        sa.ForeignKeyConstraint(
            ["experiment_id", "parent_version_id"],
            ["agent_versions.experiment_id", "agent_versions.id"],
            name="fk_agent_versions_parent",
        ),
        sa.CheckConstraint(
            "status IN ('baseline', 'accepted', 'rejected')",
            name="ck_agent_versions_status",
        ),
    )
    op.create_foreign_key(
        "fk_experiments_final_version",
        "experiments",
        "agent_versions",
        ["id", "final_version_id"],
        ["experiment_id", "id"],
    )

    op.create_table(
        "forward_history",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("owner_id", sa.Uuid(), nullable=False),
        sa.Column("version_id", sa.Uuid(), nullable=False),
        sa.Column("question", sa.Text(), nullable=False),
        sa.Column("answer", sa.Text()),
        sa.Column("duration_ms", sa.Float(), nullable=False),
        sa.Column("status", sa.String(16), nullable=False),
        sa.Column("error", sa.String(32)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["owner_id"], ["users.id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(
            ["version_id"], ["agent_versions.id"], ondelete="CASCADE"
        ),
        sa.CheckConstraint(
            "status IN ('ok', 'error')", name="ck_forward_history_status"
        ),
        sa.CheckConstraint(
            "error IN ('agent_failed', 'agent_timeout')",
            name="ck_forward_history_error",
        ),
    )
    op.create_index(
        "ix_forward_history_owner_created",
        "forward_history",
        ["owner_id", "created_at", "id"],
    )


def downgrade() -> None:
    op.drop_constraint(
        "fk_experiments_final_version", "experiments", type_="foreignkey"
    )
    op.drop_index("ix_forward_history_owner_created", table_name="forward_history")
    op.drop_table("forward_history")
    op.drop_table("agent_versions")
    op.drop_index("ix_experiments_owner_created", table_name="experiments")
    op.drop_table("experiments")
    op.drop_table("users")
