"""Track experiment stages and versions before evaluation is complete."""

from alembic import op
import sqlalchemy as sa

revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("experiments", sa.Column("current_stage", sa.Text()))
    op.add_column(
        "experiments",
        sa.Column("current_iteration", sa.Integer(), nullable=False, server_default="0"),
    )
    op.alter_column("agent_versions", "status", existing_type=sa.String(16), nullable=True)
    op.add_column(
        "agent_versions",
        sa.Column(
            "evaluation_status", sa.String(16), nullable=False, server_default="completed"
        ),
    )
    for name in ("evaluated_questions", "successful_questions", "failed_questions"):
        op.add_column(
            "agent_versions",
            sa.Column(name, sa.Integer(), nullable=False, server_default="0"),
        )
    op.create_check_constraint(
        "ck_agent_versions_evaluation_status",
        "agent_versions",
        "evaluation_status IN ('running', 'completed', 'failed')",
    )


def downgrade() -> None:
    op.execute("DELETE FROM agent_versions WHERE status IS NULL")
    op.drop_constraint(
        "ck_agent_versions_evaluation_status", "agent_versions", type_="check"
    )
    for name in ("failed_questions", "successful_questions", "evaluated_questions"):
        op.drop_column("agent_versions", name)
    op.drop_column("agent_versions", "evaluation_status")
    op.alter_column("agent_versions", "status", existing_type=sa.String(16), nullable=False)
    op.drop_column("experiments", "current_iteration")
    op.drop_column("experiments", "current_stage")
