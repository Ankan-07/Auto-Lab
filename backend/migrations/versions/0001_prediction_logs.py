"""Create the prediction logs table for an initialized AutoLab database."""

from alembic import op
import sqlalchemy as sa


revision = "0001_prediction_logs"
down_revision = None
branch_labels = None
depends_on = None

INDEX_COLUMNS = ("id", "deployed_model_id", "api_key_id", "user_id", "created_at")


def upgrade():
    # Existing installations may already have this table from the API startup.
    if not op.get_context().as_sql and sa.inspect(op.get_bind()).has_table("prediction_logs"):
        return

    op.create_table(
        "prediction_logs",
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("deployed_model_id", sa.Integer(), sa.ForeignKey("deployed_models.id"), nullable=False),
        sa.Column("api_key_id", sa.Integer(), sa.ForeignKey("api_keys.id")),
        sa.Column("user_id", sa.Integer(), sa.ForeignKey("users.id")),
        sa.Column("inputs", sa.JSON(), nullable=False),
        sa.Column("prediction", sa.JSON()),
        sa.Column("probability", sa.Float()),
        sa.Column("latency_ms", sa.Float()),
        sa.Column("source", sa.String()),
        sa.Column("drift_flagged", sa.Boolean()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    for column in INDEX_COLUMNS:
        op.create_index(f"ix_prediction_logs_{column}", "prediction_logs", [column])


def downgrade():
    # API startup and earlier releases also use this table. Preserve its history.
    pass
