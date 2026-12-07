"""Initial Sentinel control-plane and analytics aggregate schema.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-07
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001_initial_schema"
down_revision = None
branch_labels = None
depends_on = None

JSONVariant = sa.JSON().with_variant(postgresql.JSONB(), "postgresql")


def upgrade() -> None:
    op.create_table(
        "tenants",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False, unique=True),
        sa.Column("policy", JSONVariant, nullable=False),
        sa.Column("monthly_budget_usd", sa.Numeric(12, 4), nullable=False, server_default="100.0000"),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
    )

    op.create_table(
        "api_keys",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column(
            "tenant_id",
            sa.String(36),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("key_prefix", sa.String(16), nullable=False),
        sa.Column("key_hash", sa.String(128), nullable=False, unique=True),
        sa.Column("revoked_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
    )
    op.create_index("ix_api_keys_key_prefix", "api_keys", ["key_prefix"])

    op.create_table(
        "model_prices",
        sa.Column("provider", sa.String(64), primary_key=True),
        sa.Column("model", sa.String(128), primary_key=True),
        sa.Column("effective_from", sa.Date(), primary_key=True),
        sa.Column("input_per_mtok", sa.Numeric(12, 6), nullable=False),
        sa.Column("output_per_mtok", sa.Numeric(12, 6), nullable=False),
    )

    op.create_table(
        "experiments",
        sa.Column("id", sa.String(36), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column(
            "tenant_id",
            sa.String(36),
            sa.ForeignKey("tenants.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("alias", sa.String(128), nullable=False),
        sa.Column("variants", JSONVariant, nullable=False),
        sa.Column("status", sa.String(32), nullable=False, server_default="active"),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
    )
    op.create_index("ix_experiments_tenant_id", "experiments", ["tenant_id"])

    op.create_table(
        "agg_minute",
        sa.Column("window_start", sa.DateTime(timezone=True), primary_key=True),
        sa.Column("tenant_id", sa.String(64), primary_key=True),
        sa.Column("provider", sa.String(64), primary_key=True),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("requests", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("saved_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("hit_rate", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_p50_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_p95_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("overhead_p95_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("error_rate", sa.Float(), nullable=False, server_default="0"),
        sa.Column("tokens_in", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("tokens_out", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("fallback_count", sa.Integer(), nullable=False, server_default="0"),
    )

    op.create_table(
        "agg_cache",
        sa.Column("window_start", sa.DateTime(timezone=True), primary_key=True),
        sa.Column("tenant_id", sa.String(64), primary_key=True),
        sa.Column("alias", sa.String(128), primary_key=True),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("requests", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("hit_exact", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("hit_semantic", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("miss", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("bypass", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("hit_rate", sa.Float(), nullable=False, server_default="0"),
        sa.Column("saved_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("avg_similarity", sa.Float(), nullable=True),
    )

    op.create_table(
        "agg_guard",
        sa.Column("window_start", sa.DateTime(timezone=True), primary_key=True),
        sa.Column("tenant_id", sa.String(64), primary_key=True),
        sa.Column("flag", sa.String(128), primary_key=True),
        sa.Column("window_end", sa.DateTime(timezone=True), nullable=False),
        sa.Column("flag_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("blocked_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("avg_injection_score", sa.Float(), nullable=False, server_default="0"),
    )

    op.create_table(
        "agg_experiment",
        sa.Column("day", sa.Date(), primary_key=True),
        sa.Column("experiment_id", sa.String(64), primary_key=True),
        sa.Column("variant", sa.String(64), primary_key=True),
        sa.Column("requests", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cost_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("saved_usd", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_p50_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("latency_p95_ms", sa.Float(), nullable=False, server_default="0"),
        sa.Column("error_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("error_rate", sa.Float(), nullable=False, server_default="0"),
        sa.Column("guard_blocked_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("cache_hit_count", sa.Integer(), nullable=False, server_default="0"),
    )

    op.create_table(
        "redacted_samples",
        sa.Column("request_id", sa.String(64), primary_key=True),
        sa.Column(
            "ts",
            sa.DateTime(timezone=True),
            nullable=False,
            server_default=sa.text("CURRENT_TIMESTAMP"),
        ),
        sa.Column("tenant_id", sa.String(64), nullable=False),
        sa.Column("prompt_redacted", sa.Text(), nullable=False),
        sa.Column("guard_flags", JSONVariant, nullable=False),
    )
    op.create_index("ix_redacted_samples_tenant_ts", "redacted_samples", ["tenant_id", "ts"])


def downgrade() -> None:
    op.drop_index("ix_redacted_samples_tenant_ts", table_name="redacted_samples")
    op.drop_table("redacted_samples")
    op.drop_table("agg_experiment")
    op.drop_table("agg_guard")
    op.drop_table("agg_cache")
    op.drop_table("agg_minute")
    op.drop_index("ix_experiments_tenant_id", table_name="experiments")
    op.drop_table("experiments")
    op.drop_table("model_prices")
    op.drop_index("ix_api_keys_key_prefix", table_name="api_keys")
    op.drop_table("api_keys")
    op.drop_table("tenants")
