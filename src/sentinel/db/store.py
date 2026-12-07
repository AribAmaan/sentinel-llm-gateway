"""Control-plane repository with PostgreSQL & SQLite WAL support."""

from __future__ import annotations

import time
import uuid
from datetime import UTC, date, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, event, select, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from sentinel.db.models import (
    AggCacheRow,
    AggExperimentRow,
    AggGuardRow,
    AggMinuteRow,
    ApiKeyRow,
    Base,
    ExperimentRow,
    ModelPriceRow,
    RedactedSampleRow,
    TenantRow,
)
from sentinel.schemas import ExperimentVariant, TenantPolicy

DEFAULT_MODEL_PRICES: list[tuple[str, str, str, str, date]] = [
    ("mock-primary", "mock-fast", "0.150000", "0.600000", date(2026, 1, 1)),
    ("mock-primary", "mock-smart", "2.500000", "10.000000", date(2026, 1, 1)),
    ("mock-fallback", "mock-fast", "0.200000", "0.800000", date(2026, 1, 1)),
    ("mock-fallback", "mock-smart", "3.000000", "12.000000", date(2026, 1, 1)),
    ("mock-private", "mock-private-7b", "0.080000", "0.240000", date(2026, 1, 1)),
    ("openai", "gpt-4o-mini", "0.150000", "0.600000", date(2026, 1, 1)),
    ("openai", "gpt-4o", "2.500000", "10.000000", date(2026, 1, 1)),
    ("openai", "text-embedding-3-small", "0.020000", "0.000000", date(2026, 1, 1)),
    ("bedrock", "anthropic.claude-3-5-haiku-20241022-v1:0", "0.800000", "4.000000", date(2026, 1, 1)),
    ("bedrock", "anthropic.claude-3-5-sonnet-20241022-v2:0", "3.000000", "15.000000", date(2026, 1, 1)),
    ("bedrock", "amazon.nova-lite-v1:0", "0.060000", "0.240000", date(2026, 1, 1)),
    ("nvidia", "nvidia/nemotron-3.5-lightning-30b-a3b", "0.200000", "0.600000", date(2026, 1, 1)),
    ("nvidia", "nvidia/nemotron-3.5-super-vl-120b-a12b", "0.900000", "2.700000", date(2026, 1, 1)),
    ("vllm", "qwen2.5-7b-instruct", "0.050000", "0.150000", date(2026, 1, 1)),
]


def _make_engine(database_url: str) -> Engine:
    is_sqlite = database_url.startswith("sqlite")
    if is_sqlite and ":memory:" not in database_url:
        raw_path = database_url.replace("sqlite:///", "", 1)
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)
    connect_args: dict[str, Any] = {}
    if is_sqlite:
        connect_args["check_same_thread"] = False
        connect_args["timeout"] = 15.0
    engine = create_engine(
        database_url,
        future=True,
        pool_pre_ping=not is_sqlite,
        connect_args=connect_args,
    )
    if is_sqlite:

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_conn: Any, _record: Any) -> None:
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.execute("PRAGMA synchronous=NORMAL;")
            cur.close()

    return engine


class ControlPlaneStore:
    """Thread-safe SQLAlchemy repository for Sentinel control plane & aggregate views."""

    def __init__(self, database_url: str, *, exp_cache_ttl_s: float = 5.0) -> None:
        self.database_url = database_url
        self.engine = _make_engine(database_url)
        self._session_factory = sessionmaker(self.engine, expire_on_commit=False)
        self._exp_cache_ttl_s = exp_cache_ttl_s
        self._exp_cache: dict[tuple[str, str], tuple[ExperimentRow | None, float]] = {}

    def init_schema(self) -> None:
        """Create tables if missing and seed default effective-dated model prices."""
        Base.metadata.create_all(self.engine)
        self.seed_default_prices()

    def close(self) -> None:
        self.engine.dispose()

    def session(self) -> Session:
        return self._session_factory()

    def ping(self) -> bool:
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False

    # -- Tenants -------------------------------------------------------------

    def create_tenant(
        self,
        name: str,
        policy: TenantPolicy,
        monthly_budget_usd: float | None = None,
        tenant_id: str | None = None,
    ) -> TenantRow:
        budget = (
            monthly_budget_usd
            if monthly_budget_usd is not None
            else policy.limits.monthly_budget_usd
        )
        policy_copy = policy.model_copy(deep=True)
        policy_copy.limits.monthly_budget_usd = float(budget)
        row = TenantRow(
            id=tenant_id or str(uuid.uuid4()),
            name=name,
            policy=policy_copy.model_dump(mode="json"),
            monthly_budget_usd=Decimal(f"{budget:.4f}"),
        )
        with self.session() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
            return row

    def get_tenant(self, tenant_id: str) -> TenantRow | None:
        with self.session() as s:
            return s.get(TenantRow, tenant_id)

    def get_tenant_by_name(self, name: str) -> TenantRow | None:
        with self.session() as s:
            return s.scalar(select(TenantRow).where(TenantRow.name == name))

    def list_tenants(self) -> list[TenantRow]:
        with self.session() as s:
            return list(s.scalars(select(TenantRow).order_by(TenantRow.created_at.asc())).all())

    def update_tenant_policy(self, tenant_id: str, policy: TenantPolicy) -> TenantRow | None:
        with self.session() as s:
            row = s.get(TenantRow, tenant_id)
            if row is None:
                return None
            row.policy = policy.model_dump(mode="json")
            row.monthly_budget_usd = Decimal(f"{policy.limits.monthly_budget_usd:.4f}")
            s.commit()
            s.refresh(row)
            return row

    # -- API Keys ------------------------------------------------------------

    def insert_api_key(
        self,
        *,
        tenant_id: str,
        key_prefix: str,
        key_hash: str,
        key_id: str | None = None,
    ) -> ApiKeyRow:
        row = ApiKeyRow(
            id=key_id or str(uuid.uuid4()),
            tenant_id=tenant_id,
            key_prefix=key_prefix[:16],
            key_hash=key_hash,
        )
        with self.session() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
            return row

    def lookup_key_by_hash(self, key_hash: str) -> tuple[ApiKeyRow, TenantRow] | None:
        with self.session() as s:
            key_row = s.scalar(select(ApiKeyRow).where(ApiKeyRow.key_hash == key_hash))
            if key_row is None:
                return None
            tenant_row = s.get(TenantRow, key_row.tenant_id)
            if tenant_row is None:
                return None
            return key_row, tenant_row

    def touch_key_last_used(self, key_id: str) -> None:
        with self.session() as s:
            row = s.get(ApiKeyRow, key_id)
            if row is not None:
                row.last_used_at = datetime.now(UTC)
                s.commit()

    def revoke_api_key(self, key_id: str) -> ApiKeyRow | None:
        with self.session() as s:
            row = s.get(ApiKeyRow, key_id)
            if row is None:
                return None
            row.revoked_at = datetime.now(UTC)
            s.commit()
            s.refresh(row)
            return row

    def list_api_keys(self, tenant_id: str | None = None) -> list[ApiKeyRow]:
        with self.session() as s:
            stmt = select(ApiKeyRow).order_by(ApiKeyRow.created_at.desc())
            if tenant_id:
                stmt = stmt.where(ApiKeyRow.tenant_id == tenant_id)
            return list(s.scalars(stmt).all())

    # -- Model Prices --------------------------------------------------------

    def seed_default_prices(self) -> None:
        with self.session() as s:
            for provider, model, pin, pout, eff in DEFAULT_MODEL_PRICES:
                existing = s.get(ModelPriceRow, (provider, model, eff))
                if existing is None:
                    s.add(
                        ModelPriceRow(
                            provider=provider,
                            model=model,
                            effective_from=eff,
                            input_per_mtok=Decimal(pin),
                            output_per_mtok=Decimal(pout),
                        )
                    )
            s.commit()

    def upsert_price(
        self,
        *,
        provider: str,
        model: str,
        input_per_mtok: float,
        output_per_mtok: float,
        effective_from: date,
    ) -> ModelPriceRow:
        with self.session() as s:
            row = s.get(ModelPriceRow, (provider, model, effective_from))
            if row is None:
                row = ModelPriceRow(
                    provider=provider,
                    model=model,
                    effective_from=effective_from,
                    input_per_mtok=Decimal(f"{input_per_mtok:.6f}"),
                    output_per_mtok=Decimal(f"{output_per_mtok:.6f}"),
                )
                s.add(row)
            else:
                row.input_per_mtok = Decimal(f"{input_per_mtok:.6f}")
                row.output_per_mtok = Decimal(f"{output_per_mtok:.6f}")
            s.commit()
            s.refresh(row)
            return row

    def get_effective_price(
        self, provider: str, model: str, as_of: date | None = None
    ) -> tuple[Decimal, Decimal] | None:
        target_date = as_of or datetime.now(UTC).date()
        with self.session() as s:
            stmt = (
                select(ModelPriceRow)
                .where(
                    ModelPriceRow.provider == provider,
                    ModelPriceRow.model == model,
                    ModelPriceRow.effective_from <= target_date,
                )
                .order_by(ModelPriceRow.effective_from.desc())
                .limit(1)
            )
            row = s.scalar(stmt)
            if row is None:
                return None
            return Decimal(row.input_per_mtok), Decimal(row.output_per_mtok)

    def list_prices(self) -> list[ModelPriceRow]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(ModelPriceRow).order_by(
                        ModelPriceRow.provider,
                        ModelPriceRow.model,
                        ModelPriceRow.effective_from.desc(),
                    )
                ).all()
            )

    # -- Experiments ---------------------------------------------------------

    def create_experiment(
        self,
        *,
        name: str,
        tenant_id: str,
        alias: str,
        variants: list[ExperimentVariant],
        status: str = "active",
        experiment_id: str | None = None,
    ) -> ExperimentRow:
        row = ExperimentRow(
            id=experiment_id or str(uuid.uuid4()),
            name=name,
            tenant_id=tenant_id,
            alias=alias,
            variants=[v.model_dump(mode="json") for v in variants],
            status=status,
            started_at=datetime.now(UTC) if status == "active" else None,
        )
        with self.session() as s:
            s.add(row)
            s.commit()
            s.refresh(row)
            self._exp_cache.pop((tenant_id, alias), None)
            return row

    def get_active_experiment(self, tenant_id: str, alias: str) -> ExperimentRow | None:
        key = (tenant_id, alias)
        now = time.monotonic()
        cached = self._exp_cache.get(key)
        if cached is not None and cached[1] > now:
            return cached[0]
        with self.session() as s:
            stmt = (
                select(ExperimentRow)
                .where(
                    ExperimentRow.tenant_id == tenant_id,
                    ExperimentRow.alias == alias,
                    ExperimentRow.status == "active",
                )
                .order_by(ExperimentRow.started_at.desc())
                .limit(1)
            )
            row = s.scalar(stmt)
        self._exp_cache[key] = (row, now + self._exp_cache_ttl_s)
        return row

    def list_experiments(self, tenant_id: str | None = None) -> list[ExperimentRow]:
        with self.session() as s:
            stmt = select(ExperimentRow).order_by(ExperimentRow.started_at.desc())
            if tenant_id:
                stmt = stmt.where(ExperimentRow.tenant_id == tenant_id)
            return list(s.scalars(stmt).all())

    def set_experiment_status(self, experiment_id: str, status: str) -> ExperimentRow | None:
        with self.session() as s:
            row = s.get(ExperimentRow, experiment_id)
            if row is None:
                return None
            row.status = status
            if status == "ended":
                row.ended_at = datetime.now(UTC)
            s.commit()
            s.refresh(row)
            self._exp_cache.pop((row.tenant_id, row.alias), None)
            return row

    # -- Optional Redacted Debug Samples ------------------------------------

    def save_redacted_sample(
        self,
        *,
        request_id: str,
        tenant_id: str,
        prompt_redacted: str,
        guard_flags: list[str],
    ) -> None:
        with self.session() as s:
            s.merge(
                RedactedSampleRow(
                    request_id=request_id,
                    tenant_id=tenant_id,
                    prompt_redacted=prompt_redacted[:4000],
                    guard_flags=list(guard_flags),
                )
            )
            s.commit()

    # -- Analytics Aggregates Query / Upsert ---------------------------------

    def upsert_agg_minute(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self.session() as s:
            for item in rows:
                s.merge(AggMinuteRow(**item))
            s.commit()
        return len(rows)

    def upsert_agg_cache(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self.session() as s:
            for item in rows:
                s.merge(AggCacheRow(**item))
            s.commit()
        return len(rows)

    def upsert_agg_guard(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self.session() as s:
            for item in rows:
                s.merge(AggGuardRow(**item))
            s.commit()
        return len(rows)

    def upsert_agg_experiment(self, rows: list[dict[str, Any]]) -> int:
        if not rows:
            return 0
        with self.session() as s:
            for item in rows:
                s.merge(AggExperimentRow(**item))
            s.commit()
        return len(rows)

    def fetch_agg_minute(self, limit: int = 500) -> list[AggMinuteRow]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(AggMinuteRow)
                    .order_by(AggMinuteRow.window_start.desc())
                    .limit(limit)
                ).all()
            )

    def fetch_agg_cache(self, limit: int = 500) -> list[AggCacheRow]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(AggCacheRow).order_by(AggCacheRow.window_start.desc()).limit(limit)
                ).all()
            )

    def fetch_agg_guard(self, limit: int = 500) -> list[AggGuardRow]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(AggGuardRow).order_by(AggGuardRow.window_start.desc()).limit(limit)
                ).all()
            )

    def fetch_agg_experiment(self, limit: int = 500) -> list[AggExperimentRow]:
        with self.session() as s:
            return list(
                s.scalars(
                    select(AggExperimentRow).order_by(AggExperimentRow.day.desc()).limit(limit)
                ).all()
            )
