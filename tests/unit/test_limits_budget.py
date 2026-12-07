"""Concurrency, fairness, race-condition & Redis failover tests for limits and budgets."""

from __future__ import annotations

import asyncio
from decimal import Decimal
from typing import Any

import pytest

from sentinel.limits import BudgetManager, RateLimiter
from sentinel.limits.budget import BUDGET_LUA
from sentinel.limits.rate_limiter import TOKEN_BUCKET_LUA
from sentinel.schemas import LimitsPolicy


class _BrokenRedis:
    """Simulates a Redis connection outage to test fail-open vs fail-closed policies."""

    def register_script(self, _lua: str) -> Any:
        async def _boom(*_args: Any, **_kwargs: Any) -> Any:
            raise ConnectionError("Redis unreachable")

        return _boom


def test_lua_scripts_present_and_well_formed() -> None:
    assert "redis.call('HMGET'" in TOKEN_BUCKET_LUA
    assert "mode == 'reconcile'" in TOKEN_BUCKET_LUA
    assert "spent_micro" in BUDGET_LUA and "reserved_micro" in BUDGET_LUA


@pytest.mark.asyncio
async def test_concurrent_rate_limit_never_exceeds_rpm_cap() -> None:
    rl = RateLimiter()
    pol = LimitsPolicy(rpm=10, key_rpm=10, tpm=100_000, key_tpm=100_000)

    decisions = await asyncio.gather(
        *(
            rl.check_and_consume(tenant_id="t1", key_id="k1", estimated_tokens=50, policy=pol)
            for _ in range(25)
        )
    )
    allowed = [d for d in decisions if d.allowed]
    blocked = [d for d in decisions if not d.allowed]
    assert len(allowed) == 10
    assert len(blocked) == 15
    assert "retry-after" in blocked[0].headers()


@pytest.mark.asyncio
async def test_tpm_reconciliation_refunds_overestimate() -> None:
    rl = RateLimiter()
    pol = LimitsPolicy(rpm=100, key_rpm=100, tpm=1000, key_tpm=1000)
    d1 = await rl.check_and_consume(tenant_id="t1", key_id="k1", estimated_tokens=900, policy=pol)
    assert d1.allowed and d1.tpm_remaining <= 100
    # Reconcile actual = 200 -> refunds 700 tokens!
    await rl.reconcile_tokens(tenant_id="t1", key_id="k1", estimated_tokens=900, actual_tokens=200, policy=pol)
    d2 = await rl.check_and_consume(tenant_id="t1", key_id="k1", estimated_tokens=600, policy=pol)
    assert d2.allowed


@pytest.mark.asyncio
async def test_concurrent_budget_reservations_prevent_overspend_race() -> None:
    bm = BudgetManager()
    # Cap = $1.00; each concurrent request reserves $0.10 worst-case -> EXACTLY 10 may pass!
    pol = LimitsPolicy(monthly_budget_usd=1.00, soft_alert_ratio=0.80)
    results = await asyncio.gather(
        *(
            bm.reserve(
                tenant_id="t-race",
                request_id=f"req-{i}",
                worst_case_usd=Decimal("0.10"),
                policy=pol,
            )
            for i in range(40)
        )
    )
    ok = [r for r in results if r.allowed]
    denied = [r for r in results if not r.allowed]
    assert len(ok) == 10
    assert len(denied) == 30
    assert any(r.soft_alert for r in ok)

    # Reconcile each of the 10 approved requests to actual $0.02 -> total spent = $0.20, reserved = $0.00
    for i, r in enumerate(results):
        if r.allowed:
            await bm.reconcile(
                tenant_id="t-race",
                request_id=f"req-{i}",
                actual_cost_usd=Decimal("0.02"),
                policy=pol,
            )
    spent, reserved = await bm.get_monthly_spend("t-race")
    assert spent == pytest.approx(0.20, abs=1e-5)
    assert reserved == pytest.approx(0.0, abs=1e-5)


@pytest.mark.asyncio
async def test_daily_cap_rejection_rolls_back_monthly_reservation() -> None:
    bm = BudgetManager()
    pol = LimitsPolicy(monthly_budget_usd=100.0, daily_budget_usd=0.05)
    dec = await bm.reserve(
        tenant_id="t-daily", request_id="r1", worst_case_usd=Decimal("0.10"), policy=pol
    )
    assert not dec.allowed and dec.period == "daily"
    spent, reserved = await bm.get_monthly_spend("t-daily")
    assert spent == 0.0 and reserved == 0.0


@pytest.mark.asyncio
async def test_redis_down_fail_open_rate_limit_vs_fail_closed_budget() -> None:
    broken = _BrokenRedis()
    rl = RateLimiter(redis_client=broken)
    bm = BudgetManager(redis_client=broken)

    # Default policy: fail_open_rate_limit=True, fail_open_budget=False (Section 4.1)
    pol = LimitsPolicy()
    rdec = await rl.check_and_consume(tenant_id="t", key_id="k", estimated_tokens=10, policy=pol)
    assert rdec.allowed and rdec.degraded

    bdec = await bm.reserve(tenant_id="t", request_id="r1", worst_case_usd=Decimal("0.01"), policy=pol)
    assert (not bdec.allowed) and bdec.degraded
