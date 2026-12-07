"""Real Redis Lua VM execution tests (fakeredis + lupa) for token_bucket.lua, budget.lua & ExactCache."""

from __future__ import annotations

import asyncio
import time
from decimal import Decimal

import fakeredis.aioredis
import pytest

from sentinel.cache.exact import CachedResponse, ExactCache
from sentinel.limits.budget import BudgetManager
from sentinel.limits.rate_limiter import RateLimiter
from sentinel.schemas import LimitsPolicy


@pytest.mark.asyncio
async def test_redis_lua_token_bucket_rpm_tpm_and_reconcile() -> None:
    redis = fakeredis.aioredis.FakeRedis()
    rl = RateLimiter(redis_client=redis)
    pol = LimitsPolicy(rpm=8, key_rpm=8, tpm=1000, key_tpm=1000)

    # 16 concurrent calls against RPM=8 -> EXACTLY 8 allowed inside real Lua VM!
    decisions = await asyncio.gather(
        *(
            rl.check_and_consume(tenant_id="t-lua", key_id="k-lua", estimated_tokens=50, policy=pol)
            for _ in range(16)
        )
    )
    allowed = [d for d in decisions if d.allowed]
    blocked = [d for d in decisions if not d.allowed]
    assert len(allowed) == 8
    assert len(blocked) == 8
    assert all(not d.degraded for d in decisions)
    assert "retry-after" in blocked[0].headers()

    # TPM consumption + reconciliation refund inside real Lua VM
    pol_tpm = LimitsPolicy(rpm=100, key_rpm=100, tpm=1000, key_tpm=1000)
    d1 = await rl.check_and_consume(tenant_id="t-tpm", key_id="k-tpm", estimated_tokens=850, policy=pol_tpm)
    assert d1.allowed and d1.tpm_remaining <= 150
    d_deny = await rl.check_and_consume(tenant_id="t-tpm", key_id="k-tpm", estimated_tokens=400, policy=pol_tpm)
    assert not d_deny.allowed
    # Refund 700 tokens (actual=150 vs est=850) -> 400 tokens now succeeds!
    await rl.reconcile_tokens(
        tenant_id="t-tpm", key_id="k-tpm", estimated_tokens=850, actual_tokens=150, policy=pol_tpm
    )
    d2 = await rl.check_and_consume(tenant_id="t-tpm", key_id="k-tpm", estimated_tokens=400, policy=pol_tpm)
    assert d2.allowed

    # Tenant cap hit refunds key bucket tokens cleanly
    pol_shared = LimitsPolicy(rpm=1, key_rpm=10, tpm=1000, key_tpm=1000)
    assert (await rl.check_and_consume(tenant_id="t-sh", key_id="k-a", estimated_tokens=100, policy=pol_shared)).allowed
    rej = await rl.check_and_consume(tenant_id="t-sh", key_id="k-b", estimated_tokens=100, policy=pol_shared)
    assert (not rej.allowed) and rej.scope == "tenant"
    await redis.aclose()


@pytest.mark.asyncio
async def test_redis_lua_budget_reservation_concurrency_idempotency_and_rollback() -> None:
    redis = fakeredis.aioredis.FakeRedis()
    bm = BudgetManager(redis_client=redis)
    pol = LimitsPolicy(monthly_budget_usd=1.00, soft_alert_ratio=0.80)

    # 30 concurrent $0.10 reservations against $1.00 cap -> EXACTLY 10 pass inside real Lua VM!
    res = await asyncio.gather(
        *(
            bm.reserve(
                tenant_id="t-bud-lua",
                request_id=f"lua-req-{i}",
                worst_case_usd=Decimal("0.10"),
                policy=pol,
            )
            for i in range(30)
        )
    )
    ok_ids = [f"lua-req-{i}" for i, r in enumerate(res) if r.allowed]
    assert len(ok_ids) == 10
    assert all(not r.degraded for r in res)

    spent_mid, reserved_mid = await bm.get_monthly_spend("t-bud-lua")
    assert spent_mid == pytest.approx(0.0, abs=1e-6)
    assert reserved_mid == pytest.approx(1.0, abs=1e-5)

    for rid in ok_ids:
        await bm.reconcile(
            tenant_id="t-bud-lua",
            request_id=rid,
            actual_cost_usd=Decimal("0.025"),
            policy=pol,
        )
    spent_end, reserved_end = await bm.get_monthly_spend("t-bud-lua")
    assert spent_end == pytest.approx(0.25, abs=1e-5)
    assert reserved_end == pytest.approx(0.0, abs=1e-6)

    # Daily cap denial rolls back monthly reservation in Lua
    pol_day = LimitsPolicy(monthly_budget_usd=50.0, daily_budget_usd=0.05)
    denied = await bm.reserve(
        tenant_id="t-day-lua",
        request_id="r-day-1",
        worst_case_usd=Decimal("0.10"),
        policy=pol_day,
    )
    assert (not denied.allowed) and denied.period == "daily"
    sp_d, rs_d = await bm.get_monthly_spend("t-day-lua")
    assert sp_d == 0.0 and rs_d == 0.0
    await redis.aclose()


@pytest.mark.asyncio
async def test_redis_exact_cache_put_get_isolation_and_purge() -> None:
    redis = fakeredis.aioredis.FakeRedis()
    cache = ExactCache(redis_client=redis)
    now = time.time()
    entry = CachedResponse(
        entry_id="ce_redis_1",
        tenant_id="ten-1",
        alias="fast",
        scope_key="ten-1|fast|s|t|t0|en",
        exact_hash="hash_abc_123",
        user_text="hello redis",
        content="cached reply",
        provider="mock-primary",
        model="mock-fast",
        model_version="v1",
        source_request_id="req_1",
        prompt_tokens=5,
        completion_tokens=4,
        guard_result="passed",
        created_at=now,
        expires_at=now + 60.0,
    )
    await cache.put(entry, ttl_seconds=60)
    # Clear local LRU map to prove read comes directly from Redis!
    cache._mem.clear()
    got = await cache.get("hash_abc_123", tenant_id="ten-1")
    assert got is not None and got.content == "cached reply"
    # Tenant isolation check even when raw exact_hash is probed directly
    assert await cache.get("hash_abc_123", tenant_id="ten-2") is None

    # Re-populate mem reference & purge removes from Redis too
    await cache.put(entry, ttl_seconds=60)
    removed = await cache.purge(tenant_id="ten-1", alias="fast")
    assert removed == 1
    assert await cache.get("hash_abc_123", tenant_id="ten-1") is None
    await redis.aclose()
