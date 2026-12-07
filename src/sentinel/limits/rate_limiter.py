"""Dual token-bucket rate limiter (RPM + TPM) using atomic Redis Lua with local parity."""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sentinel.schemas import LimitsPolicy

_LUA_PATH = Path(__file__).with_name("token_bucket.lua")
TOKEN_BUCKET_LUA: str = _LUA_PATH.read_text(encoding="utf-8")


@dataclass(slots=True)
class RateLimitDecision:
    allowed: bool
    rpm_limit: int
    rpm_remaining: int
    tpm_limit: int
    tpm_remaining: int
    retry_after_s: float = 0.0
    degraded: bool = False
    scope: str = "tenant"

    def headers(self) -> dict[str, str]:
        hdrs = {
            "x-ratelimit-limit-requests": str(self.rpm_limit),
            "x-ratelimit-remaining-requests": str(max(0, self.rpm_remaining)),
            "x-ratelimit-limit-tokens": str(self.tpm_limit),
            "x-ratelimit-remaining-tokens": str(max(0, self.tpm_remaining)),
        }
        if not self.allowed:
            hdrs["retry-after"] = str(max(1, math.ceil(self.retry_after_s)))
        return hdrs


@dataclass(slots=True)
class _LocalBucket:
    rpm_tokens: float
    tpm_tokens: float
    last_ms: float


class RateLimiter:
    """Enforces per-tenant and per-key dual token buckets (RPM + TPM) atomically."""

    def __init__(self, redis_client: Any | None = None) -> None:
        self._redis = redis_client
        self._script: Any | None = None
        if redis_client is not None:
            self._script = redis_client.register_script(TOKEN_BUCKET_LUA)
        self._lock = asyncio.Lock()
        self._local: dict[str, _LocalBucket] = {}

    def reset_local(self) -> None:
        self._local.clear()

    async def _eval_bucket(
        self,
        *,
        bucket_id: str,
        rpm_cap: int,
        tpm_cap: int,
        req_cost: int,
        token_delta: int,
        mode: str,
        fail_open: bool,
    ) -> tuple[bool, int, int, float, bool]:
        now_ms = time.time() * 1000.0
        if self._script is not None:
            try:
                res = await self._script(
                    keys=[f"sentinel:rl:{bucket_id}:rpm", f"sentinel:rl:{bucket_id}:tpm"],
                    args=[now_ms, rpm_cap, tpm_cap, req_cost, token_delta, mode],
                )
                allowed = int(res[0]) == 1
                return allowed, int(res[1]), int(res[2]), float(res[3]) / 1000.0, False
            except Exception:
                if fail_open:
                    return True, rpm_cap, tpm_cap, 0.0, True
                return False, 0, 0, 1.0, True

        # Exact in-process parity with token_bucket.lua protected by asyncio.Lock
        rpm_rate = rpm_cap / 60_000.0
        tpm_rate = tpm_cap / 60_000.0
        async with self._lock:
            now_mono_ms = time.monotonic() * 1000.0
            state = self._local.get(bucket_id)
            if state is None:
                rpm_tok = float(rpm_cap)
                tpm_tok = float(tpm_cap)
            else:
                elapsed = max(0.0, now_mono_ms - state.last_ms)
                rpm_tok = min(float(rpm_cap), state.rpm_tokens + elapsed * rpm_rate)
                tpm_tok = min(float(tpm_cap), state.tpm_tokens + elapsed * tpm_rate)

            if mode == "reconcile":
                tpm_tok = min(float(tpm_cap), max(0.0, tpm_tok - token_delta))
                self._local[bucket_id] = _LocalBucket(
                    rpm_tokens=rpm_tok, tpm_tokens=tpm_tok, last_ms=now_mono_ms
                )
                return True, int(math.floor(rpm_tok)), int(math.floor(tpm_tok)), 0.0, False

            if rpm_tok >= req_cost and tpm_tok >= token_delta:
                rpm_tok -= req_cost
                tpm_tok -= token_delta
                self._local[bucket_id] = _LocalBucket(
                    rpm_tokens=rpm_tok, tpm_tokens=tpm_tok, last_ms=now_mono_ms
                )
                return True, int(math.floor(rpm_tok)), int(math.floor(tpm_tok)), 0.0, False

            wait_rpm = ((req_cost - rpm_tok) / rpm_rate) if (rpm_tok < req_cost and rpm_rate > 0) else 0.0
            wait_tpm = ((token_delta - tpm_tok) / tpm_rate) if (tpm_tok < token_delta and tpm_rate > 0) else 0.0
            retry_s = max(wait_rpm, wait_tpm, 100.0) / 1000.0
            return (
                False,
                int(math.floor(max(0.0, rpm_tok))),
                int(math.floor(max(0.0, tpm_tok))),
                retry_s,
                False,
            )

    async def check_and_consume(
        self,
        *,
        tenant_id: str,
        key_id: str,
        estimated_tokens: int,
        policy: LimitsPolicy,
    ) -> RateLimitDecision:
        """Atomically consume 1 request + estimated input tokens for key & tenant."""
        tok = max(1, estimated_tokens)
        key_ok, k_rpm_rem, k_tpm_rem, k_retry, k_deg = await self._eval_bucket(
            bucket_id=f"key:{key_id}",
            rpm_cap=policy.key_rpm,
            tpm_cap=policy.key_tpm,
            req_cost=1,
            token_delta=tok,
            mode="consume",
            fail_open=policy.fail_open_rate_limit,
        )
        if not key_ok:
            return RateLimitDecision(
                allowed=False,
                rpm_limit=policy.key_rpm,
                rpm_remaining=k_rpm_rem,
                tpm_limit=policy.key_tpm,
                tpm_remaining=k_tpm_rem,
                retry_after_s=k_retry,
                degraded=k_deg,
                scope="key",
            )

        t_ok, t_rpm_rem, t_tpm_rem, t_retry, t_deg = await self._eval_bucket(
            bucket_id=f"tenant:{tenant_id}",
            rpm_cap=policy.rpm,
            tpm_cap=policy.tpm,
            req_cost=1,
            token_delta=tok,
            mode="consume",
            fail_open=policy.fail_open_rate_limit,
        )
        if not t_ok:
            # Refund key token consumption if tenant cap rejected the request
            await self._eval_bucket(
                bucket_id=f"key:{key_id}",
                rpm_cap=policy.key_rpm,
                tpm_cap=policy.key_tpm,
                req_cost=0,
                token_delta=-tok,
                mode="reconcile",
                fail_open=True,
            )
            return RateLimitDecision(
                allowed=False,
                rpm_limit=policy.rpm,
                rpm_remaining=t_rpm_rem,
                tpm_limit=policy.tpm,
                tpm_remaining=t_tpm_rem,
                retry_after_s=t_retry,
                degraded=t_deg,
                scope="tenant",
            )

        return RateLimitDecision(
            allowed=True,
            rpm_limit=min(policy.key_rpm, policy.rpm),
            rpm_remaining=min(k_rpm_rem, t_rpm_rem),
            tpm_limit=min(policy.key_tpm, policy.tpm),
            tpm_remaining=min(k_tpm_rem, t_tpm_rem),
            degraded=k_deg or t_deg,
            scope="ok",
        )

    async def reconcile_tokens(
        self,
        *,
        tenant_id: str,
        key_id: str,
        estimated_tokens: int,
        actual_tokens: int,
        policy: LimitsPolicy,
    ) -> None:
        """Reconcile TPM bucket after actual response token count is known."""
        delta = actual_tokens - estimated_tokens
        if delta == 0:
            return
        await self._eval_bucket(
            bucket_id=f"key:{key_id}",
            rpm_cap=policy.key_rpm,
            tpm_cap=policy.key_tpm,
            req_cost=0,
            token_delta=delta,
            mode="reconcile",
            fail_open=True,
        )
        await self._eval_bucket(
            bucket_id=f"tenant:{tenant_id}",
            rpm_cap=policy.rpm,
            tpm_cap=policy.tpm,
            req_cost=0,
            token_delta=delta,
            mode="reconcile",
            fail_open=True,
        )
