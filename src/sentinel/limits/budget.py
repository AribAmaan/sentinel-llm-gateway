"""Atomic worst-case budget reservation & post-call reconciliation (Section 8.3).

Prevents concurrent requests from racing past a tenant's daily or monthly USD cap.
Defaults to fail-closed when Redis is unavailable (configurable per tenant).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from datetime import UTC, datetime
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any

from sentinel.schemas import LimitsPolicy

_LUA_PATH = Path(__file__).with_name("budget.lua")
BUDGET_LUA: str = _LUA_PATH.read_text(encoding="utf-8")
_MICRO = Decimal("1000000")


def usd_to_micro(amount_usd: Decimal | float) -> int:
    dec = Decimal(str(amount_usd))
    return max(0, int((dec * _MICRO).to_integral_value(rounding=ROUND_CEILING)))


def micro_to_usd(micro: int) -> float:
    return round(micro / 1_000_000.0, 6)


@dataclass(slots=True)
class BudgetDecision:
    allowed: bool
    reserved_usd: float
    spent_usd: float
    total_reserved_usd: float
    cap_usd: float
    remaining_usd: float
    soft_alert: bool = False
    period: str = "monthly"
    degraded: bool = False


@dataclass
class _LocalBudgetWindow:
    spent_micro: int = 0
    reserved_micro: int = 0
    reservations: dict[str, int] = field(default_factory=dict)


class BudgetManager:
    """Reserves worst-case USD before upstream call and reconciles to actual afterward."""

    def __init__(self, redis_client: Any | None = None) -> None:
        self._redis = redis_client
        self._script: Any | None = None
        if redis_client is not None:
            self._script = redis_client.register_script(BUDGET_LUA)
        self._lock = asyncio.Lock()
        self._local: dict[str, _LocalBudgetWindow] = {}

    def reset_local(self) -> None:
        self._local.clear()

    @staticmethod
    def _month_key(tenant_id: str) -> str:
        ym = datetime.now(UTC).strftime("%Y-%m")
        return f"sentinel:budget:{tenant_id}:m:{ym}"

    @staticmethod
    def _day_key(tenant_id: str) -> str:
        ymd = datetime.now(UTC).strftime("%Y-%m-%d")
        return f"sentinel:budget:{tenant_id}:d:{ymd}"

    async def _eval_window(
        self,
        *,
        window_key: str,
        mode: str,
        request_id: str,
        amount_micro: int,
        cap_micro: int,
        ttl_s: int,
        fail_open: bool,
    ) -> tuple[bool, int, int, int, bool]:
        if self._script is not None:
            try:
                res = await self._script(
                    keys=[f"{window_key}:spend", f"{window_key}:res"],
                    args=[mode, request_id, amount_micro, cap_micro, ttl_s],
                )
                return int(res[0]) == 1, int(res[1]), int(res[2]), int(res[3]), False
            except Exception:
                if fail_open:
                    return True, 0, 0, cap_micro, True
                return False, cap_micro, 0, 0, True

        async with self._lock:
            w = self._local.setdefault(window_key, _LocalBudgetWindow())
            if mode == "reserve":
                if w.spent_micro + w.reserved_micro + amount_micro > cap_micro:
                    rem = max(0, cap_micro - w.spent_micro - w.reserved_micro)
                    return False, w.spent_micro, w.reserved_micro, rem, False
                w.reserved_micro += amount_micro
                w.reservations[request_id] = amount_micro
                rem = max(0, cap_micro - w.spent_micro - w.reserved_micro)
                return True, w.spent_micro, w.reserved_micro, rem, False

            prev = w.reservations.pop(request_id, None)
            if prev is not None:
                w.reserved_micro = max(0, w.reserved_micro - prev)
            w.spent_micro += max(0, amount_micro)
            rem = max(0, cap_micro - w.spent_micro - w.reserved_micro)
            return True, w.spent_micro, w.reserved_micro, rem, False

    async def reserve(
        self,
        *,
        tenant_id: str,
        request_id: str,
        worst_case_usd: Decimal,
        policy: LimitsPolicy,
    ) -> BudgetDecision:
        """Atomically reserve worst-case cost across monthly (and optional daily) windows."""
        amount_micro = usd_to_micro(worst_case_usd)
        monthly_cap_micro = usd_to_micro(policy.monthly_budget_usd)

        # Monthly cap check
        m_ok, m_spent, m_res, m_rem, m_deg = await self._eval_window(
            window_key=self._month_key(tenant_id),
            mode="reserve",
            request_id=request_id,
            amount_micro=amount_micro,
            cap_micro=monthly_cap_micro,
            ttl_s=86400 * 35,
            fail_open=policy.fail_open_budget,
        )
        if not m_ok:
            return BudgetDecision(
                allowed=False,
                reserved_usd=0.0,
                spent_usd=micro_to_usd(m_spent),
                total_reserved_usd=micro_to_usd(m_res),
                cap_usd=policy.monthly_budget_usd,
                remaining_usd=micro_to_usd(m_rem),
                soft_alert=True,
                period="monthly",
                degraded=m_deg,
            )

        # Optional daily cap check
        if policy.daily_budget_usd is not None:
            daily_cap_micro = usd_to_micro(policy.daily_budget_usd)
            d_ok, d_spent, d_res, d_rem, d_deg = await self._eval_window(
                window_key=self._day_key(tenant_id),
                mode="reserve",
                request_id=request_id,
                amount_micro=amount_micro,
                cap_micro=daily_cap_micro,
                ttl_s=86400 * 2,
                fail_open=policy.fail_open_budget,
            )
            if not d_ok:
                # Release monthly reservation immediately
                await self._eval_window(
                    window_key=self._month_key(tenant_id),
                    mode="reconcile",
                    request_id=request_id,
                    amount_micro=0,
                    cap_micro=monthly_cap_micro,
                    ttl_s=86400 * 35,
                    fail_open=True,
                )
                return BudgetDecision(
                    allowed=False,
                    reserved_usd=0.0,
                    spent_usd=micro_to_usd(d_spent),
                    total_reserved_usd=micro_to_usd(d_res),
                    cap_usd=policy.daily_budget_usd,
                    remaining_usd=micro_to_usd(d_rem),
                    soft_alert=True,
                    period="daily",
                    degraded=d_deg,
                )

        utilization = (
            (m_spent + m_res) / float(monthly_cap_micro) if monthly_cap_micro > 0 else 1.0
        )
        return BudgetDecision(
            allowed=True,
            reserved_usd=micro_to_usd(amount_micro),
            spent_usd=micro_to_usd(m_spent),
            total_reserved_usd=micro_to_usd(m_res),
            cap_usd=policy.monthly_budget_usd,
            remaining_usd=micro_to_usd(m_rem),
            soft_alert=utilization >= policy.soft_alert_ratio,
            period="monthly",
            degraded=m_deg,
        )

    async def reconcile(
        self,
        *,
        tenant_id: str,
        request_id: str,
        actual_cost_usd: Decimal,
        policy: LimitsPolicy,
    ) -> float:
        """Release reservation and commit actual USD spent (idempotent per request_id)."""
        actual_micro = usd_to_micro(actual_cost_usd)
        monthly_cap_micro = usd_to_micro(policy.monthly_budget_usd)
        _, m_spent, _, _, _ = await self._eval_window(
            window_key=self._month_key(tenant_id),
            mode="reconcile",
            request_id=request_id,
            amount_micro=actual_micro,
            cap_micro=monthly_cap_micro,
            ttl_s=86400 * 35,
            fail_open=True,
        )
        if policy.daily_budget_usd is not None:
            await self._eval_window(
                window_key=self._day_key(tenant_id),
                mode="reconcile",
                request_id=request_id,
                amount_micro=actual_micro,
                cap_micro=usd_to_micro(policy.daily_budget_usd),
                ttl_s=86400 * 2,
                fail_open=True,
            )
        return micro_to_usd(m_spent)

    async def get_monthly_spend(self, tenant_id: str) -> tuple[float, float]:
        """Return `(spent_usd, reserved_usd)` for the current UTC month."""
        key = self._month_key(tenant_id)
        if self._redis is not None:
            try:
                vals = await self._redis.hmget(f"{key}:spend", "spent_micro", "reserved_micro")
                s = int(vals[0] or 0)
                r = int(vals[1] or 0)
                return micro_to_usd(s), micro_to_usd(r)
            except Exception:
                return 0.0, 0.0
        async with self._lock:
            w = self._local.get(key)
            if w is None:
                return 0.0, 0.0
            return micro_to_usd(w.spent_micro), micro_to_usd(w.reserved_micro)
