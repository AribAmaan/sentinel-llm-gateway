"""Precise USD cost calculation, worst-case estimation, and provider reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

_ONE_MILLION = Decimal("1000000")
_QUANT = Decimal("0.00000001")


@dataclass(slots=True)
class CostBreakdown:
    input_cost_usd: Decimal
    output_cost_usd: Decimal
    total_cost_usd: Decimal
    saved_usd: Decimal
    estimated: bool


def compute_cost_usd(
    *,
    tokens_in: int,
    tokens_out: int,
    input_per_mtok: Decimal,
    output_per_mtok: Decimal,
    cache_hit: bool = False,
    estimated: bool = False,
) -> CostBreakdown:
    """Compute exact Decimal USD cost (and `saved_usd` on cache hits where billed cost = 0)."""
    in_cost = (Decimal(max(0, tokens_in)) * input_per_mtok / _ONE_MILLION).quantize(
        _QUANT, rounding=ROUND_HALF_UP
    )
    out_cost = (Decimal(max(0, tokens_out)) * output_per_mtok / _ONE_MILLION).quantize(
        _QUANT, rounding=ROUND_HALF_UP
    )
    would_be = (in_cost + out_cost).quantize(_QUANT, rounding=ROUND_HALF_UP)
    if cache_hit:
        return CostBreakdown(
            input_cost_usd=Decimal("0"),
            output_cost_usd=Decimal("0"),
            total_cost_usd=Decimal("0"),
            saved_usd=would_be,
            estimated=estimated,
        )
    return CostBreakdown(
        input_cost_usd=in_cost,
        output_cost_usd=out_cost,
        total_cost_usd=would_be,
        saved_usd=Decimal("0"),
        estimated=estimated,
    )


@dataclass(slots=True)
class ReconciliationResult:
    matched_requests: int
    gateway_total_usd: float
    provider_total_usd: float
    abs_diff_usd: float
    rel_error_pct: float
    accuracy_pct: float
    estimated_requests: int


def reconcile_provider_usage(
    gateway_records: list[dict[str, Any]],
    provider_records: list[dict[str, Any]],
) -> ReconciliationResult:
    """Reconcile gateway-computed cost against provider billing/usage export (Section 8.3)."""
    by_id = {str(r["request_id"]): r for r in provider_records}
    gw_sum = Decimal("0")
    pr_sum = Decimal("0")
    matched = 0
    estimated = 0
    for rec in gateway_records:
        rid = str(rec["request_id"])
        prec = by_id.get(rid)
        if prec is None:
            continue
        matched += 1
        if rec.get("usage_estimated"):
            estimated += 1
        gw_sum += Decimal(str(rec["cost_usd"]))
        pr_sum += Decimal(str(prec["cost_usd"]))
    abs_diff = abs(gw_sum - pr_sum)
    if pr_sum == 0:
        rel_err = 0.0 if gw_sum == 0 else 100.0
    else:
        rel_err = float((abs_diff / pr_sum) * Decimal("100"))
    acc = max(0.0, 100.0 - rel_err)
    return ReconciliationResult(
        matched_requests=matched,
        gateway_total_usd=float(gw_sum),
        provider_total_usd=float(pr_sum),
        abs_diff_usd=float(abs_diff),
        rel_error_pct=round(rel_err, 6),
        accuracy_pct=round(acc, 6),
        estimated_requests=estimated,
    )
