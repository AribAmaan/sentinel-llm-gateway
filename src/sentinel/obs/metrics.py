"""Prometheus metrics registry for Sentinel (incl. in-flight gauge for K8s HPA)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

_LATENCY_BUCKETS = (0.25, 0.5, 1, 2, 5, 10, 20, 40, 80, 150, 300, 600, 1200, 3000, 10000)
_OVERHEAD_BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 25, 50, 100, 250)


@dataclass
class _TotalsTracker:
    """Fast exact totals snapshot used to cross-check Spark aggregates (Section 10.2)."""

    requests: int = 0
    ok_requests: int = 0
    error_requests: int = 0
    cache_hits_exact: int = 0
    cache_hits_semantic: int = 0
    cost_usd: float = 0.0
    saved_usd: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    guard_blocked: int = 0
    fallbacks: int = 0
    by_tenant: dict[str, int] = field(default_factory=dict)


class SentinelMetrics:
    """Isolated Prometheus CollectorRegistry so app instances & tests stay cleanly scoped."""

    def __init__(self, registry: CollectorRegistry | None = None) -> None:
        self.registry = registry or CollectorRegistry()
        self.totals = _TotalsTracker()

        self.requests_total = Counter(
            "sentinel_requests_total",
            "Total gateway requests processed",
            ["tenant", "alias", "provider", "status", "cache_status"],
            registry=self.registry,
        )
        self.request_duration_ms = Histogram(
            "sentinel_request_duration_ms",
            "End-to-end request latency in milliseconds",
            ["provider", "cache_status", "stream"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        self.overhead_ms = Histogram(
            "sentinel_overhead_ms",
            "Gateway added overhead in milliseconds per lifecycle stage",
            ["stage"],
            buckets=_OVERHEAD_BUCKETS,
            registry=self.registry,
        )
        self.ttft_ms = Histogram(
            "sentinel_ttft_ms",
            "Time-to-first-token in milliseconds",
            ["provider", "cache_status"],
            buckets=_LATENCY_BUCKETS,
            registry=self.registry,
        )
        # Key metric for Section 11.3 custom-metric Kubernetes HPA
        self.inflight_requests = Gauge(
            "sentinel_inflight_requests",
            "Current number of in-flight HTTP/SSE requests handled by this pod",
            registry=self.registry,
        )
        self.tokens_total = Counter(
            "sentinel_tokens_total",
            "Total prompt and completion tokens processed",
            ["tenant", "provider", "direction", "estimated"],
            registry=self.registry,
        )
        self.cost_usd_total = Counter(
            "sentinel_cost_usd_total",
            "Cumulative billed USD cost computed by gateway",
            ["tenant", "provider", "model"],
            registry=self.registry,
        )
        self.cache_saved_usd_total = Counter(
            "sentinel_cache_saved_usd_total",
            "Cumulative USD saved by exact and guarded semantic cache hits",
            ["tenant", "alias"],
            registry=self.registry,
        )
        self.cache_events_total = Counter(
            "sentinel_cache_events_total",
            "Cache lookup outcomes",
            ["tenant", "alias", "status"],
            registry=self.registry,
        )
        self.cache_guard_rejects_total = Counter(
            "sentinel_cache_guard_rejects_total",
            "Semantic cache candidates rejected by numeric/date/negation/entity guards",
            ["guard"],
            registry=self.registry,
        )
        self.guard_flags_total = Counter(
            "sentinel_guard_flags_total",
            "Input and output guardrail flags raised",
            ["tenant", "flag", "blocked"],
            registry=self.registry,
        )
        self.circuit_breaker_state = Gauge(
            "sentinel_circuit_breaker_state",
            "Circuit breaker state (0=closed, 1=half_open, 2=open)",
            ["provider"],
            registry=self.registry,
        )
        self.fallbacks_total = Counter(
            "sentinel_fallbacks_total",
            "Upstream fallback hops triggered",
            ["alias", "from_provider", "to_provider"],
            registry=self.registry,
        )
        self.upstream_cancellations_total = Counter(
            "sentinel_upstream_cancellations_total",
            "Upstream streams cancelled due to client disconnect",
            ["provider"],
            registry=self.registry,
        )
        self.budget_soft_alerts_total = Counter(
            "sentinel_budget_soft_alerts_total",
            "Soft budget threshold (default 80%) alerts emitted",
            ["tenant"],
            registry=self.registry,
        )
        self.events_emitted_total = Counter(
            "sentinel_events_emitted_total",
            "Total Kafka/spool telemetry events enqueued",
            registry=self.registry,
        )
        self.events_dropped_total = Counter(
            "sentinel_events_dropped_total",
            "Total telemetry events dropped due to bounded buffer or broker outage",
            registry=self.registry,
        )

    def record_request_summary(
        self,
        *,
        tenant: str,
        alias: str,
        provider: str,
        model: str,
        status: str,
        cache_status: str,
        stream: bool,
        latency_ms: float,
        ttft_ms: float,
        overhead_ms: float,
        tokens_in: int,
        tokens_out: int,
        estimated: bool,
        cost_usd: float,
        saved_usd: float,
        guard_flags: list[str],
        fallback_count: int,
        stage_ms: dict[str, float],
    ) -> None:
        self.requests_total.labels(
            tenant=tenant,
            alias=alias,
            provider=provider or "none",
            status=status,
            cache_status=cache_status,
        ).inc()
        self.request_duration_ms.labels(
            provider=provider or "none",
            cache_status=cache_status,
            stream=str(stream).lower(),
        ).observe(max(0.0, latency_ms))
        self.ttft_ms.labels(
            provider=provider or "none",
            cache_status=cache_status,
        ).observe(max(0.0, ttft_ms))
        self.overhead_ms.labels(stage="total").observe(max(0.0, overhead_ms))
        for stage, val in stage_ms.items():
            self.overhead_ms.labels(stage=stage).observe(max(0.0, val))

        self.cache_events_total.labels(tenant=tenant, alias=alias, status=cache_status).inc()
        if tokens_in > 0:
            self.tokens_total.labels(
                tenant=tenant,
                provider=provider or "none",
                direction="in",
                estimated=str(estimated).lower(),
            ).inc(tokens_in)
        if tokens_out > 0:
            self.tokens_total.labels(
                tenant=tenant,
                provider=provider or "none",
                direction="out",
                estimated=str(estimated).lower(),
            ).inc(tokens_out)
        if cost_usd > 0:
            self.cost_usd_total.labels(
                tenant=tenant, provider=provider or "none", model=model or "none"
            ).inc(cost_usd)
        if saved_usd > 0:
            self.cache_saved_usd_total.labels(tenant=tenant, alias=alias).inc(saved_usd)

        blocked_str = str(status == "guard_blocked").lower()
        for flag in guard_flags:
            self.guard_flags_total.labels(tenant=tenant, flag=flag, blocked=blocked_str).inc()

        # Mirror in fast exact totals tracker for reconciliation
        t = self.totals
        t.requests += 1
        if status == "ok":
            t.ok_requests += 1
        else:
            t.error_requests += 1
        if status == "guard_blocked":
            t.guard_blocked += 1
        if cache_status == "hit_exact":
            t.cache_hits_exact += 1
        elif cache_status == "hit_semantic":
            t.cache_hits_semantic += 1
        t.cost_usd += cost_usd
        t.saved_usd += saved_usd
        t.tokens_in += tokens_in
        t.tokens_out += tokens_out
        t.fallbacks += fallback_count
        t.by_tenant[tenant] = t.by_tenant.get(tenant, 0) + 1

    def render_prometheus(self) -> tuple[bytes, str]:
        return generate_latest(self.registry), CONTENT_TYPE_LATEST

    def totals_snapshot(self) -> dict[str, Any]:
        t = self.totals
        return {
            "requests": t.requests,
            "ok_requests": t.ok_requests,
            "error_requests": t.error_requests,
            "cache_hits_exact": t.cache_hits_exact,
            "cache_hits_semantic": t.cache_hits_semantic,
            "cache_hit_rate": round(
                (t.cache_hits_exact + t.cache_hits_semantic) / t.requests, 6
            )
            if t.requests
            else 0.0,
            "cost_usd": round(t.cost_usd, 8),
            "saved_usd": round(t.saved_usd, 8),
            "tokens_in": t.tokens_in,
            "tokens_out": t.tokens_out,
            "guard_blocked": t.guard_blocked,
            "fallbacks": t.fallbacks,
            "events_emitted": int(self.events_emitted_total._value.get()),
            "events_dropped": int(self.events_dropped_total._value.get()),
            "by_tenant": dict(t.by_tenant),
        }
