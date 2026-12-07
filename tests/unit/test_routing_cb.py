"""Tests for routing strategies, fallback chain & circuit breaker state machine."""

from __future__ import annotations

import time
from datetime import date
from pathlib import Path

from sentinel.accounting.prices import PriceBook
from sentinel.db.store import ControlPlaneStore
from sentinel.routing import CircuitBreaker, CircuitBreakerRegistry, Router
from sentinel.schemas import RouteTarget, RoutingPolicy


def test_circuit_breaker_lifecycle() -> None:
    cb = CircuitBreaker(
        "prov-a",
        consecutive_failures_to_open=3,
        recovery_timeout_s=0.08,
        half_open_successes_to_close=2,
    )
    assert cb.state == "closed" and cb.allow_request()
    cb.record_failure()
    cb.record_failure()
    assert cb.state == "closed"
    cb.record_failure()
    assert cb.state == "open"
    assert not cb.allow_request()
    assert cb.trips_total == 1

    time.sleep(0.09)
    assert cb.state == "half_open"
    assert cb.allow_request() is True
    assert cb.allow_request() is False  # Only 1 concurrent probe allowed in half_open
    cb.record_failure()
    assert cb.state == "open" and cb.trips_total == 2

    time.sleep(0.09)
    assert cb.allow_request() is True
    cb.record_success(12.0)
    assert cb.state == "half_open"
    assert cb.allow_request() is True
    cb.record_success(10.0)
    assert cb.state == "closed"
    snap = cb.snapshot()
    assert snap.health_score > 0.0 and snap.ewma_latency_ms > 0.0


def test_router_strategies_and_open_circuit_skip(tmp_path: Path) -> None:
    store = ControlPlaneStore(f"sqlite:///{tmp_path / 'r.db'}")
    store.init_schema()
    pb = PriceBook(store)
    pb.upsert(provider="cheap", model="m1", input_per_mtok=0.05, output_per_mtok=0.10, effective_from=date(2026, 1, 1))
    pb.upsert(provider="pricey", model="m2", input_per_mtok=5.00, output_per_mtok=15.00, effective_from=date(2026, 1, 1))

    cbs = CircuitBreakerRegistry()
    cbs.get("cheap").ewma_latency_ms = 90.0
    cbs.get("pricey").ewma_latency_ms = 12.0

    router = Router(breakers=cbs, price_book=pb, available_providers={"cheap", "pricey"})
    targets = [
        RouteTarget(provider="pricey", model="m2", priority=1, weight=0.5),
        RouteTarget(provider="cheap", model="m1", priority=2, weight=0.5),
    ]

    p_stat = router.plan(alias="a", policy=RoutingPolicy(strategy="static_priority", aliases={"a": targets}), unit_id="u1")
    assert p_stat.targets[0].provider == "pricey"

    p_cost = router.plan(alias="a", policy=RoutingPolicy(strategy="cost", aliases={"a": targets}), unit_id="u1")
    assert p_cost.targets[0].provider == "cheap"

    p_lat = router.plan(alias="a", policy=RoutingPolicy(strategy="latency_ewma", aliases={"a": targets}), unit_id="u1")
    assert p_lat.targets[0].provider == "pricey"

    # Sticky user must deterministically map the same user to the same primary target
    st_pol = RoutingPolicy(strategy="sticky_user", aliases={"a": targets})
    picks = {router.plan(alias="a", policy=st_pol, unit_id="user-42").targets[0].provider for _ in range(10)}
    assert len(picks) == 1

    # Trip pricey circuit -> static_priority skips straight to cheap
    for _ in range(3):
        cbs.get("pricey").record_failure()
    p_skip = router.plan(alias="a", policy=RoutingPolicy(strategy="static_priority", aliases={"a": targets}), unit_id="u1")
    assert p_skip.targets[0].provider == "cheap"
    assert "pricey" in p_skip.skipped_open_circuits
    store.close()
