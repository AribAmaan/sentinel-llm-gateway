"""Tests for effective-dated pricing, cost reconciliation, event privacy & buffer drops."""

from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from sentinel.accounting import PriceBook, compute_cost_usd, reconcile_provider_usage
from sentinel.db.store import ControlPlaneStore
from sentinel.events import BoundedEventBuffer, RequestEventV1


def test_effective_dated_prices_and_cache_savings(tmp_path: Path) -> None:
    store = ControlPlaneStore(f"sqlite:///{tmp_path / 'p.db'}")
    store.init_schema()
    pb = PriceBook(store)
    pb.upsert(provider="openai", model="gpt-test", input_per_mtok=1.0, output_per_mtok=2.0, effective_from=date(2026, 1, 1))
    pb.upsert(provider="openai", model="gpt-test", input_per_mtok=0.5, output_per_mtok=1.0, effective_from=date(2026, 6, 1))

    assert pb.get_rates("openai", "gpt-test", as_of=date(2026, 3, 15)) == (Decimal("1.000000"), Decimal("2.000000"))
    assert pb.get_rates("openai", "gpt-test", as_of=date(2026, 8, 1)) == (Decimal("0.500000"), Decimal("1.000000"))

    miss_cost = compute_cost_usd(
        tokens_in=1000, tokens_out=500, input_per_mtok=Decimal("1.0"), output_per_mtok=Decimal("2.0")
    )
    assert miss_cost.total_cost_usd == Decimal("0.00200000") and miss_cost.saved_usd == Decimal("0")

    hit_cost = compute_cost_usd(
        tokens_in=1000, tokens_out=500, input_per_mtok=Decimal("1.0"), output_per_mtok=Decimal("2.0"), cache_hit=True
    )
    assert hit_cost.total_cost_usd == Decimal("0") and hit_cost.saved_usd == Decimal("0.00200000")

    rec = reconcile_provider_usage(
        [{"request_id": "1", "cost_usd": 0.0020}, {"request_id": "2", "cost_usd": 0.0030}],
        [{"request_id": "1", "cost_usd": 0.0020}, {"request_id": "2", "cost_usd": 0.0030}],
    )
    assert rec.accuracy_pct == 100.0 and rec.matched_requests == 2
    store.close()


def test_event_schema_forbids_raw_prompt_and_pii_values() -> None:
    with pytest.raises(ValidationError):
        RequestEventV1(
            request_id="r1",
            tenant_id="t1",
            key_id="k1",
            alias="fast",
            prompt="secret raw prompt",  # type: ignore[call-arg]
        )
    with pytest.raises(ValidationError):
        RequestEventV1(
            request_id="r1",
            tenant_id="t1",
            key_id="k1",
            alias="fast",
            pii_counts={"+919876543210": 1},
        )


def test_bounded_event_buffer_drops_without_blocking() -> None:
    buf = BoundedEventBuffer(max_size=3)
    for i in range(5):
        ev = RequestEventV1(request_id=f"r{i}", tenant_id="t1", key_id="k1", alias="fast")
        ok = buf.push_nowait(ev)
        assert ok is (i < 3)
    assert buf.enqueued_total == 3 and buf.dropped_total == 2
    assert len(buf.pop_batch(10)) == 3
