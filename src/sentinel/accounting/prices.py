"""Effective-dated model price lookup with short in-memory TTL cache."""

from __future__ import annotations

import time
from datetime import date
from decimal import Decimal

from sentinel.db.store import ControlPlaneStore

_FALLBACK_IN_PER_MTOK = Decimal("0.500000")
_FALLBACK_OUT_PER_MTOK = Decimal("1.500000")


class PriceBook:
    """Queries `model_prices` with effective-date resolution (never hardcoded per request)."""

    def __init__(self, store: ControlPlaneStore, *, cache_ttl_s: float = 60.0) -> None:
        self.store = store
        self.cache_ttl_s = cache_ttl_s
        self._cache: dict[tuple[str, str, date | None], tuple[Decimal, Decimal, float]] = {}

    def invalidate(self) -> None:
        self._cache.clear()

    def get_rates(
        self, provider: str, model: str, *, as_of: date | None = None
    ) -> tuple[Decimal, Decimal]:
        """Return `(input_per_mtok, output_per_mtok)` in USD."""
        key = (provider, model, as_of)
        now = time.monotonic()
        cached = self._cache.get(key)
        if cached is not None and cached[2] > now:
            return cached[0], cached[1]
        rates = self.store.get_effective_price(provider, model, as_of=as_of)
        if rates is None:
            rates = (_FALLBACK_IN_PER_MTOK, _FALLBACK_OUT_PER_MTOK)
        self._cache[key] = (rates[0], rates[1], now + self.cache_ttl_s)
        return rates

    def upsert(
        self,
        *,
        provider: str,
        model: str,
        input_per_mtok: float,
        output_per_mtok: float,
        effective_from: date,
    ) -> None:
        self.store.upsert_price(
            provider=provider,
            model=model,
            input_per_mtok=input_per_mtok,
            output_per_mtok=output_per_mtok,
            effective_from=effective_from,
        )
        self.invalidate()
