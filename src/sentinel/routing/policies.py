"""Pure in-memory router: alias map, strategies, A/B assignment, fallback & hedged requests."""

from __future__ import annotations

import hashlib
import random
import struct
from dataclasses import dataclass, field

from sentinel.accounting.prices import PriceBook
from sentinel.db.models import ExperimentRow
from sentinel.routing.circuit_breaker import CircuitBreakerRegistry
from sentinel.routing.experiments import assign_variant
from sentinel.schemas import ExperimentVariant, RouteTarget, RoutingPolicy


@dataclass(slots=True)
class RoutePlan:
    alias: str
    targets: list[RouteTarget]
    experiment_id: str | None = None
    variant: str | None = None
    skipped_open_circuits: list[str] = field(default_factory=list)


class Router:
    """Resolves a requested alias into an ordered list of healthy fallback targets."""

    def __init__(
        self,
        *,
        breakers: CircuitBreakerRegistry,
        price_book: PriceBook,
        available_providers: set[str],
    ) -> None:
        self.breakers = breakers
        self.price_book = price_book
        self.available_providers = available_providers

    def _filter_available(self, candidates: list[RouteTarget]) -> list[RouteTarget]:
        return [t for t in candidates if t.provider in self.available_providers]

    def _order_by_strategy(
        self,
        targets: list[RouteTarget],
        policy: RoutingPolicy,
        unit_id: str,
    ) -> list[RouteTarget]:
        if len(targets) <= 1:
            return list(targets)
        strat = policy.strategy
        if strat == "static_priority":
            return sorted(targets, key=lambda t: t.priority)
        if strat == "cost":
            def _cost_key(t: RouteTarget) -> float:
                pin, pout = self.price_book.get_rates(t.provider, t.model)
                return float(pin + pout * 2)  # output-weighted rank

            return sorted(targets, key=_cost_key)
        if strat == "latency_ewma":
            return sorted(targets, key=lambda t: self.breakers.get(t.provider).ewma_latency_ms)
        if strat == "sticky_user":
            digest = hashlib.sha256(f"sticky:{unit_id}".encode()).digest()
            u = struct.unpack(">Q", digest[:8])[0] / float(1 << 64)
            total_w = sum(t.weight for t in targets)
            pick_idx = 0
            acc = 0.0
            for idx, t in enumerate(targets):
                acc += t.weight
                if u * total_w < acc:
                    pick_idx = idx
                    break
            primary = targets[pick_idx]
            rest = [t for i, t in enumerate(targets) if i != pick_idx]
            return [primary] + sorted(rest, key=lambda t: t.priority)
        # weighted random without replacement
        remaining = list(targets)
        ordered: list[RouteTarget] = []
        while remaining:
            weights = [t.weight for t in remaining]
            chosen = random.choices(remaining, weights=weights, k=1)[0]
            ordered.append(chosen)
            remaining.remove(chosen)
        return ordered

    def plan(
        self,
        *,
        alias: str,
        policy: RoutingPolicy,
        unit_id: str,
        experiment: ExperimentRow | None = None,
    ) -> RoutePlan:
        """Compute ordered execution chain respecting A/B experiments & open circuit breakers."""
        raw_targets = list(policy.aliases.get(alias, []))
        # Allow explicit `provider/model` targeting if registered and no alias exists
        if not raw_targets and "/" in alias:
            prov, mdl = alias.split("/", 1)
            if prov in self.available_providers:
                raw_targets = [RouteTarget(provider=prov, model=mdl, priority=1, weight=1.0)]
        # Also allow direct mock fallback if alias is a known OpenAI model name during SDK smoke
        if not raw_targets and "mock-primary" in self.available_providers:
            raw_targets = [
                RouteTarget(provider="mock-primary", model=alias, priority=1, weight=1.0),
            ]
            if "mock-fallback" in self.available_providers:
                raw_targets.append(
                    RouteTarget(provider="mock-fallback", model=alias, priority=2, weight=1.0)
                )

        available = self._filter_available(raw_targets)
        exp_id: str | None = None
        variant_name: str | None = None

        if experiment is not None and experiment.status == "active":
            variants = [ExperimentVariant.model_validate(v) for v in experiment.variants]
            picked = assign_variant(experiment.id, unit_id, variants)
            exp_id = experiment.id
            variant_name = picked.name
            exp_target = RouteTarget(
                provider=picked.provider, model=picked.model, priority=1, weight=picked.weight
            )
            if exp_target.provider in self.available_providers:
                rest = [
                    t
                    for t in available
                    if not (t.provider == exp_target.provider and t.model == exp_target.model)
                ]
                ordered = [exp_target] + self._order_by_strategy(rest, policy, unit_id)
            else:
                ordered = self._order_by_strategy(available, policy, unit_id)
        else:
            ordered = self._order_by_strategy(available, policy, unit_id)

        healthy: list[RouteTarget] = []
        skipped: list[str] = []
        for t in ordered:
            cb = self.breakers.get(t.provider)
            if cb.allow_request():
                healthy.append(t)
            else:
                skipped.append(t.provider)

        # If every circuit is open, keep first candidate for graceful fail-fast / probe
        final_targets = healthy if healthy else ordered[:1]
        if not policy.fallback_enabled and final_targets:
            final_targets = final_targets[:1]

        return RoutePlan(
            alias=alias,
            targets=final_targets,
            experiment_id=exp_id,
            variant=variant_name,
            skipped_open_circuits=skipped,
        )
