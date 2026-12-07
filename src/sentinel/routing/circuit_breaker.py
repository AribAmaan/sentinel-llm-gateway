"""Rolling-window circuit breaker (closed -> open -> half_open) and provider health score."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass
from typing import Literal

CircuitState = Literal["closed", "open", "half_open"]

STATE_TO_NUM: dict[CircuitState, int] = {"closed": 0, "half_open": 1, "open": 2}


@dataclass(slots=True)
class BreakerSnapshot:
    provider: str
    state: CircuitState
    error_rate: float
    window_samples: int
    health_score: float
    ewma_latency_ms: float
    trips_total: int


class CircuitBreaker:
    """Rolling-window circuit breaker with half-open probe & EWMA latency tracker."""

    def __init__(
        self,
        provider: str,
        *,
        window_seconds: float = 30.0,
        min_samples: int = 4,
        error_rate_threshold: float = 0.50,
        consecutive_failures_to_open: int = 3,
        recovery_timeout_s: float = 10.0,
        half_open_successes_to_close: int = 2,
        ewma_alpha: float = 0.25,
    ) -> None:
        self.provider = provider
        self.window_seconds = window_seconds
        self.min_samples = min_samples
        self.error_rate_threshold = error_rate_threshold
        self.consecutive_failures_to_open = consecutive_failures_to_open
        self.recovery_timeout_s = recovery_timeout_s
        self.half_open_successes_to_close = half_open_successes_to_close
        self.ewma_alpha = ewma_alpha

        self._state: CircuitState = "closed"
        self._opened_at: float = 0.0
        self._events: deque[tuple[float, bool]] = deque()  # (monotonic_ts, is_success)
        self._consecutive_failures: int = 0
        self._half_open_successes: int = 0
        self._half_open_probe_in_flight: bool = False
        self.ewma_latency_ms: float = 20.0
        self.trips_total: int = 0

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._events and self._events[0][0] < cutoff:
            self._events.popleft()

    @property
    def state(self) -> CircuitState:
        now = time.monotonic()
        if self._state == "open" and (now - self._opened_at) >= self.recovery_timeout_s:
            self._state = "half_open"
            self._half_open_successes = 0
            self._half_open_probe_in_flight = False
        return self._state

    def allow_request(self) -> bool:
        st = self.state
        if st == "closed":
            return True
        if st == "open":
            return False
        # half_open: allow a single probe at a time
        if not self._half_open_probe_in_flight:
            self._half_open_probe_in_flight = True
            return True
        return False

    def record_success(self, latency_ms: float) -> CircuitState:
        now = time.monotonic()
        self._prune(now)
        self._events.append((now, True))
        self._consecutive_failures = 0
        self.ewma_latency_ms = (
            self.ewma_alpha * max(0.1, latency_ms) + (1.0 - self.ewma_alpha) * self.ewma_latency_ms
        )
        if self._state == "half_open":
            self._half_open_probe_in_flight = False
            self._half_open_successes += 1
            if self._half_open_successes >= self.half_open_successes_to_close:
                self._state = "closed"
                self._half_open_successes = 0
        return self._state

    def record_failure(self) -> CircuitState:
        now = time.monotonic()
        self._prune(now)
        self._events.append((now, False))
        self._consecutive_failures += 1

        if self._state == "half_open":
            self._half_open_probe_in_flight = False
            self._trip(now)
            return self._state

        if self._consecutive_failures >= self.consecutive_failures_to_open:
            self._trip(now)
            return self._state

        if len(self._events) >= self.min_samples:
            err_rate = self._error_rate_unlocked()
            if err_rate >= self.error_rate_threshold:
                self._trip(now)
        return self._state

    def _trip(self, now: float) -> None:
        if self._state != "open":
            self.trips_total += 1
        self._state = "open"
        self._opened_at = now
        self._half_open_successes = 0

    def _error_rate_unlocked(self) -> float:
        if not self._events:
            return 0.0
        errs = sum(1 for _, ok in self._events if not ok)
        return errs / float(len(self._events))

    def snapshot(self) -> BreakerSnapshot:
        now = time.monotonic()
        self._prune(now)
        st = self.state
        er = self._error_rate_unlocked()
        if st == "open":
            score = 0.0
        elif st == "half_open":
            score = 0.25 * (1.0 - er)
        else:
            score = max(0.05, 1.0 - er)
        return BreakerSnapshot(
            provider=self.provider,
            state=st,
            error_rate=round(er, 4),
            window_samples=len(self._events),
            health_score=round(score, 4),
            ewma_latency_ms=round(self.ewma_latency_ms, 2),
            trips_total=self.trips_total,
        )

    def reset(self) -> None:
        self._state = "closed"
        self._events.clear()
        self._consecutive_failures = 0
        self._half_open_successes = 0
        self._half_open_probe_in_flight = False


class CircuitBreakerRegistry:
    """Manages per-provider circuit breakers."""

    def __init__(self, *, recovery_timeout_s: float = 10.0) -> None:
        self.recovery_timeout_s = recovery_timeout_s
        self._breakers: dict[str, CircuitBreaker] = {}

    def get(self, provider: str) -> CircuitBreaker:
        cb = self._breakers.get(provider)
        if cb is None:
            cb = CircuitBreaker(provider, recovery_timeout_s=self.recovery_timeout_s)
            self._breakers[provider] = cb
        return cb

    def all_snapshots(self) -> list[BreakerSnapshot]:
        return [cb.snapshot() for cb in self._breakers.values()]

    def reset_all(self) -> None:
        for cb in self._breakers.values():
            cb.reset()
