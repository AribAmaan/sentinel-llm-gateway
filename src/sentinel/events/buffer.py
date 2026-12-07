"""Non-blocking bounded event buffer — drops oldest/newest instead of stalling requests."""

from __future__ import annotations

from collections import deque

from sentinel.events.schema import RequestEventV1


class BoundedEventBuffer:
    """In-memory bounded FIFO queue with exact emitted & dropped accounting."""

    def __init__(self, max_size: int = 10_000) -> None:
        self.max_size = max(1, max_size)
        self._buf: deque[RequestEventV1] = deque()
        self.enqueued_total: int = 0
        self.dropped_total: int = 0

    def push_nowait(self, event: RequestEventV1) -> bool:
        """Append without waiting. Returns `False` and increments `dropped_total` when full."""
        if len(self._buf) >= self.max_size:
            self.dropped_total += 1
            return False
        self._buf.append(event)
        self.enqueued_total += 1
        return True

    def pop_batch(self, max_items: int = 128) -> list[RequestEventV1]:
        out: list[RequestEventV1] = []
        while self._buf and len(out) < max_items:
            out.append(self._buf.popleft())
        return out

    def __len__(self) -> int:
        return len(self._buf)
