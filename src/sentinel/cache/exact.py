"""Exact canonical-hash cache with Redis + bounded in-memory LRU/TTL parity."""

from __future__ import annotations

import contextlib
import json
import time
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class CachedResponse:
    entry_id: str
    tenant_id: str
    alias: str
    scope_key: str
    exact_hash: str
    user_text: str
    content: str
    provider: str
    model: str
    model_version: str
    source_request_id: str
    prompt_tokens: int
    completion_tokens: int
    guard_result: str
    created_at: float
    expires_at: float

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str) -> CachedResponse:
        return cls(**json.loads(raw))


class ExactCache:
    """O(1) exact canonical hash cache (fail-open if Redis is unavailable)."""

    def __init__(
        self,
        *,
        redis_client: Any | None = None,
        max_entries: int = 10_000,
    ) -> None:
        self._redis = redis_client
        self.max_entries = max_entries
        self._mem: OrderedDict[str, CachedResponse] = OrderedDict()

    @staticmethod
    def _rkey(exact_hash: str) -> str:
        return f"sentinel:cache:exact:{exact_hash}"

    async def get(self, exact_hash: str, *, tenant_id: str) -> CachedResponse | None:
        now = time.time()
        if self._redis is not None:
            try:
                raw = await self._redis.get(self._rkey(exact_hash))
                if raw is not None:
                    entry = CachedResponse.from_json(raw.decode("utf-8") if isinstance(raw, bytes) else str(raw))
                    # Belt-and-suspenders tenant isolation verification
                    if entry.tenant_id == tenant_id and entry.expires_at > now:
                        return entry
            except Exception:
                # Fail open on cache error (Section 4.1)
                return None

        entry_mem = self._mem.get(exact_hash)
        if entry_mem is None:
            return None
        if entry_mem.expires_at <= now:
            self._mem.pop(exact_hash, None)
            return None
        if entry_mem.tenant_id != tenant_id:
            return None
        self._mem.move_to_end(exact_hash)
        return entry_mem

    async def put(self, entry: CachedResponse, *, ttl_seconds: int) -> None:
        if self._redis is not None:
            with contextlib.suppress(Exception):
                await self._redis.setex(self._rkey(entry.exact_hash), ttl_seconds, entry.to_json())
        self._mem[entry.exact_hash] = entry
        self._mem.move_to_end(entry.exact_hash)
        while len(self._mem) > self.max_entries:
            self._mem.popitem(last=False)

    async def purge(
        self,
        *,
        tenant_id: str | None = None,
        alias: str | None = None,
        entry_id: str | None = None,
    ) -> int:
        removed = 0
        to_del = []
        for h, entry in self._mem.items():
            if tenant_id and entry.tenant_id != tenant_id:
                continue
            if alias and entry.alias != alias:
                continue
            if entry_id and entry.entry_id != entry_id:
                continue
            to_del.append(h)
        for h in to_del:
            self._mem.pop(h, None)
            removed += 1
            if self._redis is not None:
                with contextlib.suppress(Exception):
                    await self._redis.delete(self._rkey(h))
        return removed

    def size(self) -> int:
        return len(self._mem)
