"""Guarded semantic cache orchestrator (exact hash -> embed -> ANN search -> scope -> guards)."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from numpy.typing import NDArray

from sentinel.cache.canonical import (
    CacheKeyBundle,
    build_cache_keys,
    check_cache_bypass,
)
from sentinel.cache.embeddings import Embedder, LocalMultilingualEmbedder
from sentinel.cache.exact import CachedResponse, ExactCache
from sentinel.cache.guards import check_semantic_guards
from sentinel.schemas import CachePolicy, ChatCompletionRequest, ChatMessage

CacheStatus = Literal["hit_exact", "hit_semantic", "miss", "bypass"]


@dataclass
class _SemanticBucket:
    """Strictly scoped vector store partitioned by `(tenant_id, scope_key)`."""

    entries: list[CachedResponse] = field(default_factory=list)
    vectors: list[NDArray[np.float32]] = field(default_factory=list)
    matrix: NDArray[np.float32] | None = None

    def append(self, entry: CachedResponse, vec: NDArray[np.float32], max_per_scope: int) -> None:
        self.entries.append(entry)
        self.vectors.append(vec)
        if len(self.entries) > max_per_scope:
            self.entries.pop(0)
            self.vectors.pop(0)
        self.matrix = np.vstack(self.vectors) if self.vectors else None

    def rebuild(self) -> None:
        self.matrix = np.vstack(self.vectors) if self.vectors else None


@dataclass(slots=True)
class CacheLookupResult:
    status: CacheStatus
    keys: CacheKeyBundle
    entry: CachedResponse | None = None
    similarity: float | None = None
    bypass_reason: str | None = None
    guard_rejects: list[str] = field(default_factory=list)
    embed_ms: float = 0.0
    query_vector: NDArray[np.float32] | None = None


class GuardedSemanticCache:
    """Two-tier tenant-isolated cache: exact hash + cosine ANN with accuracy guards."""

    def __init__(
        self,
        *,
        embedder: Embedder | None = None,
        redis_client: Any | None = None,
        max_entries: int = 10_000,
        max_per_scope: int = 2_000,
    ) -> None:
        self.embedder: Embedder = embedder or LocalMultilingualEmbedder()
        self.exact = ExactCache(redis_client=redis_client, max_entries=max_entries)
        self.max_entries = max_entries
        self.max_per_scope = max_per_scope
        # Partitioned strictly by scope_key (which starts with `tenant_id|alias|...`)
        self._buckets: dict[str, _SemanticBucket] = {}

    async def lookup(
        self,
        *,
        tenant_id: str,
        alias: str,
        req: ChatCompletionRequest,
        messages: list[ChatMessage],
        policy: CachePolicy,
        pii_detected: bool,
        bypass_header: bool = False,
    ) -> CacheLookupResult:
        """Fail-open lookup returning exact hit, guarded semantic hit, miss, or bypass."""
        keys = build_cache_keys(
            tenant_id=tenant_id,
            alias=alias,
            req=req,
            messages=messages,
            allow_cross_lingual=policy.allow_cross_lingual,
        )
        bypass = check_cache_bypass(
            req=req,
            messages=messages,
            policy=policy,
            pii_detected=pii_detected,
            bypass_header=bypass_header,
        )
        if bypass.bypass:
            return CacheLookupResult(
                status="bypass",
                keys=keys,
                bypass_reason=bypass.reason,
            )

        try:
            # 1. Exact canonical hash lookup
            exact_hit = await self.exact.get(keys.exact_hash, tenant_id=tenant_id)
            if exact_hit is not None:
                return CacheLookupResult(
                    status="hit_exact",
                    keys=keys,
                    entry=exact_hit,
                    similarity=1.0,
                )

            if not policy.semantic_enabled:
                return CacheLookupResult(status="miss", keys=keys)

            # 2. Compute query embedding
            t0 = time.perf_counter()
            qvec = self.embedder.embed(keys.last_user_text)
            embed_ms = (time.perf_counter() - t0) * 1000.0

            bucket = self._buckets.get(keys.scope_key)
            if bucket is None or bucket.matrix is None or len(bucket.entries) == 0:
                return CacheLookupResult(
                    status="miss", keys=keys, embed_ms=embed_ms, query_vector=qvec
                )

            # 3. Vectorized cosine similarity (all vectors are L2-normalized)
            sims = bucket.matrix @ qvec
            now = time.time()
            # Inspect top-8 candidates above threshold in descending similarity order
            order = np.argsort(sims)[::-1][:8]
            rejected_guards: list[str] = []
            for idx_np in order:
                idx = int(idx_np)
                sim = float(sims[idx])
                if sim < policy.similarity_threshold:
                    break
                cand = bucket.entries[idx]
                if cand.expires_at <= now:
                    continue
                if cand.tenant_id != tenant_id or cand.scope_key != keys.scope_key:
                    continue
                verdict = check_semantic_guards(keys.last_user_text, cand.user_text, policy)
                if verdict.passed:
                    return CacheLookupResult(
                        status="hit_semantic",
                        keys=keys,
                        entry=cand,
                        similarity=round(sim, 4),
                        embed_ms=embed_ms,
                        query_vector=qvec,
                    )
                rejected_guards.extend(verdict.failed_guards)

            return CacheLookupResult(
                status="miss",
                keys=keys,
                guard_rejects=list(dict.fromkeys(rejected_guards)),
                embed_ms=embed_ms,
                query_vector=qvec,
            )
        except Exception:
            # Section 4.1: cache always fails open
            return CacheLookupResult(status="bypass", keys=keys, bypass_reason="cache_error")

    async def store(
        self,
        *,
        tenant_id: str,
        alias: str,
        lookup: CacheLookupResult,
        policy: CachePolicy,
        content: str,
        provider: str,
        model: str,
        source_request_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        output_guard_passed: bool,
        model_version: str = "v1",
    ) -> CachedResponse | None:
        """Persist response if eligible and output guardrails passed (anti-cache-poisoning)."""
        if lookup.status == "bypass" or not policy.enabled or not output_guard_passed:
            return None
        if not content:
            return None

        now = time.time()
        entry = CachedResponse(
            entry_id=f"ce_{uuid.uuid4().hex[:14]}",
            tenant_id=tenant_id,
            alias=alias,
            scope_key=lookup.keys.scope_key,
            exact_hash=lookup.keys.exact_hash,
            user_text=lookup.keys.last_user_text,
            content=content,
            provider=provider,
            model=model,
            model_version=model_version,
            source_request_id=source_request_id,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            guard_result="passed",
            created_at=now,
            expires_at=now + policy.ttl_seconds,
        )
        try:
            await self.exact.put(entry, ttl_seconds=policy.ttl_seconds)
            if policy.semantic_enabled and lookup.keys.last_user_text:
                vec = (
                    lookup.query_vector
                    if lookup.query_vector is not None
                    else self.embedder.embed(lookup.keys.last_user_text)
                )
                bucket = self._buckets.setdefault(lookup.keys.scope_key, _SemanticBucket())
                bucket.append(entry, vec, max_per_scope=self.max_per_scope)
                self._enforce_global_cap()
            return entry
        except Exception:
            return None

    def _enforce_global_cap(self) -> None:
        total = sum(len(b.entries) for b in self._buckets.values())
        if total <= self.max_entries:
            return
        # Evict oldest entry from the largest bucket
        while total > self.max_entries and self._buckets:
            largest_key = max(self._buckets, key=lambda k: len(self._buckets[k].entries))
            b = self._buckets[largest_key]
            if b.entries:
                b.entries.pop(0)
                b.vectors.pop(0)
                b.rebuild()
                total -= 1
            if not b.entries:
                self._buckets.pop(largest_key, None)

    async def purge(
        self,
        *,
        tenant_id: str | None = None,
        alias: str | None = None,
        entry_id: str | None = None,
    ) -> dict[str, int]:
        exact_removed = await self.exact.purge(
            tenant_id=tenant_id, alias=alias, entry_id=entry_id
        )
        sem_removed = 0
        empty_keys: list[str] = []
        for sk, bucket in self._buckets.items():
            keep_e: list[CachedResponse] = []
            keep_v: list[NDArray[np.float32]] = []
            for e, v in zip(bucket.entries, bucket.vectors, strict=True):
                match = True
                if tenant_id and e.tenant_id != tenant_id:
                    match = False
                if alias and e.alias != alias:
                    match = False
                if entry_id and e.entry_id != entry_id:
                    match = False
                if match:
                    sem_removed += 1
                else:
                    keep_e.append(e)
                    keep_v.append(v)
            if keep_e:
                bucket.entries = keep_e
                bucket.vectors = keep_v
                bucket.rebuild()
            else:
                empty_keys.append(sk)
        for sk in empty_keys:
            self._buckets.pop(sk, None)
        return {"exact_removed": exact_removed, "semantic_removed": sem_removed}

    def stats(self) -> dict[str, int]:
        return {
            "exact_entries": self.exact.size(),
            "semantic_entries": sum(len(b.entries) for b in self._buckets.values()),
            "semantic_scopes": len(self._buckets),
        }
