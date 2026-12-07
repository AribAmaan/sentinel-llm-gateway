"""Guarded exact + semantic cache subsystem (Section 6)."""

from __future__ import annotations

from sentinel.cache.canonical import (
    BypassCheck,
    CacheKeyBundle,
    build_cache_keys,
    check_cache_bypass,
    detect_language,
    extract_last_user_text,
)
from sentinel.cache.embeddings import Embedder, LocalMultilingualEmbedder, build_embedder
from sentinel.cache.exact import CachedResponse, ExactCache
from sentinel.cache.guards import GuardVerdict, check_semantic_guards
from sentinel.cache.semantic import CacheLookupResult, GuardedSemanticCache

__all__ = [
    "BypassCheck",
    "CacheKeyBundle",
    "CacheLookupResult",
    "CachedResponse",
    "Embedder",
    "ExactCache",
    "GuardVerdict",
    "GuardedSemanticCache",
    "LocalMultilingualEmbedder",
    "build_cache_keys",
    "build_embedder",
    "check_cache_bypass",
    "check_semantic_guards",
    "detect_language",
    "extract_last_user_text",
]
