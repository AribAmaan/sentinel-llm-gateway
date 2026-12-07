"""Hashed API keys with shown-once generation, revocation, last-used tracking & TTL cache."""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import secrets
import time
from dataclasses import dataclass

from sentinel.db.models import ApiKeyRow, TenantRow
from sentinel.db.store import ControlPlaneStore
from sentinel.schemas import TenantPolicy

KEY_PREFIX_TAG = "sk-snt-"


def generate_api_key() -> tuple[str, str]:
    """Generate a CSPRNG API key and its 8-char lookup/display prefix."""
    token = secrets.token_urlsafe(30)
    full_key = f"{KEY_PREFIX_TAG}{token}"
    # Display prefix includes first 8 meaningful chars after scheme or first 12 total (safe to log)
    prefix = full_key[:12]
    return full_key, prefix


def hash_api_key(raw_key: str, *, pepper: str = "sentinel-v1-key-pepper") -> str:
    """Compute HMAC-SHA-256 hex digest of an API key. Plaintext is never stored."""
    return hmac.new(
        pepper.encode("utf-8"),
        raw_key.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()


@dataclass(slots=True)
class AuthContext:
    tenant_id: str
    tenant_name: str
    key_id: str
    key_prefix: str
    policy: TenantPolicy
    monthly_budget_usd: float


@dataclass(slots=True)
class _CacheEntry:
    ctx: AuthContext
    expires_at: float


class AuthService:
    """Authenticates Bearer API keys with an in-memory TTL cache (fail-closed on failure)."""

    def __init__(
        self,
        store: ControlPlaneStore,
        *,
        pepper: str = "sentinel-v1-key-pepper",
        cache_ttl_s: float = 30.0,
    ) -> None:
        self.store = store
        self.pepper = pepper
        self.cache_ttl_s = cache_ttl_s
        self._cache: dict[str, _CacheEntry] = {}
        self._last_touch: dict[str, float] = {}

    def invalidate_all(self) -> None:
        self._cache.clear()

    def invalidate_tenant(self, tenant_id: str) -> None:
        stale = [k for k, v in self._cache.items() if v.ctx.tenant_id == tenant_id]
        for k in stale:
            self._cache.pop(k, None)

    def invalidate_key_id(self, key_id: str) -> None:
        stale = [k for k, v in self._cache.items() if v.ctx.key_id == key_id]
        for k in stale:
            self._cache.pop(k, None)

    def create_key(self, tenant_id: str, *, explicit_raw_key: str | None = None) -> tuple[ApiKeyRow, str]:
        """Create and persist a hashed key. Returns `(row, raw_key)` — display `raw_key` ONCE."""
        if explicit_raw_key is not None:
            raw_key = explicit_raw_key
            prefix = raw_key[:12]
        else:
            raw_key, prefix = generate_api_key()
        digest = hash_api_key(raw_key, pepper=self.pepper)
        row = self.store.insert_api_key(
            tenant_id=tenant_id,
            key_prefix=prefix,
            key_hash=digest,
        )
        return row, raw_key

    def revoke_key(self, key_id: str) -> ApiKeyRow | None:
        row = self.store.revoke_api_key(key_id)
        if row is not None:
            self.invalidate_key_id(key_id)
        return row

    def verify_admin_key(self, provided: str | None, expected: str) -> bool:
        if not provided or not expected:
            return False
        return hmac.compare_digest(provided.strip(), expected.strip())

    def authenticate(self, raw_key: str | None) -> AuthContext | None:
        """Validate a raw API key. Returns `AuthContext` or `None` (fail closed)."""
        if not raw_key:
            return None
        cleaned = raw_key.strip()
        if len(cleaned) < 8:
            return None
        digest = hash_api_key(cleaned, pepper=self.pepper)

        now = time.monotonic()
        cached = self._cache.get(digest)
        if cached is not None and cached.expires_at > now:
            return cached.ctx

        try:
            lookup = self.store.lookup_key_by_hash(digest)
        except Exception:
            # Fail closed on DB failure (Section 4.1)
            return None

        if lookup is None:
            return None
        key_row, tenant_row = lookup
        if key_row.revoked_at is not None:
            self._cache.pop(digest, None)
            return None

        ctx = self._build_context(key_row, tenant_row)
        self._cache[digest] = _CacheEntry(ctx=ctx, expires_at=now + self.cache_ttl_s)

        # Throttled last_used_at update (at most once every 30s per key so auth stays fast)
        prev_touch = self._last_touch.get(key_row.id, 0.0)
        if now - prev_touch >= 30.0:
            self._last_touch[key_row.id] = now
            with contextlib.suppress(Exception):
                self.store.touch_key_last_used(key_row.id)
        return ctx

    @staticmethod
    def _build_context(key_row: ApiKeyRow, tenant_row: TenantRow) -> AuthContext:
        policy = TenantPolicy.model_validate(tenant_row.policy)
        return AuthContext(
            tenant_id=tenant_row.id,
            tenant_name=tenant_row.name,
            key_id=key_row.id,
            key_prefix=key_row.key_prefix,
            policy=policy,
            monthly_budget_usd=float(tenant_row.monthly_budget_usd),
        )
