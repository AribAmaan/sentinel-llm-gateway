"""Provider protocol, error normalization, triple timeouts, and SSRF allowlist."""

from __future__ import annotations

import ipaddress
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol
from urllib.parse import urlparse

from sentinel.schemas import ChatCompletionRequest, ToolCall, UsageInfo


class SSRFViolationError(ValueError):
    """Raised when a configured provider base URL violates SSRF host allowlist."""


_BLOCKED_METADATA_IPS = {
    "169.254.169.254",
    "169.254.170.2",
    "fd00:ec2::254",
    "100.100.100.200",
}


def validate_provider_url(base_url: str, allowed_hosts: set[str]) -> str:
    """Validate provider URL against scheme rules, metadata IP bans, and host allowlist."""
    parsed = urlparse(base_url.strip())
    if parsed.scheme not in {"http", "https"}:
        raise SSRFViolationError(f"Unsupported URL scheme {parsed.scheme!r}; only http/https allowed")
    host = (parsed.hostname or "").lower()
    if not host:
        raise SSRFViolationError("Provider URL missing hostname")
    if host in _BLOCKED_METADATA_IPS:
        raise SSRFViolationError(f"Blocked cloud metadata host {host!r}")
    if host not in allowed_hosts:
        # Extra explicit message if literal IP is link-local / private
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_link_local or ip.is_private or ip.is_loopback:
                raise SSRFViolationError(
                    f"Private/loopback host {host!r} not in SENTINEL_ALLOWED_PROVIDER_HOSTS"
                )
        except ValueError:
            pass
        raise SSRFViolationError(
            f"Provider host {host!r} not in allowlist {sorted(allowed_hosts)}"
        )
    if parsed.username or parsed.password:
        raise SSRFViolationError("Embedded credentials in provider URL are forbidden")
    return base_url.rstrip("/")


@dataclass(slots=True)
class TimeoutConfig:
    """Three independent upstream timeouts (Section 5.2)."""

    connect_s: float = 5.0
    ttft_s: float = 15.0
    total_s: float = 60.0


@dataclass(slots=True)
class HealthStatus:
    provider: str
    healthy: bool
    latency_ms: float = 0.0
    detail: str = "ok"


@dataclass(slots=True)
class NormalizedChunk:
    """Provider-agnostic streaming delta chunk."""

    content: str = ""
    role: str | None = None
    tool_calls: list[dict[str, Any]] | None = None
    finish_reason: str | None = None
    usage: UsageInfo | None = None


@dataclass(slots=True)
class NormalizedChatResponse:
    """Provider-agnostic non-streaming chat completion response."""

    content: str
    model: str
    finish_reason: str = "stop"
    tool_calls: list[ToolCall] | None = None
    usage: UsageInfo = field(default_factory=UsageInfo)


ErrorCategory = Literal["rate_limit", "upstream_error", "timeout", "client_error", "auth_error"]


class ProviderError(RuntimeError):
    """Normalized upstream error determining retry vs fallback vs pass-through."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int,
        category: ErrorCategory,
        retryable: bool,
        fallbackable: bool,
        retry_after_s: float | None = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.category = category
        self.retryable = retryable
        self.fallbackable = fallbackable
        self.retry_after_s = retry_after_s

    @classmethod
    def from_http_status(
        cls,
        provider: str,
        status_code: int,
        body: str,
        retry_after_s: float | None = None,
    ) -> ProviderError:
        snippet = body[:300]
        if status_code == 429:
            return cls(
                f"{provider} rate limited (429): {snippet}",
                provider=provider,
                status_code=429,
                category="rate_limit",
                retryable=True,
                fallbackable=True,
                retry_after_s=retry_after_s,
            )
        if status_code >= 500 or status_code == 408:
            return cls(
                f"{provider} server error ({status_code}): {snippet}",
                provider=provider,
                status_code=status_code,
                category="upstream_error",
                retryable=status_code in {502, 503, 504},
                fallbackable=True,
            )
        if status_code in {401, 403}:
            return cls(
                f"{provider} auth error ({status_code}): {snippet}",
                provider=provider,
                status_code=status_code,
                category="auth_error",
                retryable=False,
                fallbackable=True,
            )
        # Other 4xx are caller errors -> pass back directly without fallback (Section 5.2)
        return cls(
            f"{provider} client error ({status_code}): {snippet}",
            provider=provider,
            status_code=status_code,
            category="client_error",
            retryable=False,
            fallbackable=False,
        )


class Provider(Protocol):
    """Unified async provider protocol (Section 5.2)."""

    name: str

    def stream(
        self,
        req: ChatCompletionRequest,
        model: str,
        *,
        timeouts: TimeoutConfig,
    ) -> AsyncIterator[NormalizedChunk]: ...

    async def complete(
        self,
        req: ChatCompletionRequest,
        model: str,
        *,
        timeouts: TimeoutConfig,
    ) -> NormalizedChatResponse: ...

    def count_tokens(self, req: ChatCompletionRequest) -> int: ...

    async def health(self) -> HealthStatus: ...
