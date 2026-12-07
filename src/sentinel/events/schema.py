"""Versioned Kafka event schema `sentinel.requests.v1` (Section 9.2).

Privacy invariant: raw prompts, model responses, and PII values are strictly forbidden
(`extra="forbid"` + field validation). Only hashes, counts, flags, and telemetry travel.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

TOPIC_V1 = "sentinel.requests.v1"

CacheStatusEnum = Literal["hit_exact", "hit_semantic", "miss", "bypass"]
RequestStatusEnum = Literal[
    "ok",
    "rate_limited",
    "budget_blocked",
    "guard_blocked",
    "provider_error",
    "client_cancelled",
]


class RequestEventV1(BaseModel):
    """Exact Section 9.2 event contract for topic `sentinel.requests.v1`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["v1"] = "v1"
    request_id: str
    ts: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tenant_id: str
    key_id: str
    alias: str
    provider: str = ""
    model: str = ""
    experiment_id: str | None = None
    variant: str | None = None
    cache_status: CacheStatusEnum = "bypass"
    cache_similarity: float | None = Field(default=None, ge=-1.0, le=1.0001)
    tokens_in: int = Field(default=0, ge=0)
    tokens_out: int = Field(default=0, ge=0)
    usage_estimated: bool = False
    cost_usd: float = Field(default=0.0, ge=0.0)
    saved_usd: float = Field(default=0.0, ge=0.0)
    latency_ms: int = Field(default=0, ge=0)
    ttft_ms: int = Field(default=0, ge=0)
    overhead_ms: int = Field(default=0, ge=0)
    status: RequestStatusEnum = "ok"
    guard_flags: list[str] = Field(default_factory=list)
    injection_score: float = Field(default=0.0, ge=0.0, le=1.0)
    pii_counts: dict[str, int] = Field(default_factory=dict)
    fallback_count: int = Field(default=0, ge=0)
    prompt_hash: str = ""

    @field_validator("pii_counts")
    @classmethod
    def _validate_pii_counts(cls, v: dict[str, int]) -> dict[str, int]:
        for k, count in v.items():
            if not k.replace("_", "").isalpha():
                raise ValueError(f"pii_counts key must be an entity label, got {k!r}")
            if count < 0:
                raise ValueError("pii_counts values must be non-negative integers")
        return v

    def partition_key(self) -> bytes:
        return self.tenant_id.encode("utf-8")

    def to_json_line(self) -> str:
        return self.model_dump_json()
