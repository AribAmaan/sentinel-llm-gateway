"""Pydantic v2 OpenAI-compatible request/response schemas and versioned admin policies."""

from __future__ import annotations

import time
import uuid
from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

# ---------------------------------------------------------------------------
# Versioned Tenant Policy (Section 4.1, 7, 8, 9.1)
# ---------------------------------------------------------------------------

PIIMode = Literal["off", "mask", "hash", "block"]
InjectionAction = Literal["off", "log", "flag", "block", "sanitize"]
OutputGuardAction = Literal["off", "flag", "redact", "block"]
RoutingStrategy = Literal["static_priority", "cost", "latency_ewma", "weighted", "sticky_user"]


class GuardrailPolicy(BaseModel):
    """Per-tenant input & output guardrail settings."""

    model_config = ConfigDict(extra="forbid")

    pii_mode: PIIMode = "mask"
    pii_reversible: bool = True
    pii_ner_enabled: bool = False
    pii_fail_closed: bool = True
    pii_entities: list[str] = Field(
        default_factory=lambda: [
            "EMAIL",
            "PHONE_IN",
            "AADHAAR",
            "PAN",
            "GSTIN",
            "UPI_ID",
            "IFSC",
            "CARD",
        ]
    )

    injection_l1_enabled: bool = True
    injection_l2_enabled: bool = True
    injection_metaphor_enabled: bool = True
    injection_crescendo_enabled: bool = True
    injection_multimodal_ocr_enabled: bool = True
    injection_action: InjectionAction = "block"
    injection_threshold: float = Field(default=0.55, ge=0.0, le=1.0)
    injection_fail_closed: bool = True
    canary_enabled: bool = True
    untrusted_boost: float = Field(default=0.20, ge=0.0, le=0.5)
    enforce_tool_allowlist: bool = True
    require_destructive_tool_approval: bool = True
    destructive_tool_patterns: list[str] = Field(
        default_factory=lambda: [
            "delete_*",
            "drop_*",
            "destroy_*",
            "truncate_*",
            "purge_*",
            "transfer_*",
            "payout_*",
            "refund_*",
            "shell_*",
            "exec_*",
            "eval_*",
            "run_sql*",
            "admin_*",
            "exfiltrate*",
            "send_bulk_*",
            "revoke_*",
        ]
    )

    output_guard_action: OutputGuardAction = "block"
    output_max_tokens: int = Field(default=4096, ge=1, le=32768)
    output_pii_leak_check: bool = True
    output_secret_check: bool = True
    output_json_schema: dict[str, Any] | None = None


class CachePolicy(BaseModel):
    """Per-tenant exact & guarded semantic cache settings."""

    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    semantic_enabled: bool = True
    similarity_threshold: float = Field(default=0.72, ge=0.0, le=1.0)
    ttl_seconds: int = Field(default=3600, ge=1, le=86400 * 30)
    max_temperature: float = Field(default=0.3, ge=0.0, le=2.0)
    enforce_numeric_guard: bool = True
    enforce_entity_guard: bool = True
    enforce_negation_guard: bool = True
    enforce_date_guard: bool = True
    allow_cross_lingual: bool = False


class LimitsPolicy(BaseModel):
    """Per-tenant & per-key rate limits, concurrency, and budget caps."""

    model_config = ConfigDict(extra="forbid")

    rpm: int = Field(default=600, ge=1)
    tpm: int = Field(default=250_000, ge=100)
    key_rpm: int = Field(default=300, ge=1)
    key_tpm: int = Field(default=150_000, ge=100)
    max_concurrency: int = Field(default=64, ge=1)
    daily_budget_usd: float | None = Field(default=None, ge=0.0)
    monthly_budget_usd: float = Field(default=100.0, ge=0.0)
    soft_alert_ratio: float = Field(default=0.80, gt=0.0, le=1.0)
    fail_open_rate_limit: bool = True
    fail_open_budget: bool = False


class RouteTarget(BaseModel):
    """Concrete upstream provider + model target behind an alias."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    weight: float = Field(default=1.0, gt=0.0)
    priority: int = Field(default=1, ge=1)


class RoutingPolicy(BaseModel):
    """Alias map and routing strategy configuration."""

    model_config = ConfigDict(extra="forbid")

    strategy: RoutingStrategy = "static_priority"
    fallback_enabled: bool = True
    max_retries: int = Field(default=1, ge=0, le=3)
    hedged_requests: bool = False
    hedge_delay_ms: int = Field(default=150, ge=10, le=10_000)
    aliases: dict[str, list[RouteTarget]] = Field(
        default_factory=lambda: {
            "fast": [
                RouteTarget(provider="mock-primary", model="mock-fast", priority=1, weight=1.0),
                RouteTarget(provider="mock-fallback", model="mock-fast", priority=2, weight=1.0),
            ],
            "smart": [
                RouteTarget(provider="mock-primary", model="mock-smart", priority=1, weight=1.0),
                RouteTarget(provider="mock-fallback", model="mock-smart", priority=2, weight=1.0),
            ],
            "private": [
                RouteTarget(provider="mock-private", model="mock-private-7b", priority=1, weight=1.0),
            ],
        }
    )


class TenantPolicy(BaseModel):
    """Versioned tenant policy persisted as JSONB/JSON in `tenants.policy`."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["v1"] = "v1"
    guardrails: GuardrailPolicy = Field(default_factory=GuardrailPolicy)
    cache: CachePolicy = Field(default_factory=CachePolicy)
    limits: LimitsPolicy = Field(default_factory=LimitsPolicy)
    routing: RoutingPolicy = Field(default_factory=RoutingPolicy)
    events_enabled: bool = True
    sample_redacted_logging: bool = False
    sample_rate: float = Field(default=0.0, ge=0.0, le=1.0)


# ---------------------------------------------------------------------------
# OpenAI-Compatible Chat Completions & Embeddings (Section 5.1)
# ---------------------------------------------------------------------------


class FunctionCall(BaseModel):
    name: str
    arguments: str


class ToolCall(BaseModel):
    id: str = Field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    type: Literal["function"] = "function"
    function: FunctionCall


class ChatMessage(BaseModel):
    """OpenAI chat message; optional `metadata.untrusted` triggers L4 injection boost."""

    model_config = ConfigDict(extra="allow")

    role: Literal["system", "developer", "user", "assistant", "tool"]
    content: str | list[dict[str, Any]] | None = None
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] | None = None
    metadata: dict[str, Any] | None = None

    def text_content(self) -> str:
        """Flatten string or multimodal text content parts."""
        if self.content is None:
            return ""
        if isinstance(self.content, str):
            return self.content
        parts: list[str] = []
        for item in self.content:
            if isinstance(item, dict) and item.get("type") == "text":
                val = item.get("text")
                if isinstance(val, str):
                    parts.append(val)
        return "\n".join(parts)


class ToolFunctionDef(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    description: str | None = None
    parameters: dict[str, Any] | None = None


class ToolDef(BaseModel):
    model_config = ConfigDict(extra="allow")

    type: Literal["function"] = "function"
    function: ToolFunctionDef


class ChatCompletionRequest(BaseModel):
    """OpenAI `/v1/chat/completions` compatible request payload."""

    model_config = ConfigDict(extra="allow")

    model: str = "fast"
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float | None = Field(default=0.0, ge=0.0, le=2.0)
    top_p: float | None = Field(default=None, ge=0.0, le=1.0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_completion_tokens: int | None = Field(default=None, ge=1)
    stream: bool = False
    stream_options: dict[str, Any] | None = None
    stop: str | list[str] | None = None
    tools: list[ToolDef] | None = None
    tool_choice: str | dict[str, Any] | None = None
    response_format: dict[str, Any] | None = None
    user: str | None = None
    seed: int | None = None
    metadata: dict[str, Any] | None = None

    def effective_max_tokens(self, cap: int) -> int:
        raw = self.max_completion_tokens or self.max_tokens or 512
        return min(raw, cap)

    def declared_tool_names(self) -> set[str]:
        if not self.tools:
            return set()
        return {t.function.name for t in self.tools}


class UsageInfo(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated: bool = False


class ChatChoice(BaseModel):
    index: int = 0
    message: ChatMessage
    finish_reason: str | None = "stop"


class ChatCompletionResponse(BaseModel):
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:18]}")
    object: Literal["chat.completion"] = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatChoice]
    usage: UsageInfo


class StreamDelta(BaseModel):
    role: str | None = None
    content: str | None = None
    tool_calls: list[dict[str, Any]] | None = None


class StreamChoice(BaseModel):
    index: int = 0
    delta: StreamDelta
    finish_reason: str | None = None


class ChatCompletionChunk(BaseModel):
    id: str
    object: Literal["chat.completion.chunk"] = "chat.completion.chunk"
    created: int
    model: str
    choices: list[StreamChoice]
    usage: UsageInfo | None = None


class EmbeddingRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    model: str = "fast-embed"
    input: str | list[str]
    encoding_format: Literal["float", "base64"] = "float"
    user: str | None = None


class EmbeddingData(BaseModel):
    object: Literal["embedding"] = "embedding"
    index: int
    embedding: list[float]


class EmbeddingResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[EmbeddingData]
    model: str
    usage: UsageInfo


class ModelCard(BaseModel):
    id: str
    object: Literal["model"] = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "sentinel"
    targets: list[str] = Field(default_factory=list)


class ModelListResponse(BaseModel):
    object: Literal["list"] = "list"
    data: list[ModelCard]


# ---------------------------------------------------------------------------
# Admin API Schemas (Section 5.1 & 9.1)
# ---------------------------------------------------------------------------


class CreateTenantRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    policy: TenantPolicy = Field(default_factory=TenantPolicy)
    monthly_budget_usd: float = Field(default=100.0, ge=0.0)


class TenantResponse(BaseModel):
    id: str
    name: str
    policy: TenantPolicy
    monthly_budget_usd: float
    created_at: datetime


class CreateKeyRequest(BaseModel):
    tenant_id: str


class CreateKeyResponse(BaseModel):
    id: str
    tenant_id: str
    key_prefix: str
    api_key: str  # Shown ONCE at creation time; never stored in plaintext
    created_at: datetime


class KeyMetadataResponse(BaseModel):
    id: str
    tenant_id: str
    key_prefix: str
    revoked_at: datetime | None = None
    last_used_at: datetime | None = None
    created_at: datetime


class ExperimentVariant(BaseModel):
    name: str = Field(min_length=1, max_length=64)
    provider: str
    model: str
    weight: float = Field(gt=0.0)


class CreateExperimentRequest(BaseModel):
    name: str = Field(min_length=1, max_length=120)
    tenant_id: str
    alias: str
    variants: list[ExperimentVariant] = Field(min_length=2)
    status: Literal["active", "paused", "ended"] = "active"

    @field_validator("variants")
    @classmethod
    def _unique_names(cls, v: list[ExperimentVariant]) -> list[ExperimentVariant]:
        names = [item.name for item in v]
        if len(names) != len(set(names)):
            raise ValueError("Experiment variant names must be unique")
        return v


class ExperimentResponse(BaseModel):
    id: str
    name: str
    tenant_id: str
    alias: str
    variants: list[ExperimentVariant]
    status: str
    started_at: datetime | None = None
    ended_at: datetime | None = None


class CachePurgeRequest(BaseModel):
    tenant_id: str | None = None
    alias: str | None = None
    entry_id: str | None = None


class UpsertPriceRequest(BaseModel):
    provider: str
    model: str
    input_per_mtok: float = Field(ge=0.0)
    output_per_mtok: float = Field(ge=0.0)
    effective_from: date = Field(default_factory=date.today)
