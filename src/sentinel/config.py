"""Application settings loaded from environment variables (12-factor, local-first)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime configuration for Sentinel LLM Gateway."""

    model_config = SettingsConfigDict(
        env_prefix="SENTINEL_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    env: Literal["dev", "test", "ci", "prod"] = "dev"
    host: str = "0.0.0.0"
    port: int = 8080
    log_level: str = "INFO"

    # Separate admin auth key (Section 17: admin API exposure mitigation)
    admin_api_key: str = "change-me-sentinel-admin-key-dev"
    key_hash_pepper: str = "sentinel-v1-key-pepper"

    # Bootstrap a demo tenant & key only in non-prod environments
    bootstrap_demo: bool = True
    demo_tenant_name: str = "demo-tenant"
    demo_api_key: str = "sk-snt-demo-local-dev-key-00000001"
    demo_monthly_budget_usd: float = 100.0

    # Control-plane DB (PostgreSQL or SQLite WAL)
    database_url: str = "sqlite:///./data/runtime/sentinel.db"

    # Redis (optional; falls back to in-process asyncio engine when empty)
    redis_url: str = ""
    redis_fail_open_rate_limit: bool = True
    redis_fail_open_budget: bool = False
    redis_socket_timeout_s: float = 0.25

    # Kafka events (optional; never blocks request path)
    kafka_enabled: bool = False
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_topic: str = "sentinel.requests.v1"
    kafka_linger_ms: int = 20
    kafka_compression: str = "gzip"
    event_spool_path: str = "./data/spool/sentinel.requests.v1.jsonl"
    event_spool_enabled: bool = True
    event_buffer_size: int = 10_000

    # Key lookup cache TTL (seconds)
    auth_cache_ttl_s: float = 30.0

    # Request limits, backpressure & graceful shutdown (Section 8.4 & 17)
    max_body_bytes: int = 1_048_576  # 1 MiB
    max_tokens_cap: int = 4096
    global_max_inflight: int = 512
    shutdown_grace_seconds: float = 30.0

    # Three distinct upstream timeouts (Section 5.2)
    timeout_connect_s: float = 5.0
    timeout_ttft_s: float = 15.0
    timeout_total_s: float = 60.0

    # SSRF host allowlist (Section 17)
    allowed_provider_hosts: str = (
        "localhost,127.0.0.1,mock-provider,api.openai.com,"
        "integrate.api.nvidia.com,vllm,sentinel-mock"
    )

    # Built-in mock provider defaults
    mock_enabled: bool = True
    mock_base_url: str = ""
    mock_latency_ms: float = 20.0
    mock_ttft_ms: float = 8.0
    mock_tokens_per_sec: float = 120.0
    mock_error_rate: float = 0.0
    mock_vulnerable: bool = False

    # OpenAI-compatible external / local vLLM upstream
    openai_api_key: str = ""
    openai_base_url: str = "https://api.openai.com/v1"
    vllm_base_url: str = ""
    vllm_api_key: str = "EMPTY"
    nvidia_api_key: str = ""
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"

    # AWS Bedrock Converse API
    bedrock_enabled: bool = False
    aws_region: str = Field(default="us-east-1", validation_alias="AWS_REGION")

    # Guarded semantic cache
    cache_embed_backend: Literal["local", "sentence-transformers"] = "local"
    cache_embed_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    cache_embed_dim: int = 384
    cache_similarity_threshold: float = 0.72
    cache_max_entries: int = 10_000
    cache_default_ttl_s: int = 3600

    # Guardrails
    injection_classifier_model_path: str = (
        "src/sentinel/guard/injection/artifacts/l2_classifier.joblib"
    )
    injection_onnx_model_path: str = ""
    pii_ner_enabled: bool = False
    pii_regex_max_chars: int = 65_536

    # Optional OTLP / Langfuse tracing
    otlp_endpoint: str = ""
    otlp_auth_header: str = ""

    def allowed_hosts_set(self) -> set[str]:
        return {h.strip().lower() for h in self.allowed_provider_hosts.split(",") if h.strip()}

    def resolve_path(self, raw: str) -> Path:
        p = Path(raw)
        if p.is_absolute():
            return p
        return (Path.cwd() / p).resolve()


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached default application settings."""
    return Settings()
