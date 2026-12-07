"""Normalized multi-provider adapters (Mock, OpenAI-compatible/vLLM, AWS Bedrock)."""

from __future__ import annotations

from sentinel.providers.base import (
    HealthStatus,
    NormalizedChatResponse,
    NormalizedChunk,
    Provider,
    ProviderError,
    SSRFViolationError,
    TimeoutConfig,
    validate_provider_url,
)
from sentinel.providers.bedrock import BedrockConverseProvider
from sentinel.providers.mock import MockConfig, MockProvider
from sentinel.providers.openai_compat import OpenAICompatProvider

__all__ = [
    "BedrockConverseProvider",
    "HealthStatus",
    "MockConfig",
    "MockProvider",
    "NormalizedChatResponse",
    "NormalizedChunk",
    "OpenAICompatProvider",
    "Provider",
    "ProviderError",
    "SSRFViolationError",
    "TimeoutConfig",
    "validate_provider_url",
]
