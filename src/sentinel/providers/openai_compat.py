"""Async OpenAI-compatible provider adapter (OpenAI, local vLLM, NVIDIA NIM, HTTP mock)."""

from __future__ import annotations

import asyncio
import email.utils
import json
import time
from collections.abc import AsyncIterator
from datetime import UTC, datetime
from typing import Any

import httpx

from sentinel.accounting.usage import (
    estimate_messages_tokens,
    estimate_text_tokens,
    extract_openai_usage,
)
from sentinel.providers.base import (
    HealthStatus,
    NormalizedChatResponse,
    NormalizedChunk,
    ProviderError,
    TimeoutConfig,
    validate_provider_url,
)
from sentinel.schemas import ChatCompletionRequest, FunctionCall, ToolCall, UsageInfo


class OpenAICompatProvider:
    """Async httpx adapter with connection pooling, triple timeouts, and disconnect cancel."""

    def __init__(
        self,
        *,
        name: str,
        base_url: str,
        api_key: str,
        allowed_hosts: set[str],
        max_connections: int = 256,
        max_keepalive_connections: int = 64,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.base_url = validate_provider_url(base_url, allowed_hosts)
        self.api_key = api_key
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            limits=httpx.Limits(
                max_connections=max_connections,
                max_keepalive_connections=max_keepalive_connections,
            ),
            http2=False,
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def count_tokens(self, req: ChatCompletionRequest) -> int:
        return estimate_messages_tokens(req.messages)

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    @staticmethod
    def _build_payload(req: ChatCompletionRequest, model: str, *, stream: bool) -> dict[str, Any]:
        msgs = []
        for m in req.messages:
            item: dict[str, Any] = {"role": m.role, "content": m.content}
            if m.name:
                item["name"] = m.name
            if m.tool_call_id:
                item["tool_call_id"] = m.tool_call_id
            if m.tool_calls:
                item["tool_calls"] = [tc.model_dump(mode="json") for tc in m.tool_calls]
            msgs.append(item)
        payload: dict[str, Any] = {
            "model": model,
            "messages": msgs,
            "stream": stream,
        }
        if req.temperature is not None:
            payload["temperature"] = req.temperature
        if req.top_p is not None:
            payload["top_p"] = req.top_p
        if req.max_tokens is not None:
            payload["max_tokens"] = req.max_tokens
        if req.max_completion_tokens is not None:
            payload["max_completion_tokens"] = req.max_completion_tokens
        if req.stop is not None:
            payload["stop"] = req.stop
        if req.tools:
            payload["tools"] = [t.model_dump(mode="json") for t in req.tools]
        if req.tool_choice is not None:
            payload["tool_choice"] = req.tool_choice
        if req.response_format is not None:
            payload["response_format"] = req.response_format
        if stream:
            payload["stream_options"] = {"include_usage": True}
        return payload

    async def health(self) -> HealthStatus:
        t0 = time.perf_counter()
        url = f"{self.base_url.removesuffix('/v1')}/healthz"
        try:
            resp = await self._client.get(url, timeout=2.0)
            healthy = resp.status_code < 500
            return HealthStatus(
                provider=self.name,
                healthy=healthy,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=f"http_{resp.status_code}",
            )
        except Exception as exc:
            return HealthStatus(
                provider=self.name,
                healthy=False,
                latency_ms=round((time.perf_counter() - t0) * 1000, 2),
                detail=str(exc)[:120],
            )

    async def complete(
        self,
        req: ChatCompletionRequest,
        model: str,
        *,
        timeouts: TimeoutConfig,
    ) -> NormalizedChatResponse:
        url = f"{self.base_url}/chat/completions"
        if not self.base_url.endswith("/v1"):
            url = f"{self.base_url}/v1/chat/completions"
        timeout = httpx.Timeout(
            connect=timeouts.connect_s,
            read=timeouts.total_s,
            write=timeouts.connect_s,
            pool=timeouts.connect_s,
        )
        try:
            resp = await self._client.post(
                url,
                headers=self._headers(),
                json=self._build_payload(req, model, stream=False),
                timeout=timeout,
            )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} timed out: {exc}",
                provider=self.name,
                status_code=504,
                category="timeout",
                retryable=True,
                fallbackable=True,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                f"{self.name} transport error: {exc}",
                provider=self.name,
                status_code=502,
                category="upstream_error",
                retryable=True,
                fallbackable=True,
            ) from exc

        if resp.status_code >= 400:
            retry_after = None
            raw_ra = resp.headers.get("retry-after")
            if raw_ra:
                try:
                    retry_after = max(0.0, float(raw_ra))
                except ValueError:
                    try:
                        dt = email.utils.parsedate_to_datetime(raw_ra)
                        if dt.tzinfo is None:
                            dt = dt.replace(tzinfo=UTC)
                        retry_after = max(0.0, (dt - datetime.now(UTC)).total_seconds())
                    except (TypeError, ValueError, OverflowError):
                        retry_after = None
            raise ProviderError.from_http_status(
                self.name, resp.status_code, resp.text, retry_after_s=retry_after
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"{self.name} returned malformed JSON response",
                provider=self.name,
                status_code=502,
                category="upstream_error",
                retryable=True,
                fallbackable=True,
            ) from exc
        choices = data.get("choices") or [{}]
        first = choices[0]
        msg = first.get("message") or {}
        content = msg.get("content") or ""
        finish_reason = first.get("finish_reason") or "stop"
        raw_tcs = msg.get("tool_calls") or []
        tool_calls: list[ToolCall] | None = None
        if raw_tcs:
            tool_calls = [
                ToolCall(
                    id=str(tc.get("id", "")),
                    function=FunctionCall(
                        name=str((tc.get("function") or {}).get("name", "")),
                        arguments=str((tc.get("function") or {}).get("arguments", "{}")),
                    ),
                )
                for tc in raw_tcs
            ]
        usage = extract_openai_usage(
            data.get("usage"),
            fallback_prompt_tokens=self.count_tokens(req),
            fallback_completion_tokens=estimate_text_tokens(content),
        )
        return NormalizedChatResponse(
            content=content,
            model=str(data.get("model") or model),
            finish_reason=str(finish_reason),
            tool_calls=tool_calls,
            usage=usage,
        )

    async def stream(
        self,
        req: ChatCompletionRequest,
        model: str,
        *,
        timeouts: TimeoutConfig,
    ) -> AsyncIterator[NormalizedChunk]:
        url = f"{self.base_url}/chat/completions"
        if not self.base_url.endswith("/v1"):
            url = f"{self.base_url}/v1/chat/completions"
        timeout = httpx.Timeout(
            connect=timeouts.connect_s,
            read=timeouts.ttft_s,
            write=timeouts.connect_s,
            pool=timeouts.connect_s,
        )
        started = time.monotonic()
        accumulated_text: list[str] = []
        seen_usage: UsageInfo | None = None

        try:
            async with self._client.stream(
                "POST",
                url,
                headers=self._headers(),
                json=self._build_payload(req, model, stream=True),
                timeout=timeout,
            ) as resp:
                if resp.status_code >= 400:
                    body = (await resp.aread()).decode("utf-8", errors="replace")
                    raise ProviderError.from_http_status(self.name, resp.status_code, body)

                got_first = False
                line_iter = resp.aiter_lines()
                while True:
                    remaining_total = timeouts.total_s - (time.monotonic() - started)
                    if remaining_total <= 0:
                        raise ProviderError(
                            f"{self.name} exceeded total stream timeout ({timeouts.total_s}s)",
                            provider=self.name,
                            status_code=504,
                            category="timeout",
                            retryable=False,
                            fallbackable=False,
                        )
                    wait_s = min(timeouts.ttft_s, remaining_total) if not got_first else remaining_total
                    try:
                        line = await asyncio.wait_for(line_iter.__anext__(), timeout=wait_s)
                    except StopAsyncIteration:
                        break
                    except TimeoutError as exc:
                        raise ProviderError(
                            f"{self.name} stream {'TTFT' if not got_first else 'total'} timeout",
                            provider=self.name,
                            status_code=504,
                            category="timeout",
                            retryable=not got_first,
                            fallbackable=not got_first,
                        ) from exc

                    if not line or line.startswith(":"):
                        continue
                    if not line.startswith("data:"):
                        continue
                    raw_data = line[5:].strip()
                    if raw_data == "[DONE]":
                        break
                    try:
                        frame = json.loads(raw_data)
                    except json.JSONDecodeError:
                        continue
                    if "error" in frame:
                        err = frame["error"]
                        raise ProviderError.from_http_status(
                            self.name,
                            int(err.get("code", 502)),
                            str(err.get("message", "upstream stream error")),
                        )
                    got_first = True
                    if frame.get("usage"):
                        seen_usage = extract_openai_usage(
                            frame["usage"],
                            fallback_prompt_tokens=self.count_tokens(req),
                            fallback_completion_tokens=estimate_text_tokens("".join(accumulated_text)),
                        )
                    choices = frame.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        delta = c0.get("delta") or {}
                        text_piece = delta.get("content") or ""
                        if text_piece:
                            accumulated_text.append(text_piece)
                        yield NormalizedChunk(
                            role=delta.get("role"),
                            content=text_piece,
                            tool_calls=delta.get("tool_calls"),
                            finish_reason=c0.get("finish_reason"),
                            usage=seen_usage if c0.get("finish_reason") else None,
                        )
                if seen_usage is None:
                    est_in = self.count_tokens(req)
                    est_out = estimate_text_tokens("".join(accumulated_text))
                    yield NormalizedChunk(
                        usage=UsageInfo(
                            prompt_tokens=est_in,
                            completion_tokens=est_out,
                            total_tokens=est_in + est_out,
                            estimated=True,
                        )
                    )
        except httpx.TimeoutException as exc:
            raise ProviderError(
                f"{self.name} timeout: {exc}",
                provider=self.name,
                status_code=504,
                category="timeout",
                retryable=True,
                fallbackable=True,
            ) from exc
        except httpx.TransportError as exc:
            raise ProviderError(
                f"{self.name} transport error: {exc}",
                provider=self.name,
                status_code=502,
                category="upstream_error",
                retryable=True,
                fallbackable=True,
            ) from exc

    async def embeddings(self, payload: dict[str, Any], *, timeout_s: float = 15.0) -> dict[str, Any]:
        url = f"{self.base_url}/embeddings"
        if not self.base_url.endswith("/v1"):
            url = f"{self.base_url}/v1/embeddings"
        resp = await self._client.post(url, headers=self._headers(), json=payload, timeout=timeout_s)
        if resp.status_code >= 400:
            raise ProviderError.from_http_status(self.name, resp.status_code, resp.text)
        return dict(resp.json())
