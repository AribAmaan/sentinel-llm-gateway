"""AWS Bedrock Converse / ConverseStream adapter with full OpenAI normalization."""

from __future__ import annotations

import asyncio
import base64
import binascii
import contextlib
import json
import re
from collections.abc import AsyncIterator
from typing import Any

from sentinel.accounting.usage import estimate_messages_tokens, estimate_text_tokens
from sentinel.providers.base import (
    HealthStatus,
    NormalizedChatResponse,
    NormalizedChunk,
    ProviderError,
    TimeoutConfig,
)
from sentinel.schemas import ChatCompletionRequest, FunctionCall, ToolCall, UsageInfo

_STOP_REASON_MAP = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "tool_use": "tool_calls",
    "content_filtered": "content_filter",
    "guardrail_intervened": "content_filter",
}


def build_converse_request(req: ChatCompletionRequest, model: str) -> dict[str, Any]:
    """Convert an OpenAI-compatible ChatCompletionRequest into Bedrock Converse kwargs."""
    system_blocks: list[dict[str, Any]] = []
    messages: list[dict[str, Any]] = []

    for m in req.messages:
        text = m.text_content()
        if m.role in {"system", "developer"}:
            if text:
                system_blocks.append({"text": text})
            continue
        if m.role == "tool":
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "toolResult": {
                                "toolUseId": m.tool_call_id or "tool_0",
                                "content": [{"text": text}],
                            }
                        }
                    ],
                }
            )
            continue
        role = "assistant" if m.role == "assistant" else "user"
        blocks: list[dict[str, Any]] = []
        if text:
            blocks.append({"text": text})
        if isinstance(m.content, list):
            for part in m.content:
                if not isinstance(part, dict) or part.get("type") != "image_url":
                    continue
                img_obj = part.get("image_url")
                url = (
                    img_obj.get("url")
                    if isinstance(img_obj, dict)
                    else (img_obj if isinstance(img_obj, str) else "")
                )
                mm = re.match(
                    r"^data:image/(png|jpeg|jpg|webp|gif);base64,(.+)$",
                    str(url).strip(),
                    re.DOTALL | re.IGNORECASE,
                )
                if mm:
                    fmt = "jpeg" if mm.group(1).lower() == "jpg" else mm.group(1).lower()
                    with contextlib.suppress(binascii.Error, ValueError):
                        raw_img = base64.b64decode(mm.group(2), validate=False)
                        if raw_img:
                            blocks.append({"image": {"format": fmt, "source": {"bytes": raw_img}}})
        if m.tool_calls:
            for tc in m.tool_calls:
                try:
                    parsed_args = json.loads(tc.function.arguments)
                except Exception:
                    parsed_args = {"raw": tc.function.arguments}
                blocks.append(
                    {
                        "toolUse": {
                            "toolUseId": tc.id,
                            "name": tc.function.name,
                            "input": parsed_args,
                        }
                    }
                )
        if not blocks:
            blocks.append({"text": ""})
        messages.append({"role": role, "content": blocks})

    inference_config: dict[str, Any] = {}
    if req.max_completion_tokens or req.max_tokens:
        inference_config["maxTokens"] = int(req.max_completion_tokens or req.max_tokens or 512)
    if req.temperature is not None:
        inference_config["temperature"] = float(req.temperature)
    if req.top_p is not None:
        inference_config["topP"] = float(req.top_p)
    if req.stop:
        inference_config["stopSequences"] = [req.stop] if isinstance(req.stop, str) else list(req.stop)

    kwargs: dict[str, Any] = {
        "modelId": model,
        "messages": messages,
    }
    if system_blocks:
        kwargs["system"] = system_blocks
    if inference_config:
        kwargs["inferenceConfig"] = inference_config
    if req.tools:
        kwargs["toolConfig"] = {
            "tools": [
                {
                    "toolSpec": {
                        "name": t.function.name,
                        "description": t.function.description or "",
                        "inputSchema": {
                            "json": t.function.parameters or {"type": "object", "properties": {}}
                        },
                    }
                }
                for t in req.tools
            ]
        }
    return kwargs


def normalize_converse_response(raw: dict[str, Any], model: str, fallback_in: int) -> NormalizedChatResponse:
    """Normalize a Bedrock `converse()` dict response to `NormalizedChatResponse`."""
    output_msg = (raw.get("output") or {}).get("message") or {}
    blocks = output_msg.get("content") or []
    texts: list[str] = []
    tool_calls: list[ToolCall] = []
    for blk in blocks:
        if "text" in blk:
            texts.append(str(blk["text"]))
        elif "toolUse" in blk:
            tu = blk["toolUse"]
            tool_calls.append(
                ToolCall(
                    id=str(tu.get("toolUseId", "")),
                    function=FunctionCall(
                        name=str(tu.get("name", "")),
                        arguments=json.dumps(tu.get("input", {}), ensure_ascii=False),
                    ),
                )
            )
    content = "".join(texts)
    raw_usage = raw.get("usage")
    if isinstance(raw_usage, dict) and ("inputTokens" in raw_usage or "outputTokens" in raw_usage):
        tin = int(raw_usage.get("inputTokens", fallback_in))
        tout = int(raw_usage.get("outputTokens", estimate_text_tokens(content)))
        usage = UsageInfo(
            prompt_tokens=tin,
            completion_tokens=tout,
            total_tokens=int(raw_usage.get("totalTokens", tin + tout)),
            estimated=False,
        )
    else:
        tout = estimate_text_tokens(content)
        usage = UsageInfo(
            prompt_tokens=fallback_in,
            completion_tokens=tout,
            total_tokens=fallback_in + tout,
            estimated=True,
        )
    stop_reason = _STOP_REASON_MAP.get(str(raw.get("stopReason", "end_turn")), "stop")
    return NormalizedChatResponse(
        content=content,
        model=model,
        finish_reason=stop_reason,
        tool_calls=tool_calls or None,
        usage=usage,
    )


def map_bedrock_exception(provider: str, exc: Exception) -> ProviderError:
    """Map botocore ClientError codes to normalized ProviderError."""
    resp = getattr(exc, "response", None) or {}
    err = resp.get("Error") or {}
    code = str(err.get("Code", ""))
    http_status = int((resp.get("ResponseMetadata") or {}).get("HTTPStatusCode", 502))
    msg = str(err.get("Message") or exc)

    if code in {"ThrottlingException", "TooManyRequestsException"} or http_status == 429:
        return ProviderError.from_http_status(provider, 429, msg)
    if code in {"AccessDeniedException", "UnrecognizedClientException"} or http_status in {401, 403}:
        return ProviderError.from_http_status(provider, http_status if http_status in {401, 403} else 403, msg)
    if code in {"ValidationException"} or 400 <= http_status < 500:
        return ProviderError.from_http_status(provider, 400, msg)
    return ProviderError.from_http_status(provider, 503, msg)


class BedrockConverseProvider:
    """Async adapter over boto3 `bedrock-runtime` Converse / ConverseStream APIs."""

    def __init__(
        self,
        *,
        name: str = "bedrock",
        region_name: str = "us-east-1",
        boto_client: Any | None = None,
    ) -> None:
        self.name = name
        self.region_name = region_name
        self._client = boto_client

    def _get_client(self, timeouts: TimeoutConfig) -> Any:
        if self._client is not None:
            return self._client
        try:
            import boto3
            from botocore.config import Config
        except ImportError as exc:
            raise ProviderError(
                "boto3 is not installed; run `pip install sentinel-gateway[aws]`",
                provider=self.name,
                status_code=503,
                category="upstream_error",
                retryable=False,
                fallbackable=True,
            ) from exc
        cfg = Config(
            connect_timeout=timeouts.connect_s,
            read_timeout=timeouts.total_s,
            retries={"max_attempts": 1},
        )
        self._client = boto3.client("bedrock-runtime", region_name=self.region_name, config=cfg)
        return self._client

    def count_tokens(self, req: ChatCompletionRequest) -> int:
        return estimate_messages_tokens(req.messages)

    async def health(self) -> HealthStatus:
        return HealthStatus(
            provider=self.name,
            healthy=True,
            latency_ms=0.0,
            detail=f"bedrock-runtime ({self.region_name})",
        )

    async def complete(
        self,
        req: ChatCompletionRequest,
        model: str,
        *,
        timeouts: TimeoutConfig,
    ) -> NormalizedChatResponse:
        client = self._get_client(timeouts)
        kwargs = build_converse_request(req, model)
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(client.converse, **kwargs),
                timeout=timeouts.total_s,
            )
        except TimeoutError as exc:
            raise ProviderError(
                f"{self.name} timed out after {timeouts.total_s}s",
                provider=self.name,
                status_code=504,
                category="timeout",
                retryable=True,
                fallbackable=True,
            ) from exc
        except ProviderError:
            raise
        except Exception as exc:
            raise map_bedrock_exception(self.name, exc) from exc
        return normalize_converse_response(raw, model, fallback_in=self.count_tokens(req))

    async def stream(
        self,
        req: ChatCompletionRequest,
        model: str,
        *,
        timeouts: TimeoutConfig,
    ) -> AsyncIterator[NormalizedChunk]:
        client = self._get_client(timeouts)
        kwargs = build_converse_request(req, model)
        try:
            raw = await asyncio.wait_for(
                asyncio.to_thread(client.converse_stream, **kwargs),
                timeout=timeouts.ttft_s,
            )
        except TimeoutError as exc:
            raise ProviderError(
                f"{self.name} TTFT timeout after {timeouts.ttft_s}s",
                provider=self.name,
                status_code=504,
                category="timeout",
                retryable=True,
                fallbackable=True,
            ) from exc
        except ProviderError:
            raise
        except Exception as exc:
            raise map_bedrock_exception(self.name, exc) from exc

        event_stream = raw.get("stream", [])
        it = iter(event_stream)
        yield NormalizedChunk(role="assistant", content="")
        acc_text: list[str] = []
        seen_usage: UsageInfo | None = None
        stop_reason = "stop"

        while True:
            try:
                ev = await asyncio.to_thread(next, it, None)
            except Exception as exc:
                raise map_bedrock_exception(self.name, exc) from exc
            if ev is None:
                break
            if "contentBlockDelta" in ev:
                delta = (ev["contentBlockDelta"] or {}).get("delta") or {}
                txt = delta.get("text")
                if txt:
                    acc_text.append(txt)
                    yield NormalizedChunk(content=txt)
            elif "messageStop" in ev:
                raw_sr = str((ev["messageStop"] or {}).get("stopReason", "end_turn"))
                stop_reason = _STOP_REASON_MAP.get(raw_sr, "stop")
            elif "metadata" in ev:
                raw_u = (ev["metadata"] or {}).get("usage") or {}
                if raw_u:
                    tin = int(raw_u.get("inputTokens", self.count_tokens(req)))
                    tout = int(raw_u.get("outputTokens", estimate_text_tokens("".join(acc_text))))
                    seen_usage = UsageInfo(
                        prompt_tokens=tin,
                        completion_tokens=tout,
                        total_tokens=int(raw_u.get("totalTokens", tin + tout)),
                        estimated=False,
                    )
        if seen_usage is None:
            tin = self.count_tokens(req)
            tout = estimate_text_tokens("".join(acc_text))
            seen_usage = UsageInfo(
                prompt_tokens=tin,
                completion_tokens=tout,
                total_tokens=tin + tout,
                estimated=True,
            )
        yield NormalizedChunk(finish_reason=stop_reason, usage=seen_usage)
