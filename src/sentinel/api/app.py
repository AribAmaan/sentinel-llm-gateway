"""FastAPI application factory, lifecycle wiring, security middleware & graceful shutdown."""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from sentinel.accounting.prices import PriceBook
from sentinel.api.admin import router as admin_router
from sentinel.api.routes import router as data_router
from sentinel.auth.keys import AuthService
from sentinel.cache.embeddings import build_embedder
from sentinel.cache.semantic import GuardedSemanticCache
from sentinel.config import Settings, get_settings
from sentinel.db.store import ControlPlaneStore
from sentinel.events.producer import EventProducer
from sentinel.guard.injection.classifier import InjectionClassifier
from sentinel.guard.injection.heuristics import HeuristicScanner
from sentinel.guard.injection.pipeline import InjectionPipeline
from sentinel.guard.output import OutputGuard
from sentinel.guard.pii.detectors import PIIDetector
from sentinel.guard.pii.tokenizer import PIITokenizer
from sentinel.limits.budget import BudgetManager
from sentinel.limits.rate_limiter import RateLimiter
from sentinel.obs.metrics import SentinelMetrics
from sentinel.obs.tracing import OTLPTracer
from sentinel.providers.base import Provider
from sentinel.providers.bedrock import BedrockConverseProvider
from sentinel.providers.mock import MockConfig, MockProvider
from sentinel.providers.openai_compat import OpenAICompatProvider
from sentinel.routing.circuit_breaker import CircuitBreakerRegistry
from sentinel.routing.policies import Router
from sentinel.schemas import TenantPolicy

logger = logging.getLogger("sentinel")


class GatewayRuntime:
    """Explicit dependency container (avoids hidden global state across tests & workers)."""

    def __init__(
        self,
        settings: Settings,
        *,
        providers_override: dict[str, Provider] | None = None,
        redis_client: Any | None = None,
    ) -> None:
        self.settings = settings
        self.draining: bool = False
        self.inflight_count: int = 0
        self._inflight_zero = asyncio.Event()
        self._inflight_zero.set()
        self.global_sem = asyncio.Semaphore(settings.global_max_inflight)
        self._tenant_sems: dict[tuple[str, int], asyncio.Semaphore] = {}

        self.metrics = SentinelMetrics()
        self.tracer = OTLPTracer(settings.otlp_endpoint, settings.otlp_auth_header)
        self.store = ControlPlaneStore(settings.database_url)
        self.store.init_schema()
        self.redis = redis_client

        self.auth = AuthService(
            self.store,
            pepper=settings.key_hash_pepper,
            cache_ttl_s=settings.auth_cache_ttl_s,
        )
        self.price_book = PriceBook(self.store)
        self.rate_limiter = RateLimiter(redis_client=self.redis)
        self.budget = BudgetManager(redis_client=self.redis)

        self.pii_detector = PIIDetector(max_chars=settings.pii_regex_max_chars)
        self.pii = PIITokenizer(self.pii_detector)

        clf_path = settings.resolve_path(settings.injection_classifier_model_path)
        onnx_path = (
            settings.resolve_path(settings.injection_onnx_model_path)
            if settings.injection_onnx_model_path.strip()
            else None
        )
        self.injection = InjectionPipeline(
            heuristics=HeuristicScanner(),
            classifier=InjectionClassifier(clf_path, onnx_model_path=onnx_path),
        )
        self.output_guard = OutputGuard(self.pii_detector)

        embedder = build_embedder(
            settings.cache_embed_backend,
            model_name=settings.cache_embed_model,
            dim=settings.cache_embed_dim,
        )
        self.cache = GuardedSemanticCache(
            embedder=embedder,
            redis_client=self.redis,
            max_entries=settings.cache_max_entries,
        )

        self.providers: dict[str, Provider] = (
            dict(providers_override) if providers_override is not None else self._build_providers()
        )
        self.breakers = CircuitBreakerRegistry(recovery_timeout_s=5.0)
        for pname in self.providers:
            self.breakers.get(pname)
            self.metrics.circuit_breaker_state.labels(provider=pname).set(0)

        self.router = Router(
            breakers=self.breakers,
            price_book=self.price_book,
            available_providers=set(self.providers),
        )
        self.events = EventProducer(
            metrics=self.metrics,
            kafka_enabled=settings.kafka_enabled,
            bootstrap_servers=settings.kafka_bootstrap_servers,
            topic=settings.kafka_topic,
            linger_ms=settings.kafka_linger_ms,
            compression=settings.kafka_compression,
            spool_path=settings.resolve_path(settings.event_spool_path),
            spool_enabled=settings.event_spool_enabled,
            buffer_size=settings.event_buffer_size,
        )
        self.demo_tenant_id: str | None = None
        if settings.bootstrap_demo and settings.env != "prod":
            self._ensure_demo_tenant()

    def _build_providers(self) -> dict[str, Provider]:
        s = self.settings
        allowed = s.allowed_hosts_set()
        provs: dict[str, Provider] = {}
        if s.mock_enabled:
            if s.mock_base_url:
                provs["mock-primary"] = OpenAICompatProvider(
                    name="mock-primary",
                    base_url=s.mock_base_url,
                    api_key="mock",
                    allowed_hosts=allowed,
                )
            else:
                provs["mock-primary"] = MockProvider(
                    name="mock-primary",
                    config=MockConfig(
                        latency_ms=s.mock_latency_ms,
                        ttft_ms=s.mock_ttft_ms,
                        tokens_per_sec=s.mock_tokens_per_sec,
                        error_rate=s.mock_error_rate,
                        vulnerable=s.mock_vulnerable,
                    ),
                )
            provs["mock-fallback"] = MockProvider(
                name="mock-fallback",
                config=MockConfig(
                    latency_ms=max(1.0, s.mock_latency_ms),
                    ttft_ms=max(1.0, s.mock_ttft_ms),
                    tokens_per_sec=s.mock_tokens_per_sec,
                    error_rate=0.0,
                    vulnerable=s.mock_vulnerable,
                ),
            )
            provs["mock-private"] = MockProvider(
                name="mock-private",
                config=MockConfig(
                    latency_ms=max(1.0, s.mock_latency_ms * 0.7),
                    ttft_ms=max(1.0, s.mock_ttft_ms * 0.7),
                    tokens_per_sec=s.mock_tokens_per_sec * 1.2,
                    error_rate=0.0,
                    vulnerable=s.mock_vulnerable,
                ),
            )
        if s.openai_api_key:
            provs["openai"] = OpenAICompatProvider(
                name="openai",
                base_url=s.openai_base_url,
                api_key=s.openai_api_key,
                allowed_hosts=allowed,
            )
        if s.vllm_base_url:
            provs["vllm"] = OpenAICompatProvider(
                name="vllm",
                base_url=s.vllm_base_url,
                api_key=s.vllm_api_key,
                allowed_hosts=allowed,
            )
        if s.nvidia_api_key:
            provs["nvidia"] = OpenAICompatProvider(
                name="nvidia",
                base_url=s.nvidia_base_url,
                api_key=s.nvidia_api_key,
                allowed_hosts=allowed,
            )
        if s.bedrock_enabled:
            provs["bedrock"] = BedrockConverseProvider(
                name="bedrock",
                region_name=s.aws_region,
            )
        return provs

    def _ensure_demo_tenant(self) -> None:
        existing = self.store.get_tenant_by_name(self.settings.demo_tenant_name)
        if existing is None:
            policy = TenantPolicy()
            policy.limits.monthly_budget_usd = self.settings.demo_monthly_budget_usd
            existing = self.store.create_tenant(
                name=self.settings.demo_tenant_name,
                policy=policy,
                monthly_budget_usd=self.settings.demo_monthly_budget_usd,
            )
            self.auth.create_key(existing.id, explicit_raw_key=self.settings.demo_api_key)
        self.demo_tenant_id = existing.id

    def tenant_semaphore(self, tenant_id: str, limit: int) -> asyncio.Semaphore:
        key = (tenant_id, limit)
        sem = self._tenant_sems.get(key)
        if sem is None:
            sem = asyncio.Semaphore(limit)
            self._tenant_sems[key] = sem
        return sem

    def enter_request(self) -> None:
        self.inflight_count += 1
        self._inflight_zero.clear()
        self.metrics.inflight_requests.set(self.inflight_count)

    def exit_request(self) -> None:
        self.inflight_count = max(0, self.inflight_count - 1)
        self.metrics.inflight_requests.set(self.inflight_count)
        if self.inflight_count == 0:
            self._inflight_zero.set()

    async def start(self) -> None:
        if self.redis is None and self.settings.redis_url:
            try:
                import redis.asyncio as aioredis

                client = aioredis.from_url(
                    self.settings.redis_url,
                    socket_connect_timeout=self.settings.redis_socket_timeout_s,
                    socket_timeout=self.settings.redis_socket_timeout_s,
                )
                await client.ping()
                self.redis = client
                self.rate_limiter = RateLimiter(redis_client=client)
                self.budget = BudgetManager(redis_client=client)
                self.cache.exact._redis = client
            except Exception as exc:
                logger.warning("Redis unavailable at %s (%s); using local engine", self.settings.redis_url, exc)
        await self.events.start()

    async def shutdown(self) -> None:
        """Graceful shutdown: mark not-ready, drain in-flight streams, flush events & close pools."""
        self.draining = True
        if self.inflight_count > 0:
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(
                    self._inflight_zero.wait(),
                    timeout=self.settings.shutdown_grace_seconds,
                )
        await self.events.stop()
        await self.tracer.aclose()
        for prov in self.providers.values():
            aclose = getattr(prov, "aclose", None)
            if callable(aclose):
                with contextlib.suppress(Exception):
                    await aclose()
        if self.redis is not None:
            with contextlib.suppress(Exception):
                await self.redis.aclose()
        self.store.close()


class SecurityAndBackpressureMiddleware:
    """Pure ASGI middleware: zero SSE buffering, strips spoofed `x-sentinel-*`, enforces body cap & tracks inflight."""

    def __init__(self, app_inner: ASGIApp) -> None:
        self.app_inner = app_inner

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app_inner(scope, receive, send)
            return

        rt: GatewayRuntime = scope["app"].state.runtime
        path: str = scope.get("path", "")
        method: str = scope.get("method", "GET")

        # 1. Strip client-supplied internal `x-sentinel-*` headers (Section 17 anti-spoofing)
        raw_headers: list[tuple[bytes, bytes]] = list(scope.get("headers") or [])
        cleaned_headers: list[tuple[bytes, bytes]] = []
        content_length: int | None = None
        for k, v in raw_headers:
            kl = k.lower()
            if kl.startswith(b"x-sentinel-"):
                continue
            if kl == b"content-length":
                with contextlib.suppress(ValueError):
                    content_length = int(v.decode("ascii"))
            cleaned_headers.append((k, v))
        scope["headers"] = cleaned_headers

        # 2. Assign authoritative server-side request ID
        req_id = f"req_{uuid.uuid4().hex[:16]}"
        scope.setdefault("state", {})["request_id"] = req_id

        # 3. Enforce max body size (413 Payload Too Large — Section 17)
        max_bytes = rt.settings.max_body_bytes
        if content_length is not None and content_length > max_bytes:
            resp = JSONResponse(
                status_code=413,
                content={
                    "error": {
                        "message": f"Request body exceeds limit of {max_bytes} bytes",
                        "type": "payload_too_large",
                        "code": "payload_too_large",
                    }
                },
                headers={"x-sentinel-request-id": req_id},
            )
            await resp(scope, receive, send)
            return

        async def _send_with_req_id(message: Message) -> None:
            if message["type"] == "http.response.start":
                hdrs = list(message.get("headers") or [])
                if not any(k.lower() == b"x-sentinel-request-id" for k, _ in hdrs):
                    hdrs.append((b"x-sentinel-request-id", req_id.encode("ascii")))
                message["headers"] = hdrs
            await send(message)

        # Probes & metrics bypass backpressure semaphore so K8s never kills a busy pod
        if path in {"/healthz", "/readyz", "/metrics"}:
            await self.app_inner(scope, receive, _send_with_req_id)
            return

        # 4. Also guard actual body bytes on POST/PUT/PATCH (catches chunked AND spoofed small Content-Length)
        replay_body: bytes | None = None
        if method in {"POST", "PUT", "PATCH"}:
            chunks: list[bytes] = []
            total_seen = 0
            while True:
                msg = await receive()
                if msg["type"] == "http.disconnect":
                    return
                body_part = msg.get("body", b"")
                total_seen += len(body_part)
                if total_seen > max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "error": {
                                "message": f"Request body exceeds limit of {max_bytes} bytes",
                                "type": "payload_too_large",
                                "code": "payload_too_large",
                            }
                        },
                        headers={"x-sentinel-request-id": req_id},
                    )
                    await resp(scope, receive, send)
                    return
                chunks.append(body_part)
                if not msg.get("more_body", False):
                    break
            replay_body = chunks[0] if len(chunks) == 1 else b"".join(chunks)

        body_sent = False

        async def _guarded_receive() -> Message:
            nonlocal body_sent
            if replay_body is not None:
                if not body_sent:
                    body_sent = True
                    return {"type": "http.request", "body": replay_body, "more_body": False}
                return await receive()
            return await receive()

        # 5. Global backpressure semaphore + accurate streaming inflight gauge (for K8s HPA!)
        if rt.global_sem.locked():
            resp = JSONResponse(
                status_code=503,
                content={
                    "error": {
                        "message": "Gateway overloaded (backpressure cap reached)",
                        "type": "server_overloaded",
                        "code": "backpressure_limit",
                    }
                },
                headers={"x-sentinel-request-id": req_id, "retry-after": "1"},
            )
            await resp(scope, receive, send)
            return

        await rt.global_sem.acquire()
        rt.enter_request()
        try:
            await self.app_inner(scope, _guarded_receive, _send_with_req_id)
        finally:
            rt.exit_request()
            rt.global_sem.release()


def create_app(
    settings: Settings | None = None,
    *,
    providers_override: dict[str, Provider] | None = None,
    redis_client: Any | None = None,
) -> FastAPI:
    """Instantiate a fully wired Sentinel FastAPI application."""
    cfg = settings or get_settings()
    runtime = GatewayRuntime(
        cfg,
        providers_override=providers_override,
        redis_client=redis_client,
    )

    @asynccontextmanager
    async def _lifespan(app_inst: FastAPI) -> AsyncIterator[None]:
        await runtime.start()

        def _handle_sigterm(*_args: Any) -> None:
            runtime.draining = True

        with contextlib.suppress(Exception):
            signal.signal(signal.SIGTERM, _handle_sigterm)
        try:
            yield
        finally:
            await runtime.shutdown()

    application = FastAPI(
        title="Sentinel LLM Gateway",
        version="1.0.0",
        description=(
            "OpenAI-compatible LLM gateway with multi-provider routing, guarded semantic cache, "
            "reversible streaming Indian PII redaction, layered prompt-injection defence, "
            "atomic Redis rate limits & budget reservations, and Kafka->Spark analytics."
        ),
        lifespan=_lifespan,
    )
    application.state.runtime = runtime
    application.add_middleware(SecurityAndBackpressureMiddleware)
    application.include_router(data_router)
    application.include_router(admin_router)
    return application


_DEFAULT_APP: FastAPI | None = None


def __getattr__(name: str) -> Any:
    """Lazily instantiate default ASGI `app` so importing `create_app` has zero DB side effects."""
    global _DEFAULT_APP
    if name == "app":
        if _DEFAULT_APP is None:
            _DEFAULT_APP = create_app()
        return _DEFAULT_APP
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main() -> None:
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "sentinel.api.app:app",
        host=cfg.host,
        port=cfg.port,
        log_level=cfg.log_level.lower(),
        timeout_graceful_shutdown=int(cfg.shutdown_grace_seconds),
    )


if __name__ == "__main__":
    main()
