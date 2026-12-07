"""FastAPI HTTP & SSE gateway application."""

from __future__ import annotations

from sentinel.api.app import GatewayRuntime, create_app

__all__ = ["GatewayRuntime", "create_app"]
