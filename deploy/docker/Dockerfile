# Hardened multi-stage non-root Dockerfile for Sentinel LLM Gateway (Section 11 & 17)
FROM python:3.12-slim-bookworm AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build
RUN apt-get update && apt-get install -y --no-install-recommends gcc && rm -rf /var/lib/apt/lists/*
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[postgres,kafka,aws]"

FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    SENTINEL_HOST="0.0.0.0" \
    SENTINEL_PORT="8080"

RUN groupadd --gid 10001 sentinel \
    && useradd --uid 10001 --gid 10001 --shell /usr/sbin/nologin --create-home sentinel \
    && mkdir -p /app /tmp/sentinel \
    && chown -R sentinel:sentinel /app /tmp/sentinel

WORKDIR /app
COPY --from=builder /opt/venv /opt/venv
COPY --chown=sentinel:sentinel src ./src
COPY --chown=sentinel:sentinel alembic.ini ./
COPY --chown=sentinel:sentinel alembic ./alembic

USER 10001:10001
EXPOSE 8080

HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/healthz', timeout=2)"

ENTRYPOINT ["uvicorn", "sentinel.api.app:app", "--host", "0.0.0.0", "--port", "8080", "--timeout-graceful-shutdown", "30"]
