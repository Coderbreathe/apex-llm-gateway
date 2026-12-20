"""FastAPI reverse proxy for OpenAI-compatible LLM providers with caching and fallback."""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis

from app.cache import SemanticCache
from app.metering import TokenMeteringMiddleware
from app.telemetry import configure_logging, configure_telemetry, get_tracer

logger = logging.getLogger("apex_llm_gateway.main")


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for an upstream OpenAI-compatible LLM provider."""

    name: str
    base_url: str
    api_key: str
    timeout_s: float = 30.0


class ChatMessage(BaseModel):
    """Single message entry in an OpenAI-compatible chat completion request."""

    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    """Validated request body for /v1/chat/completions."""

    model_config = ConfigDict(extra="allow")

    model: str
    messages: list[ChatMessage] = Field(min_length=1)
    temperature: float = 1.0
    max_tokens: int | None = None
    stream: bool = False


def load_providers() -> list[ProviderConfig]:
    """Load ordered primary and fallback provider configurations from environment."""
    timeout = float(os.getenv("UPSTREAM_TIMEOUT_S", "30.0"))
    providers = [
        ProviderConfig(
            name=os.getenv("PRIMARY_PROVIDER_NAME", "openai-primary"),
            base_url=os.getenv("PRIMARY_PROVIDER_URL", "https://api.openai.com/v1").rstrip("/"),
            api_key=os.getenv("PRIMARY_PROVIDER_API_KEY", ""),
            timeout_s=timeout,
        )
    ]

    fallback_url = os.getenv("FALLBACK_PROVIDER_URL", "").strip()
    if fallback_url:
        providers.append(
            ProviderConfig(
                name=os.getenv("FALLBACK_PROVIDER_NAME", "openai-fallback"),
                base_url=fallback_url.rstrip("/"),
                api_key=os.getenv("FALLBACK_PROVIDER_API_KEY", ""),
                timeout_s=timeout,
            )
        )

    return providers


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Initialize and tear down telemetry, Redis, cache, and HTTP client resources."""
    configure_logging()
    configure_telemetry()

    redis_url = os.getenv("REDIS_URL", "redis://localhost:6379/0")
    cache_ttl = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
    similarity_threshold = float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.92"))

    redis_client = Redis.from_url(redis_url, decode_responses=False)
    http_client = httpx.AsyncClient()

    application.state.redis = redis_client
    application.state.cache = SemanticCache(
        redis_client=redis_client,
        ttl_seconds=cache_ttl,
        similarity_threshold=similarity_threshold,
    )
    application.state.http_client = http_client
    application.state.providers = load_providers()

    logger.info("Apex LLM Gateway started")
    try:
        yield
    finally:
        await http_client.aclose()
        await redis_client.aclose()
        logger.info("Apex LLM Gateway stopped")


app = FastAPI(
    title="Apex LLM Gateway",
    description="Self-hosted LLM reverse proxy with Redis caching, metering, and OpenTelemetry.",
    version="0.1.0",
    lifespan=lifespan,
)
app.add_middleware(TokenMeteringMiddleware)


async def forward_with_fallback(
    http_client: httpx.AsyncClient,
    providers: list[ProviderConfig],
    payload: dict[str, Any],
) -> tuple[dict[str, Any], str]:
    """Forward a chat completion request across configured providers with fallback."""
    tracer = get_tracer()
    last_error: str = "No providers configured"

    for provider in providers:
        url = f"{provider.base_url}/chat/completions"
        headers = {"Content-Type": "application/json"}
        if provider.api_key:
            headers["Authorization"] = f"Bearer {provider.api_key}"

        with tracer.start_as_current_span("llm.provider.request") as span:
            span.set_attribute("llm.provider", provider.name)
            span.set_attribute("llm.model", str(payload.get("model", "")))

            try:
                response = await http_client.post(
                    url,
                    json=payload,
                    headers=headers,
                    timeout=provider.timeout_s,
                )
                if response.status_code == 429 or response.status_code >= 500:
                    last_error = f"{provider.name} returned HTTP {response.status_code}"
                    span.set_attribute("error", True)
                    logger.warning("Upstream provider degraded: %s", last_error)
                    continue

                if response.status_code >= 400:
                    raise HTTPException(
                        status_code=response.status_code,
                        detail=response.text,
                    )

                return response.json(), provider.name
            except httpx.HTTPError as exc:
                last_error = f"{provider.name} transport error: {exc}"
                span.set_attribute("error", True)
                logger.warning("Upstream request failed: %s", last_error)

    raise HTTPException(status_code=502, detail=f"All upstream providers failed: {last_error}")


@app.get("/health")
async def health(request: Request) -> JSONResponse:
    """Report gateway and Redis health status."""
    redis_client: Redis | None = getattr(request.app.state, "redis", None)
    redis_status = "disconnected"
    if redis_client is not None:
        try:
            if await redis_client.ping():
                redis_status = "connected"
        except Exception:
            redis_status = "error"

    status_code = 200 if redis_status == "connected" else 503
    return JSONResponse(
        status_code=status_code,
        content={"status": "ok" if status_code == 200 else "degraded", "redis": redis_status},
    )


@app.post("/v1/chat/completions")
async def chat_completions(
    body: ChatCompletionRequest,
    request: Request,
) -> JSONResponse:
    """Proxy OpenAI-compatible chat completions with Redis caching and fallback routing."""
    payload = body.model_dump(exclude_none=True)
    tracer = get_tracer()

    with tracer.start_as_current_span("llm.gateway.chat_completions") as span:
        span.set_attribute("llm.model", body.model)

        cache: SemanticCache | None = getattr(request.app.state, "cache", None)
        if cache is not None and not body.stream:
            try:
                cached = await cache.get(payload)
                if cached is not None:
                    span.set_attribute("llm.cache_hit", True)
                    return JSONResponse(content=cached, headers={"X-Cache": "HIT"})
            except Exception:
                logger.warning("Cache lookup failed; bypassing cache", exc_info=True)

        span.set_attribute("llm.cache_hit", False)
        providers: list[ProviderConfig] = getattr(request.app.state, "providers", [])
        http_client: httpx.AsyncClient = request.app.state.http_client

        result, provider_name = await forward_with_fallback(
            http_client=http_client,
            providers=providers,
            payload=payload,
        )

        if cache is not None and not body.stream:
            try:
                await cache.set(payload, result)
            except Exception:
                logger.warning("Cache write failed", exc_info=True)

        return JSONResponse(
            content=result,
            headers={"X-Cache": "MISS", "X-Provider": provider_name},
        )
