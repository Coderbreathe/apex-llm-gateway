"""FastAPI middleware for per-tenant prompt and completion token metering in Redis."""

from __future__ import annotations

import hashlib
import json
import logging
from typing import Awaitable, Callable, Mapping

from redis.asyncio import Redis
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

logger = logging.getLogger("apex_llm_gateway.metering")


def extract_tenant_key(headers: Mapping[str, str]) -> str:
    """Extract and hash the tenant API key from Authorization or X-API-Key headers."""
    raw_key = headers.get("x-api-key")
    if not raw_key:
        auth_header = headers.get("authorization", "")
        if auth_header.lower().startswith("bearer "):
            raw_key = auth_header[7:].strip()

    if not raw_key:
        return "anonymous"

    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()[:16]


async def record_token_usage(
    redis_client: Redis,
    tenant_id: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    """Atomically increment per-tenant token and request counters in Redis."""
    usage_key = f"llm:usage:{tenant_id}"
    total_tokens = prompt_tokens + completion_tokens
    async with redis_client.pipeline(transaction=True) as pipe:
        pipe.hincrby(usage_key, "prompt_tokens", prompt_tokens)
        pipe.hincrby(usage_key, "completion_tokens", completion_tokens)
        pipe.hincrby(usage_key, "total_tokens", total_tokens)
        pipe.hincrby(usage_key, "requests", 1)
        await pipe.execute()


class TokenMeteringMiddleware(BaseHTTPMiddleware):
    """Middleware that records prompt and completion tokens per tenant API key."""

    def __init__(
        self,
        app: Callable[..., Awaitable[Response]],
        metered_path: str = "/v1/chat/completions",
    ) -> None:
        """Initialize the middleware for the target chat completions path."""
        super().__init__(app)
        self.metered_path = metered_path

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        """Forward the request and meter token usage from non-cached 200 JSON responses."""
        response = await call_next(request)

        if request.url.path != self.metered_path or response.status_code != 200:
            return response

        if response.headers.get("x-cache") == "HIT":
            return response

        body_chunks = [chunk async for chunk in response.body_iterator]
        body = b"".join(body_chunks)

        headers = dict(response.headers)
        headers.pop("content-length", None)
        rebuilt_response = Response(
            content=body,
            status_code=response.status_code,
            headers=headers,
            media_type=response.media_type,
        )

        redis_client: Redis | None = getattr(request.app.state, "redis", None)
        if redis_client is None:
            return rebuilt_response

        try:
            payload = json.loads(body)
            usage = payload.get("usage")
            if isinstance(usage, dict):
                prompt_tokens = int(usage.get("prompt_tokens", 0))
                completion_tokens = int(usage.get("completion_tokens", 0))
                tenant_id = extract_tenant_key(request.headers)
                await record_token_usage(
                    redis_client=redis_client,
                    tenant_id=tenant_id,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                )
        except Exception:
            logger.warning("Failed to record token metering in Redis", exc_info=True)

        return rebuilt_response
