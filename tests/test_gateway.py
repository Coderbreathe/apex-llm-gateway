"""Unit tests for Apex LLM Gateway caching and token metering."""

from __future__ import annotations

import json
from collections import defaultdict
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient

from app.cache import SemanticCache, cosine_similarity
from app.main import ProviderConfig, app
from app.metering import extract_tenant_key


class FakePipeline:
    """In-memory async Redis pipeline supporting HINCRBY operations."""

    def __init__(self, hashes: dict[str, dict[str, int]]) -> None:
        self._hashes = hashes
        self._ops: list[tuple[str, str, int]] = []

    async def __aenter__(self) -> FakePipeline:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    def hincrby(self, key: str, field: str, amount: int) -> FakePipeline:
        """Queue an atomic hash field increment."""
        self._ops.append((key, field, amount))
        return self

    async def execute(self) -> list[int]:
        """Apply queued increments and return updated values."""
        results: list[int] = []
        for key, field, amount in self._ops:
            self._hashes[key][field] += amount
            results.append(self._hashes[key][field])
        self._ops.clear()
        return results


class FakeRedis:
    """Minimal in-memory async Redis stub for unit testing."""

    def __init__(self) -> None:
        self.kv: dict[str, bytes] = {}
        self.hashes: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    async def ping(self) -> bool:
        """Simulate a healthy Redis PING response."""
        return True

    async def get(self, key: str) -> bytes | None:
        """Return stored bytes for a key or None."""
        return self.kv.get(key)

    async def set(self, key: str, value: str | bytes, ex: int | None = None) -> bool:
        """Store a value by key."""
        _ = ex
        self.kv[key] = value.encode("utf-8") if isinstance(value, str) else value
        return True

    def pipeline(self, transaction: bool = True) -> FakePipeline:
        """Return an async pipeline context manager."""
        _ = transaction
        return FakePipeline(self.hashes)


def _sample_completion_response(content: str = "Hello!") -> dict[str, Any]:
    """Build a standard OpenAI-compatible chat completion payload."""
    return {
        "id": "chatcmpl-test-123",
        "object": "chat.completion",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 12,
            "completion_tokens": 8,
            "total_tokens": 20,
        },
    }


@pytest.fixture()
def gateway_env() -> tuple[TestClient, FakeRedis, list[int]]:
    """Configure app state with FakeRedis and a mocked upstream HTTP transport."""
    fake_redis = FakeRedis()
    upstream_calls = [0]

    def handler(request: httpx.Request) -> httpx.Response:
        upstream_calls[0] += 1
        return httpx.Response(200, json=_sample_completion_response())

    app.state.redis = fake_redis
    app.state.cache = SemanticCache(redis_client=fake_redis, ttl_seconds=60)  # type: ignore[arg-type]
    app.state.http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app.state.providers = [
        ProviderConfig(
            name="mock-primary",
            base_url="https://mock.llm.local/v1",
            api_key="upstream-key",
        )
    ]

    client = TestClient(app)
    return client, fake_redis, upstream_calls


def test_cache_miss_then_hit(gateway_env: tuple[TestClient, FakeRedis, list[int]]) -> None:
    """Verify first request misses cache and second identical request hits Redis cache."""
    client, _, upstream_calls = gateway_env
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "temperature": 0.0,
    }

    first = client.post("/v1/chat/completions", json=payload)
    assert first.status_code == 200
    assert first.headers["x-cache"] == "MISS"
    assert first.headers["x-provider"] == "mock-primary"
    assert upstream_calls[0] == 1

    second = client.post("/v1/chat/completions", json=payload)
    assert second.status_code == 200
    assert second.headers["x-cache"] == "HIT"
    assert second.json() == first.json()
    assert upstream_calls[0] == 1


def test_cosine_similarity_interface() -> None:
    """Verify cosine similarity math and dimension validation."""
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == pytest.approx(1.0)
    assert cosine_similarity([1.0, 0.0], [0.0, 1.0]) == pytest.approx(0.0)
    assert cosine_similarity([0.0, 0.0], [1.0, 1.0]) == 0.0

    with pytest.raises(ValueError):
        cosine_similarity([1.0], [1.0, 2.0])


def test_metering_tracks_tokens_per_tenant(
    gateway_env: tuple[TestClient, FakeRedis, list[int]],
) -> None:
    """Verify prompt and completion tokens are metered in Redis per tenant API key."""
    client, fake_redis, _ = gateway_env
    tenant_api_key = "tenant-secret-key-001"
    tenant_id = extract_tenant_key({"authorization": f"Bearer {tenant_api_key}"})

    response = client.post(
        "/v1/chat/completions",
        headers={"Authorization": f"Bearer {tenant_api_key}"},
        json={
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "Count my tokens"}],
        },
    )
    assert response.status_code == 200

    usage = fake_redis.hashes[f"llm:usage:{tenant_id}"]
    assert usage["prompt_tokens"] == 12
    assert usage["completion_tokens"] == 8
    assert usage["total_tokens"] == 20
    assert usage["requests"] == 1


def test_metering_skips_cache_hit_and_supports_anonymous(
    gateway_env: tuple[TestClient, FakeRedis, list[int]],
) -> None:
    """Verify anonymous requests are metered on MISS and not double-counted on HIT."""
    client, fake_redis, _ = gateway_env
    payload = {
        "model": "gpt-4o-mini",
        "messages": [{"role": "user", "content": "Anonymous prompt"}],
    }

    miss_resp = client.post("/v1/chat/completions", json=payload)
    assert miss_resp.status_code == 200
    assert miss_resp.headers["x-cache"] == "MISS"

    hit_resp = client.post("/v1/chat/completions", json=payload)
    assert hit_resp.status_code == 200
    assert hit_resp.headers["x-cache"] == "HIT"

    anon_usage = fake_redis.hashes["llm:usage:anonymous"]
    assert anon_usage["prompt_tokens"] == 12
    assert anon_usage["completion_tokens"] == 8
    assert anon_usage["requests"] == 1
