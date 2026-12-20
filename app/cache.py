"""Redis caching layer with SHA-256 prompt hashing and cosine-similarity stub."""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Sequence

from redis.asyncio import Redis


def cosine_similarity(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length embedding vectors."""
    if len(vec_a) != len(vec_b):
        raise ValueError("Embedding vectors must have the same length.")
    if not vec_a:
        return 0.0

    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0

    return dot_product / (norm_a * norm_b)


class SemanticCache:
    """Redis-backed LLM response cache with exact SHA-256 and semantic lookup hooks."""

    def __init__(
        self,
        redis_client: Redis,
        ttl_seconds: int = 3600,
        similarity_threshold: float = 0.92,
        key_prefix: str = "llm:cache:",
    ) -> None:
        """Initialize the cache with an async Redis client and TTL configuration."""
        self.redis = redis_client
        self.ttl_seconds = ttl_seconds
        self.similarity_threshold = similarity_threshold
        self.key_prefix = key_prefix

    def build_cache_key(self, payload: dict[str, Any]) -> str:
        """Build a deterministic SHA-256 Redis key from model, messages, and temperature."""
        canonical_input = {
            "model": payload.get("model", ""),
            "messages": payload.get("messages", []),
            "temperature": payload.get("temperature", 1.0),
        }
        serialized = json.dumps(canonical_input, sort_keys=True, separators=(",", ":"))
        digest = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        return f"{self.key_prefix}{digest}"

    async def get(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Return a cached completion payload via exact hash or semantic similarity stub."""
        key = self.build_cache_key(payload)
        raw_value = await self.redis.get(key)
        if raw_value is not None:
            data = raw_value.decode("utf-8") if isinstance(raw_value, bytes) else raw_value
            return json.loads(data)

        return await self.find_similar(payload)

    async def set(
        self,
        payload: dict[str, Any],
        response: dict[str, Any],
        ttl_seconds: int | None = None,
    ) -> None:
        """Store an LLM completion payload in Redis with an expiration TTL."""
        key = self.build_cache_key(payload)
        ttl = ttl_seconds if ttl_seconds is not None else self.ttl_seconds
        await self.redis.set(key, json.dumps(response), ex=ttl)

    async def compute_embedding(self, text: str) -> list[float]:
        """Stub interface for generating vector embeddings from prompt text.

        Override or replace this method with an embedding provider (e.g., OpenAI
        embeddings or a local sentence-transformers model) to enable semantic matching.
        """
        raise NotImplementedError("Embedding backend is not configured.")

    async def find_similar(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        """Stub interface for cosine-similarity cache lookup on near-duplicate prompts.

        Implementations should embed the prompt via ``compute_embedding``, compare
        against stored vectors using ``cosine_similarity``, and return the best match
        when its score meets ``self.similarity_threshold``.
        """
        _ = payload
        return None
