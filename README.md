# Apex LLM Gateway

A self-hosted, OpenAI-compatible LLM reverse proxy that eliminates duplicate inference costs, prevents single-provider outages, and meters per-tenant token usage at the edge.

[![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Redis 7](https://img.shields.io/badge/Redis-7-DC382D?logo=redis&logoColor=white)](https://redis.io/)
[![OpenTelemetry](https://img.shields.io/badge/OpenTelemetry-OTLP-425CC7?logo=opentelemetry&logoColor=white)](https://opentelemetry.io/)
[![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)](https://www.docker.com/)
[![Pytest](https://img.shields.io/badge/Tests-Pytest-0A9EDC?logo=pytest&logoColor=white)](https://docs.pytest.org/)

[Why It Exists](#why-this-project-exists) · [Architecture](#system-architecture) · [Features & Stack](#key-engineering-features--tech-stack) · [Sample Usage](#concrete-proof) · [Design Decisions](#architectural-decisions--trade-offs) · [Quick Start](#project-structure--frictionless-quick-start) · [Roadmap](#roadmap)

---

## Why This Project Exists

Calling LLM APIs directly from application services couples product code to a single vendor, repeats expensive inference on identical prompts, lacks per-tenant cost attribution, and hides upstream latency or rate-limit failures.

**Apex LLM Gateway** solves this by placing a lightweight, drop-in `/v1/chat/completions` proxy in front of any OpenAI-compatible provider. It caches deterministic responses in Redis, fails over automatically when a primary provider degrades, atomically meters token consumption per API key, and emits trace-correlated structured logs.

---

## System Architecture

```mermaid
flowchart LR
    Client["Client / App"] -->|POST /v1/chat/completions| Middleware["TokenMeteringMiddleware"]
    Middleware --> Gateway["FastAPI Route Handler"]
    Gateway -->|stream=false| Cache["SemanticCache (SHA-256 + Cosine Stub)"]
    Cache -->|HIT: X-Cache=HIT| Middleware
    Cache -->|MISS| Router["forward_with_fallback()"]
    Router -->|1. Primary| Primary["Primary LLM Provider"]
    Router -->|2. 429 / 5xx / HTTPError| Fallback["Fallback LLM Provider"]
    Primary -->|200 OK| CacheWrite["Cache SET (TTL)"]
    Fallback -->|200 OK| CacheWrite
    CacheWrite -->|X-Cache=MISS, X-Provider| Middleware
    Cache <-->|"GET / SET llm:cache:<sha256>"| Redis[("Redis 7")]
    Middleware -->|"HINCRBY llm:usage:<tenant_id> (MISS only)"| Redis
    Gateway -.->|Spans & JSON Logs| OTel["OpenTelemetry (OTLP / Console)"]
```

---

## Key Engineering Features & Tech Stack

- **OpenAI-Compatible Validation (`app/main.py`)**: Uses Pydantic v2 (`ChatCompletionRequest` with `ConfigDict(extra="allow")`) to enforce `model` and non-empty `messages` while forwarding provider-specific parameters transparently.
- **Resilient Provider Fallback (`forward_with_fallback`)**: Shares a connection-pooled `httpx.AsyncClient` across ordered `ProviderConfig` targets, failing over on HTTP `429`, `5xx`, or `httpx.HTTPError` while passing through client `4xx` errors immediately and returning `502` only when all upstreams fail.
- **Deterministic Caching + Semantic Hook (`app/cache.py`)**: Hashes canonical `(model, messages, temperature)` JSON into `llm:cache:<sha256>` keys with configurable TTL, degrades gracefully on Redis errors, and provides `cosine_similarity`, `compute_embedding`, and `find_similar` interfaces for vector-backed semantic lookup.
- **Atomic Per-Tenant Token Metering (`app/metering.py`)**: `TokenMeteringMiddleware` hashes `X-API-Key` or `Authorization: Bearer` tokens (falling back to `anonymous`) and runs a `MULTI/EXEC` Redis pipeline (`HINCRBY`) on `llm:usage:<tenant_id>` for `prompt_tokens`, `completion_tokens`, `total_tokens`, and `requests`—skipping `X-Cache: HIT` responses to prevent double-counting.
- **Trace-Correlated Observability (`app/telemetry.py`)**: Instruments gateway and provider calls with OpenTelemetry spans (`llm.gateway.chat_completions`, `llm.provider.request`) and formats single-line JSON logs enriched with active `trace_id` and `span_id`.
- **Isolated Unit Testing (`tests/test_gateway.py`)**: Exercises cache hits/misses, cosine similarity validation, and per-tenant/anonymous metering offline using `FastAPI TestClient`, `httpx.MockTransport`, and an in-memory `FakeRedis` stub.

| Layer | Technology | Purpose |
| :--- | :--- | :--- |
| **API & Validation** | FastAPI, Pydantic v2, Uvicorn | Async `/v1/chat/completions` and `/health` endpoints with schema validation |
| **Upstream Transport** | HTTPX (`httpx.AsyncClient`) | Connection-pooled async requests, timeouts, and transport error handling |
| **Cache & Metering** | Redis 7 (`redis.asyncio`) | TTL response caching (`llm:cache:*`) and atomic hash counters (`llm:usage:*`) |
| **Observability** | OpenTelemetry SDK + OTLP HTTP | Distributed tracing spans and `trace_id`-correlated JSON stdout logging |
| **Containerization** | Docker (`python:3.12-slim`), Compose | Reproducible gateway + Redis 7 stack gated on `service_healthy` |
| **Testing** | Pytest, `TestClient`, `MockTransport` | Deterministic unit tests without live Redis or upstream API keys |

---

## Concrete Proof

### 1. Chat Completion Request & Response (`POST /v1/chat/completions`)

```bash
curl -i http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer tenant-secret-key-001" \
  -d '{
    "model": "gpt-4o-mini",
    "messages": [{"role": "user", "content": "What is 2+2?"}],
    "temperature": 0.0
  }'
```

**First request (cache miss, routed to primary provider):**

```http
HTTP/1.1 200 OK
content-type: application/json
x-cache: MISS
x-provider: openai-primary
```

```json
{
  "id": "chatcmpl-test-123",
  "object": "chat.completion",
  "model": "gpt-4o-mini",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "4"
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 8,
    "total_tokens": 20
  }
}
```

**Second identical request:** returns the same JSON payload immediately with `x-cache: HIT`, bypassing upstream providers and skipping token metering.

### 2. Health Check (`GET /health`) & Redis Metering State

```bash
curl http://localhost:8000/health
# {"status":"ok","redis":"connected"}
```

For the request above, `TokenMeteringMiddleware` atomically updates `llm:usage:<sha256_prefix_16>` in Redis:

```text
HGETALL llm:usage:<tenant_id>
1) "prompt_tokens"     2) "12"
3) "completion_tokens" 4) "8"
5) "total_tokens"      6) "20"
7) "requests"          8) "1"
```

---

## Architectural Decisions & Trade-Offs

- **Single Redis 7 store for caching and metering**: Using `redis.asyncio` with `HINCRBY` transactions and key TTLs avoids operating a separate relational or time-series database in v1. This trades rich historical SQL querying for sub-millisecond atomic updates and minimal operational overhead.
- **Exact SHA-256 caching today, pluggable semantic lookup**: Canonicalizing `model`, `messages`, and `temperature` delivers zero-dependency, deterministic cache hits out of the box, while `SemanticCache.compute_embedding` and `find_similar` isolate future embedding-model latency and vector storage behind an async interface.
- **Fail-open caching, fail-fast client errors**: Redis read/write exceptions log a warning and fall through to upstream providers so cache instability never blocks inference. Conversely, non-`429` `4xx` responses are raised immediately rather than retrying fallback providers with invalid requests.
- **Non-streaming scope for cache and metering**: Both `SemanticCache` and `TokenMeteringMiddleware` target buffered `200` JSON responses (`stream=false`), keeping the middleware simple and avoiding SSE chunk reassembly overhead on the hot path.

---

## Project Structure & Frictionless Quick Start

```text
apex-llm-gateway/
├── app/
│   ├── __init__.py
│   ├── cache.py          # SHA-256 prompt cache & cosine similarity stub
│   ├── main.py           # FastAPI app, /health, /v1/chat/completions, fallback router
│   ├── metering.py       # Per-tenant API key hashing & Redis HINCRBY middleware
│   └── telemetry.py      # OpenTelemetry OTLP/console tracing & JSON log formatter
├── tests/
│   └── test_gateway.py   # Unit tests with FakeRedis & httpx.MockTransport
├── .env.example          # Environment configuration template
├── Dockerfile            # python:3.12-slim container image
├── docker-compose.yml    # Gateway + Redis 7 service definition
├── README.md
└── requirements.txt
```

### Run with Docker Compose

```bash
cp .env.example .env
# Edit .env and set PRIMARY_PROVIDER_API_KEY (and optional FALLBACK_PROVIDER_URL)

docker compose up --build
```

### Run Locally & Execute Unit Tests

```bash
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows:     .venv\Scripts\activate

pip install -r requirements.txt
pytest -v
```

To run the FastAPI server locally against a running Redis instance:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

---

## Roadmap

- [ ] **Vector-backed semantic caching**: Implement `SemanticCache.compute_embedding` and `find_similar` using an embedding provider or local model with Redis vector search.
- [ ] **SSE streaming support**: Support `stream=true` in `/v1/chat/completions` with pass-through `StreamingResponse` and chunk-level token usage extraction.
- [ ] **Per-tenant rate limiting & token quotas**: Enforce configurable RPM/TPM caps in `TokenMeteringMiddleware` using Redis sliding windows before forwarding upstream.
- [ ] **Usage & admin inspection endpoint**: Expose a `/v1/usage` endpoint to query per-tenant `llm:usage:*` counters and reset or export billing metrics.
