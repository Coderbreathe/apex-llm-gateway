# Apex LLM Gateway

A lean, self-hosted LLM reverse proxy built with **FastAPI**, **Redis**, and **OpenTelemetry**. Designed for OpenAI-compatible workloads with deterministic prompt caching, per-tenant token metering, automatic provider fallback, and structured observability.

## Architecture

```mermaid
flowchart LR
    Client["Client / App"] -->|POST /v1/chat/completions| Gateway["FastAPI Gateway"]
    Gateway --> Metering["Token Metering Middleware"]
    Gateway --> Cache["SemanticCache (SHA-256 + Cosine Stub)"]
    Cache -->|HIT| Client
    Cache -->|MISS| Router["Fallback Provider Router"]
    Router -->|Primary| Primary["Primary LLM Provider"]
    Router -->|429 / 5xx / Error| Fallback["Fallback LLM Provider"]
    Cache <-->|GET / SET| Redis[("Redis 7")]
    Metering -->|HINCRBY llm:usage:tenant| Redis
    Gateway -.->|Spans & JSON Logs| OTel["OpenTelemetry Collector"]
```

## Key Features

- **OpenAI-Compatible Proxy (`/v1/chat/completions`)**: Drop-in reverse proxy with Pydantic request validation and `/health` readiness checks.
- **Automatic Provider Fallback**: Routes across ordered primary and fallback providers when upstream returns `429`, `5xx`, or transport errors.
- **Redis Prompt Caching (`app/cache.py`)**: Deterministic SHA-256 hashing over `model`, `messages`, and `temperature`, paired with a `cosine_similarity` / `find_similar` stub interface for vector-backed semantic caching.
- **Per-Tenant Token Metering (`app/metering.py`)**: Starlette middleware that hashes tenant API keys (`Authorization: Bearer` or `X-API-Key`) and atomically tracks `prompt_tokens`, `completion_tokens`, `total_tokens`, and `requests` in Redis.
- **OpenTelemetry & JSON Logging (`app/telemetry.py`)**: Trace propagation with OTLP HTTP export support and single-line structured JSON logs enriched with `trace_id` and `span_id`.

## Project Structure

```text
apex-llm-gateway/
├── app/
│   ├── __init__.py
│   ├── cache.py
│   ├── main.py
│   ├── metering.py
│   └── telemetry.py
├── tests/
│   └── test_gateway.py
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── README.md
└── requirements.txt
```

## Quick Start (Docker Compose)

1. **Create your environment file:**

   ```bash
   cp .env.example .env
   ```

   Edit `.env` and set `PRIMARY_PROVIDER_API_KEY` (and optionally `FALLBACK_PROVIDER_URL` / `FALLBACK_PROVIDER_API_KEY`).

2. **Start the gateway and Redis 7:**

   ```bash
   docker compose up --build
   ```

3. **Verify health and send a chat completion request:**

   ```bash
   curl http://localhost:8000/health
   ```

   ```bash
   curl http://localhost:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer my-tenant-key" \
     -d '{
       "model": "gpt-4o-mini",
       "messages": [{"role": "user", "content": "Hello, Apex!"}]
     }'
   ```

## Running Unit Tests

```bash
pip install -r requirements.txt
pytest -v
```
