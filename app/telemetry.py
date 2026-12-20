"""OpenTelemetry tracing and structured JSON logging configuration."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

from opentelemetry import trace
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter


class JsonFormatter(logging.Formatter):
    """Format log records as single-line JSON with active OpenTelemetry trace context."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a log record into a structured JSON string."""
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }

        span = trace.get_current_span()
        span_ctx = span.get_span_context()
        if span_ctx.is_valid:
            payload["trace_id"] = format(span_ctx.trace_id, "032x")
            payload["span_id"] = format(span_ctx.span_id, "016x")

        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)

        return json.dumps(payload, default=str)


def configure_logging(level: str | None = None) -> logging.Logger:
    """Configure root structured JSON logging and return the gateway logger."""
    log_level = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(JsonFormatter())

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level)

    return logging.getLogger("apex_llm_gateway")


def configure_telemetry(
    service_name: str | None = None,
    otlp_endpoint: str | None = None,
) -> trace.Tracer:
    """Initialize the OpenTelemetry tracer provider and return a configured tracer."""
    resolved_service = service_name or os.getenv("OTEL_SERVICE_NAME", "apex-llm-gateway")
    resolved_endpoint = otlp_endpoint or os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")

    resource = Resource.create({"service.name": resolved_service})
    provider = TracerProvider(resource=resource)

    if resolved_endpoint:
        exporter = OTLPSpanExporter(endpoint=resolved_endpoint)
        provider.add_span_processor(BatchSpanProcessor(exporter))
    elif os.getenv("OTEL_CONSOLE_EXPORT", "false").lower() == "true":
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)
    return trace.get_tracer(resolved_service)


def get_tracer(name: str = "apex-llm-gateway") -> trace.Tracer:
    """Return an OpenTelemetry tracer for the given instrumentation scope."""
    return trace.get_tracer(name)
