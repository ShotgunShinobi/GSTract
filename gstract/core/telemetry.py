"""Optional OpenTelemetry tracing.

Tracing is on only when the `otel` extra is installed and OTEL_EXPORTER_OTLP_ENDPOINT is set (any OTLP/HTTP
collector: Jaeger, Grafana Tempo, Langfuse's OTel endpoint). Otherwise every call is a cheap no-op.

Spans carry ids, strategy and model names, token counts, cost and status. They never carry document text or
extracted values: a trace backend is not a place for invoice contents.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

log = logging.getLogger(__name__)

_state: dict[str, Any] = {"ready": False, "tracer": None}
_PRIMITIVES = (str, bool, int, float)


def tracer() -> Any:
    if _state["ready"]:
        return _state["tracer"]
    _state["ready"] = True
    if not os.environ.get("OTEL_EXPORTER_OTLP_ENDPOINT"):
        return None
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        log.warning("OTEL_EXPORTER_OTLP_ENDPOINT is set but the otel extra is not installed; tracing is off")
        return None
    provider = TracerProvider(resource=Resource.create({"service.name": os.environ.get("OTEL_SERVICE_NAME", "gstract")}))
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
    trace.set_tracer_provider(provider)
    _state["tracer"] = trace.get_tracer("gstract")
    return _state["tracer"]


def set_attrs(span: Any, **attrs: Any) -> None:
    if span is None:
        return
    for k, v in attrs.items():
        if isinstance(v, _PRIMITIVES):
            span.set_attribute(f"gstract.{k}", v)


@contextmanager
def span(name: str, **attrs: Any) -> Iterator[Any]:
    """Start a span (or do nothing). Yields the span, or None when tracing is off."""
    t = tracer()
    if t is None:
        yield None
        return
    with t.start_as_current_span(name) as s:
        set_attrs(s, **attrs)
        yield s
