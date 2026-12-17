import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import Any
from types import MethodType
from app.observability.models import _NOOP_SPAN, Sink, Span

from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode



_sink: ContextVar[Sink | None] = ContextVar("sink", default=None)
_current_span_id: ContextVar[str | None] = ContextVar("current_span_id", default=None)
_current_trace_id: ContextVar[str | None] = ContextVar("current_trace_id", default=None)

tracer = trace.get_tracer("my-app")


def set_sink(sink: Sink | None):
    return _sink.set(sink)


def reset_sink(token):
    _sink.reset(token)

def set_attributes(self, key=None, value=None, **kwargs):
    if key is not None:
        self.set_attribute(key, value)

    for k, v in kwargs.items():
        if v is not None:
            self.set_attribute(k, v)

@asynccontextmanager
async def span(name: str, **attrs) -> AsyncIterator[Any]:
    with tracer.start_as_current_span(name) as otel_span:
        otel_span.set =  MethodType(set_attributes,otel_span) # type: ignore
        for key, value in attrs.items():
            if value is not None:
                otel_span.set_attribute(key, value)

        try:
            yield otel_span
        except Exception as e:
            otel_span.record_exception(e)
            otel_span.set_status(
                Status(StatusCode.ERROR, str(e))
            )
            raise


__all__ = [
    "span",
    "Span",
    "Sink",
    "set_sink",
    "reset_sink",
]
