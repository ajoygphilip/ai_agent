import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

SpanStatus = Literal["ok", "error", "cancelled"]


@dataclass(slots=True)
class Span:
    trace_id: str
    span_id: str
    name: str
    start_time: float
    parent_id: str | None = None
    end_time: float | None = None
    duration_ms: float | None = None
    status: SpanStatus | None = None
    error: str | None = None
    error_message: str | None = None
    attrs: dict[str, Any] = field(default_factory=dict)
    enabled: bool = field(default=True, repr=False)

    def set(self, **attrs: Any) -> None:
        if self.enabled:
            self.attrs.update(attrs)


_NOOP_SPAN = Span(trace_id="", span_id="", name="", start_time=0.0, enabled=False)

Sink = Callable[["Span"], None]

__all__ = ["Span", "Sink"]
