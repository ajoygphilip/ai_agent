from dataclasses import dataclass, field
import time
from typing import Any, Literal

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
