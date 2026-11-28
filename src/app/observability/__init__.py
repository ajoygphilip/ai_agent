import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
import asyncio
from collections.abc import AsyncGenerator
from app.observability.models import Span

_current_span_id: ContextVar[str | None] = ContextVar("current_span_id", default=None)
_current_trace_id: ContextVar[str | None] = ContextVar("current_trace_id", default=None)

def emit(record: Span) -> None:
    try:
        print(record)
        # print("emitting", json.dumps(record, default=str))
        pass #todo: implement later
    except:
         pass


@asynccontextmanager
async def span(name: str, **attrs)->AsyncGenerator:
    start_time = time.time()
    t0 = time.perf_counter_ns()
    span_id = uuid.uuid4().hex[:16]
    parent_id = _current_span_id.get()
    
    trace_id = _current_trace_id.get() or uuid.uuid4().hex

    token_span = _current_span_id.set(span_id)
    token_trace = _current_trace_id.set(trace_id)

    rec = Span(
        trace_id=trace_id,
        span_id=span_id,
        parent_id=parent_id,
        name=name,
        start_time=start_time,
        attrs=dict(attrs),
    )
    try:
        yield rec
        if rec.status is None:
            rec.status = "ok"
    except asyncio.CancelledError: 
            rec.status = "cancelled"
            raise
    except (BaseException,Exception) as e:
        rec.status = "error"
        rec.error = type(e).__name__
        rec.error_message = str(e)
        raise
    finally:
        rec.end_time = time.time()
        rec.duration_ms = round((time.perf_counter_ns() - t0) / 1_000_000, 3)
        _current_span_id.reset(token_span)
        _current_trace_id.reset(token_trace)
        emit(rec)


__all__ = ["span"]
