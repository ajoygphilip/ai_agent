import time
import uuid
from contextlib import asynccontextmanager
from contextvars import ContextVar
import asyncio

_current_span_id: ContextVar[str | None] = ContextVar("current_span_id", default=None)
_current_trace_id: ContextVar[str | None] = ContextVar("current_trace_id", default=None)

def emit(record: dict) -> None:
    # print("emitting", json.dumps(record, default=str))
    pass #todo: implement later


@asynccontextmanager
async def span(name: str, **attrs):
    start_time = time.perf_counter()
    span_id = uuid.uuid4().hex[:6]
    parent_id = _current_span_id.get()
    
    trace_id = _current_trace_id.get() or uuid.uuid4().hex[:8]

    token_span = _current_span_id.set(span_id)
    token_trace = _current_trace_id.set(trace_id)

    rec = {
        **attrs,
        "trace_id": trace_id,
        "span_id": span_id,
        "parent_id": parent_id,
        "name": name,
        "start_time": start_time,
    }
    try:
        yield rec
        rec.setdefault("status", "ok")
    except Exception as e:
        rec["status"] = "error"
        rec["error"] = type(e).__name__
        rec["error_message"] = str(e)
        raise
    except asyncio.CancelledError: 
        rec["status"] = "cancelled"
        raise
    finally:
        rec["end_time"] = time.perf_counter()
        _current_span_id.reset(token_span)
        _current_trace_id.reset(token_trace)
        emit(rec)


__all__ = ["span"]
