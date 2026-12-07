"""Lightweight timing spans for one agent request (no dependencies, safe to import from any tool).

A span records: operation name, start and end (ISO-8601 UTC), duration in milliseconds, success flag, the run id and a
small `detail` dict (token counts, row counts; never prompts, answers or reasoning). Spans are collected into the list
opened by `collect()`; outside a collection `span()` does nothing, so the independent tools stay usable on their own.

`contextvars` carry the active collector, so spans created in worker threads are recorded too when the thread is started
with `contextvars.copy_context().run(...)` (the agent does this for parallel tool calls). Durations of parallel spans
overlap on purpose: the wall-clock span of the enclosing step is what adds up to the request time.
"""
from __future__ import annotations

import contextvars
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Iterator

_collector: contextvars.ContextVar[list[dict[str, Any]] | None] = contextvars.ContextVar("span_collector", default=None)
_run_id: contextvars.ContextVar[str] = contextvars.ContextVar("span_run_id", default="")


def _iso(epoch: float) -> str:
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="milliseconds")


def make_span(name: str, start: float, end: float, ok: bool = True, run_id: str = "", **detail: Any) -> dict[str, Any]:
    """Build a span record from epoch seconds (start/end) - also used for durations measured elsewhere (Ollama)."""
    return {"operation": name, "start": _iso(start), "end": _iso(end), "duration_ms": round((end - start) * 1000, 1),
            "success": ok, "run_id": run_id, "detail": detail}


@contextmanager
def collect(run_id: str = "") -> Iterator[list[dict[str, Any]]]:
    """Open a collector; every span() inside (also in copied-context threads) is appended to the yielded list."""
    spans: list[dict[str, Any]] = []
    t1, t2 = _collector.set(spans), _run_id.set(run_id)
    try:
        yield spans
    finally:
        _collector.reset(t1)
        _run_id.reset(t2)


@contextmanager
def span(name: str, **detail: Any) -> Iterator[dict[str, Any]]:
    """Time a block. The yielded dict may be filled with more detail (for example row counts) inside the block.
    An exception marks the span as failed and is re-raised unchanged."""
    spans = _collector.get()
    extra: dict[str, Any] = dict(detail)
    if spans is None:
        yield extra
        return
    wall0, perf0, ok = time.time(), time.perf_counter(), True
    try:
        yield extra
    except BaseException:
        ok = False
        raise
    finally:
        # duration from the monotonic clock, timestamps from the wall clock
        dur = time.perf_counter() - perf0
        rec = make_span(name, wall0, wall0 + dur, ok, _run_id.get(), **extra)
        spans.append(rec)


def record(name: str, start: float, end: float, ok: bool = True, **detail: Any) -> None:
    """Add a span for something measured elsewhere (epoch seconds)."""
    spans = _collector.get()
    if spans is not None:
        spans.append(make_span(name, start, end, ok, _run_id.get(), **detail))


def summarize(spans: list[dict[str, Any]], total_ms: float) -> dict[str, Any]:
    """Per-operation totals. `wall_ms` of a group is the union of its (possibly overlapping) intervals."""
    groups: dict[str, list[dict[str, Any]]] = {}
    for s in spans:
        groups.setdefault(s["operation"], []).append(s)
    out: dict[str, Any] = {"total_ms": round(total_ms, 1), "operations": {}}
    for name, items in groups.items():
        intervals = sorted((datetime.fromisoformat(s["start"]).timestamp(), datetime.fromisoformat(s["end"]).timestamp())
                           for s in items)
        wall, cur_s, cur_e = 0.0, None, None
        for a, b in intervals:
            if cur_e is None or a > cur_e:
                wall += (cur_e - cur_s) if cur_e is not None else 0.0
                cur_s, cur_e = a, b
            else:
                cur_e = max(cur_e, b)
        wall += (cur_e - cur_s) if cur_e is not None else 0.0
        out["operations"][name] = {"count": len(items), "sum_ms": round(sum(s["duration_ms"] for s in items), 1),
                                   "wall_ms": round(wall * 1000, 1), "failed": sum(1 for s in items if not s["success"])}
    return out
