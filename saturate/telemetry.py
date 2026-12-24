"""Telemetry ticks (CONTRACT §6) + client-side bottleneck advisor."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any, TypedDict


class Tick(TypedDict):
    """One controller tick, also the full telemetry schema (CONTRACT §6)."""

    run_id: str  # unique per-run identifier shared with Stats
    ts: float  # wall-clock Unix epoch seconds when the tick closed
    t: float  # seconds since the run began
    dt_s: float  # actual tick duration in seconds
    limit: int
    next_limit: int
    inflight: int
    active: int | None
    breaker_open: bool
    bp: int
    ok: int
    failed: int
    retries: int
    input_bound: bool
    tok_s: float | None
    prompt_tok_s: float | None
    completion_tok_s: float | None
    controller_metric: str
    reason: str
    phase: str | None
    ceiling: int | None
    paused_s: float
    errors_429: int
    errors_5xx: int
    errors_4xx: int
    errors_timeout: int
    latency_s: float | None
    latency_p90_s: float | None
    latency_p99_s: float | None
    oldest_active_s: float | None
    bound_by: str | None
    source_s: float
    source_n: int
    prep_s: float
    sink_s: float
    prep_n: int
    prep_workers: int
    loop_lag_s: float
    decisions: list[dict[str, Any]]


class LeanTick(TypedDict):
    """Compact telemetry line for pump(telemetry="lean") (CONTRACT §6)."""

    run_id: str
    elapsed_s: float
    interval_s: float
    concurrency_limit: int
    in_flight: int
    requests_succeeded: int
    rows_failed: int
    tokens_per_sec: float | None
    latency_p50_s: float | None
    latency_p90_s: float | None
    retries: int
    errors_429: int
    errors_5xx: int
    errors_4xx: int
    errors_timeout: int
    paused_s: float
    controller_phase: str | None
    bottleneck: str | None
    decisions: list[dict[str, Any]]


def lean_tick(tick: Tick) -> LeanTick:
    """Project a full tick onto the lean schema, using the post-decision concurrency limit."""
    return {
        "run_id": tick["run_id"],
        "elapsed_s": tick["t"],
        "interval_s": tick["dt_s"],
        "concurrency_limit": tick["next_limit"],
        "in_flight": tick["inflight"],
        "requests_succeeded": tick["ok"],
        "rows_failed": tick["failed"],
        "tokens_per_sec": tick["tok_s"],
        "latency_p50_s": tick["latency_s"],
        "latency_p90_s": tick["latency_p90_s"],
        "retries": tick["retries"],
        "errors_429": tick["errors_429"],
        "errors_5xx": tick["errors_5xx"],
        "errors_4xx": tick["errors_4xx"],
        "errors_timeout": tick["errors_timeout"],
        "paused_s": tick["paused_s"],
        "controller_phase": tick["phase"],
        "bottleneck": tick["bound_by"],
        "decisions": list(tick["decisions"]),
    }


# Tick records as the advisor functions take them: a run's own (list[Tick]), or partial records
# with only the keys a function reads, so a key that may be missing is read with .get.
Telemetry = Sequence[Mapping[str, Any]]


def tick_record(
    t: float,
    limit: int,
    inflight: int,
    bp: int,
    ok: int,
    input_bound: bool,
    tok_s: float | None,
    reason: str,
    latency_s: float | None = None,
    bound_by: str | None = None,
    source_s: float = 0.0,
    prep_s: float = 0.0,
    prep_n: int = 0,
    prep_workers: int = 0,
    sink_s: float = 0.0,
    loop_lag_s: float = 0.0,
    retries: int = 0,
    *,
    run_id: str = "",
    ts: float = 0.0,
    next_limit: int | None = None,
    dt_s: float = 0.0,
    active: int | None = None,
    breaker_open: bool = False,
    failed: int = 0,
    source_n: int = 0,
    latency_p90_s: float | None = None,
    latency_p99_s: float | None = None,
    oldest_active_s: float | None = None,
    prompt_tok_s: float | None = None,
    completion_tok_s: float | None = None,
    controller_metric: str = "rows",
    phase: str | None = None,
    ceiling: int | None = None,
    paused_s: float = 0.0,
    errors_429: int = 0,
    errors_5xx: int = 0,
    errors_4xx: int = 0,
    errors_timeout: int = 0,
    decisions: list[dict[str, Any]] | None = None,
) -> Tick:
    return {
        "run_id": run_id,
        "ts": round(ts, 3),
        "t": round(t, 2),
        "dt_s": round(dt_s, 3),
        "limit": limit,
        "next_limit": limit if next_limit is None else next_limit,
        "inflight": inflight,
        "active": active,
        "breaker_open": breaker_open,
        "bp": bp,
        "ok": ok,
        "failed": failed,
        "retries": retries,
        "input_bound": input_bound,
        "tok_s": None if tok_s is None else round(tok_s, 1),
        "prompt_tok_s": None if prompt_tok_s is None else round(prompt_tok_s, 1),
        "completion_tok_s": None if completion_tok_s is None else round(completion_tok_s, 1),
        "controller_metric": controller_metric,
        "reason": reason,
        "phase": phase,
        "ceiling": ceiling,
        "paused_s": round(paused_s, 3),
        "errors_429": errors_429,
        "errors_5xx": errors_5xx,
        "errors_4xx": errors_4xx,
        "errors_timeout": errors_timeout,
        "latency_s": None if latency_s is None else round(latency_s, 3),
        "latency_p90_s": None if latency_p90_s is None else round(latency_p90_s, 3),
        "latency_p99_s": None if latency_p99_s is None else round(latency_p99_s, 3),
        "oldest_active_s": None if oldest_active_s is None else round(oldest_active_s, 3),
        "bound_by": bound_by,
        "source_s": round(source_s, 3),
        "source_n": source_n,
        "prep_s": round(prep_s, 3),
        "sink_s": round(sink_s, 3),
        "prep_n": prep_n,
        "prep_workers": prep_workers,
        "loop_lag_s": round(loop_lag_s, 3),
        "decisions": [] if decisions is None else decisions,
    }


def cut_reasons(telemetry: Telemetry) -> dict[str, int]:
    """How many times the window was reduced, by the controller's stated reason (`cut:*`).

    Per tick: counts discrete `cut:*` entries in `t["decisions"]` when present, and falls back
    to `t["reason"]` when a tick has no `decisions` (preserving headline-only cuts such as
    `cut:signal` and legacy tick-driven controllers)."""
    counts: Counter[str] = Counter()
    for t in telemetry:
        decs = t.get("decisions") or ()
        if decs:
            for d in decs:
                r = str(d.get("reason", ""))
                if r.startswith("cut:"):
                    counts[r] += 1
        else:
            r = str(t.get("reason", ""))
            if r.startswith("cut:"):
                counts[r] += 1
    return dict(counts)


def bound_by_counts(telemetry: Telemetry) -> dict[str, int]:
    """Ticks per `bound_by` verdict (engine / source / prep / sink / loop); inconclusive ticks
    are not counted."""
    return dict(Counter(t["bound_by"] for t in telemetry if t.get("bound_by")))


MIN_INPUT_ADVICE_ROWS = 8  # tiny smoke runs are dominated by dataset/source startup


def advise_input(telemetry: Telemetry, prepare_workers: int = 0) -> list[str]:
    """Client-side bottlenecks: when at least 30% of ticks were bound by `to_request` (prep),
    by the source iterator, by the sink, or by a blocked event loop, say so with what was
    measured and the remedy. A run under three ticks is too short to diagnose (start-up and
    the sink's first flushes dominate it), and source/prep advice additionally requires at least
    `MIN_INPUT_ADVICE_ROWS` measured rows/calls so tiny smoke runs do not trigger false advice
    (a very short run with a genuinely slow source still appears in `stats.bound_by`)."""
    if len(telemetry) < 3:
        return []
    counts = bound_by_counts(telemetry)
    hints = []
    prep_calls = sum(t.get("prep_n", 0) for t in telemetry)
    if counts.get("prep", 0) / len(telemetry) >= 0.3 and prep_calls >= MIN_INPUT_ADVICE_ROWS:
        ms = 1000 * sum(t.get("prep_s", 0.0) for t in telemetry) / prep_calls
        if prepare_workers >= 4:
            hints.append(
                f"PREP-BOUND: prep is still the bottleneck at {prepare_workers} workers "
                f"({ms:.0f} ms/row): raise prepare_workers, or move the work to prepare_ahead "
                "with a process pool"
            )
        else:
            hints.append(
                f"PREP-BOUND: to_request took {ms:.0f} ms/row on average; if it releases the "
                "GIL (Pillow, ffmpeg, I/O) set pump(prepare_workers=4), otherwise prepare rows "
                "ahead of the pump with prepare_ahead(rows, fn, executor=ProcessPoolExecutor())"
            )
    source_rows = sum(
        t["source_n"] if "source_n" in t else t.get("ok", 0) + t.get("bp", 0) for t in telemetry
    )
    if counts.get("source", 0) / len(telemetry) >= 0.3 and source_rows >= MIN_INPUT_ADVICE_ROWS:
        ms = 1000 * sum(t.get("source_s", 0.0) for t in telemetry) / source_rows
        hints.append(
            f"SOURCE-BOUND: the source took {ms:.0f} ms/row; prefetch it "
            "(prepare_ahead / bucket_rows(prefetch=)), select fewer columns, or shard the input"
        )
    if counts.get("sink", 0) / len(telemetry) >= 0.3:
        run_s = max(telemetry[-1].get("t", 0.0), 1e-9)
        pct = min(100, round(100 * sum(t.get("sink_s", 0.0) for t in telemetry) / run_s))
        hints.append(
            f"SINK-BOUND: admission stalled on the backlog/writer for {pct}% of the run; "
            "raise backlog= (if set small) or sink flush_every/flush_bytes, "
            "or write to a bucket (hf://buckets/...) or local disk instead of a dataset repo"
        )
    if counts.get("loop", 0) / len(telemetry) >= 0.3:
        run_s = max(telemetry[-1].get("t", 0.0), 1e-9)
        pct = min(100, round(100 * sum(t.get("loop_lag_s", 0.0) for t in telemetry) / run_s))
        hints.append(
            f"LOOP-BOUND: the event loop was blocked {pct}% of the run (parse, and any "
            "to_request share under the prep threshold); keep parse cheap and move "
            "to_request work off the loop"
        )
    return hints
