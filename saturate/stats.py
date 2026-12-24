"""Stats: what one run counted. pump() creates it, finishes it and returns it; skip_done() and
drain() add their counts. Its JSON is the run summary on storage and, in agent mode, the one
line on stdout (CONTRACT §5, §7).

It imports nothing from saturate, so every stage can name it in its signature.
"""

from __future__ import annotations

import dataclasses
import json


@dataclasses.dataclass
class Stats:
    """Counts for one pump() run, not the whole output directory.

    `rows_total` includes rows skipped on resume (`rows_done_prior`) and repeats of ids
    admitted this run (`rows_deduped`). `rows_errored_prior` counts the subset of resume
    skips with only errors. `rows_processed` and `rows_failed` count this run's successful
    and failed rows; `error_counts` groups failures by cause.
    """

    run_id: str = ""  # unique per-run identifier shared with telemetry ticks
    saturate_version: str = ""  # saturate package version that executed the run
    rows_total: int = 0
    rows_done_prior: int = 0
    rows_errored_prior: int = 0
    rows_processed: int = 0
    rows_failed: int = 0
    rows_deduped: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    elapsed_s: float = 0.0
    final_limit: int = 0  # the window at the end (maybe mid-trial); Auto(initial=final_limit) starts near it
    limit_mean: float | None = None  # time-weighted mean concurrency limit across ticks
    inflight_mean: float | None = None  # time-weighted mean in-flight count across ticks
    paused_s: float = 0.0  # total overload-drain pause seconds across ticks
    controller: str = ""  # compact controller fingerprint (e.g. "EventAuto(min=1,max=512,initial=16)")
    latency_p50_s: float | None = None  # run-wide p50 successful attempt latency in seconds
    latency_p90_s: float | None = None  # run-wide p90 successful attempt latency in seconds
    latency_p99_s: float | None = None  # run-wide p99 successful attempt latency in seconds
    decisions_total: int = 0  # discrete controller evaluation/cut/pause decisions recorded across the run
    input_bound: bool = False
    breaker_opens: int = 0
    retries: int = 0  # retry attempts over the run (a row that failed three times and then succeeded: 3)
    errors_429: int = 0  # total HTTP 429 attempts observed over the run
    errors_5xx: int = 0  # total saturation 5xx/transport (non-timeout) attempts observed over the run
    errors_4xx: int = 0  # total non-429/408 client-error HTTP attempts observed over the run
    errors_timeout: int = 0  # total timeout / HTTP 408 attempts observed over the run
    hints: list[str] = dataclasses.field(default_factory=list)
    # window reductions by controller reason
    cut_reasons: dict[str, int] = dataclasses.field(default_factory=dict)
    # ticks per bottleneck verdict (CONTRACT §6)
    bound_by: dict[str, int] = dataclasses.field(default_factory=dict)
    # counts of choices[*].finish_reason (or generic x-finish-reason header) across responses
    finish_reasons: dict[str, int] = dataclasses.field(default_factory=dict)
    # failed rows grouped by error class; sums to rows_failed
    error_counts: dict[str, int] = dataclasses.field(default_factory=dict)

    @property
    def rows_unaccounted(self) -> int:
        """Rows read but neither skipped nor handed to the sink; 0 after every run that ends
        normally."""
        accounted = self.rows_done_prior + self.rows_deduped + self.rows_processed + self.rows_failed
        return self.rows_total - accounted

    @property
    def tokens_per_sec(self) -> float:
        total = self.prompt_tokens + self.completion_tokens
        return round(total / self.elapsed_s, 1) if self.elapsed_s else 0.0

    @property
    def rows_per_sec(self) -> float:
        return round(self.rows_processed / self.elapsed_s, 2) if self.elapsed_s else 0.0

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        d["tokens_per_sec"] = self.tokens_per_sec
        d["rows_per_sec"] = self.rows_per_sec
        return json.dumps(d, allow_nan=False)
