# Design

saturate exists for one loop: **data → model → nicer data** — run any iterable of rows through
any OpenAI-compatible endpoint and write resumable output. This page gives the high-level shape
first, then how `0.5.0` is implemented. (Comparisons: [why.md](why.md) · on-disk format and sink
protocols: [../CONTRACT.md](../CONTRACT.md) · benchmark numbers:
[../bench/RESULTS.md](../bench/RESULTS.md).)

## The shape

Three decoupled pieces:

- **a row source** — any iterable of dicts or `(id, dict)` pairs; typed `Rows` helpers exist for
  Hub datasets (`dataset_rows`), Parquet files/directories/globs (`parquet_rows`), and object
  stores (`bucket_rows`), plus `Rows.from_iterable()`.
- **a pure inference core** — `AdaptiveClient`, `Auto`, `Fixed`, `AdaptiveLimiter`, and
  `through()` tune concurrency from client-observed throughput, latency, wire occupancy, and
  backpressure, with a retry ladder and route-agnostic half-open circuit breaker. Importing the
  core never loads `pyarrow`, `fsspec`, or `datasets`.
- **a storage-agnostic output seam** — `pump(output=...)` requires an explicit `Sink`
  (`ParquetSink`, `JsonlSink`, `FileSink`, or any 3-method custom sink + optional 2-method
  `ErrorSink`). Resume reads directly from the sink (`success_ids()` / `error_ids()`).

```text
              ┌────────── saved ids on rerun ──────────┐
              ▼                                        │
        ┌────────────────────────────────┐      ┌──────┴──────┐
rows ──▶│        saturate.pump()         │─────▶│    Sink     │
        │         Skip saved ids         │      │ (Parquet /  │
        │   Tune concurrency and retry   │      │ JSONL / DB) │
        └───────┬────────────────▲───────┘      └─────────────┘
                │                │
            to_request         parse        ← your functions
                │                │
                ▼                │
        ┌────────────────────────────────┐
        │         Model endpoint         │
        └────────────────────────────────┘
```

`to_request` builds the request. `parse` returns your payload fields (raise an exception for an
invalid response). `saturate` supplies `id` and routes failures through the writer's single
acceptance boundary (`fail_fast=32`, optional `ErrorSink.append_error()`).

The endpoint is anything that speaks the OpenAI HTTP API — vLLM, SGLang, llama.cpp, TEI, Ollama,
an Inference Endpoint, or a hosted API. `Engine` can boot a local server for you but is never
required: launch whatever you want and pass its URL.

Progress and resume live in storage. A coordinator or UI can watch a run by reading storage; it
never needs to talk to the running process.

## The life of one row

```text
source (iterable / dataset_rows / parquet_rows / bucket_rows)
  → id derivation (yours, source strategy, or content-hash)   source.py / sources.py
  → skip_done: anti-join against sink.success_ids()           source.py  ← resume happens HERE
      (+ optional sink.error_ids() when retry_errors=False;
       pushed down into Rows sources before download/decode)
  → optional order(pending) on the reader thread              __init__.py, pipeline.py
  → to_request(row) (on loop or prepare_workers threads)      pipeline.py
  → admission: wait for a window slot                         core.py (AdaptiveLimiter)
  → HTTP POST (+retry ladder, route-agnostic circuit breaker) transport.py, http.py
  → parse(row, response) → payload dict                       pipeline.py
  → writer thread: sink.append(id, payload) (or RowRejected)  writer.py, sink.py / jsonl_sink.py
      + optional sink.append_error(id, error) + flush()
```

On built-in directory sinks (`ParquetSink`, `JsonlSink`), successes land in append-only
`part-*.parquet` or `part-*.jsonl` (never mixed; no `[id]` manifest sidecars) and failures land
in `__saturate/errors/*.jsonl`. A re-run skips done IDs exactly and `retry_errors=True` skips
scanning error files and retries error-only IDs. A later success heals a prior error:
`read_output()` returns successes only and `read_errors()` omits healed IDs by default.

## How it is currently implemented

### Modules

| module | role |
|---|---|
| `controller.py` | pure sans-IO `step()` / `decide(obs, limit) -> new_limit`: `Fixed(n)` or `Auto` (below) |
| `http.py` | `HttpClient`: one pooled aiohttp session per client; deterministic `open_multipart()` for replayable local `Path` uploads |
| `transport.py` | typed `Request` (json ⊕ multipart, `response="json"\|"text"\|"bytes"`), `Response`, `Failure`, RFC 9110 retry ladder, route-agnostic half-open `Breaker` |
| `core.py` | `AdaptiveLimiter` (slot/observe; the admission window is an anyio `CapacityLimiter` resized each tick) → `AdaptiveClient.send()` (+ `post()` compat) |
| `pipeline.py` | `through()` and `ResponseParser`: pure streaming rows in → `Done` results out ([pipeline.md](pipeline.md)) |
| `writer.py` | `drain()`: single-threaded writer owning `append`/`append_error`/`flush`, `RowRejected`, and Option A `fail_fast` |
| `_protocol.py` | zero-dependency `Resumable`, `Sink`, `ErrorSink`, `SinkHooks`, `sink_hooks()`, `RowRejected`, `cap_error()` |
| `_store.py` | shared zero-`pyarrow` storage helpers and `_PartStore` (composed by `ParquetSink`/`JsonlSink`): uniform fsspec publication, `__saturate/errors/*.jsonl`, `read_output`, `read_errors`, `read_existing_ids`, completion markers, telemetry |
| `source.py` | `stream` (lazy normalize, content-hash IDs), `skip_done` (anti-join + dedup), `shard_of` / `shard_select`, `prepare_ahead` |
| `sources.py` | typed `Rows` wrapper (`.arrow_schema`, `.schema_with()`, `Rows.from_iterable()`, pushdown): `dataset_rows` (`[hf]`), `parquet_rows` (zero `datasets` dep), `bucket_rows` |
| `sink.py` | lazy-imported `ParquetSink` (fixed-schema `part-*.parquet` + `__saturate/errors/*.jsonl`, remote `cache_type="none"` resume) and `ArrowSchemaLike` |
| `jsonl_sink.py` | `JsonlSink`: zero-`pyarrow`/`datasets` strict UTF-8 `part-*.jsonl` + shared `__saturate/errors/*.jsonl` |
| `file_sink.py` | `FileSink`: strict `str` (UTF-8) or `bytes`/`bytearray`/`memoryview` one-file-per-row local sink |
| `schema.py` | strict fixed-schema and Python-representation validation for `ParquetSink` |
| `engine.py` | optional server lifecycle: boot templates (`vllm`/`sglang`/`llamacpp`), readiness gate, process-group kill |
| `telemetry.py` | per-tick records (CONTRACT §6) + run-end bottleneck advisor |
| `settings.py` | range checks for `pump()`, `Auto`, `Fixed`, `AdaptiveClient`, `through()`, `drain()`, and sinks |
| `_logs.py` | the `[pump]` stderr fallback while the caller has no logging handler |
| `stats.py` | `Stats`: what one run counted (imports nothing from saturate) |
| `labs/` | lab helpers outside the contract (`compile_cache`); nothing in core imports them |
| `__init__.py` | `pump()` composition, lazy `ParquetSink`/`ArrowSchemaLike` exports, agent-mode stdout contract |

### The controller (`Auto`)

`Auto` operates strictly from **client-observed signals** — no Prometheus `/metrics` scraping and
no startup engine probing (dropped in `0.5.0`, see [decisions.md](decisions.md)). That keeps the
controller identical across vLLM, SGLang, llama.cpp, TEI, proxies, and hosted APIs without
engine-specific metric tables or fragile scrape endpoints.

Terms used below:

- **tick** — the controller runs on a ~2-second cadence (`TICK_S = 2.0`), integrating actual
  elapsed `dt_s` per tick; each tick it receives an `Obs` snapshot and returns the next window.
- **delivered throughput** — dt-weighted throughput over an evidence window, preferring
  `completion` tokens/sec, falling back to `prompt` tokens/sec, and finally `rows/s` when tokens
  are absent or explicit 0 (comparisons are always like-for-like on the same metric identity).
- **admitted vs active work** — `AdaptiveLimiter` tracks both admitted slots (`inflight`) and
  active on-wire HTTP POSTs (`active`, `peak_active`, `oldest_active_s`, `active_retries`). A row
  sleeping on a paced `429 Retry-After` or retry backoff holds an admitted slot without being
  active on the wire. A tick is **parked** (`hold:parked`) when wire activity is tracked, nothing
  completed this tick, and either zero attempts are on the wire (`active == 0`) or every active
  attempt is a brief retry probe started during this tick (`active_retries >= active` and
  `oldest_active_s < tick`). Any active fresh first attempt keeps the tick unparked.

**The search is a knee-seeking hill climber.** Holding a window, `Auto` waits for an evidence
window (`limit` eligible completions and at least two samples; during a trial, a positive-completion
sample 0 is skipped so prior-window spillover cannot distort the trial reading, while silent wave
buildup ticks and steady-state ticks are preserved). Then it opens a
*trial* by multiplying the window by the next factor in `MOVES` (`2.0, 4.0, 0.5, 1.5, 0.75, 1.25,
0.875`, cycling). Once three ticks and two p50 latencies at the trial window have passed (or
earlier if a clean widening trial already exceeds the stronger `EFFICIENCY_IMPROVE = 1.10` bar),
`Auto` compares the trial reading against the pre-trial reference:

- **Widening (`new > origin`):** requires clean (non-retry) completions and at least `improve`
  (default `1.05`, +5%) throughput gain — rising to `EFFICIENCY_IMPROVE = 1.10` (+10%) whenever
  p50 latency grew nearly linearly with the window (`lat_ratio >= 1 + 0.85 * (widen - 1)`,
  indicating queueing rather than genuine batching gain). Keeping a wider window resets `MOVES`
  to `×2` (slow-start).
- **Narrowing (`new < origin`):** kept when throughput holds within `max(1 / improve, 1 - (1 -
  widen) * 0.25)`, anchoring a run of downward trims against the reading where the run began so
  small losses cannot accumulate.
- **Reverting:** restores `origin`, advances to the next move, and doubles backoff
  (`1, 2, 4, …, 32` evidence windows) with additive random jitter (`0–4` due ticks when
  `backoff > 1`, desynchronising multiple clients sharing one endpoint). Continuously underused
  or input-bound trials exit cleanly as `trial:inconclusive` instead of wedging.

Per tick, `step()` in `saturate/controller.py` evaluates a flat 9-step priority order over a
frozen `State` whose phase is `Steady`, `Trial`, or `Settling`:

```mermaid
flowchart TD
    CD{1. Settling after cut\nor revert?} -- yes --> H1[hold:cooldown]
    CD -- no --> BP{2. Backpressure share\n>= bp_frac?}
    BP -- yes --> CUT1[cut:bp — halve or\nstep under ceiling]
    BP -- no --> ST{3. Armed & full window\nsilent >= p90 patience?}
    ST -- yes --> CUT2[cut:stall — halve]
    ST -- no --> INC{4. Open trial continuously\nunderused past horizon?}
    INC -- yes --> TI[trial:inconclusive\nrestore origin]
    INC -- no --> IB{5. Client-side\ninput_bound?}
    IB -- yes --> H2[hold:input_bound]
    IB -- no --> PK{6. All admitted rows\nparked in sleeps?}
    PK -- yes --> H3[hold:parked]
    PK -- no --> TR{7. Trial open?}
    TR -- yes --> J[judge when settled or\nclear gain: keep / revert]
    TR -- no --> U{8. Window >= 80%\noccupied?}
    U -- no --> H4[hold:underused]
    U -- yes --> S[9. Collect evidence, wait\nbackoff/jitter, open trial]
```

| reason | when | action |
|---|---|---|
| `hold:cooldown` | after a cut or revert: at least `max(2 ticks, last p50)` (3 ticks if unknown), and while the oldest active on-wire POST predates the change (capped at stall patience) | hold; old-window completions are not evidence |
| `cut:bp` | backpressure (429 without positive `Retry-After`, 408, timeouts/transport failures, retryable 5xx) on at least `bp_frac` (default 0.05) of outcomes | halve and record ceiling (released after 300 s); at a known ceiling, step ⅛ below it (or halve if pressure persists) |
| `cut:stall` | `stall_armed`, full window, non-parked, zero completions for `max(stall_ticks * tick, 3 * p90)` (with `oldest_active_s >= patience` when tracked) | halve once per episode |
| `trial:inconclusive` | open trial continuously underused or input-bound for `max(3 * tick, 2 * p90)` | restore `origin`, advance move, double backoff |
| `hold:input_bound` | source, prep, or sink starves admission | hold; starved ticks are not evidence |
| `hold:parked` | all admitted rows parked in `Retry-After` or backoff waits | hold; freeze samples and trial tick counters |
| `hold:breaker` | circuit breaker open (recorded by `AdaptiveLimiter` via `note_pause()`) | hold; clear samples and clamp an open upward trial back to `origin` |
| `hold:kept` / `revert` | open trial judged | kept upward trial restarts `MOVES`; kept downward trial anchors `ref`; revert restores `origin` and doubles backoff |
| `hold:underused` | window under 80% occupied (or unable to widen at ceiling/floor) | hold |
| `hold:ack` | collecting `limit` completions + ≥2 samples, or waiting for trial to settle | hold |
| `hold:plateau` / `hold:jitter` | waiting out backoff or 0–4 tick jitter between trials | hold |
| `trial:up` / `trial:down` | next `MOVES` factor opens | move window; judged later |
| `hold:ceiling` / `hold:floor` | move hits `max_limit` / active ceiling or `min_limit` | skip to next move |

Defaults: `Auto()` (`initial=None` → 64, `min_limit=1`, `max_limit=512`, `improve=1.05`,
`stall_ticks=3`, `bp_frac=0.05`, `seed=None`). `Fixed(n)` holds the admission limit constant at `n`.

The controller, circuit breaker, and Parquet/JSONL sink state machines are backed by discrete-event
simulation fuzzing (`tests/des_sim.py`, `tests/test_des_fuzz.py`) and hand-written Lean 4
transition-model proofs in
[`formal/`](https://github.com/davanstrien/saturate/blob/v0.5.0/formal/README.md).

### Seams

- **Transport** — HTTP (`transport.py` over `http.py`) is the built-in transport.
  `Request(response="json"|"text"|"bytes")` decodes arbitrary JSON values, strict charset-decoded
  text, or raw binary bytes into `Response(body, headers, status_code)`, returning
  `(Response | None, Failure | None)` from `AdaptiveClient.send()`. Local `Path` multipart uploads
  are opened and closed per attempt via `open_multipart()` so they replay across retries and
  breaker recovery trials. Retry and backoff follow RFC 9110 (`408`, `Retry-After` on
  `429`/`408`/`5xx`), with generic optional fallback headers (`x-prompt-tokens`,
  `x-completion-tokens`, `x-finish-reason`).
- **Sink & ErrorSink** — one invariant: *an ID returned by `success_ids()` implies its record is
  durable; an ID absent implies re-processing is safe.* `Sink` (`success_ids`, `append(id, row)`,
  `flush`) and optional paired `ErrorSink` (`error_ids`, `append_error(id, error)`) have zero
  inheritance and zero Arrow dependency. `ParquetSink` (fixed-schema Parquet + JSONL errors),
  `JsonlSink` (schemaless strict JSONL + JSONL errors), and `FileSink` (local flat files) are
  built-in peers; custom sinks (SQLite, DuckDB, LanceDB, S3) implement the same 3–5 methods.
- **AdaptiveLimiter** — `slot()` / `observe(Attempt)`: a drop-in replacement for a fixed
  semaphore in hosts that keep their own transport and I/O (datatrove-shaped stacks).

### Invariants (tested and formally modeled)

Durable error sidecars, not lost rows (`ParquetSink`/`JsonlSink`) · success-only `part-*.parquet`
and `part-*.jsonl` (never mixed; no `error` column) · fixed schemas verified against on-disk
Parquet footers before writing · idempotent pending-flush retries under stable keys (zero
duplicate successes on partial flush failure; no append-behind-pending) · no
`read_output()`/resume split-brain · single writer-owned acceptance boundary (`RowRejected` +
Option A `fail_fast=32`) · exactly-once admission per ID (across runs via direct resume; within
runs via dedup) · reserved keys `id`, `error` stripped from payload before `append(id, payload)` ·
cold-import boundary (zero `pyarrow`/`fsspec`/`datasets` loaded by core) · route-agnostic breaker
can pause but never strand · stdout in agent mode is exactly one JSON line.

### Known bounds (documented, not hidden)

Resume/dedup ID sets are held in memory (~10M rows comfortable; shard-scoped done sets are the
planned fix beyond). Multi-step async job routes (submit → poll → download) are out of core scope
and belong in recipes over `AdaptiveLimiter`. Frequent flushes to `hf://datasets/…` mean frequent
git commits — prefer `hf://buckets/…` while a multi-shard run is hot and publish to a dataset
repo at the end.
