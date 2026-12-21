# Design

saturate exists for one loop: **data → model → nicer data** — run every row of a
dataset (or every file in a bucket) through a model and get a dataset back. This page
gives the high-level shape first, then how it is currently implemented. (Comparisons: [why.md](why.md) · on-disk
format: [../CONTRACT.md](../CONTRACT.md) · benchmark numbers:
[../bench/RESULTS.md](../bench/RESULTS.md).)

## The shape

Three pieces:

- **a row source** — any iterable of `(id, row)`; helpers exist for Hub datasets and
  buckets, but nothing requires them
- **an adaptive client** — keeps the endpoint busy without overloading it, by adjusting
  the number of in-flight requests at runtime
- **a storage contract** — the output is append-only parquet plus a manifest, so it is
  itself a dataset, and resume works by reading it back

With the default Parquet output, you supply the rows and two functions:

```text
              ┌────────── saved ids on rerun ──────────┐
              ▼                                        │
        ┌────────────────────────────────┐      ┌──────┴──────┐
rows ──▶│        saturate.pump()         │─────▶│   Parquet   │
        │         Skip saved ids         │      │  + manifest │
        │   Tune concurrency and retry   │      └─────────────┘
        └───────┬────────────────▲───────┘
                │                │
            to_request         parse        ← your functions
                │                │
                ▼                │
        ┌────────────────────────────────┐
        │         Model endpoint         │
        └────────────────────────────────┘
```

`to_request` builds the request. `parse` returns your output fields. Raise an exception
for an invalid response. `saturate` supplies `id` (and writes failures to `__saturate/errors/`).

The endpoint is anything that speaks the OpenAI HTTP API — vLLM, SGLang, llama.cpp,
TEI, an Inference Endpoint, a colleague's server. The library can boot a server for you
(`Engine`, a convenience) but never requires it: launch whatever you want, pass its URL.

Progress and resume live entirely in the output directory. A coordinator or UI can
watch a run by reading storage; it never needs to talk to the running process.

## The life of one row

```
source (any iterable / dataset_rows / bucket_rows)
  → id derivation (yours, or content-hash)          source.py
  → skip_done: anti-join against existing_ids()      source.py   ← resume happens HERE
  → to_request(row)                                  pipeline.py
  → admission: wait for a window slot                core.py (AdaptiveLimiter)
  → HTTP POST (+retry ladder, circuit breaker)       transport.py, http.py
  → parse(row, response) → output dict               pipeline.py
  → writer thread: buffered append → success parquet part   writer.py, sink.py
      + [id] manifest + __saturate/errors/*.jsonl (flush_every rows, flush_bytes, or flush age)
```

Failures become durable records in `__saturate/errors/*.jsonl` (never gaps, never polluting
`part-*.parquet`); a re-run skips done ids exactly and can retry errored ones
(`retry_errors=True`). A later success for a previously errored id is called healing:
`read_output()` returns successes only and `read_errors()` omits healed ids by default.

## How it is currently implemented

### Modules

| module | role |
|---|---|
| `controller.py` | pure `decide(obs, limit) -> new_limit`: `Fixed(n)` or `Auto` (below) |
| `signals.py` | engine metrics scrape (`HttpScrape`: the `METRICS` table covers vLLM, SGLang, llama.cpp and TensorRT-LLM; TEI's one metric only names the engine) or none (`Null`); the startup `probe` (engine, capacity, metrics on?) |
| `http.py` | `HttpClient`: one pooled aiohttp session per client |
| `transport.py` | typed `Request` (json ⊕ multipart, `response="json"\|"text"\|"bytes"`), `Response`, `Failure`, RFC 9110 retry ladder, route-agnostic half-open circuit breaker |
| `core.py` | `AdaptiveLimiter` (slot/observe; the admission window is an anyio `CapacityLimiter` the controller resizes each tick) → `AdaptiveClient.send()` (+ `post()` compat) |
| `pipeline.py` | `through()` and `ResponseParser`: rows in, a stream of `Done` results out (`id`, `row`, `out`, `error`, `usage`, `finish_reasons`, `error_kind`); [pipeline.md](pipeline.md) |
| `writer.py` | `drain()`: finished rows to the sink on one writer thread; re-exports `SinkHooks`/`sink_hooks()` |
| `source.py` | `stream` (lazy normalize, content-hash ids), `skip_done` (anti-join + dedup), `shard_of` / `shard_select` (fan-out by a hash of the id), `prepare_ahead` |
| `sources.py` | HF-native inputs (`[hf]` extra, lazy): `dataset_rows` (streaming Hub datasets), `bucket_rows` (raw objects by fsspec glob, bounded prefetch) |
| `sink.py` | `Sink` / `Resumable` protocols, `sink_hooks()`, `ParquetSink` (full contract), `read_output`, `read_errors`; re-exports `FileSink` |
| `file_sink.py` | `FileSink`: strict `str` (UTF-8) or `bytes`/`bytearray`/`memoryview` one-file-per-row local sink |
| `schema.py` | type rules for `ParquetSink`'s pinned schema |
| `engine.py` | optional server lifecycle: boot templates, readiness gate, process-group kill |
| `telemetry.py` | per-tick records (CONTRACT §6) + run-end advisor |
| `settings.py` | range checks for the numbers `pump()` and `Auto` take |
| `_logs.py` | the `[pump]` stderr fallback while the caller has no logging handler |
| `stats.py` | `Stats`: what one run counted (imports nothing from saturate, so every stage can name it) |
| `labs/` | lab helpers outside the contract (`compile_cache`: an engine's start-up caches as one archive in a Bucket); nothing in the core imports them |
| `__init__.py` | `pump()` = the composition of the above; agent-mode stdout contract |

### The controller (`Auto`)

Terms used below:

- **tick** — the controller runs on a ~2-second cadence; each tick it sees an `Obs`
  snapshot and returns the new window limit.
- **gauges** — engine-reported metrics scraped from `/metrics`: `waiting`
  (queued requests), `running` (active requests; used by the advisor), `kv` (KV-cache
  utilization, 0–1), `preempts` (cumulative preemptions / SGLang retractions; gates `cut:kv`),
  and `hits` (prefix-cache hit
  rate: SGLang's gauge, over the engine's own window; on vLLM, new hit tokens over new query
  tokens between two scrapes of its `prefix_cache_{queries,hits}_total` counters, per engine
  series, vLLM 0.12 or later — before it they count preempted requests' recompute as reuse. On
  vLLM it is absent on a tick with no new query, after a missed scrape, and across a counter
  reset). No gauges = **blind mode** (successes, errors/timeouts and delivered throughput only).
- **band** — the target range for the engine's `waiting` queue:
  `[max(1, target_waiting//4), target_waiting*2]` (default target 8 → band [2, 16]). Small
  and positive: the engine always has work, never a runaway backlog.
- **delivered throughput** — tokens/sec actually completed this tick; the primary
  signal. Gauges speed decisions up; throughput decides them.

- **admitted vs active work** — `AdaptiveLimiter` tracks both admitted slots (`inflight`) and
  active on-wire HTTP POSTs (`active`, `oldest_active_s`, `active_retries`). A row sleeping on a
  paced `429 Retry-After`, retry backoff, or `_EngineBudget` wait holds an admitted slot without
  being active on the wire. A tick is treated as **parked** when wire activity is tracked,
  nothing completed this tick, and either zero attempts are on the wire (`active == 0`) or every
  active attempt is a brief retry probe started during this tick (`active_retries >= active` and
  `oldest_active_s < tick`). Any active fresh first attempt keeps the tick unparked.

**The search is a hill climber.** Holding a window, `Auto` measures its throughput (tokens/s,
or rows/s when tokens are absent or explicit 0; `tok_s` is compared only when both readings
have positive token throughput). Then it tries one move, a *trial*: the window
times the next factor of `MOVES` (×2, ×4, ×1.5, ×1.25, ×⅞, then over again). Once the trial
window's own readings have arrived (two latencies at that window, by Little's law, and three
ticks — a wider trial that already shows a gain of `improve` is kept as soon as its evidence
window is in; only a loss waits for the settle), its throughput is compared with the reading
just before the move. A gain of 5% keeps
a wider window and starts `MOVES` over at ×2, so while each doubling pays it keeps doubling
(slow-start). A narrower window is kept unless throughput fell 5%, and a run of moves down is
judged against the reading where the run began. Anything else reverts, moves on to the next
factor, and doubles the wait before the next trial (1, 2, 4 … 32 evidence windows): a plateau
is retried rarely but never given up on. The ×4 move crosses a flat stretch that a doubling
cannot see past (SGLang's from 32 to 64); ×⅞ trims a window that overshot the engine's cap.
The same search runs with or without gauges: gauges feed the cuts below, and no trial opens
while the engine's queue stands at or above the band's low end. Parked ticks do not append
zero-throughput samples, do not advance trial ticks or open-age, and do not open or judge trials
on stale evidence (without calling `note_pause()`, which remains reserved for breaker outages).

Per tick, the first rule that applies wins and names itself as the tick's `reason` (telemetry
§6); `Stats.cut_reasons` counts the `cut:*` ones. Each rule is a sans-IO function
(it changes nothing but the jitter's `auto.rng`) in `saturate/controller.py`'s `RULES`, built from
`when(condition, action)`, over a frozen `State` whose phase is `Steady`, `Trial` or
`Settling`:

```mermaid
flowchart TD
    CD{settling after a cut\nor revert?} -- yes --> HOLD[hold]
    CD -- no --> BP{backpressure share?\n429 no Retry-After / 408 / timeout / 5xx}
    BP -- yes --> CUT[halve, or step under\na known ceiling]
    BP -- no --> KV{KV high AND hit rate low\nAND a preemption, if counted?}
    KV -- yes --> CUT
    KV -- no --> ST{window full, active POST\nsilent past patience?}
    ST -- yes --> CUT
    ST -- no --> IB{source slower\nthan engine?}
    IB -- yes --> HOLD
    IB -- no --> HI{queue above band?}
    HI -- yes --> DOWN[step down by\nthe excess queue]
    HI -- no --> PK{all admitted rows parked\nin quota/retry sleeps?}
    PK -- yes --> HOLD
    PK -- no --> TR{trial open?}
    TR -- yes --> J[judge when gain shows\nor settled: keep or revert]
    TR -- no --> U{window ≥80% used\nand queue below band?}
    U -- no --> HOLD
    U -- yes --> S[after the backoff:\nopen the next trial]
```

| reason | when | action |
|---|---|---|
| `hold:cooldown` | after a cut or revert: at least max(2 ticks, the last latency) (3 ticks when unknown), and longer while the oldest active on-wire POST (`oldest_active_s`, falling back to `oldest_s` when untracked) predates the change (draining capped at the stall patience) | hold; the old window's completions are not evidence |
| `cut:bp` | backpressure (429 without `Retry-After`, 408, timeouts/transport failures, 5xx; a `Retry-After` 429 is waited out, never cut; a `Retry-After` on 408/5xx is waited out while still counting as pressure) on at least `bp_frac` of this tick's outcomes | halve and remember the window as a ceiling (growth stops ⅛ under it); at a ceiling met before, step under it instead — unless the previous cut already stepped below a ceiling while holding and backpressure continues, in which case halve (capacity dropped). A ceiling is released after 300 s, because a provider's limit can rise; the first move past a released ceiling goes at most ⅛ past it |
| `cut:kv` | KV ≥ 0.9 AND prefix-hit rate < 0.5 or absent (no evidence of reuse this tick) AND, when this observation carries a preemption counter (vLLM; SGLang retractions), a preemption since the last reading (the first reading, or the first after a missing one, is a baseline; a counter that goes down counts as a preemption) | halve — a full cache without preemptions is a busy engine (a large model runs there); high KV with healthy hits is cache reuse |
| `cut:stall` | window full, not a parked tick, and nothing completed for max(`stall_ticks` × tick [default 3 ticks], 3× latency) (with `oldest_active_s >= patience` when wire activity is tracked), after at least one completion has arrived since run start or after the last cut finished draining (`stall_armed`; completions during settling do not arm it, and a trial revert preserves `stall_armed`); once per episode | halve — a wedged engine reads as an empty queue because nothing new is admitted (paced `429 Retry-After` sleeps never trip stall; a cold-start hang before any completion is left to request timeouts) |
| `hold:input_bound` | the source, not the engine, starves admission | hold; starved ticks are not evidence |
| `cut:queue` | queue above band (not before the first completion ever) | step down by the excess queue: at least `step`, at most half the window |
| `hold` (parked) | wire activity is tracked, nothing completed this tick, and either zero attempts are on the wire (`active == 0`) or every active attempt is a brief retry probe started during this tick (`active_retries >= active` and `oldest_active_s < tick`; any active fresh first attempt keeps the tick unparked) | hold window and search state; freeze samples and trial age without opening/judging trials or calling `note_pause()` |
| `hold:kept` / `revert` | a trial's readings are in: kept on a gain (up) or no loss (down), else reverted | a kept move up restarts `MOVES`; a revert advances it and doubles the backoff |
| `hold` | window under 80% used, or a queue at or above the band's low end | hold |
| `hold:ack` | waiting for an evidence window (`limit` completions and two throughput samples), or for a trial to settle — and no trial opens on a zero-throughput reading or a silent tick | hold |
| `hold:plateau` | waiting out the backoff between trials | hold |
| `hold:jitter` | the backoff is out, after a failed trial (backoff > 1): a random 0–4 more ticks on which the trial is due, drawn once per trial; other holds do not count | hold — clients sharing one endpoint fall out of step, and a hold they all see (a shared queue in band) does not put them back in step |
| `trial:up` / `trial:down` | the next move opens | move the window; judged later |
| `hold:ceiling` / `hold:floor` | a move would cross `max_limit` or a backpressure ceiling (or try a narrower move at an active backpressure ceiling) / `min_limit`, or a cut is already at `min_limit` | skip to the next move; a cut arms nothing |

A cut during a trial counts as a failed trial: the window goes no higher than where the trial
began (except a queue cut, which steps by what the gauge shows). Latency is the p50 of successful
attempts only — retries, backoff, breaker waits and
poison rows are excluded — and waits are integrated in seconds from the measured tick.
Trial jitter is inspired by BBR's probe desynchronisation and the additive jitter of stamina and
tenacity (a uniform 0–4 extra ticks when `backoff > 1`, none during Startup). Without it, clients that share one
endpoint (sharded Jobs, or a team on one server) open their trials on the same tick, all see the
shared queue or the shared 429s, and all cut at once: a sawtooth. `Auto(seed=...)` fixes the
schedule (tests); by default each Auto draws its own. Blind clients sharing one engine (no
gauges, no 429s) remain a known gap: each judges its own throughput, a larger share of a fixed
total reads as a gain, and all grow to `max_limit` (a strict xfail in tests/test_controller_slow.py
pins it). Set `max_limit`, or expose the engine's /metrics.

`bench/controller_sim.py` scores any version of the controller against simulated engines
(tests/sim_engine.py). On random engines (a Hypothesis property) it reaches at least 75% of the
best fixed window: past a flat stretch that starts below the initial window, a gain just over
`improve` can read as flat, and the climber stays below it.

Before the first request, `AdaptiveClient` probes the engine once (`signals.probe`, unless
signals are off) for three things. Its capacity: SGLang `/v1/loads` or `/get_server_info`
`max_running_requests`, llama.cpp `/props` `total_slots`, TEI `/info`
`max_concurrent_requests`, TensorRT-LLM `/server_info` `max_batch_size` (1.3 and later); vLLM
reports none. Its engine, from the same response shapes. And, on llama.cpp, whether its metrics
endpoint is on (`/props` `endpoint_metrics`). The paths are asked at once, with 2 s per-phase timeouts (up to 6 s per path),
and each is read by its engine's own response shape.

Unless the caller set `initial`, `Auto` starts at the capacity (`Auto.begin`, once per run, from
the caller's unchanged configuration): above it by min(capacity, 2 × target_waiting) for an
engine that queues the rest, so a waiting request refills a free slot; exactly there, and never
above it, for TEI, which rejects the rest with 429s.

TEI's number counts inputs, not requests: it takes one permit per text of a batch request, and
rejects the request when one is missing. So for TEI the client also keeps its own copy of that
count (`core._EngineBudget`, with `signals.tei_inputs`): a request holds one unit per input
for the whole row, retries and their backoff included, under a `Fixed` window as well as
`Auto`. The window still counts requests. The copy counts this client only; a second client of the same server can still cause
rejections, and without the probe (`signal_source="none"`) there is no copy.

The scrape reads the probed engine's own metrics path. TensorRT-LLM's `/metrics` is JSON
iteration stats that each read clears, so a scrape there would take them from every other
reader: its Prometheus gauges are read at `/prometheus/metrics` instead. A TensorRT-LLM too old
for `/server_info` is named by its first `/metrics` reply (JSON); that read is the only one. An
engine that reports its metrics off is never scraped. Blind mode names why the reads missed
(unreachable, an HTTP status, no engine gauges in the reply) and, for a known engine, the flag
that turns its gauges on (`signals.METRICS_FLAG`).

`Fixed(n)` bypasses the `Auto` search (its capacity start, moves, and bounds); the startup
probe, gauge scrape, and TEI budget still run. Defaults: `Auto(target_waiting=8, initial=None (the engine's
capacity, else 64),
max_limit=512, step=8)`; cap `max_limit` (~128) for vision workloads — in-flight
images live in host RAM.

### Seams

- **Transport** — HTTP (`transport.py` over `http.py`) is the only built-in transport, and
  there is no transport protocol class. `Request(response="json"|"text"|"bytes")` decodes
  arbitrary JSON values (including JSON arrays such as TEI `/embed` and `/rerank`), strict
  charset-decoded text, or raw binary bytes into `Response(body, headers, status_code)`,
  returning `(Response | None, Failure | None)` from `AdaptiveClient.send()`. Callers opt into
  full `(row, Response)` access via `ResponseParser(fn)` without changing `pump()`'s signature.
  An in-process vLLM/SGLang transport is planned (high-rate, short-output regime); custom
  transports can drive `AdaptiveLimiter` directly.
- **Provider- and modality-agnostic boundary** — `transport.py` stays free of MIME-prefix
  registries, vendor-branded headers, `200`-body error-envelope heuristics, and provider error
  text matching. Retry and backoff follow RFC 9110 (`408`, `Retry-After` on `429`/`408`/`5xx`),
  decoding uses strict stdlib MIME/charset checks, and optional fallback headers are restricted
  to generic names (`x-prompt-tokens`, `x-completion-tokens`, `x-finish-reason`). Engine
  metrics and capacity knowledge stays isolated in `signals.py` tables and degrades to blind
  mode on any ambiguity.
- **SignalSource** — a scrape of the engine's metrics path (`HttpScrape`: `/metrics`, or the
  engine's own, `signals.METRICS_PATH`) or none (`Null`); the controller only ever sees an
  `Obs`. A source that raises leaves that tick without gauges (blind mode); it never ends the
  run. The metrics table (`signals.METRICS`, one row per engine metric)
  matches both metric-name spellings per engine because the k8s Gateway API Inference Extension (GAIE) protocol fixes gauge *semantics* but
  not their names (see [why.md §7](why.md)). TEI publishes
  one gauge, its queue depth (`te_queue_size`), and the controller does not read it: every
  text waits in that queue for a GPU batch, so it is deep on a healthy server and counts
  texts, not requests. On TEI the controller runs on throughput and rejections alone.
- **Sink** — one invariant: *an id returned by `existing_ids()` implies its record is
  durable; an id absent implies re-processing is safe.* `ParquetSink` carries the full
  CONTRACT; `FileSink` (`saturate/file_sink.py`, one file per row, strict `str` UTF-8 or raw
  `bytes`/`bytearray`/`memoryview`, filesystem as manifest) is the second implementation; bring
  your own. All optional hooks are read in one place (`sink_hooks()`).
- **AdaptiveLimiter** — `slot()/observe(outcome)`: a drop-in replacement for a fixed
  semaphore in hosts that keep their own transport and IO (datatrove-shaped stacks).

### Invariants (tested)

Durable error sidecars, not lost rows · success-only `part-*.parquet` (no `error` column) ·
idempotent pending-flush retries under stable keys (zero duplicate successes on partial flush
failure) · no `read_output()`/resume split-brain · exactly-once admission per id (across runs
via manifest-first exact resume; within runs via dedup) · reserved keys `id`, `error` always win
over parse output · schema-invalid responses are never marked success · the breaker can pause
but never strand (waiters always released; an outage — or a window filled entirely by persistent
5xx-poison rows — that outlives `max_open_s` ends the run with `FatalTransportError` and
unwritten in-flight rows) · stdout in agent mode is exactly one JSON line.

### Known bounds (documented, not hidden)

Resume/dedup id-sets are in-memory (~10M rows comfortable; shard-scoped done-sets are
the planned fix beyond). Multi-step async job routes (submit → poll → download) are out of core
scope and belong in recipes over `AdaptiveLimiter`. vLLM
pooling-model serving (embeddings) processes one batch per request, so embeddings
scale by fan-out, not by window. Frequent flushes to `hf://datasets/…` sinks mean
frequent commits — prefer buckets while a fan-out run is hot, publish to a dataset
repo at the end.
