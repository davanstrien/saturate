# CONTRACT.md — saturate on-disk format and stdout schema (0.x)

Practical guarantees for what `saturate` writes on disk and to stdout so any tool that reads
Parquet or JSON can consume, monitor, or resume an output **without importing `saturate`**.

**Stability (0.x):** this describes the current format (0.5+). During 0.x, pin an exact version
if a downstream tool depends on exact filenames or columns, and check `CHANGELOG.md` before
upgrading. Controller, transport, breaker, and engine lifecycle are runtime implementation
details documented in [docs/design.md](docs/design.md) and [docs/pipeline.md](docs/pipeline.md).

## 1. Output layout and sink protocol

Any object implementing `existing_ids(retry_errors=False)`, `append(record)`, and `flush()` is
a sink; optional hooks live in `saturate.sink_hooks()`. In the sink protocol, `id` and `error`
are reserved keys: a record with `error is None` (or absent) is a success, and `error: str`
(including `""`) is a failure.

The default `ParquetSink` writes:

```text
out/
├── part-{ms}-{seq}-{uuid8}.parquet                         # append-only success parts (zstd)
└── __saturate/
    ├── errors/err-{ms}-{seq}-{uuid8}-{chunk}-n{n}-b{b}.jsonl  # authoritative failure records
    ├── manifest/ids-part-….parquet                         # [id] sidecar, 1:1 with its part
    ├── completions/shard-{rank}.done                       # advisory completion marker per shard
    ├── completions/stats-{rank}.json                       # exact run summary (Stats + rank/world)
    └── telemetry/telemetry-shard{rank}-….jsonl             # per-tick controller trajectory
```

- **Success-only Parquet parts:** `part-*.parquet` holds `id: string` plus your output columns —
  no `error` column. Parts are append-only with globally unique names across shards and re-runs.
  An all-error flush writes zero Parquet parts and zero manifests.
- **Authoritative error sidecars:** `__saturate/errors/err-*.jsonl` holds uncompressed pure-ASCII
  JSONL (`{"id": ..., "error": ...}\n`, compact separators, `ensure_ascii=True`, mandatory
  trailing `\n`). Clean flushes write zero error files. Individual diagnostics are capped at
  8 KiB (`... [truncated]`; IDs are never truncated), oversized error flushes split between
  complete lines at ~16 MiB actual encoded bytes, and `-n{count}-b{bytes}` enables truncation
  detection on non-atomic stores. Error writes are authoritative (never downgraded to warnings);
  failed mixed flushes retry idempotently under the same stable keys so successes are never
  duplicated.
- **Publication by store:** locally, parts, manifests, and error files write to hidden temp files
  and commit with `os.replace`. On `hf://datasets/...`, part + manifest + error chunks land in
  one commit; on `hf://buckets/...`, they upload in one `batch_bucket_files` call (with
  best-effort deletion on failure). Explicit `@revision` HF paths fall back to independent fsspec
  writes; any uncovered part is scanned on resume.
- **Declared vs inferred schema:**
  - `schema=` accepts a `pyarrow.Schema` or any `.arrow_schema` carrier (e.g. `datasets.Features`,
    preserving Arrow metadata on parts and stripping it from manifests). It must declare
    `id: string`, must **not** include `error`, and allows non-nullable user fields. Unwritable or
    unroundtrippable Arrow types (unions, run-end encoded, intervals, empty structs, zero-width
    binary/fixed-size lists, duplicate nested names, `list_view` on PyArrow `<25`, and
    `FixedSizeList` on PyArrow `<26`) are rejected before creating the output directory.
  - Without `schema=`, types are inferred from successes only (fields seen only as `null` or
    empty lists are omitted until typed). Once pinned, every later part carries the full pinned
    schema and never changes column types; incompatible values are demoted to
    `__saturate/errors/` before Arrow construction. Use `schema=` for multi-shard runs or direct
    `load_dataset()` / `pq.read_table()` consumption.
- **Loaders & readers:** `datasets` and PyArrow skip `__*` directories automatically, reading
  clean success parts directly (see [docs/guide.md](docs/guide.md#publishing-outputs-buckets-vs-datasets)
  for private Bucket → `push_to_hub` and dataset-card `configs:` handoff). `read_output(out)`
  yields `(id, row)` for successes (latest success wins; holds successes in RAM, ~1M-row comfort)
  and **enforces no-split-brain**: uncovered corrupt parts are logged and skipped (matching
  resume), while any part that resume can establish as durable (via a readable manifest or
  readable ID projection) raises `RuntimeError` with the path, PyArrow version, and cause.
  `read_errors(out)` yields `(id, error)` for unresolved failures by default
  (`unresolved_only=False` streams every historical failure attempt).

## 2. Row IDs and sharding

IDs must be non-empty, valid UTF-8 strings that are globally unique across writers sharing one
output and stable across re-runs:

- **Default (`saturate.source.content_id`):** 16-hex-char (~64-bit) content hash of the row
  (`json.dumps` semantics; raw `bytes`/`bytearray`/1D single-byte `memoryview` hash under a
  `bytes-v1:` prefix with their paths). Safe to ~10M rows; supply your own IDs well before
  ~5×10⁹ rows.
- **`dataset_rows`:** `{repo}[@{revision}]:{config}:{split}:{i:09d}` by default (`revision`
  included only when pinned), or `ids=("column", name)` to select a literal column even if named
  `index` or `content`.
- **`bucket_rows`:** fsspec path without scheme (relative to `root=` when given); widening a glob
  preserves existing IDs.
- **Sharding (`shard=(r, K)`):**

```text
shard_of(id, K) = int.from_bytes(sha1(id.encode("utf-8")).digest()[:8], "big") % K
```

  Disjoint, covering, order-independent, and safe if `K` changes between runs. Pass the same
  `(r, K)` to source and `pump()`; `limit=` counts input rows before sharding.

## 3. Resume semantics

- **Exact anti-join on `id`:** within-run duplicate IDs are admitted once (`rows_deduped`).
  Across runs, `existing_ids()` computes:
  `successes` (from `[id]` or legacy `[id, error]` manifests and uncovered parts) and
  `failures` (legacy inline errors ∪ `__saturate/errors/err-*.jsonl`, discovered even with zero
  Parquet parts). `error_only_ids = failures - successes`. Default resume skips
  `successes | failures`; `retry_errors=True` skips `successes` alone.
- **Fault tolerance:** orphan manifests (missing part) are ignored with a warning; missing or
  corrupt manifests fall back to scanning their part; demonstrably corrupt uncovered parts and
  corrupt/truncated JSONL error files are warned and skipped so resume re-requests them. Logs at
  INFO past 1,000 manifests or 1,000 error files.
- **Flush triggers (`ParquetSink`):** `flush_every` rows (default 1,000), `flush_bytes` soft
  estimated payload trigger (default 128 MiB; `None` disables), or `flush_interval_s` (default
  10 s local / 60 s remote; `0` disables age-based flushing — use `flush_every=1` for per-row
  durability). Breaker pause/recovery and cancellation rules live in
  [docs/pipeline.md](docs/pipeline.md).

## 4. Errors and healing

- **Durable errors (`ParquetSink`):** unrecoverable endpoint, `to_request`, `parse`, or schema
  failures land in `__saturate/errors/*.jsonl`. Default `fail_fast=32` holds early failures
  until the first success and aborts with `FatalTransportError` (writing none of them) if the
  first 32 completed rows all fail (`fail_fast=0` or `retry_errors=True` disables it).
  (`FileSink` writes one atomic file per success, accepts strict `str` UTF-8 or raw bytes, writes
  no file on failure, and retries failures by absence on the next run.)
- **Healing:** when `retry_errors=True` succeeds for a previously failed ID, the new success
  lands in `part-*.parquet` while historical JSONL errors remain untouched. Success always wins:
  `read_output()` returns successes only and `read_errors()` omits healed IDs by default.
- **No invalid successes:** raise in `parse` for an HTTP 200 whose body fails your workload's
  checks so it is recorded as a failure.

## 5. Completion markers and stats

- `__saturate/completions/shard-{rank}.done` (`done`) is written last on normal return (omitted
  on any abnormal exit). Markers are advisory and sticky; they do not certify best-effort
  telemetry/stats writes, and resume never reads them.
- `stats-{rank}.json` holds exact final `Stats` (§7) plus `rank`/`world` (best-effort write).
- Before writing the marker, normal completion verifies
  `rows_total == rows_done_prior + rows_deduped + rows_processed + rows_failed`, raising
  `RowsLostError` (with no marker) if pipeline accounting disagrees.

## 6. Telemetry

One `__saturate/telemetry/telemetry-shard{rank}-….jsonl` per run/shard, one JSON object per
controller tick (~2 s), rewritten periodically and once more on normal exit.

| key | meaning |
|---|---|
| `t` | seconds since run start |
| `dt_s` | actual elapsed seconds since the previous tick |
| `limit` / `next_limit` | window limit before / after this tick's controller decision |
| `inflight` / `active` | admitted rows in flight / on-wire POSTs (`null` when untracked) |
| `breaker_open` | `true` while the circuit breaker paused controller updates this tick |
| `bp` | backpressure events this tick (saturation-shaped 429 without `Retry-After`, 408, timeout, 5xx) |
| `ok` | requests that succeeded this tick (saturation failures surface in `bp`; poison 3xx/4xx and paced `Retry-After` 429s appear in `error_counts` / `read_errors()`) |
| `retries` | retry attempts started this tick (`bp` counts each row once; this counts every resend) |
| `input_bound` | `true` when `bound_by` is `source`, `prep`, or `sink` with `inflight < 0.5 * limit` |
| `tok_s` | delivered tokens/sec this tick (`null` when responses report no token usage) |
| `reason` | controller decision (`hold`, `trial:up`, `trial:down`, `trial:inconclusive`, `revert`, `cut:*`, `hold:*`; unknown values are not errors — treat as hold) |
| `latency_s` | p50 duration of recent successful attempts alone (`null` before first success) |
| `bound_by` | bottleneck verdict (`engine`, `source`, `prep`, `sink`, `loop`, or `null`) |
| `source_s` / `prep_s` | seconds in source iterator / `to_request` (`prep_s` summed across prepare workers) |
| `source_n` | rows read from the source iterator this tick |
| `sink_s` | seconds new rows waited for backlog room because the writer was behind |
| `prep_n` / `prep_workers` | `to_request` calls measured this tick / worker threads (`0` = event loop) |
| `loop_lag_s` | seconds the event loop was blocked this tick (tick-period overrun or on-loop `parse`) |

## 7. Agent stdout / stderr

When any variable in `saturate.AGENT_ENV_VARS` is set to a non-empty, non-falsy value after
stripping (values `"0"`, `"false"`, `"no"`, `"off"`, case-insensitive, count as disabled; e.g.
`AI_AGENT`, `AGENT`, `CLAUDECODE`, `CODEX_SANDBOX`, `CODEX_CI`, `CURSOR_AGENT`), **stdout emits
exactly one line**: the run's `Stats` JSON (unless the caller attaches a logging handler to
stdout). Human logs and hints go to stderr via the `saturate` logger.

`Stats` keys: `rows_total`, `rows_done_prior`, `rows_errored_prior`, `rows_processed`,
`rows_failed`, `rows_deduped`, `prompt_tokens`, `completion_tokens`, `elapsed_s`, `final_limit`,
`input_bound` (`true` if any tick was `input_bound`), `breaker_opens`, `retries`, `hints`,
`tokens_per_sec`, `rows_per_sec` (successful rows per elapsed second), `cut_reasons` (counts by
telemetry `cut:*` reason), `bound_by` (counts by verdict, excluding `null`), `finish_reasons`
(counts of reported finish reasons), `error_counts` (structured failure classes summing to
`rows_failed`).

## 8. Non-guarantees

- **No output ordering** and **no deduplication beyond `id`**.
- **One request per row** (rollouts, batching, and fan-out compose outside `pump()`).
- **No price estimation:** observed tokens and latencies only.
- **No automatic schema migration:** without `schema=`, a pinned type never moves and reloads
  from the newest readable part on resume; concurrent shards without `schema=` can disagree.

*Legacy compatibility:* 0.5 still reads legacy 0.4 inline `[id, error]` parts/manifests and
pre-0.3 `_manifest/` sidecars on resume, `read_output()`, and `read_errors()`. Prefer a fresh
output directory when upgrading from 0.4 so all parts share the clean success-only schema.
