# CONTRACT.md — saturate on-disk format and stdout schema (0.x)

What `saturate` writes on disk and to stdout so any tool that reads Parquet or JSON can
consume, monitor, or resume an output **without importing `saturate`**.

**Stability (0.x):** this describes the current format. During 0.x we aim to keep changes
additive (new columns, sidecars, JSON keys), but renames, retypes, or layout changes can still
happen between 0.x releases — pin an exact version if a downstream tool depends on it, and
check `CHANGELOG.md` before upgrading. The format freezes as v1 at `1.0`. Controller,
transport, and engine lifecycle are implementation details outside this spec.

## 1. Output layout

```text
out/
├── part-{ms}-{seq}-{uuid8}.parquet        # append-only data parts (zstd)
└── __saturate/
    ├── manifest/ids-part-….parquet        # [id, error] sidecar, 1:1 with its part
    ├── completions/shard-{rank}.done      # advisory completion marker per shard
    ├── completions/stats-{rank}.json      # exact run summary (Stats + rank/world)
    └── telemetry/telemetry-shard{rank}-….jsonl
```

- **Append-only parts:** `out` is a single fsspec URI (local path, `hf://datasets/...`,
  `hf://buckets/...`). Part names are globally unique across shards and re-runs (`{seq}` orders
  same-writer parts); landed parts are never mutated or removed (a failed or retried write may
  re-use or delete its own failed key).
- **Parts are the truth:** each flush writes the part first, then its manifest sidecar. On
  `hf://datasets/...`, both land in one commit; on `hf://buckets/...`, both upload in one batch
  call (with best-effort deletion of both keys on failure). Explicit `@revision` HF paths fall
  back to two separate fsspec writes; any uncovered part is scanned on resume.
- **Loaders:** `datasets` and PyArrow skip `__*` directories automatically, reading the parts
  raw (including error rows and duplicate rows from retries; for an `hf://datasets` subdir use
  `load_dataset("org/repo", data_dir="data")`). `read_output()` reads every column and applies
  the reader rule (§4); it loads all successful rows into RAM before yielding (~1M-row comfort)
  and logs/skips unreadable parts.

### Columns and schema

| column | type | meaning |
|---|---|---|
| `id` | `string` | globally unique, stable row key (§2) |
| `error` | `string` (nullable) | `null` on success; diagnostic string on failure |

- **Row shape:** success rows carry `{id, <parse fields…>, error: null}`; error rows carry
  `{id, error}` with user columns `null`. `saturate` writes no token/latency columns itself;
  when your `parse` emits them, conventional names are `prompt_tokens`, `completion_tokens`,
  `latency_s` (observed values only, never guessed).
- **Declared schema (`schema=`):** accepts a `pyarrow.Schema` or any object exposing
  `.arrow_schema` (such as `datasets.Features`, preserving Arrow schema metadata such as
  `b"huggingface"` on every data part). Must include `id: string`, nullable `error: string`, and
  nullable output fields, with no duplicate field names at any struct depth and only Parquet
  write/read-back-safe Arrow types (unwritable types such as unions, run-end encoded, intervals,
  empty structs, zero-width fixed-size binary, and `list_view` on PyArrow `<25` are rejected at
  construction; fixed-size lists — including `FixedShapeTensor` storage — require positive
  length, PyArrow `>=26` for both writers and readers, and a nullable field whenever nested
  inside a nullable container). Every part has the exact same schema, so `load_dataset`,
  `pq.read_table`, and `pyarrow.dataset` load the directory directly. Rows with extra, mistyped,
  or non-Python-materializable temporal values (at any depth, including inside lists) become
  error rows under `pump()` (a direct sink `flush()` raises).
- **Inferred schema (default):** no part ever writes a null-typed column or struct field (fields
  seen only as `null` or empty lists are omitted from early parts until typed). Once a column or
  struct field is pinned, every later part carries the full pinned schema (absent values as
  typed nulls) and never changes its type; new struct keys extend the struct from that part on.
  Readers doing strict schema unions must therefore expect nullable user columns. Every part is
  type-compatible with every other (`pq.read_table` and `pyarrow.dataset` never fail on a type
  mismatch), though `pq.read_table` takes the first part's schema and silently drops columns
  introduced in later parts (and `load_dataset` fails if later parts add columns). Read
  multi-part dynamic outputs with `read_output()`,
  `ds.dataset(dir, schema=pa.unify_schemas([pq.read_schema(p) for p in parts]))`, or DuckDB
  `union_by_name`.

## 2. Row IDs and sharding

IDs must be globally unique across writers sharing one output and stable across re-runs (never
from a per-shard counter; a caller-designated key column via `id_key=` / `id_fn=` or global
index is equally conformant):

- **Default (`saturate.source.content_id`):** 16-hex-char (~64-bit) content hash of the row
  (`json.dumps` semantics: tuples as lists, int keys as strings; non-JSON-serialisable objects
  refused). Raw `bytes`/`bytearray`/1D single-byte `memoryview` values at any depth hash by
  SHA-1 under a `bytes-v1:` prefix with their paths so strings cannot spoof bytes. Negligible
  collision odds at ~10M rows; widen or supply your own IDs well before ~5×10⁹ rows.
- **`dataset_rows` index IDs:** `{repo}[@{revision}]:{config}:{split}:{i:09d}` (`revision` is
  included only when pinned — an unpinned run follows the branch and trusts rows were not
  reordered, while a new pin re-runs every row; `config` is what the dataset reports, so
  omitting it equals naming the default; preloaded datasets use `{config}:{split}:{i:09d}` or
  `{split}:{i:09d}`).
- **`bucket_rows` path IDs:** fsspec path without scheme (absolute path for local files, or
  relative to `root=`); the glob does not enter the ID, so widening a glob keeps existing IDs.
- **Sharding (`shard=(r, K)`):**

```text
shard_of(id, K) = int.from_bytes(sha1(id.encode("utf-8")).digest()[:8], "big") % K
```

  A shard of rank `r` keeps only rows with `shard_of(id, K) == r` (disjoint, covering,
  order-independent, and safe when `K` changes between runs because resume keys on `id` across
  the whole output). `pump()` applies the rule to whatever input it
  is given: input already split by `shard_of` passes through whole, whereas input split by any
  other rule (e.g. position) silently drops rows and belongs in its own output without `shard`.
  Passing `shard=` to `bucket_rows` skips fetching other shards; passing it to `dataset_rows`
  skips decoding when loading a repo with index/column IDs and known `dataset.features`
  (content/callable IDs and preloaded datasets decode every row, and `dataset_rows` still
  streams all rows). Pass the same `(r, K)` to source and `pump()`: a different rank with the
  same `K` yields nothing; different `K` values can partially intersect. `limit=` counts input
  rows before sharding.

## 3. Resume semantics

- **Exact anti-join on `id`:** rows with an existing durable record are skipped; within-run
  duplicate IDs are admitted once, and repeats are skipped and counted in `rows_deduped`.
- **Manifest-first scan:** reads manifest sidecars concurrently for existing parts (order-independent;
  orphan sidecars whose part is absent are ignored with a warning), scans any part missing its
  sidecar, and skips unreadable files (at most one part per unreadable uncovered part —
  triggered by `flush_every` rows, `flush_bytes` estimated buffered payload bytes on `ParquetSink`
  checked after append, or the flush interval, whichever comes first, plus any single-row
  overshoot — of rework, never a hard error). Logs at INFO past 1,000 sidecars (raise
  `flush_every`, `flush_bytes`, or `flush_interval_s` on `ParquetSink` to write fewer files).
- **Breaker recovery & run-fatal exception:** while the circuit is open, the breaker pauses
  traffic and trials recovery with one real pending request at a time (FIFO-rotated across
  eligible callers holding window/engine permits, paced by `probe_interval` and any server
  `Retry-After`, bounded by one shared `max_open_s` = 600 s deadline per outage — zero
  synthetic requests, works on any route and modality). A trial that gets a decoded 2xx or
  non-breaker 3xx/4xx/429 answer closes the circuit and returns without double-sending (a
  non-breaker error such as 422 or exhausted 429 records a durable row failure); a
  breaker-failing resendable trial stays in the open breaker without burning a row retry
  attempt; a one-shot non-resendable multipart request that fails a trial with a breaker failure
  aborts with `FatalTransportError` so it stays resumable instead of landing as a durable error. If persistent 5xx-poison rows occupy
  every admitted window/engine slot simultaneously, no healthy row can reach the breaker queue
  and the run aborts at `max_open_s` with `FatalTransportError` (resumable, zero fake errors).
  Rows in flight when the breaker aborts (`FatalTransportError`) write no record so the next
  run retries them.

## 4. Error rows and healing

- **Durable errors (`ParquetSink`):** unrecoverable endpoint, `to_request`, or `parse` failures
  write `{id, error: "<diagnostic>"}` — never dropped, with two resume-favouring guards: default
  `fail_fast=32` (`pump()` and `through()`) holds early failures until the first success and
  raises `FatalTransportError` without writing them if the first 32 completed rows all fail
  (`fail_fast=0` or `retry_errors=True` disables it), and error rows still held by `fail_fast`
  on a breaker `FatalTransportError` stay unwritten so a re-run retries them. (`FileSink`
  accepts only `str` as UTF-8 or `bytes`/`bytearray`/`memoryview` as raw bytes — no implicit
  `str()` conversion — writes no file on failure, and retries next run.)
- **Reader rule (healing):** when `retry_errors=True` re-admits an error-only ID and succeeds,
  both records remain on disk and readers let `error IS NULL` win.
- **No invalid successes:** raise in `parse` for an HTTP 200 whose body fails your workload's
  structural check so it lands as an error row.

## 5. Completion markers and stats

- `__saturate/completions/shard-{rank}.done` (payload: `done`) is written last when a shard
  returns normally (omitted on any abnormal exit, e.g. `FatalTransportError`, `RowsLostError`,
  source/sink error, or cancellation). Markers are advisory and sticky across re-runs; they do
  not certify row-level success or sidecar presence, and resume never reads them.
- `stats-{rank}.json` holds exact final `Stats` (§7) plus `rank`/`world` (telemetry tick sums
  are approximate; stats are exact). Stats and telemetry sidecars are best-effort (write
  failures are non-fatal; custom sinks without `write_stats` write no stats file).
- Before writing the marker, normal completion verifies
  `rows_total == rows_done_prior + rows_deduped + rows_processed + rows_failed`, raising
  `RowsLostError` (with no marker; rows already written stay and a re-run resumes the rest) if
  pipeline accounting disagrees. The check covers pipeline counts, not the sink's own storage.

## 6. Telemetry

One `__saturate/telemetry/telemetry-shard{rank}-….jsonl` per run/shard, one JSON object per
controller tick (~2 s), rewritten periodically (interval =
`max(30 ticks local / 150 ticks remote, ticks / 4)`) and once more on a normal exit.

| key | meaning |
|---|---|
| `t` | seconds since run start |
| `limit` | window limit this tick |
| `inflight` | requests in flight |
| `waiting` / `running` | engine queue gauges (`null` when blind) |
| `bp` | backpressure events this tick (saturation-shaped 429 without `Retry-After`, 408, timeout, 5xx) |
| `ok` | requests that succeeded this tick (saturation failures surface in `bp`; poison 3xx/4xx and paced `Retry-After` 429s appear in row `error` / `error_counts`) |
| `retries` | retry attempts started this tick (`bp` counts each row once; this counts every resend) |
| `input_bound` | `true` when `bound_by` is `source`, `prep`, or `sink` with `inflight < 0.5 * limit` |
| `tok_s` | delivered tokens/sec this tick |
| `kv` / `hits` / `preempts` | KV-cache utilization · prefix-cache hit rate · scheduler preemptions (when exposed) |
| `reason` | controller decision (`hold`, `trial:up`, `trial:down`, `revert`, `cut:*` e.g. `cut:bp`/`cut:kv`/`cut:stall`/`cut:queue`, `hold:*`; `hold` for `Fixed`; custom controller's `last_reason`; the value set is not frozen — treat unknown values as hold) |
| `latency_s` | p50 duration of recent successful attempts alone (`null` before first success) |
| `bound_by` | bottleneck verdict (`dt` = actual tick duration in seconds), first matching wins: (1) largest of `source_s`, `prep_s / max(1, prep_workers)`, `sink_s` (tie order: `source`, `prep`, `sink`) when `>= 0.25 * dt` and `inflight < 0.5 * limit`; (2) `prep` when `prep_workers == 0` and `prep_s >= 0.5 * dt`; (3) `loop` when `loop_lag_s >= 0.5 * dt`; (4) `engine` when window full or admission wait `> source_s + prep_s`; else `null` |
| `source_s` / `prep_s` | seconds in source iterator / `to_request` (`prep_s` summed across prepare workers) |
| `sink_s` | seconds new rows waited for backlog room because the writer was behind |
| `prep_n` / `prep_workers` | `to_request` calls measured this tick / worker threads (`0` = event loop) |
| `loop_lag_s` | seconds beyond tick period and gauge scrape (blocked event loop) |

## 7. Agent stdout / stderr

When any variable in `saturate.AGENT_ENV_VARS` is non-empty after stripping (e.g. `AI_AGENT`,
`AGENT`, `CLAUDECODE`, `CODEX_SANDBOX`, `CODEX_CI`, `CURSOR_AGENT`; any non-empty value enables
it — there is no off-switch once set), **stdout emits exactly one line**: the run's `Stats` JSON
(unless the caller attaches a logging handler to stdout). All human logs and hints go to stderr
via the `saturate` logger while the caller has configured no logging handler.

`Stats` keys (kept additive where possible during 0.x; frozen at 1.0): `rows_total`, `rows_done_prior`, `rows_errored_prior`,
`rows_processed`, `rows_failed`, `rows_deduped`, `prompt_tokens`, `completion_tokens`,
`elapsed_s`, `final_limit`, `input_bound` (`true` if any tick was `input_bound`),
`breaker_opens`, `retries`, `hints`, `tokens_per_sec`, `rows_per_sec` (successful rows per
elapsed second), `cut_reasons` (counts by telemetry `cut:*` reason), `bound_by` (counts by
verdict, excluding `null`), `finish_reasons` (counts of `choices[*].finish_reason` or generic
`x-finish-reason` response headers across responses that reported them; empty otherwise),
`error_counts` (structured failure classes summing to `rows_failed`).

## 8. Non-guarantees

- **No output ordering** and **no deduplication beyond `id`**.
- **One request per row** (rollouts/trajectories are a different primitive).
- **No dollar figures:** cost-like values are measured tokens and latencies only, never guessed
  prices.
- **No automatic schema migration:** without a declared schema, a pinned column type never moves
  and is reloaded from the newest readable part on resume. Same-kind values that fit are cast
  (`int` → `double` or `int32`, `[1]` → `list<double>`, struct missing a pinned field; new
  struct fields extend the struct); incompatible values or overflows (`float` → `int`, `int` →
  `string`, `int` overflow) become error rows at flush and never reshape the pin (only rows
  written as successes shape the pin — a demoted error row introduces no new column or field
  type). Concurrent shards with a dynamic schema each pin from their own first rows and can
  disagree — pass `schema=` for multi-shard runs.

*Pre-0.3 compatibility:* 0.3 changed `dataset_rows`/`bucket_rows` ID formats and moved sidecars
under `__saturate/`. 0.3 does not resume 0.2 `dataset_rows`/`bucket_rows` outputs (their rows
run again), and outputs written before null-typed fields were omitted from parts can still fail
whole-folder reads.
Resume still reads legacy `_manifest/` sidecars, but move pre-0.3 `_manifest/`, `completions/`,
and root telemetry under `__saturate/` before loading with `datasets` or PyArrow.
