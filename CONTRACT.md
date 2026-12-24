# CONTRACT.md — saturate on-disk format and stdout schema (0.5+)

Practical guarantees for what `saturate` writes on disk and to stdout so any tool that reads
Parquet or JSON can consume, monitor, or resume an output **without importing `saturate`**.

**Stability (0.x):** this specifies the `0.5.0` format. During `0.x`, pin an exact version if a
downstream tool depends on exact filenames or columns, and check `CHANGELOG.md` before upgrading.
Controller, transport, breaker, and engine lifecycle are runtime implementation details documented
in [docs/design.md](docs/design.md) and [docs/pipeline.md](docs/pipeline.md).

## 1. Output layout and sink protocol

### Sink and ErrorSink protocols

`pump(output=...)` requires an explicit `Sink` (passing a bare `str` or `Path` raises
`TypeError`). Any object implementing the 3-method `Sink` protocol works:

- `success_ids() -> AbstractSet[str]` — returns all durable succeeded IDs.
- `append(id: str, row: dict[str, Any], /) -> None` — receives payload-only clean successes (no
  `"id"` or `"error"` keys). Raise `RowRejected` (a `ValueError` subclass) **before mutating sink
  state** to reject a single row; any other exception aborts the run.
- `flush() -> None` — makes buffered writes durable. `pump()` calls `flush()`, never `close()`;
  the caller owns opening and closing external resources (database connections, clients).

Durable failure recording is an optional paired protocol (`ErrorSink`). Implement **both** methods
or **neither** (implementing only one raises `TypeError` in `pump()` and `drain()`):

- `error_ids() -> AbstractSet[str]` — returns all durable failed IDs (may include healed IDs;
  `saturate` computes `error_only = error_ids - success_ids` and does not call `error_ids()` when
  `retry_errors=True`).
- `append_error(id: str, error: str, /) -> None` — records a capped diagnostic string for a
  failed row.

Optional lifecycle and telemetry hooks (`flush_interval_s`, `buffered_since`, `begin_run`,
`write_telemetry`, `write_stats`, `write_marker`, `telemetry_every_ticks`, `retry_hint`) are read
in one place via `saturate.sink_hooks()`.

### Built-in directory sinks (`ParquetSink` and `JsonlSink`)

A directory holds **either** `part-*.parquet` (`ParquetSink`) **or** `part-*.jsonl` (`JsonlSink`)
— never both. Mixing Parquet and JSONL parts in one directory raises `ValueError` on resume,
initial/first-success flush validation, and unified directory reads. There are **no**
`__saturate/manifest/` files in `0.5+`.

```text
out/
├── part-{ms}-{seq}-{uuid8}.parquet              # OR part-{ms}-{seq}-{uuid8}.jsonl (never mixed)
└── __saturate/
    ├── errors/err-{ms}-{seq}-{uuid8}-n{n}-b{b}.jsonl          # authoritative failure records
    ├── completions/shard-{rank}.done            # advisory completion marker per shard
    ├── completions/stats-{rank}.json            # exact run summary (Stats + rank/world)
    └── telemetry/telemetry-shard{rank}-….jsonl  # opt-in per-tick controller trajectory
```

- **Success-only parts:** `part-*.parquet` (zstd-compressed) and `part-*.jsonl` (strict UTF-8
  JSONL with an `"id"` key) hold successes only — never an `"error"` column or key. Parts are
  append-only with globally unique names across shards and re-runs. An all-error flush writes zero
  data parts.
- **Authoritative error sidecars:** `__saturate/errors/err-*.jsonl` holds uncompressed pure-ASCII
  JSONL (`{"id": ..., "error": ...}\n`, compact separators, `ensure_ascii=True`, mandatory
  trailing `\n`). Clean flushes write zero error files. Individual diagnostics are capped at
  8 KiB UTF-8 (`... [truncated]`; IDs are never truncated), buffered errors trigger a flush once
  they reach ~16 MiB so each flush writes at most one data part and one error file, and
  `-n{count}-b{bytes}` enables truncation detection on non-atomic stores. Error writes are
  authoritative (never downgraded to warnings).
- **Publication by store:** locally, data parts and error files write to hidden temp files and
  commit with `os.replace` (process-crash atomic; `saturate` does not issue `fsync` for sudden
  host power loss). Remote stores (`hf://buckets/...`, `hf://datasets/...`, `s3://...`, including
  explicit `@revision` paths) write each file independently through `fsspec` (`HfFileSystem`
  publishes on close and invalidates cache automatically): clean flushes write one part file (one
  commit on `hf://datasets/...`); mixed flushes write one data part and one disjoint error file,
  so a crash mid-flush leaves already-landed successes durable and safely retries any unlanded rows
  on resume without duplicating successes. Pre-existing HF dataset repos with `.gitignore` rules
  matching `part-*` or `__saturate/` are not supported (repos auto-created by `saturate` have no
  `.gitignore`).
- **Legacy pre-0.5 layouts rejected loudly:** pre-0.5 `_manifest/` directories and Parquet parts
  containing an inline `error` column raise `ValueError` on resume, initial flush validation,
  `read_output()`, `read_errors()` (with default `unresolved_only=True`, or when no sidecars
  exist yet), and `existing_ids()`. Finish or read pre-0.5 directories with `saturate 0.4.x`, or
  write `0.5.0` output to a fresh directory.
- **Fixed required schema (`ParquetSink`):** `schema=` is mandatory — `ParquetSink` never infers
  or evolves schemas. Accepted forms:
  - dict shorthand `{"col": str | int | float | bool | bytes | pa.DataType}` (payload columns
    only; `saturate` prepends non-nullable `id: string` automatically; nullable by default),
  - `rows.schema_with({...})` from a typed `Rows` source (`dataset_rows`, `parquet_rows`,
    `bucket_rows`),
  - `pyarrow.Schema` or any `.arrow_schema` carrier (e.g. `datasets.Features`, preserving
    `b"huggingface"` metadata); an optional `id: string` field is tolerated, `"error"` is
    rejected, and non-nullable user fields are allowed.
- **Strict JSON (`JsonlSink`):** zero `pyarrow`/`datasets` imports. Validates and UTF-8 encodes
  every row at `append()` time with `allow_nan=False` (rejecting `NaN`/`Infinity`), recursive
  `str` dict keys (rejecting non-string keys), no `default=str` fallback, and rejecting `bytes`,
  `set`, lone UTF-16 surrogates, or arbitrary objects with `RowRejected`.
- **Local flat files (`FileSink`):** local directory only (`{outdir}/{id}{ext}` from `row[key]`).
  Accepts `str` (UTF-8) or raw `bytes`/`bytearray`/`memoryview`. Rejects `/`, `\`, leading `.`,
  control characters, overlong filenames (>255 bytes including temp suffix), reserved
  `key="id"|"error"`, and case/Unicode filename aliasing. Does not implement `ErrorSink`: failed
  rows leave no file and retry on the next run.
- **Directory readers (`read_output`, `read_errors`, `existing_ids`):** work uniformly for both
  `ParquetSink` and `JsonlSink` directories (refusing mixed directories and pre-0.5 layouts).
  `datasets` and PyArrow skip `__saturate/` automatically, reading clean success parts directly
  (see [docs/guide.md](docs/guide.md#publishing-outputs-buckets-vs-datasets) for private Bucket →
  `push_to_hub` and dataset-card `configs:` handoff). `read_output(out)` yields `(id, row)` for
  successes (latest success wins; holds successes in RAM) and enforces no-split-brain: corrupt
  unreadable parts are logged and skipped (matching resume), while any Parquet part whose ID
  projection is readable but full decode fails raises `RuntimeError` with path, PyArrow version,
  and cause. JSONL parts are validated atomically (whole file valid or corrupt-skipped), so a
  JSONL directory never splits resume from `read_output()`. `read_errors(out)` yields `(id, error)`
  for unresolved failures by default (`unresolved_only=False` streams every historical failure
  attempt).

## 2. Row IDs and sharding

IDs must be non-empty, valid UTF-8 strings that are globally unique across writers sharing one
output and stable across re-runs:

- **Default (`saturate.source.content_id`):** 16-hex-char (~64-bit) content hash of the row
  (`json.dumps` semantics; raw `bytes`/`bytearray`/1D single-byte `memoryview` hash under a
  `bytes-v1:` prefix with their paths). Safe to ~10M rows; supply your own IDs well before
  ~5×10⁹ rows.
- **`dataset_rows`:** `{repo}[@{revision}]:{config}:{split}:{i:09d}` by default (`revision`
  included only when pinned), `"content"`, a column name, `ids=("column", name)` (works even if
  the column is named `"index"` or `"content"`), or a callable. When `ids=("column", "id")` (or
  `ids="id"`), `"id"` is consumed as row identity and omitted from yielded row payloads and
  `.arrow_schema` whether `"id"` was listed in `columns=` or omitted. With repo-id loading and
  index/column IDs, resume-skipped and out-of-shard rows are skipped before decoding media.
- **`parquet_rows`:** zero `datasets` dependency. Reads a single `.parquet` file, an immediate
  directory of `*.parquet` (excluding `__saturate/` and dotfiles), or a glob (`**/*.parquet`),
  opening remote files with `cache_type="none"` and decoding Arrow maps with
  `maps_as_pydicts="strict"`. Multi-file inputs validate payload schema and `b"huggingface"`
  metadata consistency against the first file. Default IDs are positional `row:{i:09d}`; supports
  `"content"`, `ids=("column", name)` (consuming `"id"` from payload & schema when `"id"` is
  selected), or a callable.
- **`bucket_rows`:** fsspec path without scheme; widening a glob preserves existing IDs. Passing
  `root=` enforces path containment under `root` (blocking `..` and symlink escapes locally) and
  strips `root` both for `ids="path"` and as the argument passed to a callable `ids=`.
- **Sharding (`shard=(r, K)`) and `Rows` pushdown:**

```text
shard_of(id, K) = int.from_bytes(sha1(id.encode("utf-8")).digest()[:8], "big") % K
```

  Disjoint, covering, order-independent, and safe if `K` changes between runs. For `Rows` sources
  (`dataset_rows`, `parquet_rows`, `bucket_rows`, `Rows.from_iterable`), pass `shard=` once on
  `pump()`: it pushes `shard=` down automatically (and for `bucket_rows` and eligible repo-loaded
  `dataset_rows`, also pushes the single-scan resume skip-set before downloading bytes or decoding
  media; `parquet_rows` filters batches after read and `Rows.from_iterable` filters yielded pairs),
  and raises `ValueError` if a different `shard=` was already set on the source. `limit=` counts
  input rows before sharding.

## 3. Resume semantics

- **Exact anti-join on `id`:** within-run duplicate IDs are admitted once (`rows_deduped`).
  Across runs, `pump()` and `skip_done()` call `sink.success_ids()` once. When `retry_errors=False`
  and the sink implements `ErrorSink`, they also call `sink.error_ids()`, compute
  `error_only_ids = error_ids - success_ids`, and skip `success_ids | error_only_ids`. When
  `retry_errors=True`, `error_ids()` is **not** called (skipping `__saturate/errors/` scans
  completely) and only `success_ids` are skipped.
- **Manifest-free direct part reads:** `ParquetSink.success_ids()` reads `part-*.parquet`
  directly (opening remote parts with `cache_type="none"` so PyArrow range-reads only the Parquet
  footer and `"id"` column rather than caching entire parts), validating every readable part's
  footer schema against the sink's declared schema on the same handle. `JsonlSink.success_ids()`
  validates each `part-*.jsonl` whole-file atomically.
- **Fault tolerance:** demonstrably corrupt data parts and corrupt/truncated JSONL error files
  are warned and skipped so resume re-requests them. Schema mismatches, legacy pre-0.5 layouts,
  mixed Parquet+JSONL directories, and exhausted operational I/O failures raise. Logs at INFO past
  1,000 parts or 1,000 error files.
- **Flush triggers (`ParquetSink` and `JsonlSink`):** `flush_every` rows (default 1,000),
  `flush_bytes` soft estimated payload trigger (default 128 MiB; `None` disables), buffered
  encoded error bytes reaching 16 MiB (even when `flush_bytes=None`, keeping each flush to at most
  one error file), or `flush_interval_s` (default 10 s local / 60 s remote; `0` disables
  age-based flushing — use `flush_every=1` for per-row durability). Breaker pause/recovery and
  cancellation rules live in [docs/pipeline.md](docs/pipeline.md).

## 4. Failure, acceptance, and healing semantics

- **Single acceptance boundary:** HTTP and `parse()` run in the async row task; only sink
  acceptance and writes (`sink.append(id, row)` / `sink.append_error(id, error)` / `sink.flush()`)
  run on the dedicated writer thread. If `sink.append()` rejects a row for schema, type, JSON, or
  filename reasons, it raises `RowRejected` without mutating sink state; `drain()` counts it as a
  per-row failure and routes it to `append_error(id, error)` when the sink implements `ErrorSink`.
  Once accepted into the buffer, a row is never retroactively demoted at flush.
- **Writer-owned `fail_fast` (`pump()` default `32`; direct `drain()` default `0`):** covers HTTP
  errors, `to_request()`/`parse()` exceptions, and `RowRejected` uniformly. Failures before the
  first accepted success are held in memory; if `fail_fast` consecutive rows fail before any
  succeeds **or** the run reaches normal EOF with `> 0` failures and `0` successes, `drain()` /
  `pump()` aborts with `FatalTransportError` and writes **zero** errors so a fixed re-run retries
  them. Zero-row and all-resumed runs succeed normally. Disabled by `fail_fast=0` (or negative)
  or `retry_errors=True` on `pump()`.
- **Strict `ParquetSink` schema & Python validation:**
  - Exact top-level payload keys (missing or unexpected keys raise `RowRejected`; explicit `None`
    is allowed for nullable fields).
  - Plain `dict` for Arrow structs and maps, `list`/`tuple` for lists, and strict scalar types
    (no silent `int`→`str`, `bool`→`int`, or `float`→`int` coercions; `NaN`/`Infinity` allowed
    in floats, non-nullable fields enforced).
  - Rejected Arrow schema types (checked at `ParquetSink(...)` construction before creating the
    output directory): explicit `pa.dictionary(...)` (declare the underlying value type; Parquet
    dictionary-encodes on disk automatically), unions, run-end encoded, intervals, empty structs,
    zero-width fixed-size binary/lists, duplicate nested field names, `list_view`/`large_list_view`
    on PyArrow `<25`, `FixedSizeList` on PyArrow `<26` (or non-nullable inside a nullable
    container), and unsupported extension storage types. Out-of-range temporal values (e.g.
    timestamps outside Python `datetime` bounds) are rejected per row at `append()` with
    `RowRejected`.
- **Healing:** when `retry_errors=True` succeeds for a previously failed ID on an `ErrorSink`, the
  new success lands in a new data part while historical `__saturate/errors/*.jsonl` records remain
  untouched. Success always wins: `read_output()` returns successes only and `read_errors()` omits
  healed IDs by default.
- **No invalid successes:** raise in `parse` for an HTTP 200 whose body fails your workload's
  checks so it is recorded as a failure (and caught by `fail_fast` if systematic).

## 5. Durability, completion markers, and stats

- **Idempotent pending-flush retry:** if a flush fails partway through publishing its data part
  and/or error file, `ParquetSink` and `JsonlSink` retain the prepared `_PendingFlush` under the
  same stable filenames so retrying `flush()` converges idempotently without duplicating successes.
  Calling `append()` or `append_error()` while a failed flush is still unacknowledged raises
  `RuntimeError` (no append-behind-pending).
- **Row accounting & completion markers:** before writing the marker, normal completion verifies
  `rows_total == rows_done_prior + rows_deduped + rows_processed + rows_failed`, raising
  `RowsLostError` (with no marker) if pipeline accounting disagrees.
- `__saturate/completions/shard-{rank}.done` (`done`) is written last on normal return (omitted
  on any abnormal exit). Markers are advisory and sticky; they do not certify best-effort
  telemetry/stats writes, and resume never reads them.
- `stats-{rank}.json` holds exact final `Stats` (§7) plus `rank`/`world` (best-effort write).

## 6. Telemetry

`pump(telemetry=...)` controls **file persistence only**. An explicit mode overrides
`SATURATE_TELEMETRY` (trimmed, case-insensitive; unset or empty means `off`). Unknown modes
raise `ValueError`.

- `"off"` (default): no telemetry file or periodic rewrites. The controller still ticks;
  `Stats`, hints and error files are unaffected.
- `"lean"`: `lean_tick(tick)` projects each full tick to a 19-key `LeanTick`: `run_id`,
  `elapsed_s`, `interval_s`, `concurrency_limit` (after the decision), `in_flight`,
  `requests_succeeded` (decoded HTTP 2xx responses, before parsing or sink validation),
  `rows_failed`, `tokens_per_sec`, `latency_p50_s`, `latency_p90_s`, `retries`, `errors_429`,
  `errors_5xx`, `errors_4xx`, `errors_timeout`, `paused_s`, `controller_phase`, `bottleneck`,
  `decisions`.
- `"full"`: the original 39-key `Tick` schema below.

With persistence enabled, sinks supporting `write_telemetry` rewrite one
`__saturate/telemetry/telemetry-shard{rank}-….jsonl` per shard-run periodically and on normal
exit, one JSON object per tick (~2 s). No ticks means no file. `EventController` also flushes
pending observations on clean exit; `Auto` and `Fixed` report only completed intervals. `Stats`
counts errors and retries over **all** attempts, including those after the last tick.

In every mode, `pump(on_tick=..., on_attempt=...)` accepts synchronous observers. `on_tick`
receives a full `Tick` on each tick. `on_attempt` receives each `Attempt` observation, including
a separate `retry=True` event when a resend starts. Keep callbacks fast: they run on the event
loop. `pump()` logs observer exceptions without aborting the run.

| key | meaning |
|---|---|
| `run_id` | unique per shard-run; joins that shard’s ticks to its own `Stats` |
| `ts` | wall-clock Unix epoch seconds when the tick closed (aligns multi-client / noisy-neighbor traces) |
| `t` | seconds since run start |
| `dt_s` | actual elapsed seconds since the previous tick |
| `limit` / `next_limit` | window limit before / after this tick's controller decision |
| `inflight` / `active` | admitted rows in flight / on-wire POSTs (`null` when untracked) |
| `breaker_open` | `true` while the circuit breaker paused controller updates this tick |
| `bp` | backpressure events this tick (saturation-shaped 429 without `Retry-After`, 408, timeout, 5xx) |
| `ok` | decoded HTTP 2xx responses this tick, before parsing or sink validation |
| `failed` | rows permanently failed during this tick (transport exhaustion, `to_request()`, `parse()`, or sink `RowRejected`) |
| `retries` | retry attempts started this tick (`bp` counts each row once; this counts every resend) |
| `input_bound` | `true` when `bound_by` is `source`, `prep`, or `sink` with `inflight < 0.5 * limit` |
| `tok_s` | delivered tokens/sec this tick (`null` when responses report no token usage) |
| `prompt_tok_s` / `completion_tok_s` | delivered prompt / completion tokens/sec this tick (`null` when responses report no token usage) |
| `controller_metric` | active controller throughput unit (`weighted_tokens` = `completion + 0.1 * prompt` for `EventAuto`, `completion`/`prompt` for `Auto`, or `rows`) |
| `reason` | controller decision (`hold`, `trial:up`, `trial:down`, `trial:inconclusive`, `revert`, `cut:*`, `hold:*`; unknown values are not errors — treat as hold) |
| `phase` / `ceiling` | controller phase (`ramp`, `steady`, `probe_up`, `probe_down`, `trial`, `settling`, or `null`) / exclusive concurrency ceiling cap (`limit < ceiling`, or `null` when uncapped) |
| `paused_s` | seconds spent in overload drain pause inside this tick (`0.0` when unpaused; excludes post-429 dispatch pacing) |
| `errors_429` / `errors_5xx` / `errors_4xx` / `errors_timeout` | HTTP 429 / non-timeout 5xx & transport / non-429 & non-408 client-error / timeout & HTTP 408 attempt counts observed this tick |
| `latency_s` / `latency_p90_s` / `latency_p99_s` | p50 / p90 / p99 duration of recent successful attempts alone (rolling 128-success window; `null` before first success) |
| `oldest_active_s` | age in seconds of the oldest currently active on-wire request (`null` when none active or untracked) |
| `bound_by` | bottleneck verdict (`engine`, `source`, `prep`, `sink`, `loop`, or `null`) |
| `source_s` / `prep_s` | seconds in source iterator / `to_request` (`prep_s` summed across prepare workers) |
| `source_n` | rows read from the source iterator this tick |
| `sink_s` | seconds new rows waited for backlog room because the writer was behind |
| `prep_n` / `prep_workers` | `to_request` calls measured this tick / worker threads (`0` = event loop) |
| `loop_lag_s` | seconds the event loop was blocked this tick (tick-period overrun or on-loop `parse`) |
| `decisions` | list of discrete controller decisions (`t`, `old_limit`, `new_limit`, `reason`, `from_phase`, `phase`, `rate`, `base_rate`, `ratio`, `metric`, `avg_inflight`, `cohort_completions`, `window_busy_s`, `mean_latency_s`, `mean_work_tokens`, `ceiling`, `pause_remaining_s`, `retry_after_s`) recorded during this tick (`[]` on quiet ticks) |

## 7. Agent stdout / stderr

When any variable in `saturate.AGENT_ENV_VARS` is set to a non-empty, non-falsy value after
stripping (values `"0"`, `"false"`, `"no"`, `"off"`, case-insensitive, count as disabled; e.g.
`AI_AGENT`, `AGENT`, `CLAUDECODE`, `CODEX_SANDBOX`, `CODEX_CI`, `CURSOR_AGENT`), **stdout emits
exactly one line**: the run's `Stats` JSON (unless the caller attaches a logging handler to
stdout). Human logs and hints go to stderr via the `saturate` logger.

`Stats` keys: `run_id` (shared with telemetry ticks), `saturate_version`, `rows_total`,
`rows_done_prior`, `rows_errored_prior`, `rows_processed`, `rows_failed`, `rows_deduped`,
`prompt_tokens`, `completion_tokens`, `elapsed_s`, `final_limit`, `limit_mean` (time-weighted mean
concurrency limit across ticks), `inflight_mean` (time-weighted mean in-flight count across ticks),
`paused_s` (total overload-drain pause seconds across ticks), `controller` (compact controller
fingerprint), `latency_p50_s` (run-wide p50 latency over bounded 4,096-success reservoir),
`latency_p90_s` (run-wide p90 latency), `latency_p99_s` (run-wide p99 latency), `decisions_total`
(discrete controller decisions recorded), `input_bound` (`true` if any tick was `input_bound`),
`breaker_opens`, `retries`, `errors_429`, `errors_5xx`, `errors_4xx`, `errors_timeout`, `hints`,
`tokens_per_sec`, `rows_per_sec` (successful rows per elapsed second), `cut_reasons` (counts by
telemetry `cut:*` reason), `bound_by` (counts by verdict, excluding `null`), `finish_reasons`
(counts of reported finish reasons), `error_counts` (structured failure classes summing to
`rows_failed`).

## 8. Non-guarantees

- **No output ordering** and **no deduplication beyond `id`**.
- **One request per row** (rollouts, batching, and fan-out compose outside `pump()`).
- **No price estimation:** observed tokens and latencies only.
- **No dynamic schema inference or automatic migration:** `ParquetSink` requires a fixed `schema=`
  and verifies existing part footers against it before writing; use `JsonlSink` when row shapes
  vary. Pre-0.5 `_manifest/` directories and inline-`error` Parquet parts are rejected loudly —
  finish or read them with `saturate 0.4.x`, or write `0.5.0` output to a fresh directory.
