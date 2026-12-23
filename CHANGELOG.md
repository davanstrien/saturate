# Changelog

All notable changes to saturate are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/).

saturate is experimental. Before 1.0, any minor release (0.x) can change the API, the
defaults or the output layout, often with no deprecation period. Pin an exact version
(for example `saturate==0.5.0`) if you depend on current behaviour.

## [0.5.0] - 2026-12-23

Architecture reset separating the zero-I/O inference core from pluggable storage sinks,
moving to fixed-schema Parquet + schemaless JSONL + 3-method custom sinks, dropping `[id]`
manifest sidecars and Prometheus `/metrics` scraping, and adding typed `Rows` sources with
zero-join schema augmentation.

### Breaking changes

- **Explicit `output=sink` required on `pump()`:** passing a bare `str` or `Path` raises
  `TypeError`, and `pump()` no longer accepts `schema=` or `flush_every=` (removed
  `as_sink()`). Pass an explicit sink instead (#198):
  - `0.4.x`: `pump(rows, to_req, parse, endpoint, "out/", schema=s, flush_every=500)`
  - `0.5.0`: `pump(rows, to_req, parse, endpoint, ParquetSink("out/", schema=s, flush_every=500))`
  - Or `JsonlSink("out/")` for schemaless JSON, or `FileSink("out/", ext=".md", key="text")`.
- **Fixed required `schema=` on `ParquetSink` (zero schema inference or evolution):**
  `ParquetSink(outdir, schema)` requires `schema` (`{"text": str}` dict shorthand,
  `rows.schema_with({...})`, `pa.Schema`, or `datasets.Features`). Existing part footers on
  disk are verified against `schema` before writing. Explicit `pa.dictionary(...)` and
  `"error"` columns are rejected; strict Python representations are enforced (exact top-level
  keys, plain `dict` for structs/maps, `list`/`tuple` for lists, no silent scalar coercions).
  Use `JsonlSink(outdir)` when row shapes vary (#196, #199).
- **Success-only parts, error sidecars, and no `[id]` manifests:** `part-*.parquet` stores
  clean successes only (no `"error"` column) and failures live in
  `__saturate/errors/err-*.jsonl` (#184). `[id]` manifest sidecars (`__saturate/manifest/`)
  are removed; resume reads `part-*.parquet` directly (`cache_type="none"` remotely). Legacy
  pre-0.5 `_manifest/` directories and inline-`error` Parquet parts are rejected loudly —
  finish or read `0.4.x` directories with `0.4.x`, or write `0.5.0` output to a fresh
  directory (#194).
- **New 3-method `Sink` + optional paired `ErrorSink` protocol:** replaces
  `existing_ids(retry_errors)` + `append(record)` + `probe()` with `Sink` (`success_ids()`,
  payload-only `append(id, row)` raising `RowRejected` before mutating state, `flush()`) and
  optional paired `ErrorSink` (`error_ids()`, `append_error(id, error)` — implement both or
  neither; partial implementations raise `TypeError`). `FileSink` also moves to
  `success_ids()` / `append(id, row)` and removes `FIRST_ROWS` (#197, #202).
- **Writer-owned Option A `fail_fast` moved from `through()` to `drain()`:** `through()` is
  pure streaming (no `fail_fast=` parameter); `drain(..., fail_fast=...)` holds failures
  (HTTP, `to_request()`, `parse()`, and `RowRejected`) until the first accepted success and
  aborts with `FatalTransportError` and 0 stored errors at `N` consecutive failures before any
  success **or** at normal EOF with `> 0` failures and `0` successes (#197).
- **Dropped Prometheus `/metrics` scraping and startup engine introspection:** removed
  `saturate/signals.py`, `AdaptiveClient(signal_source=...)`, `Auto(target_waiting=...,
  step=...)`, TEI per-input admission budgeting (each request now acquires one admission slot,
  including under `Fixed`), and engine-specific `cut:kv`/`cut:queue` decisions. `Auto` now runs
  purely from client-observed throughput, latency efficiency, wire occupancy, and backpressure
  (#186, #187).
- **Dropped legacy `post()` introspection in `through()`:** custom clients passed to
  `through()` must implement `send(request, route, on_admit=...) -> (Response | None,
  Failure | None)` (#198).
- **Minimum Python raised to 3.11** (dropped Python 3.10) (#181).

### Added

- **`JsonlSink` and zero-`pyarrow` shared storage (`saturate/_store.py`,
  `saturate/jsonl_sink.py`):** strict UTF-8 `part-*.jsonl` + shared
  `__saturate/errors/*.jsonl` with zero `pyarrow`/`datasets` imports, format-agnostic
  `read_output()`, `read_errors()`, and `existing_ids()` (refusing mixed Parquet+JSONL
  directories) (#201).
- **Typed `Rows` input sources (`dataset_rows`, `parquet_rows`, `bucket_rows`,
  `Rows.from_iterable`):** lazy `.arrow_schema`, pure `.schema_with({...})` for zero-join
  dataset augmentation (filtering `b"huggingface"` metadata and guarding against decoded media
  columns), zero-`datasets` `parquet_rows()` (file, directory, or glob with `cache_type="none"`
  and multi-file schema validation), automatic single-`shard=` pushdown across all `Rows`
  sources, and single-scan resume skip-set pushdown for `bucket_rows` and eligible repo-loaded
  `dataset_rows` (#200).
- **`pump(order=...)`, `dataset_rows(decode=False)`, `ids=("column", name)`, and
  `Engine(env=...)`:** lazy permutation-checked stream reordering (for prefix caching and
  length bucketing), pre-decode media loading and `"id"` column consumption, and child-only
  server environments (#183, #200).
- **Replayable local `Path` multipart uploads:** `make_multipart_request()` accepts
  `(filename, Path, content_type)` (or bare `Path`), opening and closing files
  deterministically per attempt so retries and breaker recovery trials replay cleanly (#200).
- **`RowRejected`, `Sink`, `ErrorSink`, `read_errors()`:** exported from top-level
  `saturate`; `examples/custom_sink.py` demonstrates a runnable SQLite `Sink` + `ErrorSink`
  (#184, #197, #202).
- **Cold-import core/I/O boundary:** importing core inference (`AdaptiveClient`, `Auto`,
  `Fixed`, `AdaptiveLimiter`, `through`, `drain`, `pump`, `JsonlSink`, `FileSink`) never
  imports `pyarrow`, `fsspec`, or `datasets` (`ParquetSink` and `ArrowSchemaLike` are lazy
  exports) (#195).
- **Lean 4 transition-model proofs & DES fuzz suite:** hand-written abstract transition models for
  `Auto`, `Breaker`, and Parquet/JSONL crash/restart/resume convergence in `formal/`, plus a
  Hypothesis discrete-event simulation fuzz suite (`tests/des_sim.py`,
  `tests/test_des_fuzz.py`) (#189, #192).

### Changed

- **Sans-I/O `Auto` controller:** refactored to flat 9-step `step()` with controller-owned RNG,
  separating admitted `inflight` slots from active on-wire POSTs (`active`, `peak_active`,
  `oldest_active_s`, `active_retries`), adding dt-weighted throughput metrics, p50/p90
  latency efficiency gating, `hold:parked` for quota/backoff sleeps, `trial:inconclusive`,
  and honest tick telemetry (`dt_s`, `next_limit`, `active`, `breaker_open`, `source_n`)
  (#182, #187, #190).
- **Unified `backlog=`:** single row-count cap downstream of `order=` shared from feeder
  admission through writer acceptance (`Results.defer_release()`), with the reader thread
  separately capped at `min(64, backlog)` rows of read-ahead (#198).
- **Python 3.11 `Breaker` & transport:** stdlib `asyncio.Lock` + `asyncio.timeout` half-open
  FIFO breaker and `remaining_s` active row budget accounting (#185).
- **Idempotent pending-flush retry & uniform `fsspec` publication:** each flush writes at most
  one data part and one disjoint error file (buffered errors trigger a flush at ~16 MiB) through
  one uniform `fsspec` write path (local atomic `os.replace` or remote `fs.open("wb")`, dropping
  HF-specific multi-chunk/rollback plumbing); failed flushes retry under stable keys without
  duplicating successes (no append-behind-pending), and `read_output()` enforces no-split-brain
  against resume (#184, #201, #202).

### Fixed

- Fixed trailing-slash directory-only semantics in `_strict_glob_detail` and `bucket_rows`
  (#202), `bucket_rows(root=...)` symlink/traversal containment and root-relative callable
  IDs (#200), pre-0.5 audit bugs and Arrow schema edge cases (#199), and 117 controller
  mutation-testing gaps (#190).

### Removed

- Removed `saturate/signals.py`, `[id]` manifest sidecars (`__saturate/manifest/`), legacy
  pre-0.5 `_manifest/` and inline-`error` Parquet readers, dynamic schema inference /
  `_salvage` / `rows_demoted`, `sink.probe()`, `FileSink.FIRST_ROWS`, `as_sink()`, and
  legacy `post()` introspection in `through()`.

## [0.4.1] - 2026-12-20

Corrective patch release with measurement, validation, documentation, and packaging fixes
(no breaking changes).

### Fixed

- **TEI `/predict` query-string permit counting & live-check oracle:** `tei_inputs()` now
  strips `#fragment` and `?query` literally before matching `/predict` (handling
  `/predict?truncate=true`, `/predict/?…`, and `//predict`), and `bench/live_checks.py`
  aligns TEI expectations with `signals.py` omitting `te_queue_size` (#177).
- **Explicit zero-token search freeze:** `Reading.nothing` now checks `rows_s == 0`, and
  `Reading.ratio()` compares `tok_s` only when both readings have positive token throughput
  (falling back to `rows_s` when tokens are absent or explicit `0`) (#177).
- **Multi-series KV aggregation & rank correlation:** `parse_gauges()` now aggregates finite
  `kv` series with `max` instead of exporter line order, and correlates direct `hits` gauges
  to the hottest `kv` rank(s) using canonicalized Prometheus label sets (immune to label
  reordering, spacing, trailing commas, and ties; never borrowing a cooler rank's hit rate)
  (#177).
- **Direct-API config validation parity:** `Fixed` (`self.n: int`), `AdaptiveClient`
  (rejecting invalid `signal_source` before network work and matching `pump()` duration and
  budget checks), and `through()` (`prepare_workers`, `backlog`, whole-integer `fail_fast`
  preserving `<= 0` disable semantics) now share `settings.py` validation; `pump()` validates
  `window` before creating output directories or repositories (#178).
- **Single-conversion row ID validation:** `stream()`, `dataset_rows()`, and `bucket_rows()`
  now call `str(id_)` once and emit the exact validated string, backed by Hypothesis
  properties for `shard_of` and `content_id` (#178).

### Changed

- **Truthful cancellation, failure & flush docs:** aligned docstrings and docs
  (`pipeline.py`, `writer.py`, `transport.py`, `sink.py`, `__init__.py`, `docs/pipeline.md`,
  `docs/why.md`, `docs/design.md`) with actual held-error sink handoff, `_END` sentinel
  draining, `FatalTransportError` causes, `flush_interval_s=0` behavior, best-effort
  stats/telemetry writes, zero-token fallback, and vLLM's opt-in queue caps (#177, #178).
- **Repository hygiene, slim sdist & CI deep tier:** moved `spikes/RESULTS.md` to
  `bench/RESULTS.md`, removed archived `spikes/*.py` scripts and `docs/history/` drafts
  (preserved at tag `v0.4.0`), slimmed the Hatch source distribution (`707 KB` → `481 KB`
  while keeping tests, benchmarks, and examples runnable), stabilized the prepare-offload
  and flush-interval timing tests, and wired the Parquet crash/resume machine, Breaker state
  machine, and retry property suite into the `slow` (`SATURATE_DEEP=1`) CI job (#178, #179).

## [0.4.0] - 2026-12-20

Makes the transport, response decoding, circuit breaker, and local sinks modality- and
provider-agnostic while keeping `pump()`'s parameter surface and Parquet output layout
unchanged.

### Breaking changes

- **`FileSink` now writes strictly typed values only:** `FileSink` accepts `str` (encoded as
  UTF-8) or raw bytes (`bytes`, `bytearray`, `memoryview`) and rejects any other type
  (`ValueError` from `probe()`/`append()`, `RuntimeError` after 32 consecutive initial
  rejections, recorded as a row error under `pump()`) instead of calling `str(value)`.
  Existing `0.3.x` textified binary outputs are trusted on resume — use a fresh output
  directory when migrating existing binary runs. Stricter `ext` validation (rejecting path
  separators, glob metacharacters, and the temp suffix), control-character rejection in row
  IDs, a 255-byte temporary filename limit, and literal suffix matching (ignoring dotfiles
  and temp files) now apply on resume (#171).
- **Route-agnostic half-open `Breaker`:** removes synthetic OpenAI chat probes
  (`probe_body`, `PROBE_HEADERS`, `PROBE_TIMEOUT_S`, `_server_answered`, and `Breaker.gate()`)
  from `saturate.transport`. Boot-time readiness helpers (`probe_body`, `PROBE_HEADERS`) now
  live in `saturate.engine`. Internal callers subclassing `Breaker` should use `attempt()` /
  `sleep()`. A **breaker-failing** half-open trial on a non-resendable open-file (`IOBase`)
  multipart request now raises `FatalTransportError` so the consumed row stays resumable
  rather than landing as a durable error (a non-breaker response such as `422` or `429` closes
  the breaker and can produce a durable row failure; zero `retry_budget_s` ends failed trials
  early; `bytes` and `BytesIO` multipart requests remain retryable). A window filled entirely
  by persistent 5xx-poison rows aborts at `max_open_s` with `FatalTransportError` (#174, #176).
- **Stricter input, request, response, and sink boundaries:**
  - Non-mapping `(id, row)` payloads now raise `TypeError` — supply a `dict` or `Mapping` as
    the tuple's second element (#170).
  - `Request` construction now validates `kind`/`response` XOR, normalizes non-`dict`
    `Mapping` payloads to `dict`, and requires a non-empty multipart `files` mapping
    (`ValueError` for invalid combinations, `TypeError` for non-mappings) (#173, #176).
  - `AdaptiveClient.post()` no longer guarantees a `dict` on successful JSON responses (may
    return JSON arrays, scalars, or `None` for JSON `null` / HTTP `204`) — check
    `error is not None`, not `body is None`, and validate application-specific response
    structure (#173).
  - Custom sink `probe()` rejection exceptions are narrowed to `ValueError`, `TypeError`, or
    `OverflowError` — other exceptions abort the run, so custom sinks should translate
    backend-specific rejection errors into one of those types (#171).
  - `ParquetSink` rejects declared schemas that cannot round-trip cleanly through Parquet +
    PyArrow (nested duplicate struct/map field names, zero-width `FixedSizeList`, non-nullable
    `FixedSizeList` inside nullable containers, `FixedSizeList` on PyArrow `<26`, unwritable
    Arrow types, and extension schemas that cannot build an error row) before creating the
    output directory (#176).
  - Internal `call_endpoint()` returns `(Response | None, Failure | None)` and `adapt_parse()`
    accepts `Response` — internal integrations must consume `Response`/`Failure` rather than
    body/error strings (#173).
- **Dependency requirements:** raised `anyio>=4.16.0` (#159) and added `multidict>=6.0` as a
  direct runtime dependency (#170).

### Added

- **Canonical transport surface (`Response`, `Failure`, `ResponseParser`, `AdaptiveClient.send()`):**
  - `AdaptiveClient.send()` returns `(Response | None, Failure | None)` with read-only
    case-insensitive `Response.headers`, `Response.status_code`, and structured `Failure.kind`
    carried straight into `Stats.error_counts`. `AdaptiveClient.post()` stays as a thin
    body-only compatibility wrapper (returning `(None, None)` for valid JSON `null` and for
    HTTP `204 No Content` in default `"json"` mode, and `("", None)` / `(b"", None)` in
    `"text"` / `"bytes"` modes) (#173).
  - Explicit `parse=ResponseParser(lambda row, resp: ...)` opt-in when parsers need response
    headers or status codes without changing `pump()`'s signature (#173).
  - `Request`, `make_json_request()`, and `make_multipart_request()` accept
    `response="json" | "text" | "bytes"` (default `"json"`) and enforce strict JSON-vs-multipart
    validation (#173).
- **`ParquetSink` `.arrow_schema` duck-typing and `flush_bytes` soft part cap:**
  - `ParquetSink(schema=...)` accepts any object implementing `ArrowSchemaLike` (such as
    Hugging Face `datasets.Features`) without importing `datasets`, preserving `b"huggingface"`
    schema metadata on data parts while stripping it from manifests (#172).
  - `ParquetSink(flush_bytes=128 * 1024 * 1024)` (default 128 MiB; `None` disables) caps
    buffered part sizes using shallow-first, cycle-safe byte estimation (#172).
- **Sink extension seam & contract suite:** `FileSink` split into `saturate/file_sink.py`
  (re-exported from `saturate` and `saturate.sink`), optional sink hooks consolidated behind
  `SinkHooks` / `sink_hooks()`, and a parameterized Sink contract suite added (#171).
- **`agent_mode()` harness detection:** recognizes standard and coding-agent harness
  environment variables (`CLAUDECODE`, `CODEX_CI`, `PI_CODING_AGENT`, etc.) alongside
  `AI_AGENT` (#163).

### Changed

- **Modality-agnostic wire decoding & RFC 9110 classification:** `response="json"` accepts any
  valid JSON value (including top-level arrays and `null`) plus HTTP `204 No Content`;
  `response="text"` validates charsets via `email.message.Message` and rejects non-text
  codecs; `HttpClient` closes 2xx non-204 `text/event-stream` responses before buffering so
  open SSE streams fail fast; `classify()` retries HTTP `408` and honors `Retry-After` on
  `408` and `5xx`; generic `X-Prompt-Tokens` / `X-Completion-Tokens` (bounded) and
  `X-Finish-Reason` headers serve as accounting fallbacks (#173).
- **Route-agnostic half-open circuit breaker:** recovers using one real pending request at a
  time (FIFO across eligible callers, honoring server `Retry-After`, never double-sending on
  recovery, never burning a row's 5-attempt ladder on failed outage trials, and capping
  closed/open retry backoff to any active outage deadline). Delays `on_admit()` until first
  wire send to preserve the prepared-body bound during outages, and pauses `Auto` across
  open-breaker and boundary ticks via `Auto.note_pause()` (#174).
- **Memory & buffer hygiene:** `pump()` drops input `Done.row` references before `drain()`
  while direct `through()` callers keep `Done.row` (#173); `through()` snapshots mutable
  `bytearray` / `memoryview` buffers before handing records to the writer thread (#171).
- **Dependencies, packaging, & typing:** bumped `anyio>=4.16.0` (#159), declared
  `multidict>=6.0` directly, tightened `pump()`/`Sink`/`sources` consumer annotations for
  installed wheels, extracted the wheel typing check to `tests/typing/consumer.py`, and
  excluded `/.hypothesis` and `.DS_Store` from Hatch source distributions (#170, #172, #176).
- **Documentation:** streamlined README with animated/static diagrams and moved the
  operational guide to `docs/guide.md`, promoted `docs/decisions.md`, tightened
  `CONTRACT.md`, and added `tests/test_docs_contract.py` (#157, #158, #162, #164–#166, #169, #176).
- **CI & verification:** kept declared floor versions intact during `lowest` pytest runs
  (#160), added contract key and `__all__` docstring guards (#167), deduplicated PR CI
  triggers and parallelized `lowest` jobs (#168), added Hypothesis crash/resume/healing
  fuzzing for `ParquetSink` (#172), and replaced lambda preconditions in
  `tests/test_breaker.py` with named functions for Hypothesis 6.100 on Python 3.10 (#176).

### Fixed

- Fixed sticky token-reporting in `AdaptiveLimiter._tick()` via `Attempt.tokens_reported` so
  the controller receives `Obs.tok_s=None` on exclusively tokenless ticks instead of
  false-stalling at `0.0` (telemetry JSONL continues to emit numeric `0.0`), and reset
  pending counts and the token baseline (leaving accumulated `tokens_total` intact) on
  limiter context re-entry (#173).
- Hardened `saturate.schema` and `ParquetSink` read-after-write safety across declared,
  inferred, and legacy footer-seeded schemas — validating `FixedSizeListType` /
  `BaseExtensionType` storage, list views, map arrays, positional struct tuples, struct
  pair-lists, nested duplicate field names, error-row construction, and Python
  materialization (`to_pylist()`) of temporal columns (#172, #176).
- Fixed `ParquetSink.error_only_ids` initialization before `existing_ids()`, decoupled
  `saturate.writer` probe rejection handling from PyArrow-specific exceptions (`UNSTORABLE`),
  and guarded lazy `__getattr__` behind `if not TYPE_CHECKING:` in `saturate.sink` (#170, #171).
- Hardened timeout, cancellation, and retry-budget handling in `saturate.transport` across
  Python 3.10–3.14: simultaneous timer/completion/cancel interleavings propagate cancellation
  without double-cancelling child async cleanup or leaking unretrieved child exceptions, and
  `call_endpoint()` rechecks finite row `budget_s` before every resend (shrinking retry
  timeouts and preserving mixed half-open trial failure kinds/diagnostics) (#174, #176).

## [0.3.7] - 2026-12-16

If a batch finishes with failed rows, `pump()` now tells you how to retry them right away.
The output format and resume rules are unchanged.

### Changed

- Retry hints distinguish new failures from earlier errors skipped on resume. For Parquet
  output, inspect the error column and rerun with `retry_errors=True` after fixing the cause.
  With `FileSink`, a normal rerun retries failed rows. Agent mode also warns that resume
  matches by id alone: use a new output when the prompt, model or input contract changes (#154).
- `ParquetSink` now explains how to declare `id` and `error` and which fields must be
  nullable. Duplicate top-level field names in a declared schema raise `ValueError` (#154).
- `examples/quickstart.py` checks that the destination dataset is private before starting
  the model and exits nonzero if any errors remain. It writes the completion message to
  stderr, leaving one line of JSON on stdout in agent mode (#154, #155).

### Added

- A batch classification guide and `examples/classify.py` show how to try a sample, extend
  it and retry failed rows against an existing server or on Hugging Face Jobs (#150).
- The README shows how to stream Parquet input in batches and check which ids still need a
  successful result (#155).

## [0.3.6] - 2026-12-16

Fixes a hang at interpreter exit after reading Parquet output or resuming a run.
The output format and resume rules are unchanged.

### Fixed

- `read_output()` and Parquet resume now read each file synchronously to work around
  [a PyArrow shutdown bug](https://github.com/apache/arrow/issues/50482). Resume still reads
  separate files in parallel (#152).
- `ParquetSink`, `existing_ids()` and `read_output()` now accept `pathlib.Path` even on
  fsspec 2024.3.0. The type hints for all three and `FileSink` accept `Path` too (#151).
- If backoff or a `429 Retry-After` wait would use up the remaining retry budget, the row
  now fails immediately instead of sleeping until the budget runs out. The error reports
  when `Retry-After` was too long (#146).
- Retries recheck the remaining budget after the circuit breaker lets them through, so an
  expired retry is neither sent nor counted (#147).
- The circuit breaker no longer treats a probe status below 200 as evidence that the
  server is back up (#148).

### Added

- The wheel now includes `py.typed` so type checkers can use the public API annotations.
  `pump()` and `through()` describe both parser signatures. The docstrings explain how to
  declare a schema, which ids a rerun skips and what the `Stats` counters cover (#149).

## [0.3.5] - 2026-12-03

Reliability and edge-case fixes across the controller, transport, sink, and settings —
including `usage.input_tokens`/`output_tokens` fallback for Responses/Anthropic-style routes,
`retry_budget_s=math.inf` hardening (`aiohttp` timeouts and 24 h `429 Retry-After` limit),
small-window controller stepping and stall-arming across trial reverts, and safer `Engine`
shutdown and `multipart` list fields. Nothing changes in the output layout or in `pump()`'s
arguments.

### Added

- `usage_tokens()` now falls back to `usage.input_tokens` and `usage.output_tokens` when
  `prompt_tokens` / `completion_tokens` are absent or `null`, so endpoints such as OpenAI's
  `/v1/responses`, Anthropic's `/v1/messages`, and Flide's `/v1/systemone` populate
  `Stats.prompt_tokens`, `Stats.completion_tokens`, `tokens_per_sec`, and controller `tok_s`
  (#131).

### Fixed

- `Auto.settle()` now keeps `stall_armed` armed across a trial `revert` (while cuts still disarm
  it), so a server that hangs right after a reverted trial still fires `cut:stall` once settling
  drains instead of waiting out `read_timeout` (#123, #132).
- `Auto` trial probing now steps by at least ±1 before clamping from small windows, clears
  `anchor` when no trial is open, accepts `Decimal` and custom numeric types consistently with
  `pump()`, and falls back to remembered `state.latency_s` in `patience_s()` (#138, #140, #141).
- `Engine.__exit__()` now still `SIGKILL`s and reaps the server process group if a second
  `KeyboardInterrupt` arrives during the 30 s graceful `SIGTERM` wait (#133).
- `multipart()` now sends one form field per item for `list` and `tuple` values in `data`
  (restoring pre-0.3 `httpx` behaviour instead of serialising `str(value)`) (#133).
- `Timeouts.capped(math.inf)` and retry sends with `retry_budget_s=math.inf` no longer pass
  `inf` to `aiohttp` (which raised `OverflowError` on the first retry when `read_timeout=None`
  or `0`) (#134).
- `AdaptiveClient(read_timeout=None)` now raises `ValueError` asking for `retry_budget_s`
  (matching `pump()`) instead of a bare `TypeError` (#134).
- `ParquetSink.flush()` now commits the updated dynamic schema pin only after the part write
  succeeds (#134), and `ParquetSink.existing_ids()` treats empty-string errors (`error=""`) as
  failed rows under `retry_errors=True` (#137).
- `through()` now validates `backlog > 0` up front and checks `room < 1` before `room < fail_fast`;
  `_parse_retry_after()` strips whitespace, matches ASCII digits only, and guards against
  `IndexError` on malformed HTTP-dates; `CONTRACT.md` §3 is aligned with §1 on orphan manifests
  (#137).
- `pump(..., retry_budget_s=math.inf)` (and `call_endpoint(..., budget_s=math.inf)`) now refuses
  non-finite `429` `Retry-After` waits (such as overflowing delta-seconds) and `429` `Retry-After`
  header values above `transport.MAX_RETRY_WAIT_S` (24 h, before 1.0–1.2× upward jitter), failing
  the row with an explicit error instead of hanging indefinitely while continuing to honour
  realistic hourly/daily quotas (#139, #143).

## [0.3.4] - 2026-11-30

Faster single-call `hf://` flushes (`batch_bucket_files` for buckets, single-commit `create_commit`
for dataset repos), hosted-API run stats (`rows_per_sec`, `finish_reasons`, `error_counts`),
customizable `Engine` readiness routes, and controller/writer correctness fixes (`#122`,
quiet-buffer flush timer, orphan-manifest safety). Nothing changes in the output layout or in
`pump()`'s arguments.

### Added

- `Stats.rows_per_sec` (included in `Stats.to_json()` and the run-end `done:` log line).
- `Stats.finish_reasons`: counts `choices[*].finish_reason` across responses that report them
  (empty on routes without choices), with a `TRUNCATED` advisor hint when any response stopped
  with `finish_reason="length"`.
- `Stats.error_counts`: groups failed rows by error class (`http <code>`, `http <code> (not json)`,
  `transport: <Exc>`, `client: <Exc>`, `schema`, `retry budget exhausted`, `engine limit`, `other`),
  including flush-time schema demotions so `sum(stats.error_counts.values()) == stats.rows_failed`.
- README section showing hosted-API authentication (`headers={"Authorization": ...}`) with
  `signal_source="none"`.
- `Engine(health_route=..., ready_method=...)` and `wait_for_health(health_route=..., method=...)`:
  allow non-`/health` health paths (such as `/healthz` or `/livez`) and `GET` trial probes (such as
  `GET /v1/models` with `ready_accept=` / `accept=lambda r: r.status_code == 200`) instead of
  hard-coding `/health` and `POST`.
- `SINK-BOUND` hint in `advise_input()` when at least 30% of ticks are bound by the writer,
  reporting the share of the run stalled on the sink and suggesting larger `flush_every` or a
  bucket / local output.

### Changed

- `ParquetSink` flushes to `hf://buckets/...` now upload part and manifest together via a single
  `HfApi.batch_bucket_files()` call (~4× faster per flush than two `HfFileSystem` writes), and
  flushes to `hf://datasets/...` land both files in a single `HfApi.create_commit()` call instead
  of two commits. Because part and manifest travel together on `hf://`, a failed batch/commit
  raises after retries rather than continuing without a manifest, and `existing_ids()` now ignores
  any manifest whose matching part is absent.
- The run-end `done:` log line now reports `rows/s`, omits `tok/s` when no tokens were reported
  (for example Whisper transcription or pooling routes), and says `final window N` instead of
  `window settled at N`.
- `advise_input()` now requires at least `MIN_INPUT_ADVICE_ROWS` (8) measured rows/calls before
  emitting `SOURCE-BOUND` or `PREP-BOUND` hints, so tiny smoke runs dominated by dataset startup
  no longer print misleading prefetch advice.

### Fixed

- Response `usage` tokens and `finish_reasons` are now recorded even when `parse()` raises or
  returns a non-dict, so paid tokens from failed parses are no longer dropped from `Stats`.
- `wait_for_health()` now raises `http.client.InvalidURL` immediately on a malformed endpoint
  instead of swallowing it and polling until `timeout_s`.
- `_Writer` now syncs its quiet-buffer flush clock to `ParquetSink.buffered_since()` after each
  batch, preventing spurious early timer flushes of tiny buffers right after a size-triggered
  `flush_every` flush.
- `Auto` (`cut_for_backpressure`) no longer ratchets down by 1/8 per cut when server capacity
  drops below a previously recorded ceiling; after one 1/8 step below a ceiling while holding,
  continued backpressure now halves the window instead of taking 10+ consecutive backpressure cuts.

## [0.3.3] - 2026-11-27

Slow-request evidence fix for `Auto`, the `saturate.labs.compile_cache` helper, quieter
hosted-API `/metrics` logging, and small bug fixes. Nothing changes in the output layout or
in `pump()`'s arguments.

### Added

- `saturate.labs`, for lab helpers: not part of the contract; they may change or be removed in
  any release, without deprecation. The first import gives one `FutureWarning`.
- `saturate.labs.compile_cache`: keeps vLLM's or SGLang's start-up caches as one archive in a
  Bucket you own, restored before the engine starts and saved when cache files are new or
  changed. Short form: `compile_cache(engine="vllm", model=MODEL)`, kept in
  `hf://buckets/<you>/compile-cache`. Measured warm against cold server-ready time: Qwen3.6-35B-A3B-FP8 on vLLM, h200,
  449 → 150 s; Nemotron NVFP4 on vLLM, rtx-pro-6000, 274 → 156 s; Unlimited-OCR-2 on SGLang,
  rtx-pro-6000, 161 → 117 s with identical output; LightOnOCR-3 on vLLM, a10g-small, 221 → 122 s.

### Changed

- Against a hosted API, the missing metrics endpoint is no longer logged as a warning. A
  404 from `/metrics` on a server that the probe did not name now logs one info line: "no
  engine metrics at ... (HTTP 404), as on a hosted API: running on throughput and
  backpressure alone". The old line, "metrics scrape unavailable ... running blind", read
  as a fault on runs where nothing was wrong. A named engine's 404 and every other miss
  (unreachable, 5xx, no gauges in the reply) still warn as before.

### Fixed

- `pump()` now awaits any in-flight periodic telemetry write before propagating an error, so a
  background writer thread cannot outlive a failed run or race a subsequent run on the same sink.
- `bucket_rows(..., ids=callable)` and `stream`/`normalize` with `(id, row)` tuples now raise
  `ValueError` when an id is `None` or empty, matching `dataset_rows` and dict rows instead of
  silently colliding rows on `"None"` or `""`.
- `Engine` now passes its configured `model` to the default readiness probe instead of
  `"readiness-probe"`, avoiding a spurious 404 error in server logs on every healthy boot while
  still honoring an explicit `ready_payload`. `wait_for_health` also uses `time.monotonic()` for
  its boot deadline.
- `Auto` no longer starves of evidence when request latency exceeds `MAX_SAMPLES` ticks (~32 s).
  Keeping only the last 16 ticks dropped completions faster than a slow window could accumulate
  `limit` of them, which froze slow runs (long generations, heavy OCR/video pages, slow TEI) at
  their starting window or left an overshooting trial permanently stuck in `hold:ack`. `Auto` now
  retains enough ticks to hold `limit` completions (up to `MAX_EVIDENCE_TICKS = 1024`), while still
  requiring recent completions within the last `MAX_SAMPLES` ticks so an old burst cannot qualify
  a silent window. Workloads where the last 16 ticks already hold `limit` completions are
  unchanged.

## [0.3.2] - 2026-11-18

Two fixes for TEI. Nothing changes in the output layout or in `pump()`'s arguments.

### Changed

- On TEI, `Auto` no longer reads `te_queue_size` as requests waiting. Every text waits in
  that queue for a GPU batch, so it is deep on a healthy server, and the queue cut shrank
  the window: to about 20 on single-text rows, which was about 10% slower in the one setup
  measured (20,000 texts, live TEI 1.9.4, bge-m3 on one A10G, 2 to 3 runs each: 268
  texts/s, against 297 with the gauge not read and 297 for `Fixed(512)`). On TEI the
  window is now set by throughput and rejections alone.

### Fixed

- Rows that are batches of texts no longer fail on TEI. TEI's `max_concurrent_requests`
  (512 by default) counts texts, not requests: it takes one permit per text and rejects a
  request with a 429 when one is missing. saturate read it as a number of requests, so
  with rows of 64 texts most rows ended as `http 429 after retries` error rows (70 of 313
  succeeded on a live TEI 1.9.4), under `Auto()` and under a `Fixed` window above
  limit / texts per row. The client now keeps its own count of TEI's permits and a request
  holds one per input (`input`, `inputs` or `texts`) for the whole row, so one client does
  not ask TEI for more than it admits (a retry after a client-side timeout can still be
  rejected, while TEI finishes the abandoned request). The window still counts requests. A row with more inputs than TEI's
  limit fails at once with an error that says so. Not covered: two clients on one TEI
  server, `signal_source="none"`, and TEI's `/similarity` and Vertex routes.

## [0.3.1] - 2026-11-10

Fixes and small changes in behaviour from a code review of 0.3.0. Nothing changes in the
output layout or in `pump()`'s arguments.

### Changed

- Engine teardown logs one line before it stops the server, which says that shutdown may
  produce engine error logs. The SIGKILL sweep warning now says that its usual cause
  is harmless zombies.

- An endpoint with `/v1` that is not its last path segment (`.../v1beta/openai`, or an
  endpoint that already holds a route, `.../v1/chat/completions`) is no longer cut there:
  its `/metrics`, `/health` and probe paths are read under the full endpoint, not at the
  host root. `endpoint` is the API base; the route is given separately (`route=`).

- A signal source that raises no longer ends the run. An unexpected exception from the
  metrics scrape, or from a custom `signals=` object on `AdaptiveLimiter`, used to stop
  the controller loop, and the run then failed with `FatalTransportError: controller loop
  died`. That tick now runs without gauges (blind mode). A run of failures is logged once
  as a warning when it starts, and once at INFO when the source reads again. A failure in
  the controller itself still stops the run.

- `pump()` called where an asyncio event loop is already running (a Jupyter or Colab cell,
  an async function) raises a `RuntimeError` that names the cause and the way to run it
  there (`await asyncio.to_thread(pump, ...)`). It used to fail with asyncio's own message,
  `asyncio.run() cannot be called from a running event loop`. See the README.

- A multipart request whose files are all bytes (or a `BytesIO`) is retried after a 5xx, a
  429 or a transport failure, like a JSON request. It used to be sent once whatever it held, so a
  transient failure became an error row. A request that holds an open file is still sent
  once: the first send reads and closes the file. A retry of a multipart request has its
  timeouts capped to what is left of the row's retry budget.

### Fixed

- `through()`: leaving the `async with`, or calling `results.stop()`, before the run had
  started did not stop it. The run then started anyway and hung once its backlog was full.
  A stop before the start now holds: no row is read and no request is sent. An input that
  is not iterable raises its `TypeError` when `through()` is entered, not inside an
  exception group.

- `AdaptiveClient`: a client entered a second time kept the circuit breaker of its first
  run. After a run whose breaker had given up, every request of the next run failed at
  once, and `breaker.opens` carried over. Each `async with` now starts with a new breaker.

- The server's own paths (`/metrics`, `/health`, the engine probe) were derived from the
  endpoint by cutting at the last `/v1` anywhere in the URL. An endpoint whose host starts
  with `v1` and has no `/v1` path (`http://v1-gpu:8000`) was scraped at `http://metrics`,
  so the run was blind. Only a final `/v1` path segment is removed now.

- `Engine(engine="sglang")` starts the server with a Python that has sglang: this
  process's own if sglang is installed there, else the first `python3` on PATH where it is. It used to start it with the script's
  own Python, which under `uv run` on the SGLang image has no sglang, so each recipe looked
  the image's Python up itself and passed `cmd=`.

### Known issues

- A process that exits soon after a Hub Parquet stream was stopped early, for example by
  `dataset_rows(limit=)`, can abort or hang during interpreter exit. See the README.

## [0.3.0] - 2026-10-30

### Breaking changes and migration

Read this section before you upgrade a running pipeline. Each item says what changed and
what to do.

- **`pump(shard=(k, n))` now selects input** (#61, fixes #19). In 0.2 it only labelled the
  output, so each shard ran every row unless you split the input yourself. Now each shard
  processes only rows with `shard_of(id, n) == k`, a hash of the id. This is the one change
  that can lose rows without an error.
  - **If you split the input yourself by another rule** (for example `split_dataset_by_node`)
    and passed `shard=` as a label, remove `shard=`: with it, pump drops the rows that hash
    to other shards and still writes a completion marker. Without `shard=`, give each Job
    its own output.
  - Give every Job the same `rows` and its own `shard`. You no longer need `shard_select`:

    ```python
    # 0.2
    pump(shard_select(stream(rows), rank, world), ..., shard=(rank, world))
    # 0.3
    pump(rows, ..., shard=(rank, world))
    ```

    The 0.2 form still works in 0.3, because `shard_select` now uses the same hash rule.
  - `shard_select` no longer does strided assignment, and its `skip` parameter is removed.
  - For large objects, also pass `shard=` to the source. `bucket_rows` then reads only its
    own objects. `dataset_rows` decodes only its own rows when it loads a repo id itself
    and uses index or column ids. Otherwise it decodes every row and then drops the other
    shards' rows.
  - `shard` must be a pair of ints with `0 <= rank < world`. Other values raise.
  - The `limit` of `dataset_rows` and `bucket_rows` counts input rows before sharding and
    `skip`. Both sources now load or list when you call them, not at the first row.

- **Finish or restart in-flight 0.2 runs that use `dataset_rows` or `bucket_rows` ids.**
  The id formats changed, so a 0.3 resume of a 0.2 output does not recognise those rows and
  runs them again (#61). Content ids, column ids and your own `id_key`/`id_fn` ids do not
  change.
  - `dataset_rows` index ids were `{split}-{i:09d}`. For a repo id they are now
    `{repo}[@{revision}]:{config}:{split}:{i:09d}`, for example
    `org/books:en:train:000000012`. For an already-loaded dataset object they are
    `{config}:{split}:{i:09d}`. The revision is in the id only when you pin one, and the
    config only when you pass one, in both forms.
  - `bucket_rows` ids were relative to the glob's static prefix. They are now the full path
    that fsspec lists, without the scheme (`buckets/org/b/scans/p1.png`). To keep the 0.2
    ids, pass `root=` as the directory before the first glob character:

    ```python
    # 0.2 ids, under 0.3
    bucket_rows("hf://buckets/org/b/scans/**/*.png", root="hf://buckets/org/b/scans")
    ```

- **Sidecars moved under `__saturate/`** (#62). `datasets` and pyarrow skip paths that start
  with `__`, so `load_dataset(out)` and `pq.read_table(out)` now read the data parts alone.

  | 0.2 | 0.3 |
  |---|---|
  | `_manifest/ids-part-….parquet` | `__saturate/manifest/ids-part-….parquet` |
  | `completions/shard-{rank}.done`, `stats-{rank}.json` | `__saturate/completions/…` |
  | `telemetry-shard{rank}-….jsonl` | `__saturate/telemetry/telemetry-shard{rank}-….jsonl` |

  - Resume reads manifests from both places, so a 0.2 output still resumes. 0.3 writes only
    the new layout and leaves the old files where they are.
  - To load a 0.2 output with `load_dataset` or `pq.read_table`, move `_manifest/`,
    `completions/` and the `telemetry-*.jsonl` files to the paths in the table. Resume
    still works after the move.
  - A coordinator that watches `completions/` must watch `__saturate/completions/`.
  - A whole-folder read of a 0.2 output can still fail on its null-typed fields (see Fixed,
    #59). Use `read_output` for those.

- **The HTTP client is aiohttp, not httpx2** (#57). httpx2 is no longer a dependency.
  - `proxy=` on `pump()` and `AdaptiveClient` sets the proxy. `None` (the default) uses the
    environment's `HTTPS_PROXY`/`NO_PROXY` for the endpoint's host, and never proxies
    localhost. `False` uses no proxy. A URL uses that proxy.
  - Redirects are not followed. A 3xx is an error row, as before.
  - The `"pool"` timeout is now the whole wait for a connection, connect included. When
    pool, write and `read_timeout` all have a limit, a request also has a total limit of
    their sum.
  - `Engine(ready_accept=...)` receives a reply object with `status_code`, not an
    `httpx.Response`.

- **Progress messages go through `logging`** (#71). All messages use loggers under
  `saturate`. If your program configures no handler, saturate prints the same `[pump] …`
  lines to stderr as before. When you add a handler (for example `logging.basicConfig()`),
  the lines go to your handlers instead. Set the level on `logging.getLogger("saturate")`.
  Code that parsed stderr should read the log records instead.

- **The default retry budget scales with `read_timeout`** (#48). The budget is the time
  after which a row starts no new retry, and it caps each retry's timeouts. The first
  attempt always gets the full `read_timeout`, and time paused on an open breaker does not
  count. In 0.2 the budget was a fixed 300 s, so a slow request never got a retry. The
  default is now `max(300, 2 * read_timeout)`, which is 3600 s at the default
  `read_timeout`. Set `pump(retry_budget_s=...)` to change it.

- **`pump()` checks its settings before the run** (#76). It raises `ValueError` for values
  that cannot work: a negative `flush_every`, `read_timeout`, `retry_budget_s` or
  `prepare_workers`; an infinite `read_timeout` or phase timeout; an unknown `timeouts`
  phase; and any `signal_source` other than `"auto"` or `"none"`. In 0.2,
  `signal_source="metrics"` scraped anyway. `read_timeout=None` (no read limit) now needs
  an explicit `retry_budget_s`, because the default budget is derived from `read_timeout`. `Auto` checks its settings the same way
  (#70, #74).

- **A run stops when its first 32 completed rows all fail** (#38). It raises `FatalTransportError`
  and stores none of those rows, so a fixed re-run retries them. Set `fail_fast=0` to keep
  the 0.2 behaviour. The check is off with `retry_errors=True`.

- **A run checks that every row it read reached the sink** (#58). If the counts do not
  match, it raises the new `RowsLostError` and writes no completion marker.

- **Ids and outputs that were silently wrong now raise** (#43):
  - A `None` or empty id from `id_key` or `id_fn`. In 0.2 a `None` id became `"None"`,
    and all but the first such row were deduped.
  - `id_key` or `id_fn` with `(id, row)` input. In 0.2 they were ignored.
  - `FileSink("hf://…")`. In 0.2 it wrote to a local directory named `hf:`.

- **Embedder API** (#50, #54):
  - `through()` is an async context manager:

    ```python
    # 0.2
    results = through(client, rows, to_request, parse)
    stats = await drain(results, sink)
    # 0.3
    async with through(client, rows, to_request, parse) as results:
        stats = await drain(results, sink)
    ```

  - `AdaptiveLimiter.observe(ok=..., tokens=..., rate_limited=...)` is now
    `observe(Attempt(...))`. Report each attempt as it ends, and set `pressure` at most
    once per row.
  - `AdaptiveLimiter.limit` and `.inflight` are public properties. `limiter.window` and
    `limiter.events` are removed.
  - `through` moved to `saturate.pipeline` and `drain` to `saturate.writer`. Import them
    from `saturate`: `from saturate.core import through` no longer works.
  - `Stats` has new fields between existing ones. Construct it with keywords, not
    positional arguments.

- **Telemetry and stats** (CONTRACT §6, §7):
  - The telemetry `reason` values `grow` and `probe` are replaced by `trial:up`,
    `trial:down` and `revert` (#65). New `hold:<why>` values appear, for example
    `hold:jitter`. The set of values is no longer frozen: treat an unknown value as a hold.
  - `bp` counts each row once, not each failed attempt (#37). The new `retries` key counts
    every re-send (#42).
  - `bound_by` has a new value, `sink`, and `input_bound` is also true when the sink is
    behind (#54). The new `sink_s` key gives the wait.
  - `Stats` gains fields (see Added); no key is removed.

- **A custom sink runs on a writer thread** (#54). `append`, `flush` and the other sink
  calls run on one thread off the event loop, in order. A 0.2 sink that touches the event
  loop, or state shared with other threads, must be made thread-safe.

- **Dependency floors** (#36, #51, #57, #59): `anyio>=4.15.1` and `aiohttp>=3.14.4` are new
  direct dependencies. `pyarrow>=21` (was 15) and `fsspec>=2024.3` (was 2024.2).
  Python stays at 3.10 or later.

### Added

- `shard_of(row_id, world)`: the shard that owns an id (#61).
- `shard=` on `dataset_rows` and `bucket_rows`, and `root=` on `bucket_rows` (#61).
- `pump(retry_budget_s=, timeouts=)` and the same on `AdaptiveClient`. `timeouts` sets the
  `"connect"`, `"write"` and `"pool"` limits, 30 s each by default (#48).
- `pump(proxy=)` and `AdaptiveClient(proxy=)` (#57).
- `pump(fail_fast=)` and `through(fail_fast=)` (#38).
- `ParquetSink(flush_interval_s=, create=)` (#28, #48).
- `Auto(bp_frac=0.05)`: the share of a tick's rows under backpressure that cuts the
  window (#37). `Auto(seed=)` fixes the trial jitter (#70).
- `RowsLostError`, `Attempt`, the `Sink` protocol and `sink_hooks()` in the public API
  (#50, #54, #58).
- Stats: `rows_errored_prior`, `retries`, `rows_unaccounted`. Telemetry: `retries`,
  `sink_s` (#38, #42, #54, #58).
- A resume that skips error rows logs how many, and the run adds a `RETRY-ERRORS` hint
  (#38).
- The run logs how many rows it deduped and how to keep repeats (#43).
- The README shows how to start a new batch at the last window:
  `Auto(initial=stats.final_limit)` (#69).
- Rows with raw bytes (`bytes`, `bytearray` or a one-dimensional single-byte `memoryview`,
  at any depth) get a default content id: each bytes value is hashed by its content, so
  identical files dedupe. In 0.2 such a row raised `TypeError`. Ids of JSON-only rows do
  not change (#89).

### Changed

- **Auto finds the best window faster and holds it more steadily** (#41, #64, #65, #67,
  #70, #77, #78). What you see:
  - Without your own `initial`, Auto starts from the capacity that SGLang, llama.cpp,
    TEI or TensorRT-LLM reports: a little above it on engines that queue, at it on TEI.
    Elsewhere it starts at 64 (was 16).
  - On TEI, Auto never goes above the engine's `max_concurrent_requests`, even with your
    own `initial` or `max_limit`.
  - Auto tries larger and smaller windows (×2, ×4, ×1.5, ×1.25, ×⅞). It keeps a larger
    window only when throughput improves, and a smaller one when throughput holds. It
    waits longer after each move it reverts.
  - Blind mode (no engine gauges, for example SGLang without `--enable-metrics`) no longer
    stops near a window of 20.
  - Auto remembers the window where a hosted API returned 429s and stays below it. After
    5 minutes it tries again, at most an eighth above.
  - Random delays make clients on one endpoint less likely to try new windows on the
    same tick. The known gap: blind clients that share one engine all grow to `max_limit`.
  - A full KV cache cuts the window only on a tick with a preemption, when the engine
    counts preemptions (vLLM, SGLang). Large models with a full cache and no preemptions
    are no longer held back.
  - A backpressure cut needs at least `bp_frac` (5%) of the tick's outcomes to be
    backpressure, counted once per row. In 0.2 any single 429, timeout or 5xx cut the
    window. A few rows that always fail no longer hold the window down.
- **Engine probe at startup** (#67, #78). Every run, `Fixed` included, sends a few GETs
  with short timeouts to name the engine and read its capacity. `signal_source="none"` skips
  them. TensorRT-LLM is scraped at `/prometheus/metrics`. llama.cpp without `--metrics` is
  not scraped. A blind run logs why it is blind and the flag that turns gauges on.
- vLLM's prefix-cache hit rate comes from its counters, because vLLM V1 has no hit-rate
  gauge. This needs vLLM 0.12 or later (#79).
- **Flushing** (#28, #68). `flush_every=None` is the default. A `ParquetSink` output writes
  a part at 1000 rows, or when the oldest buffered row is 10 s old (60 s for remote
  outputs). In 0.2 a local output wrote a part every 10 rows.
- Part and manifest writes retry a transient I/O error 3 times under the same name (#28).
- Local parts are written to a temporary name and then renamed, so a kill leaves no
  truncated part (#43).
- Any 2xx response with a JSON object body is a success (#47).
- `Engine` refuses a port that is already in use before it starts a server (#48).
- `existing_ids()` and `skip_done()` no longer create the output repo, bucket or directory.
  A missing output reads as empty (#48).
- A struct field seen only as `None` or `[]` is not written until it has a type. A new
  nested key extends the struct, like a new column (#59).
- `Retry-After` waits get up to 20% random extra, so rows told the same delay do not
  return together (#42).
- A row whose attempts fail in different ways keeps the first failure in its error text
  (#50).
- The pipeline runs on anyio task groups, with one writer thread for the sink (#51, #54).
  The aiohttp client uses less CPU per row, and is faster at large windows with short
  outputs (#57; numbers in `bench/README.md`).

### Fixed

- `read_output` keeps only successful records; a later error no longer replaces a success
  (#27).
- A rejected row no longer changes the pinned schema. Values Arrow cannot convert (for
  example `uuid.UUID`) become error rows and do not stop the run (#40, #59).
- Parts with optional nested fields can be read together; no part carries a null-typed
  field (#59).
- A parse function with a default second parameter gets the response, not the row (#38).
- 5xx and 429 error rows keep the server's message (#42, #44).
- A non-JSON 2xx body is retried and reported as such, not as a `JSONDecodeError` (#47).
- A flush error after a failed run no longer hides the run's own error (#47).
- `drain()` stops upstream requests when the sink fails (#43). On cancel, every finished
  row is written (#54).
- `rolling_map` (used by `prepare_ahead`) no longer stops at a `None` item (#43).
- Cancelling a task no longer leaks a window slot (#51).
- A controller loop cancelled from outside fails admissions instead of freezing the
  window. The breaker gives up on time at `max_open_s` (#58).
- `load_dataset(out)` and `pq.read_table(out)` no longer fail on sidecar files (#62).
- Multipart uploads send the file name only, and send a file from its start (#57).
- A Prometheus value of `+Inf` or `NaN` no longer breaks the metrics scrape (#80).
- A `FileSink` record it cannot write (an id that is not a safe filename, or a `key` value
  that is missing or `None`) becomes an error row that runs again next run, with the
  reason logged. In 0.2 it stopped the run, and a `None` value was written as the text
  `None`. If the first 32 records of a run are all rejected, the run stops (#83).
- On vLLM `/rerank` and `/classify` routes the `running` gauge reads 0, so the run no
  longer advises `--max-num-seqs 0` (#88).
- The `LOOP-BOUND` hint no longer names sink writes or `flush_every`: sink writes run on
  the writer thread (#84).

[Unreleased]: https://github.com/davanstrien/saturate/compare/v0.5.0...HEAD
[0.5.0]: https://github.com/davanstrien/saturate/compare/v0.4.1...v0.5.0
[0.4.1]: https://github.com/davanstrien/saturate/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/davanstrien/saturate/compare/v0.3.7...v0.4.0
