# DECISIONS.md — build decisions (kickoff 2026-07-27)

Confirmed at kickoff (2026-07-27). Source lineage: the 14 staged sprint decisions
(internal planning notes), amended by the prior-art deep dive and the
validation-thread replies. POC = oracle,
not substrate: `pumpjack-poc` is frozen; this repo is judged by `pumpjack-oracle` (9 tests).

| # | Decision | Resolution |
|---|---|---|
| 1 | Layout | 9 modules (+`sources`). Scope-creep rule (final form, 2026-07-28): surface grows only by deliberate, recorded decision — a decisions.md entry naming the new surface and why. No line counting (the numeric ceiling/note is retired; its history below) |
| 2 | Request | Typed union json⊕multipart, `.kind` discriminator; `_files` hack dead |
| 3 | parse | `parse(row, resp)` row passthrough; single-arg `parse(resp)` also accepted (introspected) — keeps oracle + POC recipes working |
| 4 | Engine | Boot templates (vllm/sglang/sgl-omni/llamacpp) + ceiling-flag table; readiness = health×N + trial response (**alive-only by default**: <500 incl. 404; workload-strict via `ready_accept=`); killpg group lifecycle; GGUF = download weights *(amended 2026-12-19: built-in templates are `vllm`/`sglang`/`llamacpp`; other engines such as `sglang-omni` use `cmd=`)* |
| 5 | Controller | Sans-IO `decide(obs, limit)`; **throughput-primary, gauges secondary, blind AIMD floor**; debounced slow-start exit (the traces' priority fix); two-condition cut (kv high AND hits low); fixed band pending calibration grid; 429+Retry-After honored, never cut; `breaker_max_open_s` so a dead server exits *(superseded 0.5.0 — see below: pure client-observed 9-step `step()`, no gauges)* |
| 6 | Signals | `SignalSource` seam: `http-scrape` (MVP) / `in-process` (post-v1) / `none`. Scrape table keyed on GAIE model-server-protocol semantics, **dual prefix spellings** (`vllm:`/`vllm_`, `sglang:`/`sglang_`) — SGLang broke once (#12618), vLLM flip is roadmapped *(superseded 0.5.0 — see below: `/metrics` scraping and `signals.py` removed)* |
| 7 | Sink | `_manifest/` sidecar 1:1 with parts; manifest-first **exact** resume (unmatched parts scanned individually — kill-safe, no dupes) *(superseded 0.5.0 — see below: manifests removed; direct part reads with `cache_type="none"`)* |
| 8 | CONTRACT | Frozen 2026-07-27 (this repo). id = content-hash default (`content_id`), simplest correct form |
| 9 | Name/repo | Prototyped under working name `pumpjack`, published publicly as `davanstrien/saturate` (`pip install saturate`). Layer split: higher-level pipeline/UI wrappers sit ON TOP of this client rather than merging into it |
| 10 | Schemas | Telemetry v1 = 8 core + `tok_s`/`kv`/`hits`/`preempts`; Stats v1 = POC 11 keys + `breaker_opens`. Frozen in CONTRACT §6–7 *(superseded 0.5.0 — see `CONTRACT.md` §6–7: `kv`/`hits`/`preempts` removed; `dt_s`/`next_limit`/`active`/`breaker_open`/`source_n` added)* |
| 11 | Recipes | uv-scripts stay static mini-pumps; pilot = lighton-ocr2 transport swap, gate: name + CONTRACT + pilot green. Not this build |
| 12 | Micro-batch-as-row | **PROVEN LIVE for embeddings** (64/req vLLM, 32/req TEI — array input is OpenAI-spec and effectively universal on `/v1/embeddings`). Route matrix (2026-07-28): `/embeddings` universal · `/completions` accepts `prompt: [list]` on vLLM+SGLang → a cheap high-rate escape for base-model workloads, worth trying BEFORE the in-process transport · `/chat/completions` never batches (spec: one conversation/request; `n`=samples) → chat keeps the in-process case alive |
| 13 | Embeddings/TEI | DEFER. TEI-side steer (2026-07-27): TEI router is **token-based** (`--max-batch-tokens`, opt. `--max-batch-requests`); `/embed` takes string or list → batch-per-request natively supported; right admission unit is likely tokens. TEI dialect gauge ready when needed: `te_queue_size` (canonical KEDA signal). Ref: the TEI FineWiki/Cloud Run example (hf.co/docs/google-cloud) *(amended 2026-12-19: TEI capacity budget landed in `core.py` + `signals.py`; `te_queue_size` only names the engine and remains unread because queue depth is not overload evidence for embedding batching)* |
| 14 | Pacer | DEFER post-v1; seams only (header-dialect slot, 429 taxonomy in controller) |
| 15 | In-process async transports | Engine-side steer (2026-07-27): use AsyncLLM, manage concurrency with asyncio, skip /metrics. SGLang parallel: `sgl.Engine.async_generate`. Verdict: **transport option, not redesign** — neither has persistence/resume/admission/remote; `Transport` is a protocol from day 0 (HTTP-only impl in MVP); the adaptive controller is a remote/shared-endpoint thesis, in-process degenerates to a Fixed feed-ahead window |

## Prior-art correction (2026-07-28, DataDesigner recon)

**NVIDIA DataDesigner ships runtime-adaptive AIMD admission, default-on** — the exception to
round-1's "nothing adapts" sweep (which had it as "fixed, user-set": wrong; the sweep saw the
config knob, not the `request_admission` controller behind it). Precise surviving claim for
all external writing: *pumpjack is the only standalone client whose controller **discovers**
capacity (throughput-primary + gauges) — DataDesigner's controller **throttles down** from a
static cap (default 4) on 429s only, which self-hosted engines never send.* Full analysis:
[docs/history/functional-core-proposal.md](https://github.com/davanstrien/saturate/blob/v0.4.0/docs/history/functional-core-proposal.md). Their admission/transport split independently
validates the AdaptiveLimiter layering.

## Thread receipts informing the design (2026-07-27)

- **vLLM PR #48757, the author's benchmark comment (read in full 2026-07-27)**: residual-add+RMSNorm
  fusion gives **+18.3% tok/s / −15.7% TPOT at concurrency 32, and no measurable gain in an
  UNCAPPED 1000-prompt run** (noise ±34%) — FlashInfer's allreduce fusion has a 51-token size gate
  on SM90/TP8, so *which kernels run depends on the concurrency the client picks*. Cross-hardware
  kicker (same PR, comment 5100074377): on 8×MI355X the identical `--max-concurrency 32` gives only
  **+2.9%** — thresholds are hardware/TP/version-specific. The efficiency-vs-concurrency landscape
  is non-monotonic and unknowable in advance → runtime delivered-throughput watching is the only
  general answer. Decision 5's receipt, from a vLLM maintainer's bench.
  **Bench rule banked from the same comment**: `--dataset-name random` regenerates identical
  prompts (the reported prefix-cache hit rate climbed 20%→98% across trials) — Tier 1/2 runs use
  unique prompts or disable prefix caching on both arms.
- Product steer: name first, then an official UI built on it → the wrapper seam in CONTRACT
  ("The wrapper seam") is the interface that UI builds on.
- A datatrove-home suggestion was raised → position held: lightweight primitive datatrove
  can *build on*, not built inside (interop via the storage contract + `completions/` convention).

## Deviations from staged defaults

- **Ceiling retired (2026-07-28, owner steer, truly final form)**: the number is gone
  (`tests/test_loc_ceiling.py` removed). The mission it stood for stays as the scope-creep
  rule in decision 1: new surface area requires a deliberate decision recorded here —
  correctness fixes, validation, and comments are never scope and never negotiate for
  space. History of the numeric form kept below for the record.
- LOC ceiling set to **800** (was ~700): the clean split carries module boundaries, the typed
  Request union, manifest sidecars, SignalSource seam, and the observable breaker the POC
  lacked. Enforced in CI; renegotiate downward after M3 trims, not by deleting docstrings.
- **Ceiling → NOTE (2026-07-28, owner steer, final form)**: the LOC check no longer fails CI.
  It *warns* past the noted figure so that new surface area gets a deliberate decision here —
  a feature-creep note, not a budget. Five renegotiations in one day showed the hard gate was
  taxing correctness work, which was never the point.
- **Renegotiated to 1200 (2026-07-28, 5th)**: codex round-5 robustness batch — declared-schema
  mode (the one genuinely new, deliberate surface: `schema=` on pump/ParquetSink, the reviewer's
  correct answer to schema stability), full process-group teardown verification, per-attempt
  retry-timeout capping, prompt controller-death detection, serializability probing. Applied
  the clarified intent below: correctness/robustness raises the ceiling, it doesn't golf.
- **Renegotiated to 1120 (2026-07-28, 4th)**: codex round-3/4 correctness fixes (fatal-abort
  path, schema pinning, retry-budget deadline, teardown/leak guards, input validation).
  **Intent clarified with this bump (owner steer)**: the ceiling is a *feature-creep
  tripwire* — it forces a documented decision before new surface area lands (a fourth
  building block, DAG authoring, live-cluster features). It is NOT a line budget:
  correctness fixes, input validation, and honest comments never need to golf against it —
  just raise it and record why. Trips should be read as "is this new scope?", not "find
  lines to delete".
- **Renegotiated to 1100 (2026-07-28 PM)**: +10 for the `completions/stats-{n}.json` sidecar
  (console-gap findings G2/G5 from the UI POC — exact counts + shard geometry for
  storage-only readers). Prior step was 1050 for probe-and-revert.
- **Renegotiated to 1000 (2026-07-28)** with the approved functional core: `core.py`
  (AdaptiveLimiter/AdaptiveClient/through, 187) + FileSink/read_output/drain are new public
  surface with named consumers, not bloat — the facade itself *shrank* 203→123. Current
  total 971 **non-blank lines** (the CI measure: `grep -cve '^\s*$' pumpjack/*.py`; raw
  `wc -l` reads ~1190). Same rule: trim honestly later, never by stripping docs.
- Markers: **advisory** (CONTRACT §5). Sparse error rows kept (§1). Per-row token columns
  standardized-when-present, not required (§1). Telemetry: all four proposed keys enter v1
  (the controller consumes them; a v2 bump later would be sillier).

## Verification bars (this build)

Tier 0: oracle `ORACLE_ADAPTER=clean` → 9 passed / 0 xfail; ruff clean; LOC check green.
Tier 1 (≤$20, signal-first): throughput parity vs bare-httpx/POC on one real model →
kill/resume on a real Job → 50-page OCR parity → engine boots if budget remains.
Tier 2 (~$30–50) is sprint-week material, flagged before spend.

## Sources module (2026-07-28, owner-approved — the input half of "dataset in")

Owner steer: pumpjack is **transport-agnostic but IO-native to HF** — the output side
already was (hf:// sink, buckets); `sources.dataset_rows` completes the input side.
Evidence it belongs here and not a layer up: every consumer was rewriting the same loop
(spike drivers, console codegen, uv-scripts recipes), and the input-side failure modes are
this library's concerns (streaming-default after the EBDC disk death; the
resume-rematerialization wart's fix — id-first streaming — is only reachable inside the
source). Streaming default backed by hf.co/blog/streaming-datasets (persistent file cache,
bundled resolution, prefetching — local-SSD speed for the one-sequential-pass pattern);
`streaming=False` is a flag for small datasets. Accepts a repo id or an already-loaded
(Iterable)Dataset. **Ids are a trust contract, not an enforced policy** (owner steer):
the strategy — index (default: cheap, image-safe, stable per dataset+revision+order),
content (strict JSON-only hash, dedups), a key column, or any callable — is the caller's
assertion of uniqueness + resume-stability; the pump trusts what it is handed (CONTRACT
§2 posture). Index as default is a deliberate divergence from `normalize()`'s
content-hash default: it works on image/audio columns and costs nothing. Lives under the
[hf] extra (now `huggingface_hub>=1.20` + `datasets>=5.0`, pinned deliberately recent —
hf:// URIs landed in hub 1.19; datasets 5.0 carries the streaming overhaul), lazy-imported
so the core pays nothing.

**bucket_rows (2026-07-29, follow-up PR)**: raw objects by fsspec glob ->
(id, {path, bytes}); id = path relative to `root=` (or full fsspec path without scheme;
amended in `CONTRACT.md` §2 so widening a glob preserves existing IDs). datasets/imagefolder was probed and REJECTED for this: measured 1.6x
slower on a real bucket and, decisively, streaming imagefolder drops the file
path — no stable id to hang resume on. `skip=` filters paths BEFORE reading
(id-first resume for buckets — partially answers #9: a re-run with
skip=existing_ids pays listing only); `prefetch` is a BOUNDED rolling
read-ahead window (unbounded prefetch = bucket-sized RAM; the vision-OOM
lesson), measured 3.5x over sequential on 20 real pages. **PDF-to-pages (and
any decode-to-N-rows transform) deliberately excluded**: one object becoming N
rows silently changes id semantics (resume/dedup keyed on the object would
lose pages; keyed on pages needs a paging scheme the source cannot invent) —
that is caller/task-layer territory; the driver-side pattern is a 5-line
wrapper over (id, bytes).

Boundary held: sources yield rows, **never construct content** — prompt building, batching
opinions, multi-stage pipelines stay above (datatrove is that layer). Deliberate new
surface, recorded per the decision-1 scope rule (the numeric ceiling was retired the same
day). Deferred to issues: `bucket_rows` (raw objects + parquet manifest, the production
image shape from the 2026-07-16 input-side notes) and id-first streaming for cheap resume.

## Console-gap findings (2026-07-28, from the UI POC — storage-only dashboard build)

The POC's job was to find where the CONTRACT makes a console awkward. It found five (G1–G5);
dispositions:

| gap | disposition |
|---|---|
| G5 exact counts need parquet · G2 world undiscoverable | **FIXED in pumpjack**: `completions/stats-{n}.json` (full Stats + rank/world, CONTRACT §5). Telemetry Σok stays approximate mid-run — documented |
| G1 no progress denominator · G4 items-per-row not in storage | **Wrapper layer** (`run.json` launch-spec sidecar: expected rows, world, items_per_row, written by the pipelines layer at launch — it's intent, not output; pumpjack stays a recorder of what happened). Spec belongs in the inference-pipelines design |
| G2 dead-on-arrival shard (live case) | run.json's `world` covers it at launch time; stats-{n}.json covers it at completion |
| G3 liveness (stalled vs slow) | **DEFERRED with tension named**: a heartbeat needs the CONTRACT to promise a telemetry flush cadence, which costs commits on dataset-repo sinks (free on buckets). Candidate: periodic telemetry flush (default ~60s, configurable), cadence advisory. Decide alongside the staged-output (bucket-hot) work — heartbeats and buckets want each other |

## Lab helpers and `compile_cache` (2026-11-19)

New surface, recorded per the decision-1 scope rule: the `saturate.labs` namespace and its
first module, `compile_cache`.

- **Why `labs`.** Some helpers are useful next to saturate but too young for the contract:
  they follow engine internals that change every release. `saturate.labs.*` is outside
  `__all__` and CONTRACT.md, may change or be removed in any release without deprecation, and
  gives one `FutureWarning` on first import. The namespace is the marker: no decorator.
- **Why not inside `Engine`.** `Engine` is an optional lifecycle helper and keeps its
  signature. The cache wraps whatever starts the server (`Engine`, a recipe's own `vllm serve`,
  anything), so it is a separate context manager with plain `restore()`/`save()`/`close()`.
  Nothing in the core imports it, so it can be removed cleanly.
- **Shape.** One uncompressed tar per coarse key (engine, model, GPU, engine version, image),
  in the user's own private bucket. Measured on Jobs: one archive restores in 1–3 s; per-file
  reads through a mount cost ~85 ms each and `hf buckets sync` ~8 ms each, so an archive wins
  for caches of thousands of small files. Uncompressed, so Xet dedups re-saves (a warm re-save
  uploaded about the bytes the tar grew by). Re-save when a (path, size) manifest shows new or
  changed files; size, not mtime, because autotune files are rewritten every run. The engines
  key their own folders by hashes this helper never computes; a coarse key costs size, not
  correctness. Per-engine profiles name folder groups explicitly (`skip=` leaves a group out),
  never-archive patterns and env vars (vLLM: `TRITON_CACHE_DIR` pinned, which removed a
  warm-run Triton miss). The CUDA driver's PTX cache is left out: on rtx-pro-6000, restoring
  it did not change server-ready time on either engine, while it was 60–80% of each archive
  and grew 90–100 MB per warm run.
- **Short form.** `compile_cache(engine=, model=)` defaults the location to
  `hf://buckets/<you>/compile-cache` (a bucket of its own, private when created) and the key
  to `default_key(engine, model)`. For that to work in a uv script, the vLLM version is read
  from the Python the `vllm` command runs with, as `Engine` starts it; the image stays out of
  the default key because the script cannot see it.
- **Boundaries.** Warn and record, never raise, on bucket I/O; never replace an archive that
  could not be read; last writer wins per key, with a warning. Out of scope: shared or
  "official" caches (the archive is code), merging concurrent saves, pruning stale hash
  folders, a `keep=N` setting (old archives are deleted by hand; they are 25–120 MB).
- **Version fallback: measured, not built.** Restoring an older engine version's archive when
  the current key has none (GitHub Actions' restore-keys) helped in these tests only while
  torch stayed the same. LightOnOCR-3 on a10g-small: a vLLM 0.30 archive in 0.31 (same torch 2.13) cut server
  ready 234 → 151 s, ~84% of a full warm gain; in 0.33 (torch 2.14) 237 → 235 s, nothing.
  A changed serve flag (`--max-model-len`) kept ~94%: the engine recompiles its graph and
  reuses the kernels.
- **Promotion / removal.** Promote (e.g. to an `Engine` option) only with receipts on more
  engines and GPUs and a stable profile for a few engine releases; remove when the engines or
  the platform persist these caches themselves.

## 0.4 interface boundaries and format-agnostic direction (2026-12-19)

Recorded per Decision #1 before landing the `0.4` PR series. Guiding principle: supporting more
modalities (text, JSON, audio, images, video, PDF, embeddings, arbitrary bytes) and more HTTP
providers should make the core understand **less**, never more.

- **One canonical exchange & explicit response parsing:** introduce frozen `Response(body,
  headers, status_code)` and `Failure(kind, message)`, with one canonical client method
  `AdaptiveClient.send(request) -> (Response | None, Failure | None)` (`post()` remains a
  body-only compatibility wrapper, preserving subclasses that override `post()`). Freeze legacy
  1- and 2-argument `parse` introspection; opt into `(row, Response)` explicitly via a
  non-callable `ResponseParser(fn)` wrapper rather than a third positional argument.
- **Format- and provider-agnostic transport (`transport.py`):** add `Request.response` in
  `Literal["json", "text", "bytes"]` (default `"json"`) and enforce `Request` `kind` XOR at
  construction. `"json"` mode accepts any valid JSON value (including arrays such as TEI
  `/embed`/`/rerank`; `parse() -> dict` remains the storage invariant) and handles `204 No
  Content` cleanly. Keep `transport.py` free of MIME-prefix lists, vendor-prefixed token
  headers, `200`-body error-envelope heuristics, and `503` message matching: stick to RFC 9110
  status/header rules (`408`, `Retry-After` on `429`/`5xx`), strict stdlib charset decoding,
  and generic fallback headers (`x-prompt-tokens`, `x-completion-tokens`, `x-finish-reason`).
- **Route-agnostic half-open `Breaker`:** replace synthetic OpenAI chat `probe_body()` probes
  on open circuits with a single real-request half-open trial under one shared outage deadline
  (moving `probe_body()` into `engine.py` where local readiness lives).
- **Minimal, strict sinks & frozen `pump()` surface:** keep the 3-method `Sink` `Protocol`
  (zero inheritance/metaclasses) and consolidate optional hooks into `sink_hooks()`. Move
  `FileSink` into `saturate/file_sink.py` (re-exported from `saturate` and `saturate.sink`) and
  make it strictly type-directed (`str` as UTF-8, `bytes`/`bytearray`/`memoryview` as raw bytes
  — no implicit `str()` coercion, no `mode=` flag). Add `ParquetSink`-only `flush_bytes`
  (128 MiB default, explicitly a soft part-size threshold rather than a process RAM bound) and
  `.arrow_schema` duck-typing (preserving Arrow metadata with zero `datasets` import in core).
  Freeze `pump()`'s convenience parameters instead of mirroring new sink/client knobs onto it.
- **Declarative `signals.py`:** engine metric/capacity knowledge stays isolated in declarative
  tables and degrades to blind mode on any ambiguity. No media libraries or `datasets` imports
  enter core.

## 0.5.0 decoupled I/O, fixed schemas, and manifest-free resume (2026-12-22)

Recorded per Decision #1 for the `0.5.0` architecture reset:

- **Drop Prometheus `/metrics` scraping and startup engine introspection (#186, #187):**
  removed `signals.py`, `HttpScrape`, startup `/info`/`/props`/`/server_info` probing, and
  engine-specific `cut:kv`/`cut:queue` rules. `Auto` is now a pure sans-IO knee-seeking hill
  climber (`step()`) driven solely by client-observed dt-weighted throughput, p50/p90 latency
  efficiency, active wire occupancy, and backpressure — behaving identically across vLLM,
  SGLang, llama.cpp, TEI, proxies, and hosted APIs, backed by DES fuzzing and Lean 4 proofs
  (`formal/`).
- **Fixed required schemas on `ParquetSink`, zero schema inference (#196):** in async
  concurrent runs, rows finish in completion order, so inferring or evolving schemas mid-run
  locks wrong Arrow types on early empty/integer outputs and produces incompatible multi-part
  Parquet that breaks `datasets.load_dataset()` and `pq.read_table()`. `ParquetSink` now
  requires `schema=` (1-line dict shorthand `{"text": str}`, `rows.schema_with({...})`,
  `pa.Schema`, or `datasets.Features`), rejects explicit `pa.dictionary(...)` and `"error"`
  columns, enforces strict Python representations, and validates existing part footers on disk
  before writing. Removed dynamic schema pinning, `_salvage`, and `rows_demoted`.
- **Drop `[id]` manifest sidecars after `cache_type="none"` benchmark (#194):** opening remote
  Parquet parts with `cache_type="none"` lets PyArrow range-read only the Parquet footer and
  `"id"` column directly, making `__saturate/manifest/ids-part-*.parquet` redundant while
  eliminating half the files/uploads and removing every manifest-vs-part split-brain class
  (proved in `formal/Saturate/Sink.lean`). Pre-0.5 `_manifest/` directories and inline-`error`
  Parquet parts are rejected loudly instead of carrying legacy readers forward.
- **Explicit `output=sink`, cold-import boundary, `JsonlSink`, and `Rows` (#195, #198, #200,
  #201):** `pump(output=...)` requires an explicit `Sink` (dropping `schema=`, `flush_every=`,
  and `as_sink()` from `pump()`), and core inference never imports `pyarrow`, `fsspec`, or
  `datasets` (`ParquetSink` and `ArrowSchemaLike` are lazy exports). Added zero-Arrow
  `JsonlSink` for exploratory/irregular JSON, unified `backlog=` downstream of `order=` shared
  through `_Writer`, `Rows` + `.schema_with({...})` + `Rows.from_iterable()` + single `shard=`
  and resume pushdown, zero-`datasets` `parquet_rows()`, and replayable `Path` multipart uploads.
- **3-method `Sink` + optional paired `ErrorSink` + writer-owned `fail_fast` (#197, #202):**
  replaced `existing_ids(retry_errors)` + `append(record)` + `probe()` with `Sink`
  (`success_ids()`, payload-only `append(id, row)` raising `RowRejected` before mutating state,
  `flush()`) and optional paired `ErrorSink` (`error_ids()`, `append_error(id, error)` —
  enforced all-or-nothing in `pump()` and `drain()`). Moved Option A `fail_fast=32` into
  `drain()` so HTTP, `parse()`, and `RowRejected` share one acceptance boundary, and kept
  `through()` pure streaming.
