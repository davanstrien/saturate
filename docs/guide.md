# Operational guide

Reference details for tuning, output sinks, custom sinks, typed input sources, `Engine`, input
preparation, notebooks, logging, and experimental helpers. For the overview and quickstart see
[README.md](../README.md); for architecture see [design.md](design.md); for the on-disk format
see [CONTRACT.md](../CONTRACT.md).

Jump to: [Tuning the window](#tuning-the-window) ·
[Ids and output paths](#ids-and-output-paths) ·
[Writing a custom Sink](#writing-a-custom-sink-sqlite-lancedb-duckdb-s3) ·
[Scaling details](#scaling-details) ·
[About `Engine`](#about-engine) ·
[Preparing input](#preparing-input) ·
[Notebooks, async, and logging](#notebooks-async-and-logging) ·
[Lab: compile cache](#lab-keep-the-engines-compile-cache-in-a-bucket) ·
[Known issue: stopped stream exit](#known-issue-exit-after-a-stream-stopped-early)

## Tuning the window

The in-flight window tunes itself using client-observed signals alone (no `/metrics` scraping or
startup engine introspection). It backs off when the server shows pressure (saturation-shaped
429s without a positive `Retry-After`, 408, timeouts, retryable 5xx — `501` and `505` are
permanent) or stalls; a 429 carrying a positive `Retry-After` is waited out rather than cut (a
positive `Retry-After` on `408`/retryable `5xx` is also waited out while still counting as
server pressure), and other 3xx/4xx poison responses never retry or cut. Otherwise `Auto` runs a
knee-seeking hill climber over dt-weighted delivered throughput (`completion tok/s` →
`prompt tok/s` → `rows/s`): it keeps a wider window when throughput improves (requiring a stronger
gain when widening inflates latency nearly linearly), trims when a narrower window holds
throughput, and freezes when your source/prep/sink starves admission
([design.md](design.md), "The controller").

**Want control anyway?** `window=Fixed(64)` pins it. `window=Auto(initial=32, max_limit=128)`
sets the starting point (default 64) and ceiling (default 512) — cap `max_limit` and set
`backlog=` for vision/audio workloads whose payloads sit in RAM. For the next batch against the
same endpoint, start near where the last one ended: `window=Auto(initial=stats.final_limit)`.
Only the window carries over; a hosted API's 429 limit is met again.

With a shared or hosted API: after sustained 5xx or transport failures the circuit breaker pauses
the run and trials recovery using one real pending request at a time (paced by `probe_interval`
for up to `max_open_s` — no synthetic requests, works on any route or modality); if a trial
succeeds it closes the circuit and returns its result directly without double-sending.

For per-request and transport overrides, `pump()` accepts `read_timeout=`, `timeouts=`,
`retry_budget_s=`, `proxy=`, `backlog=`, and `fail_fast=` (default 32; see the `pump()` docstring
and [CONTRACT.md §4](../CONTRACT.md#4-failure-acceptance-and-healing-semantics)). For non-JSON
endpoints (e.g. TTS audio or SRT/VTT transcripts), build requests with
`make_json_request(..., response="bytes" | "text")` or
`make_multipart_request(..., response="bytes" | "text")`, and wrap `parse` in
`ResponseParser(lambda row, resp: ...)` when you also need response headers or status codes.

For HF Jobs runs driven by CI or coding agents, pass `-e AGENT=1` (e.g.
`hf jobs uv run -e AGENT=1 ...`) so stdout carries exactly one `Stats` JSON line and human
progress goes to stderr.

## Ids and output paths

### Ids: yours, or a content hash

Pass `(id, row)` tuples, or `id_key="my_column"`, or an `id_fn=` callable. Default for a plain
dict row: a stable content-hash of the row — identical input rows dedupe for free
(`dataset_rows` and `parquet_rows` default to row position; `bucket_rows` defaults to path). Raw
bytes (an audio or image file as read, at any depth) hash by content, so identical rows with
identical bytes are one row; the same bytes at a different place in the row make a different ID.
A decoded object (PIL image, array) needs one of the ID options above, or load the column
undecoded with `dataset_rows(..., decode=False)`.

### Ids that survive fan-out and resume

Resume and sharding both key on the ID, so the typed `Rows` helpers produce IDs that name the
data, not the query:

- `dataset_rows` index IDs are `{repo}[@{revision}]:{config}:{split}:{i:09d}`, for example
  `org/books:en:train:000000012`. Two configs or splits in one output do not share IDs. The
  revision is in the ID only when you pin one: a position names the same row only in one
  snapshot, so a new pin runs every row again. Pass `ids=("column", name)` to read a column even
  when it is literally called `index` or `content`; when `ids=("column", "id")` (or `ids="id"`),
  `"id"` is consumed as row identity and omitted from yielded payloads and `.arrow_schema`
  whether `"id"` was in `columns=` or not.
- `parquet_rows` defaults to positional IDs (`row:{i:09d}`), and supports `"content"`,
  `ids=("column", name)` (consuming `"id"` from payload & `.arrow_schema` when `"id"` is
  selected — ideal for Stage-2 chaining from Stage-1 `ParquetSink` output), or a callable.
- `bucket_rows` IDs are the paths fsspec lists, without the scheme: `buckets/org/b/scans/p1.png`
  for `hf://buckets/org/b/scans/p1.png`, `bucket/key` for `s3://`, the absolute path for a local
  file. `vol1/*.png` and `vol2/*.png` do not share IDs, and a wider glob keeps the IDs a narrower
  one gave. Pass `root=` to enforce containment under that prefix (blocking `..` and symlink
  escapes locally) and strip `root` both for `ids="path"` and as the argument passed to a
  callable `ids=`.

### Choosing the built-in sink and output path

`pump(output=...)` requires an explicit `Sink`:

- **`ParquetSink(outdir, schema, ...)`** — fixed-schema `part-*.parquet` +
  `__saturate/errors/*.jsonl`. Use dict shorthand (`{"text": str, "score": float}`),
  `rows.schema_with({"reply": str})` for zero-join augmentation, `pa.Schema`, or
  `datasets.Features`. Works locally, on `hf://buckets/...`, and on `hf://datasets/...`.
- **`JsonlSink(outdir, ...)`** — schemaless strict UTF-8 `part-*.jsonl` +
  `__saturate/errors/*.jsonl` with zero `pyarrow`/`datasets` imports. Works locally, on
  `hf://buckets/...`, and on `hf://datasets/...`.
- **`FileSink(outdir, ext=".txt", key="text")`** — local flat directory, one file per row
  (`{outdir}/{id}{ext}`), accepting `str` UTF-8 or raw `bytes`/`bytearray`/`memoryview`. Failed
  rows leave no file and retry next run. Because filenames cannot contain `/` or `\`, hash nested
  IDs (e.g. `hashlib.sha256(rel.encode()).hexdigest()[:16]`) when piping `bucket_rows` or repo
  IDs into `FileSink`.

Do not mix `ParquetSink` and `JsonlSink` in the same directory (mixing raises `ValueError`).
Clean flushes write a single data part (one object upload on `hf://buckets/...`, one commit on
`hf://datasets/...`); mixed flushes also write one `__saturate/errors/*.jsonl` file. Dataset repos
are git-backed, so several shards flushing concurrently means commit contention, while buckets are
object storage with no commit path. Rule of thumb: buckets while a multi-shard or high-throughput
run is hot, dataset repos for single-writer runs and as the final publish target.

### Publishing outputs (Buckets vs Datasets)

Because `part-*.parquet` stores successes only (`id` plus your declared columns, no `error`
column) and failures live in `__saturate/errors/*.jsonl`, raw Parquet readers and `datasets` see
clean rows directly. Two clean publishing patterns cover most runs:

1. **Private Bucket → `load_dataset` / `push_to_hub` (cleanest for public datasets):**
   `datasets` skips `__saturate/` when loading, **but ignored is not private** — files under
   `__saturate/` (including error diagnostics that may echo prompts or server replies, telemetry,
   and run stats) remain visible in a public dataset repository's file tree. Run hot jobs into a
   **private Bucket** (`hf://buckets/<you>/<bucket>/run`), verify unresolved errors with
   `read_errors()`, then publish only the clean Parquet parts:

   ```python
   from datasets import load_dataset
   from saturate import read_errors

   bucket_out = "hf://buckets/<you>/runs/my-run"
   assert not list(read_errors(bucket_out))
   ds = load_dataset("parquet", data_files=f"{bucket_out}/part-*.parquet", split="train")
   ds.push_to_hub("<you>/my-public-dataset")
   ```

2. **Direct private Dataset repo with explicit dataset-card `configs:`:**
   When writing directly to `hf://datasets/<you>/<repo>/data`, add a `README.md` YAML block at
   the repo root so Dataset Viewer and `load_dataset("<you>/<repo>")` target only the Parquet
   parts:

   ```yaml
   ---
   configs:
     - config_name: default
       data_files:
         - split: train
           path: data/part-*.parquet
   ---
   ```

### Reading outputs, inspecting errors, and flush intervals

- **`read_output(out)`** yields `(id, row)` for successful rows from either a `ParquetSink` or
  `JsonlSink` directory (latest success wins). For Parquet, it enforces no-split-brain and raises
  `RuntimeError` if a part whose ID projection is readable fails full decode; JSONL parts are
  validated atomically.
- **`read_errors(out)`** yields `(id, error)` for unresolved failures by default (matching
  `existing_ids(out) - existing_ids(out, retry_errors=True)`). Pass `unresolved_only=False` to
  stream every historical failure attempt, including IDs later healed by `retry_errors=True`.
- **`ParquetSink` / `JsonlSink` flush triggers:** `flush_every` rows (default 1,000),
  `flush_bytes` soft estimated payload trigger (default 128 MiB; `None` disables), buffered
  encoded errors reaching 16 MiB (so each flush writes at most one error file), or
  `flush_interval_s` (default 10 s local / 60 s remote; `0` disables age-based flushing
  consistently in both `append()` and the writer — use `flush_every=1` for per-row durability).

## Writing a custom Sink (SQLite, LanceDB, DuckDB, S3)

Any object satisfying the 3-method `Sink` protocol works directly with `pump()` and `drain()`,
with zero inheritance and zero `pyarrow`/`fsspec` dependency.

**Critical threading & lifecycle rules:**
- Do **not** spawn threads or add locks inside a custom sink — `saturate` serializes core sink
  calls in time (`success_ids()`/`error_ids()`/`begin_run` complete before the dedicated writer
  thread runs `append`/`append_error`/`flush`; if you also implement the optional periodic
  `write_telemetry` hook, keep it independent of buffered row state since it runs on a separate
  worker thread). For SQLite, simply pass `check_same_thread=False`.
- `pump()` calls `flush()`, **never** `close()` — you own opening and closing database
  connections or external clients (use a `with` block or `try`/`finally`).
- `append(id, row)` receives payload-only clean successes (no `"id"` or `"error"` keys). Raise
  `RowRejected` **before mutating sink state** to reject a single invalid row so `fail_fast`
  catches systematic bugs; any other exception aborts the run.

### Level 1: Minimal 3-method `Sink` (failures retry next run)

If you do not need durable error recording (failed rows simply retry on the next run, like
`FileSink`), implement just three methods:

```python
import sqlite3
from typing import Any

from saturate import RowRejected, pump


class MinimalSqliteSink:
    def __init__(self, path: str) -> None:
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, reply TEXT)")
        self.con.commit()

    def success_ids(self) -> set[str]:
        return {r[0] for r in self.con.execute("SELECT id FROM results")}

    def append(self, id: str, row: dict[str, Any], /) -> None:
        if not isinstance(row.get("reply"), str):
            raise RowRejected("expected str reply")
        self.con.execute("INSERT OR REPLACE INTO results VALUES (?, ?)", (id, row["reply"]))

    def flush(self) -> None:
        self.con.commit()

    def close(self) -> None:
        self.con.commit()
        self.con.close()
```

### Level 2: Add durable errors (`ErrorSink`, 5 methods total)

Add **both** `error_ids()` and `append_error(id, error)` (implementing only one raises
`TypeError` in `pump()`/`drain()`). `saturate` computes `error_only = error_ids - success_ids`
automatically (so `error_ids()` may include healed IDs), skips both successes and unresolved
errors on default resume, and skips calling `error_ids()` altogether when `retry_errors=True`:

```python
class SqliteSink(MinimalSqliteSink):
    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.con.execute("CREATE TABLE IF NOT EXISTS errors (id TEXT PRIMARY KEY, error TEXT)")
        self.con.commit()

    def error_ids(self) -> set[str]:
        return {r[0] for r in self.con.execute("SELECT id FROM errors")}

    def append_error(self, id: str, error: str, /) -> None:
        self.con.execute("INSERT OR REPLACE INTO errors VALUES (?, ?)", (id, error))
```

See [examples/custom_sink.py](../examples/custom_sink.py) for the complete runnable script. For
buffered columnar stores (DuckDB, LanceDB, S3 Parquet), accumulate rows in a Python list inside
`append()` and write a batch inside `flush()`.

## Scaling details

- **Single `shard=` with `Rows` pushdown:** for `Rows` sources (`dataset_rows`, `parquet_rows`,
  `bucket_rows`, `Rows.from_iterable`), pass `shard=(RANK, world)` **once on `pump()`**.
  `pump()` pushes down `shard=` and the single-scan resume skip-set automatically: `bucket_rows`
  skips downloading other shards' and already-done files, and `dataset_rows` (with repo-id
  loading and index/column IDs) skips decoding other shards' and already-done media rows.
  Passing a different `shard=` on the source and `pump()` raises `ValueError`. `limit=` in all
  three sources counts the first N input rows before sharding, so K shards with one `limit=`
  cover those N rows between them.
- **Custom input splitters:** to split the input yourself, split it by `shard_of` (or
  `shard_select(rows, rank, world)`), so it agrees with `pump(shard=)`. If you split it any
  other way (for example `datasets.distributed.split_dataset_by_node`, which splits by
  position), pass no `shard` and give each Job its own output.
- **Shards sharing one endpoint:** in the usual fan-out, each Job serves its own engine. If
  instead shards share one endpoint without rate-limit feedback, each shard's `Auto` sees only
  its own completions and can grow toward `max_limit`. Set `window=Auto(max_limit=...)` to about
  the engine's request cap divided by the number of shards.

## About `Engine`

You never need `Engine`. Any server that speaks the OpenAI HTTP API — vLLM, SGLang, llama.cpp,
TGI, TEI, something a colleague runs — can be launched however you like and passed as `endpoint=`
its URL. `Engine` is a convenience for the common case where the model server and the pump share
one process/Job: it boots the server in its own process group, health-gates it, and kills it on
exit. SGLang starts with the first Python that has `sglang` (this one, else a `python3` on
`PATH`), so a script run with `uv run` on the SGLang image needs no `cmd=`. Pass `env={...}` to
set a child-only environment for the server process (a `None` value removes a variable);
`os.environ` is never modified, and an explicit `PATH` in `env` is used first when locating
SGLang's Python.

Health checks lie during warm-up, so readiness also sends a trial request — but the default
acceptance is **alive-only**: any response below 500, including 404, counts, because it proves
the API path parses requests. To gate readiness on your actual workload, pass
`ready_route=`/`ready_payload=` (or `ready_method="GET"` for a GET route such as `/models`) and
`ready_accept=lambda r: r.status_code == 200`. For servers whose health endpoint is not `/health`
(such as `/healthz` or `/livez`), pass `health_route=`. If you launch the server yourself and
still want the same health + trial-request readiness gate, call `saturate.wait_for_health(...)`
directly. On HF Jobs, see
[Lab: compile cache in a Bucket](#lab-keep-the-engines-compile-cache-in-a-bucket) to reuse
vLLM/SGLang startup caches across runs.

## Preparing input

Any iterable of dicts or `(id, dict)` pairs works as `rows` (or wrap `(id, dict)` pairs with
`Rows.from_iterable(pairs, arrow_schema=...)` — where `pairs` yields `(id, dict)` tuples — to use
`schema_with()` and `shard=` pushdown). Three typed `Rows` helpers ship out of the box:

- **`dataset_rows(dataset, ...)`** (`saturate[hf]`): streams Hub datasets by default at
  local-SSD speed for one sequential pass. Pass `decode=False` (repo-id strings only; for an
  already-loaded `IterableDataset`, call `ds.decode(False)` yourself) to keep image/audio
  columns as raw `{"bytes", "path"}` structs (mandatory when passing media columns straight
  through to `ParquetSink` via `rows.schema_with(...)`). Default `"index"` IDs are
  `repo[@rev]:config:split:000000000` for repo IDs, or `split:000000000` for already-loaded
  objects.
- **`parquet_rows(path, *, columns=None, ids="index", limit=None, shard=None, batch_size=1024)`**
  (no `datasets` import): streams a single `.parquet` file, an immediate directory of
  `*.parquet` (ignoring `__saturate/` and dotfiles), or a local/remote glob
  (`hf://buckets/.../*.parquet`, `s3://...`), with `cache_type="none"` remote opens and
  multi-file schema validation.
- **`bucket_rows(pattern, *, ids="path", root=None, skip=None, limit=None, read=True, prefetch=8, shard=None)`**:
  streams raw objects from `hf://buckets/...`, `s3://...`, or local directories with bounded
  prefetch, yielding `{"path": str, "bytes": bytes}` when `read=True` (default) or
  `{"path": str}` when `read=False`.

### Local file multipart uploads (`Path`)

When uploading local audio, video, or document files via `make_multipart_request()`, pass a
`pathlib.Path` (e.g. `Path(row["path"])`) — **not** an open file handle or a raw `str`. Local
`Path` entries are opened and closed deterministically per attempt and remain replayable across
retries and circuit-breaker recovery trials:

```python
from pathlib import Path

from saturate import ParquetSink, make_multipart_request, pump


def to_request(row: dict):
    p = Path(row["path"])
    return make_multipart_request(
        "/audio/transcriptions",
        data={"model": "whisper-large-v3"},
        files={"file": (p.name, p, "audio/wav")},
    )
```

### Offloading heavy `to_request` work

`to_request` runs on the event loop. Cheap work (a dict, a template) belongs there. Real work per
row (decoding and re-encoding an image for OCR, rendering a PDF page) serialises the whole pump:
the GPU idles and the run-end advisor says `PREP-BOUND` with the measured ms/row. Three options:

- **On the loop** (the default) for cheap `to_request`.
- **`pump(..., prepare_workers=4)`** when `to_request` calls libraries that release the GIL
  (Pillow, ffmpeg, numpy, file and network I/O): the same function runs in threads ahead of
  admission, bounded so prepared bodies never pile up.
- **`prepare_ahead`** with your own executor for pure-Python CPU work, subprocess pipelines, or
  when you want the pool's lifetime and size under your control:

```python
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from saturate import ParquetSink, prepare_ahead, pump, stream


def main() -> None:
    # spawn: pump runs threads, and forking a threaded process (Linux's default) can deadlock
    with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
        ready = prepare_ahead(stream(rows), render_page, workers=8, executor=pool)  # order kept
        sink = ParquetSink("out/", schema={"markdown": str})
        stats = pump(ready, to_request, parse, endpoint, sink)


if __name__ == "__main__":
    main()
```

`render_page` and the rows must be picklable for a process pool. The work happens before the pump
sees the row, so the verdict then reads `SOURCE-BOUND` rather than `PREP-BOUND`.

### Reordering pending rows (prefix caching & length bucketing)

`pump(..., order=...)` transforms the pending `(id, row)` stream after `skip_done` (so resume
still scans the output once) and before rows reach the engine (and upstream of `backlog=`, so a
tumbling window never deadlocks against a small `backlog=`). Grouping rows with a shared prompt
prefix keeps the engine's prefix cache warm; grouping similar lengths reduces padding and
long-tail batches:

```python
from collections.abc import Iterable, Iterator
from typing import Any

from saturate import ParquetSink, dataset_rows, pump


def sort_window(
    rows: Iterable[tuple[str, dict[str, Any]]],
    key=lambda item: len(item[1]["prompt"]),
    window: int = 512,
) -> Iterator[tuple[str, dict[str, Any]]]:
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}")
    batch: list[tuple[str, dict[str, Any]]] = []
    for item in rows:
        batch.append(item)
        if len(batch) == window:
            yield from sorted(batch, key=key)
            batch.clear()
    yield from sorted(batch, key=key)


rows = dataset_rows(
    "org/scans", columns=["prompt", "image"], decode=False, ids=("column", "page_id")
)
sink = ParquetSink("out/", schema=rows.schema_with({"markdown": str}))
stats = pump(
    rows,
    to_request,
    parse,
    endpoint,
    sink,
    order=lambda pending: sort_window(
        pending, key=lambda item: item[1]["prompt"].split("\n", 1)[0]
    ),
)
```

`order` runs lazily on the reader thread and must yield an exact permutation of the `(id, row)`
pairs it received: do not drop, duplicate, substitute, or fabricate rows (violations fail the run
with `RowsLostError` or `ValueError` and write no completion marker). For media datasets, pair
`order` with `dataset_rows(..., decode=False)` so a buffering window holds raw `{"bytes", "path"}`
dicts instead of decoded images.

Each tick of the telemetry names the bottleneck as `bound_by`: `engine`, `source`, `prep`, `sink`
(the output fell behind), or `loop` (`parse` or other work blocked the event loop). Read it to
find which side to scale before you change anything.

## Notebooks, async, and logging

### In a notebook or an async function

`pump()` runs its own asyncio event loop, so it cannot start where one is already running: a
Jupyter or Colab cell, or the inside of an `async def`. It raises a `RuntimeError` that says so.
Run it in a thread there:

```python
import asyncio

from saturate import ParquetSink, pump

sink = ParquetSink("out/", schema={"reply": str})
stats = await asyncio.to_thread(pump, rows, to_request, parse, endpoint, sink)
```

Interrupting the cell does not stop a run started this way. The cell stays busy until the run
ends, then shows `CancelledError` in place of the stats. The run itself is not affected: it
writes its output and stats as usual. To stop a run, restart the kernel. Do not start a second
run on the same output while the first is still going: both would request the same rows.

With `nest_asyncio` applied, `asyncio.run` nests, and `pump()` runs in a cell as it is.

### Logging

saturate logs through the standard `logging` module, under the `saturate` logger: progress
(resume, dedup, `done:`) at INFO, degraded states (circuit open, a failed write that was retried)
at WARNING. The `saturate` logger is at INFO unless you set its level. While your program has no
logging handler (on the root logger or on `saturate`), saturate prints these lines to stderr as
`[pump] …`. Once you add a handler, your handlers get them instead:

```python
import logging

logging.basicConfig()  # saturate's INFO and WARNING lines go through your handler
logging.getLogger("saturate").setLevel(logging.WARNING)  # only problems
```

In agent mode, a handler you point at stdout puts its lines next to the stats JSON line.

## Lab: keep the engine's compile cache in a Bucket

> Experimental helper — may change or be removed without deprecation.

`saturate.labs.compile_cache` archives vLLM or SGLang start-up caches (compiled graphs,
Triton/FlashInfer kernels, autotune results) into a Hub Bucket so later Jobs with the same model,
engine version, and GPU can reuse them:

```python
from saturate.labs.compile_cache import compile_cache

with compile_cache(engine="vllm", model=MODEL) as cache:
    with Engine(MODEL, engine="vllm") as endpoint:
        cache.save()  # keep the boot's compiled kernels even if pump() fails later
        pump(...)
print(cache.report.to_json())  # what was restored, refused, new, saved; errors as text
```

- **Keys & location:** defaults to `hf://buckets/<you>/compile-cache` under
  `default_key(engine, model)` (engine, model, GPU, engine version). Pass an explicit bucket and
  `key=default_key("vllm", MODEL, image=IMAGE)` to include the image tag (coarse on purpose; the
  engine checks its own hashes).
- **Restore & save:** place outside `Engine` so caches restore before server boot (any server
  works; `restore()`, `save()`, and `close()` work without a `with` block). Uploads only when
  cache files are new or changed, skipping CUDA's PTX cache (no measured gain; grows every run).
  Typical archive size: 25–120 MB.
- **Options:** `save=False` restores read-only from a shared team or recipe bucket with no write
  token; `skip={"deep_gemm"}` excludes cache groups (`compile`, `triton`, `flashinfer`,
  `deep_gemm`, plus `jit` for SGLang).
- **Caveats & safety:** one writer per key (last save wins, with a warning); download/upload
  failures log and never raise; delete old archives by hand with `hf buckets rm`. Needs
  `saturate[hf]` (and a write token when saving). Archives hold executable code (`.py`, `.so`,
  cubins) — only restore from buckets you trust, and keep writable caches private.

### Measured startup savings

Image cached, cold → warm server ready (archive restore took 1–3 s across all runs):

| Model / engine | Hardware | Cold → warm | Job ids |
|---|---|---:|---|
| Nemotron NVFP4 (vLLM) | `rtx-pro-6000` | 274 → 156 s | `6aff1176`, `6aff137c`; warm without PTX: `6aff220e` (156 s) |
| Unlimited-OCR-2 (SGLang, identical output) | `rtx-pro-6000` | 161 → 117 s | `6aff1182`, `6aff137f`; repeat `6aff2212` (118 s); without PTX: `6aff2215` (117 s) |
| LightOnOCR-3 (vLLM via `Engine`) | `a10g-small` | 221 → 122 s | `6aff2219`, `6aff23ad` |
| Qwen3.6-35B-A3B-FP8 (vLLM) | `h200` | 449 → 150 s | `6aff25da`, `6aff27f8` |
| Qwen3-0.6B (vLLM, short form, no `version=`) | `a10g-small` | 99 → 49 s | `6aff56c2`, `6aff58f7` |

## Known issue: exit after a stream stopped early

On Python 3.12 with pyarrow 26, a process that exits soon after a Hub Parquet stream stopped
before its end (`dataset_rows(limit=)`) can abort with `Fatal Python error: PyGILState_Release`,
or hang until its Job times out
([datasets#8793](https://github.com/huggingface/datasets/issues/8793),
[arrow#54536](https://github.com/apache/arrow/issues/54536)). A Job can show as failed after
`pump` has returned, so check for the completion marker; a re-run is always safe. To avoid it,
make `sys.stdout.flush()` and `os._exit(0)` the last statements of the success path, after your
own uploads and log finalisers. `os._exit` skips `finally` blocks, `atexit` handlers and
buffered file writes, so never call it in a `finally` or `except` path: exit code 0 would hide
a failed run.
