# Operational guide

Reference details for tuning, sources, `Engine`, input preparation, notebooks, logging, and
experimental helpers. For the overview and quickstart see [README.md](../README.md); for
architecture see [design.md](design.md); for the on-disk format see [CONTRACT.md](../CONTRACT.md).

Jump to: [Tuning the window](#tuning-the-window) ·
[Ids and output paths](#ids-and-output-paths) ·
[Scaling details](#scaling-details) ·
[About `Engine`](#about-engine) ·
[Preparing input](#preparing-input) ·
[Notebooks, async, and logging](#notebooks-async-and-logging) ·
[Lab: compile cache](#lab-keep-the-engines-compile-cache-in-a-bucket) ·
[Known issue: stopped stream exit](#known-issue-exit-after-a-stream-stopped-early)

## Tuning the window

The in-flight window tunes itself. It backs off when the server shows pressure
(saturation-shaped 429s without `Retry-After`, 408, timeouts, 5xx, a growing queue); a 429
carrying `Retry-After` is waited out rather than cut (`Retry-After` on `408`/`5xx` is also
waited out while still counting as server pressure), and other 3xx/4xx poison responses never
retry or cut.
Otherwise it tries a wider or narrower window: it keeps a wider
one when delivered throughput improves, and a narrower one when throughput holds
([design.md](design.md), "The controller"). When the engine's metrics gauges are reachable
(vLLM, SGLang, llama.cpp, TensorRT-LLM), they sharpen the decisions. Against TEI and opaque
endpoints (a hosted API, a proxy that drops `/metrics`), it works from errors, timeouts and
delivered throughput alone. It grows only after the first completion arrives, and it freezes
(and tells you) when your *source* is the bottleneck rather than the server.

**Want control anyway?** `window=Fixed(64)` pins it. `window=Auto(initial=32, max_limit=128)`
sets the starting point and the ceiling — do cap it for vision workloads, because in-flight
images live in RAM. Without `initial`, `Auto` starts at the engine's capacity when the engine
reports one (SGLang's running-request limit, llama.cpp's slots, TEI's concurrency limit,
TensorRT-LLM's batch size from 1.3), a little above it so a waiting request refills a free
slot. TEI rejects requests past its limit, so on TEI it starts at the limit and never goes
above. Elsewhere (vLLM, a hosted API) it starts at 64. For the next batch against the same
endpoint, start near where the last one ended: `window=Auto(initial=stats.final_limit)`. Auto
corrects from there (the run may have ended during a trial). Only the window carries over; a
hosted API's 429 limit is met again.

With a shared hosted API: after sustained 5xx or transport failures the circuit breaker pauses
the run and trials recovery using one real pending request at a time (paced by `probe_interval`
for up to `max_open_s` — no synthetic requests, works on any route or modality); if a trial
succeeds it closes the circuit and returns its result directly without double-sending.

For per-request and transport overrides, `pump()` also accepts `read_timeout=`, `timeouts=`,
`retry_budget_s=`, `proxy=`, and `fail_fast=` (default 32; see the `pump()` docstring for
details). For non-JSON endpoints (e.g. TTS audio or SRT/VTT transcripts), build requests with
`make_json_request(..., response="bytes" | "text")` or
`make_multipart_request(..., response="bytes" | "text")`, and wrap `parse` in
`ResponseParser(lambda row, resp: ...)` when you also need response headers or status codes.

## Ids and output paths

### Ids: yours, or a content hash

Pass `(id, row)` tuples, or `id_key="my_column"`, or an `id_fn=` callable. Default for a plain
dict row: a stable content-hash of the row — identical input rows then dedupe for free
(`dataset_rows` defaults to the row's position; see below). Raw bytes (an audio or image file
as read, at any depth) hash by content, so identical rows with identical bytes are one row;
the same bytes at a different place in the row make a different id. A decoded object (PIL
image, array) needs one of the id options above, or load the column undecoded with
`load_dataset(...).decode(False)`.

### Ids that survive fan-out and resume

Resume and sharding both key on the id, so the sources make ids that name the data, not the
query:

- `dataset_rows` index ids are `{repo}[@{revision}]:{config}:{split}:{i:09d}`, for
  example `org/books:en:train:000000012`. Two configs or splits in one output do not share
  ids. The revision is in the id only when you pin one: a position names the same row only
  in one snapshot, so a new pin runs every row again. Pass `ids=("column", name)` to read a
  real id column even when it is literally called `index` or `content` (which the bare
  strings select as strategies).
- `bucket_rows` ids are the paths fsspec lists, without the scheme: `buckets/org/b/scans/p1.png`
  for `hf://buckets/org/b/scans/p1.png`, `bucket/key` for `s3://`, the absolute path for a
  local file. `vol1/*.png` and `vol2/*.png` do not share ids, and a wider glob keeps the ids a
  narrower one gave. Pass `root=` to enforce containment under that prefix and strip it from
  ids (both for `ids="path"` and as the argument passed to a callable `ids=`): shorter ids, or
  ids that survive moving a local directory.

### Choosing the output path

Parts stream incrementally to `hf://datasets/…` and `hf://buckets/…` alike (each flush lands
success parts, `[id]` manifests, and any `__saturate/errors/*.jsonl` chunks together — one batch
upload on buckets, one commit on dataset repos; explicit `@revision` paths fall back to separate
fsspec writes, and any uncovered part is scanned on resume). Dataset repos are git-backed, so
several shards flushing concurrently means commit contention, while buckets are object storage
with no commit path. Rule of thumb: buckets while a multi-shard or high-throughput run is hot,
dataset repos for single-writer runs and as the final publish target.

### Publishing outputs (Buckets vs Datasets)

Because `part-*.parquet` stores successes only (`id` plus your output columns, no `error` column)
and failures live in `__saturate/errors/*.jsonl`, raw Parquet readers and `datasets` see clean
rows directly. Two clean publishing patterns cover most runs:

1. **Private Bucket → `load_dataset` / `push_to_hub` (cleanest for public datasets):**
   `datasets` skips `__saturate/` when loading, **but ignored is not private** — files under
   `__saturate/` (including error diagnostics that may echo prompts or server replies, telemetry,
   and run stats) remain visible in a public dataset repository's file tree. Run hot jobs into a
   fresh **private Bucket** (`hf://buckets/<you>/<bucket>/run`, 0.5+ output only — mixed 0.4/0.5
   outputs still contain inline diagnostics in older 0.4 parts and should be re-materialized via
   `read_output()` before publishing), verify unresolved errors with `read_errors()`, confirm no
   legacy `error` column is present, then publish only the clean Parquet parts:

   ```python
   from datasets import load_dataset
   from saturate import read_errors

   bucket_out = "hf://buckets/<you>/runs/my-run"  # fresh 0.5+ output
   assert not list(read_errors(bucket_out))
   ds = load_dataset("parquet", data_files=f"{bucket_out}/part-*.parquet", split="train")
   assert "error" not in ds.column_names  # guard against legacy 0.4 inline-error parts
   ds.push_to_hub("<you>/my-public-dataset")
   ```

2. **Direct private Dataset repo with explicit dataset-card `configs:`:**
   When writing directly to `hf://datasets/<you>/<repo>/data`, add a `README.md` YAML block at
   the repo root so Dataset Viewer and `load_dataset("<you>/<repo>")` target only the Parquet
   parts (and pass `schema=` on `pump()` so every part has identical columns):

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

- **`read_output(out)`** yields `(id, row)` for successful rows (latest success wins) and raises
  `RuntimeError` if a part that resume considers durable cannot be decoded — it only skips
  genuinely uncovered corrupt parts.
- **`read_errors(out)`** yields `(id, error)` for unresolved failures by default (matching
  `existing_ids(out) - existing_ids(out, retry_errors=True)`). Pass `unresolved_only=False` to
  stream every historical failure attempt, including IDs later healed by `retry_errors=True`.
- **`schema=`:** declare `id: pa.string()` plus your own fields (no `error` column; non-nullable
  user fields are allowed). Declaring an `error` column raises `ValueError` with a migration hint.
- **`ParquetSink(flush_interval_s=0)`:** disables age-based flushing consistently in both
  `append()` and the background writer (use `flush_every=1` for per-row durability; `None` keeps
  the 10 s local / 60 s remote default).

## Scaling details

- **Sharding both source and `pump()`:** `pump()` selects after the source yields each row.
  Passing the same `shard=(RANK, world)` to `bucket_rows` skips fetching other shards' files;
  passing it to `dataset_rows` skips decoding other shards' rows when loading a repo with
  index/column ids and known `dataset.features` (content/callable ids and preloaded `Dataset`
  objects decode every row, and `dataset_rows` still streams the full dataset). `pump()` then
  selects again and keeps every row the source gave it. Use the same pair on both: a source
  sharded for a different rank with the same world leaves the Job nothing to process, while
  different worlds can leave a partial intersection. `limit=` in both sources counts the first N
  rows of the input before sharding, so K shards with one limit cover those N rows between them.
- **Custom input splitters:** to split the input yourself, split it by `shard_of` (or
  `shard_select(rows, rank, world)`), so it agrees with `pump(shard=)`. If you split it any
  other way (for example `datasets.distributed.split_dataset_by_node`, which splits by
  position), pass no `shard` and give each Job its own output.
- **Shards sharing one endpoint:** in the usual fan-out, each Job serves its own engine. If
  instead shards share one endpoint, each shard's `Auto` sees that endpoint's limits through a
  hosted API's 429s, or a self-hosted engine's queue gauges from `/metrics`. If a shared engine
  shows neither (blind mode), the shards cannot see each other's load, and each one grows its
  window to `max_limit`. Set `window=Auto(max_limit=...)` to about the engine's request cap
  divided by the number of shards.

## About `Engine`

You never need `Engine`. Any server that speaks the OpenAI HTTP API — vLLM, SGLang,
llama.cpp, TGI, TEI, something a colleague runs — can be launched however you like and
passed as `endpoint=` its URL. `Engine` is a convenience for the common case where the
model server and the pump share one process/Job: it boots the server in its own process
group, health-gates it, and kills it on exit. SGLang starts with the first Python that has
sglang (this one, else a `python3` on PATH), so a script run with `uv run` on the SGLang image
needs no `cmd=`. Pass `env={...}` to set a child-only environment for the server process (a
`None` value removes a variable); `os.environ` is never modified, and an explicit `PATH` in
`env` is used first when locating SGLang's Python.

Health checks lie during warm-up, so readiness also sends a trial request — but the default
acceptance is **alive-only**: any response below 500, including 404, counts, because it
proves the API path parses requests. To gate readiness on your actual workload, pass
`ready_route=`/`ready_payload=` (or `ready_method="GET"` for a GET route such as `/models`)
and `ready_accept=lambda r: r.status_code == 200`. For servers whose health endpoint is not `/health` (such as `/healthz` or `/livez`), pass
`health_route=`. If you launch the server yourself and still want the same health + trial-request
readiness gate, call `saturate.wait_for_health(...)` directly. On HF Jobs, see
[Lab: compile cache in a Bucket](#lab-keep-the-engines-compile-cache-in-a-bucket) to reuse
vLLM/SGLang startup caches across runs.

## Preparing input

Any iterable of dicts works as `rows`. For Hub datasets, `dataset_rows` streams by default: for
one sequential pass, `load_dataset(streaming=True)` reads at about local-SSD speed (see
hf.co/blog/streaming-datasets). Pass `decode=False` to keep image/audio columns as raw
`{"bytes", "path"}` dicts (repo ids only), and `ids=("column", name)` to name an id column
that is literally called `index` or `content`. For files in a bucket,
`bucket_rows("hf://buckets/org/b/**/*.png")`.

For a local or remote Parquet file (`hf://...`, `s3://...`), stream batches instead of calling
`pq.read_table(...).to_pylist()` — reading a whole file loads it into RAM, and passing a Python
file handle to `pq.read_table(f)` can trigger an upstream PyArrow exit hang
([apache/arrow#50482](https://github.com/apache/arrow/issues/50482)):

```python
import fsspec
import pyarrow.parquet as pq


def parquet_rows(uri: str, columns: list[str]):
    with fsspec.open(uri, "rb") as f:
        for batch in pq.ParquetFile(f, pre_buffer=False).iter_batches(
            columns=columns, use_threads=False
        ):
            yield from batch.to_pylist()
```

`to_request` runs on the event loop. Cheap work (a dict, a template) belongs there. Real work
per row (decoding and re-encoding an image for OCR, rendering a PDF page) serialises the whole
pump: the GPU idles and the run-end advisor says `PREP-BOUND` with the measured ms/row. Three
options, by what the work is:

- **On the loop** (the default) for cheap `to_request`.
- **`pump(..., prepare_workers=4)`** when `to_request` calls libraries that release the GIL
  (Pillow, ffmpeg, numpy, file and network I/O): the same function runs in threads ahead of
  admission, bounded so prepared bodies never pile up.
- **`prepare_ahead`** with your own executor for pure-Python CPU work, subprocess pipelines,
  or when you want the pool's lifetime and size under your control:

```python
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from saturate import prepare_ahead, pump, stream

# spawn: pump runs threads, and forking a threaded process (Linux's default) can deadlock
with ProcessPoolExecutor(8, mp_context=multiprocessing.get_context("spawn")) as pool:
    ready = prepare_ahead(stream(rows), render_page, workers=8, executor=pool)  # order kept
    stats = pump(ready, to_request, parse, endpoint, output)
```

`render_page` and the rows must be picklable for a process pool. The work happens before
the pump sees the row, so the verdict then reads `SOURCE-BOUND` rather than `PREP-BOUND`.

### Reordering pending rows (prefix caching & length bucketing)

`pump(..., order=...)` transforms the pending `(id, row)` stream after `skip_done` (so resume
still scans the manifest once) and before rows reach the engine. Grouping rows with a shared
prompt prefix keeps the engine's prefix cache warm; grouping similar lengths reduces padding
and long-tail batches. A tumbling window keeps memory bounded:

```python
from collections.abc import Iterable, Iterator
from typing import Any

from saturate import dataset_rows, pump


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
stats = pump(
    rows,
    to_request,
    parse,
    endpoint,
    "out/",
    order=lambda pending: sort_window(
        pending, key=lambda item: item[1]["prompt"].split("\n", 1)[0]
    ),
)
```

`order` runs lazily on the reader thread, so eager transforms such as
`itertools.chain([next(p)], p)` or `sorted(p)` still read rows on that single thread rather
than the event loop. It must yield an exact permutation of the `(id, row)` pairs it received:
do not drop, duplicate, or fabricate rows. Truncated, duplicate, unknown, or dropped rows
fail the run (`RowsLostError` or `ValueError`) and no completion marker is written; `Stats`
stay exact. For media datasets, pair `order` with
`dataset_rows(..., decode=False)` so a buffering window holds raw `{"bytes", "path"}` dicts
instead of decoding every image into RAM up front.

Each tick of the telemetry names the bottleneck as `bound_by`: `engine`, `source`, `prep`,
`sink` (the output fell behind), or `loop` (`parse` or other work blocked the event loop).
Read it to find which side to scale before you change anything.

## Notebooks, async, and logging

### In a notebook or an async function

`pump()` runs its own asyncio event loop, so it cannot start where one is already running: a
Jupyter or Colab cell, or the inside of an `async def`. It raises a `RuntimeError` that says
so. Run it in a thread there:

```python
import asyncio

stats = await asyncio.to_thread(pump, rows, to_request, parse, endpoint, "out/")
```

Interrupting the cell does not stop a run started this way. The cell stays busy until the run
ends, then shows `CancelledError` in place of the stats. The run itself is not affected: it
writes its output and stats as usual. To stop a run, restart the kernel. Do not start a second
run on the same output while the first is still going: both would request the same rows.

With `nest_asyncio` applied, `asyncio.run` nests, and `pump()` runs in a cell as it is.

### Logging

saturate logs through the standard `logging` module, under the `saturate` logger: progress
(resume, dedup, `done:`) at INFO, degraded states (circuit open, a failed write that was
retried) at WARNING. The `saturate` logger is at INFO unless you set its level. While your
program has no logging handler (on the root logger or on `saturate`), saturate prints these
lines to stderr as `[pump] …`. Once you add a handler, your handlers get them instead:

```python
import logging

logging.basicConfig()  # saturate's INFO and WARNING lines go through your handler
logging.getLogger("saturate").setLevel(logging.WARNING)  # only problems
```

In agent mode, a handler you point at stdout puts its lines next to the stats JSON line.

## Lab: keep the engine's compile cache in a Bucket

> Experimental helper — may change or be removed without deprecation.

`saturate.labs.compile_cache` archives vLLM or SGLang start-up caches (compiled graphs,
Triton/FlashInfer kernels, autotune results) into a Hub Bucket so later Jobs with the same
model, engine version, and GPU can reuse them:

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
