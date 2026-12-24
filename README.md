# saturate

**Data → model → nicer data.** Crash-safe, self-tuning batch inference for any OpenAI-compatible
endpoint — for your own scripts or bulk jobs run by a coding agent.

<picture>
  <source media="(prefers-reduced-motion: no-preference)" srcset="./docs/assets/saturate.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="./docs/assets/saturate-static.svg">
  <img src="https://raw.githubusercontent.com/davanstrien/saturate/main/docs/assets/saturate-static.svg"
       alt="saturate cuts the parallel request limit from 5 to 3 when the OCR endpoint is busy. After an interruption it skips 4,450 saved pages and adds the remaining 550 to Parquet without duplicates.">
</picture>

- **Inference core** (`AdaptiveClient`, `Auto`, `AdaptiveLimiter`, `through`) tunes concurrency
  from delivered throughput, latency, wire occupancy, and backpressure — importing it never loads
  `pyarrow`, `fsspec`, or `datasets`.
- **Choose your I/O flavour:** fixed-schema `ParquetSink`, schemaless `JsonlSink`, local
  `FileSink`, or a ~20-line custom `Sink` (SQLite, DuckDB, LanceDB, Postgres, S3).
- **Any input:** plain Python iterables of dicts or `(id, dict)` pairs, plus typed `Rows` helpers
  (`dataset_rows`, `parquet_rows`, `bucket_rows`, `Rows.from_iterable`).

```bash
uv pip install saturate        # core + ParquetSink, JsonlSink, FileSink, parquet_rows, bucket_rows
uv pip install 'saturate[hf]'  # adds huggingface_hub + datasets for hf:// URIs and dataset_rows
```

> **Experimental (0.x).** APIs can change without deprecation — pin `saturate==0.5.0` and read
> [CHANGELOG.md](https://github.com/davanstrien/saturate/blob/main/CHANGELOG.md) before upgrading.

Jump to: [Quickstart](#quickstart) · [Choose your output sink](#choose-your-output-sink) ·
[Augment datasets](#augment-a-dataset-zero-joins) · [Custom sinks](#bring-your-own-sink-sqlite-lancedb-duckdb) ·
[Coding agents & HF Jobs](#built-for-coding-agents-and-hf-jobs) · [Scaling](#scaling-fan-out-to-storage) ·
[Inference core](#pure-inference-core-and-composable-layer) ·
[Guide](https://github.com/davanstrien/saturate/blob/main/docs/guide.md)

## Quickstart

Point `pump()` at any OpenAI-compatible server (vLLM, SGLang, llama.cpp, Ollama, TEI, or a hosted
API), pass your `to_request` and `parse` functions, and choose a sink:

```python
import json

from saturate import ParquetSink, pump

MODEL = "google/gemma-4-E4B-it"


def load_tickets(path: str):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


def to_request(row: dict) -> dict:
    return {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": "Reply with one label: billing, bug, or feature."},
            {"role": "user", "content": row["text"]},
        ],
        "max_tokens": 16,
    }


def parse(row: dict, body: dict) -> dict:
    return {
        "text": row["text"],
        "label": body["choices"][0]["message"]["content"].strip(),
    }


sink = ParquetSink("labeled/", schema={"text": str, "label": str})
stats = pump(
    load_tickets("tickets.jsonl"),  # any iterable of dicts — streams lazily
    to_request,
    parse,
    endpoint="http://localhost:8000/v1",  # vLLM, SGLang, llama.cpp, Ollama, …
    output=sink,
)
```

For runnable scripts against any running server (or HF Jobs), see
[examples/classify.py](https://github.com/davanstrien/saturate/blob/main/examples/classify.py)
(`uv run examples/classify.py --endpoint http://localhost:8000/v1 --limit 2`) and
[examples/custom_sink.py](https://github.com/davanstrien/saturate/blob/main/examples/custom_sink.py).

**On Hugging Face Jobs (or no server running)?** Swap in `dataset_rows` and an `hf://` output,
and let `Engine` boot and health-gate vLLM, SGLang, or llama.cpp in the same GPU Job:

```python
from saturate import Engine, ParquetSink, dataset_rows, pump

rows = dataset_rows("you/tickets", columns=["text"])  # streams from the Hub
sink = ParquetSink(
    "hf://datasets/you/tickets-labeled/data",  # or hf://buckets/...
    schema=rows.schema_with({"label": str}),
)

with Engine(MODEL, engine="vllm") as endpoint:  # needs a GPU and `vllm` on PATH
    stats = pump(
        rows,
        to_request,
        lambda row, body: {**row, "label": body["choices"][0]["message"]["content"].strip()},
        endpoint,
        sink,
    )
```

Run a self-contained PEP 723 script on HF Jobs (pass `-e AGENT=1` for structured 1-line JSON on
stdout and progress on stderr — ideal for coding agents and CI):

```bash
hf jobs uv run --image vllm/vllm-openai:v0.30.0 --flavor a10g-small \
    -e AGENT=1 --secrets HF_TOKEN examples/quickstart.py
```

What you didn't have to write:

- **Concurrency tuning.** `Auto` finds the smallest window that delivers peak throughput from
  delivered tok/s, latency efficiency, wire occupancy, and backpressure
  ([tuning guide](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#tuning-the-window)).
  Cap it for vision/audio workloads whose payloads sit in RAM: `window=Auto(max_limit=48)`,
  `backlog=32`.
- **Checkpointing & resume.** Kill the process anytime and re-run the same command: completed IDs
  are skipped with zero duplicates, even across separate Jobs. Resume keys on ID alone — use a
  new output when changing prompt, model, or input contract.
- **ID plumbing.** Plain dict rows default to a stable content hash; `dataset_rows` defaults to
  row position; or pass `id_key=` / `id_fn=` / `(id, dict)` pairs
  ([IDs guide](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#ids-and-output-paths)).

## Choose your output sink

`pump(output=...)` takes an explicit sink (a bare path raises `TypeError`):

| Output sink | Best for | Schema | Dependencies | Durable errors? |
|---|---|---|---|---|
| `ParquetSink(out, schema=...)` | Augmented datasets, embeddings, OCR, classification, HF Hub publishing, DuckDB/Polars | **Fixed** (dict shorthand, `rows.schema_with(...)`, `pa.Schema`, or `datasets.Features`) | `pyarrow` + `fsspec` | Yes (`__saturate/errors/*.jsonl`) |
| `JsonlSink(out)` | Exploratory runs, irregular/varying nested LLM JSON, zero schema setup | **None** (strict UTF-8 JSON objects) | `fsspec` only (zero `pyarrow`/`datasets`) | Yes (`__saturate/errors/*.jsonl`) |
| `FileSink(out, ext=".md", key="text")` | One local file per row (`.md`, `.srt`, `.wav`, `.png`, `.mp4`) | **None** (`str` UTF-8 or raw `bytes`) | stdlib only | No (failed rows leave no file and retry next run) |
| Custom `Sink` (+ optional `ErrorSink`) | SQLite, DuckDB, LanceDB, Postgres, custom object stores | Whatever your store enforces | Whatever your store uses | Optional (`error_ids` + `append_error`) |

**Why `ParquetSink` requires a fixed schema:** async responses finish in completion order, not
input order. Inferring or evolving schemas mid-run lets an empty list or integer lock the wrong
Arrow type and breaks `datasets.load_dataset()` / `pq.read_table()` across flushes and GPU
shards. Declaring the 1–3 columns your `parse()` returns takes one line and guarantees every
`part-*.parquet` has the exact same schema.

## Augment a dataset (zero joins)

### HF Dataset → augmented HF Dataset (including multimodal `Image`/`Audio`)

Typed sources (`dataset_rows`, `parquet_rows`, `bucket_rows`) carry their payload `.arrow_schema`
(`dataset_rows` and `parquet_rows` also preserve `b"huggingface"` `Image`/`Audio`/`ClassLabel`
metadata). Declare only the new columns with `rows.schema_with({...})` — no manual
`import pyarrow`, no post-run join. For image/audio columns passed straight through to Parquet,
pass `decode=False` so rows stay as raw `{"bytes", "path"}` structs:

```python
import base64

from saturate import Engine, ParquetSink, dataset_rows, pump

MODEL = "lightonai/LightOnOCR-2-1B"
rows = dataset_rows("org/historical-pages", columns=["image", "page"], decode=False)


def to_request(row: dict) -> dict:
    b64 = base64.b64encode(row["image"]["bytes"]).decode("ascii")
    return {
        "model": MODEL,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                    {"type": "text", "text": "Transcribe this page to Markdown."},
                ],
            }
        ],
    }


def parse(row: dict, body: dict) -> dict:
    return {**row, "markdown": body["choices"][0]["message"]["content"]}


sink = ParquetSink(
    "hf://buckets/me/ocr-out/run-01",
    schema=rows.schema_with({"markdown": str}),
)

with Engine(MODEL, engine="vllm") as endpoint:
    stats = pump(rows, to_request, parse, endpoint, sink, prepare_workers=4, backlog=32)
```

### Stage-2 chaining via `parquet_rows` (zero `datasets` dependency)

`parquet_rows()` streams a single `.parquet` file, a directory of `*.parquet` (ignoring
`__saturate/`), or a remote glob (`hf://buckets/.../*.parquet`, `s3://...`) using PyArrow +
fsspec only. Pass `ids=("column", "id")` to reuse Stage 1's `"id"` column as row identity
(automatically consumed from payload & `.arrow_schema`):

```python
from saturate import ParquetSink, parquet_rows, pump

rows = parquet_rows("out/stage1", ids=("column", "id"))
sink = ParquetSink("out/stage2", schema=rows.schema_with({"quality_score": float}))


def parse(row: dict, body: dict) -> dict:
    return {**row, "quality_score": float(body["choices"][0]["message"]["content"].strip())}


stats = pump(rows, to_request, parse, endpoint, sink)
```

## Schemaless JSON (`JsonlSink`) and local files (`FileSink`)

When responses have varying keys or ad-hoc nested JSON, use `JsonlSink` — zero `pyarrow` or
`datasets` imports, strict UTF-8 JSON (`NaN`/`Infinity`, non-string dict keys, and `bytes` are
rejected per row), full crash-safe resume, and the same `__saturate/errors/*.jsonl` sidecar
(readable with `read_output()` / `read_errors()` or DuckDB):

```python
import json

from saturate import JsonlSink, pump, read_output


def parse(row: dict, body: dict) -> dict:
    return {**row, "extracted": json.loads(body["choices"][0]["message"]["content"])}


stats = pump(rows, to_request, parse, endpoint, JsonlSink("out/explore"))
for row_id, record in read_output("out/explore"):
    print(row_id, record["extracted"])
```

For one local file per row (`.md`, `.srt`, `.wav`, `.png`, `.mp4`), use `FileSink`. Values must
be `str` (written UTF-8) or `bytes`/`bytearray`/`memoryview` (written raw). Because `FileSink`
writes flat files (`{outdir}/{id}{ext}`), IDs cannot contain `/` or `\` — hash nested paths or HF
repo IDs with `sha256` when feeding `bucket_rows` or nested paths into `FileSink`:

```python
import hashlib

from saturate import FileSink, bucket_rows, pump

pages = bucket_rows(
    "hf://buckets/org/scans/**/*.png",
    root="hf://buckets/org/scans",
    ids=lambda rel: hashlib.sha256(rel.encode("utf-8")).hexdigest()[:16],
)
stats = pump(
    pages,
    to_request,
    parse,
    endpoint,
    FileSink("ocr-out/", ext=".md", key="markdown"),
    backlog=16,
)
```

## Bring your own sink (SQLite, LanceDB, DuckDB)

Resume isn't tied to Parquet or JSONL. Implement the 3-method `Sink` protocol (`success_ids`,
`append(id, row)`, `flush`) — plus the optional paired 2-method `ErrorSink` (`error_ids`,
`append_error(id, error)`) if you want durable error tracking:

- **Threading rule:** Do **not** spawn threads or add locks inside a custom sink — `saturate`
  serializes all calls (`success_ids()`/`error_ids()`/`begin_run` complete before the writer
  thread runs `append`/`append_error`/`flush`). For SQLite, simply pass `check_same_thread=False`.
- **Lifecycle:** `pump()` calls `flush()`, never `close()` — open and close DB connections in
  your own `with` block.
- **Row rejection:** raise `RowRejected` before mutating sink state to reject one bad row (so
  `fail_fast` catches systematic parser bugs); any other exception aborts the run.

```python
import sqlite3
from typing import Any

from saturate import RowRejected, pump


class SqliteSink:
    def __init__(self, path: str) -> None:
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.execute("CREATE TABLE IF NOT EXISTS out (id TEXT PRIMARY KEY, reply TEXT)")
        self.con.execute("CREATE TABLE IF NOT EXISTS err (id TEXT PRIMARY KEY, error TEXT)")
        self.con.commit()

    def success_ids(self) -> set[str]:
        return {r[0] for r in self.con.execute("SELECT id FROM out")}

    def error_ids(self) -> set[str]:
        return {r[0] for r in self.con.execute("SELECT id FROM err")}

    def append(self, id: str, row: dict[str, Any], /) -> None:
        if not isinstance(row.get("reply"), str):
            raise RowRejected("missing str reply")
        self.con.execute("INSERT OR REPLACE INTO out VALUES (?, ?)", (id, row["reply"]))

    def append_error(self, id: str, error: str, /) -> None:
        self.con.execute("INSERT OR REPLACE INTO err VALUES (?, ?)", (id, error))

    def flush(self) -> None:
        self.con.commit()

    def close(self) -> None:
        self.con.commit()
        self.con.close()


items = [{"id": "a", "prompt": "Say hi"}, {"id": "b", "prompt": "Say bye"}]
sink = SqliteSink("replies.sqlite")
try:
    stats = pump(
        items,
        to_request=lambda r: {"model": "m", "messages": [{"role": "user", "content": r["prompt"]}]},
        parse=lambda r, body: {"reply": body["choices"][0]["message"]["content"]},
        endpoint="http://localhost:8000/v1",
        output=sink,
        id_key="id",
    )
finally:
    sink.close()
```

See the full runnable example in
[examples/custom_sink.py](https://github.com/davanstrien/saturate/blob/main/examples/custom_sink.py)
and the progressive 3-method → 5-method walkthrough in
[docs/guide.md](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#writing-a-custom-sink-sqlite-lancedb-duckdb-s3).

## Built for coding agents and HF Jobs

When `AGENT=1`, `AI_AGENT=1`, or a supported coding-agent harness env var (`CLAUDECODE`,
`CODEX_SANDBOX`, `CODEX_CI`, `PI_CODING_AGENT`, `CURSOR_AGENT`, etc. — see
`saturate.AGENT_ENV_VARS`) is set, stdout carries **one line of `Stats` JSON** and all human logs
and hints go to stderr (unless you attach a logging handler to stdout). On HF Jobs, pass
`-e AGENT=1` so an agent or CI script can parse the final line directly:

- **Bottleneck diagnosis (`bound_by` + `hints`):** flags `PREP-BOUND` (with measured ms/row →
  `prepare_workers=4` or `prepare_ahead`), `SOURCE-BOUND`, `SINK-BOUND` (raise `backlog=` or
  `flush_every`/`flush_bytes`, or write to a bucket), and `LOOP-BOUND`.
- **Output quality signals (`finish_reasons` + `hints`):** flags `TRUNCATED` whenever responses
  hit `max_tokens` (`finish_reason="length"`).
- **Error & retry guidance (`error_counts`, `rows_errored_prior`, `hints`):** groups failures by
  cause and emits `RETRY-ERRORS` with the recovery rule for the active sink.

```json
{
  "rows_processed": 97,
  "rows_failed": 3,
  "rows_errored_prior": 0,
  "final_limit": 32,
  "bound_by": {"prep": 9, "engine": 4},
  "finish_reasons": {"stop": 94, "length": 6},
  "error_counts": {"client: ValueError": 3},
  "hints": [
    "PREP-BOUND: to_request took 42 ms/row on average; if it releases the GIL (Pillow, ffmpeg, I/O) set pump(prepare_workers=4), otherwise prepare rows ahead of the pump with prepare_ahead(rows, fn, executor=ProcessPoolExecutor())",
    "TRUNCATED: 6 completions stopped with finish_reason='length' (hit max_tokens); ignore if intentional, otherwise raise max_tokens or check for output loops",
    "RETRY-ERRORS: 3 rows failed this run (client: ValueError: 3). Failures are recorded in __saturate/errors/; a plain re-run skips them. Inspect them with read_errors(output), fix the cause, then re-run with retry_errors=True."
  ]
}
```

## What lands on disk

```text
out/
├── part-1785318644693-000000-5b670c82.parquet   # OR part-*.jsonl (never mixed; successes only)
└── __saturate/                                  # saturate's own files; loaders skip them
    ├── errors/err-1785318644693-….jsonl         # failure diagnostics (omitted on clean runs)
    ├── completions/shard-0.done                 # advisory completion marker per shard
    ├── completions/stats-0.json                 # exact run summary (Stats)
    └── telemetry/telemetry-shard0-….jsonl       # only with telemetry="lean" or "full"
```

- **Manifest-free direct resume:** `ParquetSink` reads `part-*.parquet` directly (remote opens
  use `cache_type="none"` so only footer + `"id"` byte ranges transfer) and verifies existing
  part footers against your declared `schema=` before sending requests. `JsonlSink` validates
  each `part-*.jsonl` atomically. Legacy pre-0.5 `_manifest/` and inline-`error` Parquet
  directories are rejected loudly — write `0.5.0` output to a fresh directory.
- **Unified acceptance & `fail_fast=32`:** HTTP errors, `to_request()`/`parse()` exceptions,
  and sink rejections (`RowRejected`) share one acceptance path on the writer thread. If the
  first 32 completed rows all fail — or a run finishes cleanly with 0 successes and >0 failures —
  `pump()` aborts with `FatalTransportError` and writes 0 errors so a fixed re-run retries them
  (`fail_fast=0` or `retry_errors=True` disables it).
- **Exact resume & healing:** inspect unresolved failures with `read_errors(out_dir)` (readers
  take the output directory path/URI, not the sink object, and work for both `ParquetSink` and
  `JsonlSink`), fix the cause, and re-run with `retry_errors=True` (which skips scanning
  `__saturate/errors/`, skips durable successes, and runs both previously failed and
  never-attempted rows). New successes heal old errors: `read_output(out_dir)` returns successes
  only and `read_errors(out_dir)` omits healed IDs.

Check for unresolved errors before treating an output as complete (`pump()` returns normally
when only some rows fail):

```python
from saturate import existing_ids, read_errors

out_dir = "labeled/"  # output directory path or URI (not the Sink instance)
unresolved = stats.rows_failed + stats.rows_errored_prior
if unresolved:
    raise SystemExit(
        f"{unresolved} unresolved error(s); inspect read_errors({out_dir!r}) before retrying"
    )
# or reconcile against expected ids across runs:
missing = expected_ids - existing_ids(out_dir, retry_errors=True)
```

Everything on disk is specified in
[CONTRACT.md](https://github.com/davanstrien/saturate/blob/main/CONTRACT.md).

## Scaling: fan out to storage

K Jobs, one output directory, no coordinator. Give every Job the same input and its own rank —
for `Rows` sources (`dataset_rows`, `parquet_rows`, `bucket_rows`, `Rows.from_iterable`), pass
`shard=` **once on `pump()`**: it pushes `shard=` down automatically (and for `bucket_rows` and
eligible repo-loaded `dataset_rows`, also pushes the single-scan resume skip-set before
downloading bytes or decoding media):

```python
from saturate import ParquetSink, bucket_rows, pump

rows = bucket_rows("hf://buckets/org/scans/**/*.png", root="hf://buckets/org/scans")
# bucket_rows yields {"path": ..., "bytes": ...}; declare only what your parse() returns
sink = ParquetSink("hf://buckets/org/ocr-out/v1", schema={"path": str, "markdown": str})
stats = pump(
    rows,
    to_request,
    lambda row, body: {"path": row["path"], "markdown": body["choices"][0]["message"]["content"]},
    endpoint,
    sink,
    shard=(RANK, 4),
)
```

Because every shard shares the same declared `schema=`, the combined `part-*.parquet` files load
directly in `datasets.load_dataset()` or DuckDB with zero conversion step. See
[Scaling details](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#scaling-details).

## Hosted APIs and other routes

Works with HF Inference Providers, OpenAI, OpenRouter, or any OpenAI-compatible API — pass your
bearer token in `headers=`:

```python
import os

from saturate import Auto, ParquetSink, dataset_rows, pump

MODEL = "google/gemma-4-26B-A4B-it"
rows = dataset_rows("databricks/databricks-dolly-15k", columns=["instruction"], limit=100)
sink = ParquetSink("out/", schema=rows.schema_with({"response": str}))

stats = pump(
    rows,
    to_request=lambda row: {
        "model": MODEL,
        "messages": [{"role": "user", "content": row["instruction"]}],
        "max_tokens": 128,
    },
    parse=lambda row, body: {
        **row,
        "response": body["choices"][0]["message"]["content"],
    },
    endpoint="https://router.huggingface.co/v1",
    output=sink,
    headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"},
    window=Auto(initial=16, max_limit=64),
)
```

Embeddings, reranking, binary TTS audio (`ResponseParser` + `response="bytes"`), and multipart
uploads (`make_multipart_request`) use the exact same `pump()` loop:

```python
from pathlib import Path

import pyarrow as pa

from saturate import ParquetSink, make_multipart_request, pump

# Embeddings: mix Python primitives and PyArrow types in the dict shorthand
embed_sink = ParquetSink("out/embeddings", schema={"embeddings": pa.list_(pa.list_(pa.float32()))})
pump(
    batches,
    to_request=lambda b: {"model": "Qwen/Qwen3-Embedding-0.6B", "input": b["texts"]},
    parse=lambda body: {"embeddings": [item["embedding"] for item in body["data"]]},
    endpoint=endpoint,
    output=embed_sink,
    route="/embeddings",
)


# Multipart upload from local files: pass Path(row["path"]), NOT a raw str!
# Local Path entries are opened/closed deterministically per attempt and replayable across retries.
def to_audio_request(row: dict):
    p = Path(row["path"])
    return make_multipart_request(
        "/audio/transcriptions",
        data={"model": "openai/whisper-large-v3-turbo"},
        files={"file": (p.name, p, "audio/flac")},
    )
```

## Pure inference core and composable layer

Importing the core (`AdaptiveClient`, `Auto`, `Fixed`, `AdaptiveLimiter`, `through`, `drain`,
`pump`, `JsonlSink`, `FileSink`) never imports `pyarrow`, `fsspec`, or `datasets`.

### Drop-in adaptive concurrency (`AdaptiveLimiter`)

```python
from saturate import AdaptiveLimiter, Attempt, Auto

async with AdaptiveLimiter(window=Auto()) as limiter:  # drop-in for asyncio.Semaphore
    async with limiter.slot():
        result = await your_send(payload)
    limiter.observe(Attempt(ok=True, tokens=n, latency_s=took))
```

### Direct async streaming (`through` + `drain`)

```python
from saturate import AdaptiveClient, Auto, drain, skip_done, stream, through

pending = skip_done(stream(raw_rows), sink)
async with AdaptiveClient(endpoint, window=Auto()) as client:
    async with through(client, pending, to_request, parse) as results:
        stats = await drain(results, sink, fail_fast=32)
```

Or skip sinks altogether and consume `through()` directly:

```python
async with AdaptiveClient(endpoint, window=Auto()) as client:
    async with through(client, stream(raw_rows), to_request, parse) as results:
        async for done in results:
            if done.error is None:
                my_database.insert(done.id, done.out)
```

## Why saturate

Writing the 15 lines of task glue (`to_request` and `parse`) for OCR, classification, extraction,
embeddings, or transcription is easy. `saturate` owns the parts that break at 10k–1M rows:
self-tuning concurrency, circuit-breaker outage recovery, bounded memory (`backlog=`), exact
crash-safe resume, and durable error tracking (full comparisons with receipts in
[docs/why.md](https://github.com/davanstrien/saturate/blob/main/docs/why.md)).

**Measured on live runs** ([bench/](https://github.com/davanstrien/saturate/blob/main/bench/README.md)
and [bench/RESULTS.md](https://github.com/davanstrien/saturate/blob/main/bench/RESULTS.md)):

- **Auto vs best fixed window:** across 14 engine/workload cells on HF Jobs (vLLM, SGLang,
  llama.cpp, TEI), `Auto` reached **83–100% (97% median)** of the best `Fixed` window's rows/s
  with zero tuning ([bench/results](https://github.com/davanstrien/saturate/tree/main/bench/results)).
- **Crash recovery:** across four cross-job kill/resume runs — including an unplanned platform
  SIGTERM at **4,450 / 5,000** OCR pages — identical relaunches processed only the remaining
  rows with **0 duplicates**.
- **Coordinator-free fan-out:** 4 independent GPU Jobs writing to one output directory produced
  **4,000 / 4,000** unique rows with **0 duplicates**.

**Not for:** agent loops or multi-turn rollouts (one request per row), DAG authoring, or pacing
to a hosted API's published rate-limit headers (it backs off on saturation-shaped 429s, timeouts,
and 5xx, and honors `Retry-After`, but does not schedule against a published quota).

## More

- [docs/guide.md](https://github.com/davanstrien/saturate/blob/main/docs/guide.md) — operational guide: tuning, custom sinks, `parquet_rows`, `JsonlSink`, `Path` multipart, `Engine`, `order=`, compile cache
- [CONTRACT.md](https://github.com/davanstrien/saturate/blob/main/CONTRACT.md) — on-disk output format, sink protocols, and stdout JSON schema
- [docs/pipeline.md](https://github.com/davanstrien/saturate/blob/main/docs/pipeline.md) — how a row moves through `through()` and `drain()`
- [docs/batch-classification.md](https://github.com/davanstrien/saturate/blob/main/docs/batch-classification.md) — walkthrough: sample, resume, and retry failed rows (local or HF Jobs)
- [docs/design.md](https://github.com/davanstrien/saturate/blob/main/docs/design.md) — architecture and `Auto` controller
- [docs/why.md](https://github.com/davanstrien/saturate/blob/main/docs/why.md) — "why not just use X", with receipts
- [docs/decisions.md](https://github.com/davanstrien/saturate/blob/main/docs/decisions.md) — design decision log
- [examples/](https://github.com/davanstrien/saturate/tree/main/examples) — `quickstart.py`, `classify.py`, `custom_sink.py`
- [bench/RESULTS.md](https://github.com/davanstrien/saturate/blob/main/bench/RESULTS.md) and [bench/README.md](https://github.com/davanstrien/saturate/blob/main/bench/README.md) — benchmark receipts
