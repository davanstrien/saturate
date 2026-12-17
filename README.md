# saturate

**Data → model → nicer data.** A Python library for fast, crash-safe batch inference
against any OpenAI-compatible endpoint. `saturate` automatically adjusts how many requests
to send in parallel to get as much throughput as your endpoint can sustain.

Run every row of a dataset or every file in a bucket through a model. What comes out is a
Parquet dataset you can publish, not a pile of responses.

<picture>
  <source media="(prefers-reduced-motion: no-preference)" srcset="./docs/assets/saturate.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="./docs/assets/saturate-static.svg">
  <img src="https://raw.githubusercontent.com/davanstrien/saturate/main/docs/assets/saturate-static.svg"
       alt="saturate cuts the parallel request limit from 5 to 3 when the OCR endpoint is busy. After an interruption it skips 4,450 saved pages and adds the remaining 550 to Parquet without duplicates.">
</picture>

Each blue lane represents one request slot. If three parallel requests deliver the same
throughput as five, `saturate` prefers three.

On the [real OCR rerun](https://github.com/davanstrien/saturate/blob/v0.3.7/spikes/RESULTS.md#L222-L226),
saturate settled on a limit of 58 parallel requests and processed just the remaining 550 pages.

Use the same pattern to
[classify reviews](https://github.com/davanstrien/saturate/blob/main/docs/batch-classification.md),
[embed text or transcribe audio](#other-routes).

Point `pump()` at a server you run (vLLM, SGLang, llama.cpp, TEI), an Inference Endpoint
or a hosted API. You write two functions: `to_request` turns a row into a request and
`parse` turns the response into output columns. `saturate` retries transient failures and
writes results as it goes.

```bash
uv pip install 'saturate[hf]'   # or: pip install 'saturate[hf]'
```

The `[hf]` extra adds `huggingface_hub` and `datasets`, for `hf://` outputs and `dataset_rows`.
Plain `saturate` works with your own iterables and local output.

Jump to: [Quickstart](#quickstart-one-model-one-job-one-dataset) ·
[Batch classification](https://github.com/davanstrien/saturate/blob/main/docs/batch-classification.md) ·
[Hosted APIs (no GPU)](#hosted-apis) ·
[What you get](#what-you-get) · [Scaling](#scaling-fan-out-to-storage) ·
[Other routes](#other-routes) · [Composable layer](#the-composable-layer-for-building-on-top)

> **Experimental.** The API and behaviour can change in any 0.x release, often with no
> deprecation period. Pin an exact version (`saturate==0.3.7`) if you rely on how it behaves
> now, and read
> [CHANGELOG.md](https://github.com/davanstrien/saturate/blob/main/CHANGELOG.md) before you
> upgrade. See [Status](#status).

## Quickstart: one model, one Job, one dataset

The most common shape — boot the model and pump a dataset through it, all in one process
(e.g. a single GPU Job on HF Jobs):

```python
import sys

from saturate import Engine, dataset_rows, pump

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

rows = dataset_rows("databricks/databricks-dolly-15k", columns=["instruction"], limit=100)

with Engine(MODEL, engine="vllm") as endpoint:  # needs a GPU and `vllm` on PATH
    stats = pump(
        rows,  # any iterable of dicts — streams, never materializes
        to_request=lambda row: {  # row -> OpenAI-style request body
            "model": MODEL,
            "messages": [{"role": "user", "content": row["instruction"]}],
            "max_tokens": 150,
        },
        parse=lambda row, body: {  # response JSON -> your output columns
            "instruction": row["instruction"],
            "response": body["choices"][0]["message"]["content"],
        },
        endpoint=endpoint,
        output="out",  # a local dir, hf://datasets/you/repo/data, or hf://buckets/...
    )
print(stats.rows_processed, stats.tokens_per_sec, file=sys.stderr)
```

`pump()` is a plain blocking call. Already have a server running — or want to try it with no GPU
against a hosted API (HF Inference Providers, OpenAI, …)? Skip `Engine` and pass its URL directly
(`endpoint="http://localhost:8000/v1"` or see [Hosted APIs](#hosted-apis)).

The runnable version is
[examples/quickstart.py](https://github.com/davanstrien/saturate/blob/main/examples/quickstart.py)
— a self-contained uv script (PEP 723) that works the same on your machine and on HF Jobs:

```bash
hf jobs uv run --image vllm/vllm-openai:v0.30.0 --flavor a10g-small \
    --secrets HF_TOKEN examples/quickstart.py
```

What a run prints (a 20-page OCR smoke run on HF Jobs, LightOnOCR-2-1B on an A10G):

```
[pump] engine: vllm serve lightonai/LightOnOCR-2-1B --port 8000 --max-model-len 8192 …
[pump] engine ready (health x3 + trial 200)
[pump] done: 20 ok, 0 failed, 0.54 rows/s, 1507.9 tok/s, final window 32
```

The *window* is the limit on requests in flight. At the end of a run saturate can also print
an *advisor* line when it measured that something other than the model limited throughput —
slow input, slow request preparation, slow sink writes, a server cap, or responses truncated
at `max_tokens` — with what to change.

Output is append-only parquet, read back with `read_output` (or `load_dataset`, given a
`schema=`); a failed row is a durable *error row*, not a gap (see [What you get](#what-you-get)).
Re-running the same command skips the rows already done; `retry_errors=True` retries the
failed ones. An id names the input row, not the prompt or model: to re-run with a new prompt
or model, write to a new output.

For complete recipes, see the `-saturate` scripts in
[uv-scripts/ocr](https://huggingface.co/datasets/uv-scripts/ocr) (for example
`lighton-ocr2-saturate.py`), which run saturate on HF Jobs end to end.

Notes on what you didn't have to do:

- **No concurrency number.** The window tunes itself to the endpoint (see
  [Tuning the window](#tuning-the-window)). Cap it for image workloads, because in-flight
  images live in RAM: `window=Auto(max_limit=48)`.
- **`kill -9` it, re-run the same command.** Resume skips the ids already written; rows that were
  not yet written run again, and no row is duplicated. This holds across separate Jobs.
- **No id column.** A plain dict row's default id is a stable hash of its content, so
  identical rows dedupe (`dataset_rows` uses the row's position instead); or bring your own
  (see [Ids](#ids-yours-or-a-content-hash)).
- **Buckets or dataset repos.** Both work as `output=`. Use a bucket while several Jobs
  write at once (a dataset repo makes every flush a commit), and a dataset repo for a
  single writer or the final publish.

## Why not just…

- **a semaphore loop?** You pick the number, a crash loses the work, and failed rows leave gaps.
  saturate picks the number, resumes exactly, and records each failure as an error row.
- **vLLM's offline `LLM.generate`?** That is one engine library inside one process. saturate
  talks HTTP to any OpenAI-compatible server, including one that is shared or already running,
  and resumes across separate Jobs.
- **a provider's Batch API?** Their models, their queue, results within a day. This is your
  endpoint, now.
- **datatrove?** It orchestrates pipelines. saturate is the inference step; it can sit inside a
  datatrove stage.

Not for: agent loops or multi-turn rollouts (one request per row), DAG authoring, or pacing to a
hosted API's published rate limit — it backs off on 429s and errors, but it does not schedule
requests against a quota. It records measured tokens and latency and leaves dollars to you.
Scaling is shards writing to storage, not a live cluster. `pump()` is deliberately the highest
level here: task-shaped wrappers ("OCR this dataset with model X") belong a layer up, in recipe
scripts built out of `pump()`.

## What you get

What lands on disk (real rows from a live run):

```
out/
├── part-1785318644693-000000-5b670c82.parquet   # append-only parts
└── __saturate/                                  # saturate's own files; loaders skip them
    ├── manifest/ids-part-…parquet               # [id, error] sidecar per part
    ├── completions/shard-0.done                 # marker when a shard finishes
    ├── completions/stats-0.json                 # the shard's exact run summary (Stats)
    └── telemetry/telemetry-shard0-….jsonl       # per-tick controller records
```

`read_output("out")` gives the successful rows, one per id; ids that only failed are left out.
With a declared `schema=`, every part has the same columns and `load_dataset("out")` and
`pq.read_table("out")` load the output too. They read the parts raw: error rows included,
and a row that failed and later succeeded appears twice. Without `schema=`, a column can first
appear in a later part, and those loaders fail or drop it (see CONTRACT.md). saturate writes no
dataset card; the Hub finds the parts.

```python
# a success row and an error row from one live run (its parse() kept token counts and the category):
{
    "id": "c5c71ae175e872ab",
    "error": None,
    "instruction": "Why mobile is bad for human",
    "response": "As an AI language model, I do not have personal opinions or …",
    "prompt_tokens": 35,
    "completion_tokens": 150,
    "category": "brainstorming",
}
{
    "id": "2d5c520f7b45877e",
    "error": "http 409: …",
    "instruction": None,
    "response": None,
    "prompt_tokens": None,
    "completion_tokens": None,
    "category": None,
}
```

A failed row is a durable *error row*, never a gap — re-running the same command skips
the done ids exactly, and `retry_errors=True` retries the errored ones. When a retry
succeeds, the output holds both records for that id and readers let the success win
(we call that **healing**).

Because `pump()` records failures and returns normally, a zero exit does not mean every
row succeeded. Before treating an output as complete, check for unresolved error rows:

```python
unresolved = stats.rows_failed + stats.rows_errored_prior
if unresolved:
    raise SystemExit(f"{unresolved} unresolved error(s); inspect the error column before retrying")
# or reconcile against expected ids across runs:
missing = expected_ids - existing_ids(output, retry_errors=True)
```

## Tuning the window

The in-flight window tunes itself. It backs off when the server shows pressure (errors,
timeouts, a growing queue). Otherwise it tries a wider or narrower window: it keeps a wider
one when delivered throughput improves, and a narrower one when throughput holds
([docs/design.md](https://github.com/davanstrien/saturate/blob/main/docs/design.md), "The
controller"). When the engine's metrics gauges are reachable (vLLM, SGLang, llama.cpp,
TensorRT-LLM), they sharpen the decisions. Against TEI and opaque endpoints (a
hosted API, a proxy that drops `/metrics`), it works from errors, timeouts and delivered
throughput alone. It grows only after the first completion arrives, and it freezes (and tells
you) when your *source* is the bottleneck rather than the server.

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

With a shared hosted API: after sustained 5xx the circuit breaker pauses the run and probes
the real route about once a second (a one-token request) for up to `max_open_s`; those probes
may count toward a requests-per-minute quota.

### Ids: yours, or a content hash

Pass `(id, row)` tuples, or `id_key="my_column"`, or an `id_fn=` callable. Default for a plain
dict row: a stable content-hash of the row — identical input rows then dedupe for free
(`dataset_rows` defaults to the row's position; see below). Raw bytes (an audio or image file
as read, at any depth) hash by content, so identical rows with identical bytes are one row;
the same bytes at a different place in the row make a different id. A decoded object (PIL
image, array) needs one of the id options above, or load the column undecoded (`datasets`
`decode=False`).

### Choosing the output path

Parts stream incrementally to `hf://datasets/…` and `hf://buckets/…` alike (each flush lands part
and manifest together — one batch upload on buckets, one commit on dataset repos). Dataset repos
are git-backed, so several shards flushing concurrently means commit contention, while buckets are
object storage with no commit path. Rule of thumb: buckets while a multi-shard or high-throughput
run is hot, dataset repos for single-writer runs and as the final publish target.

## About `Engine` (an optional helper)

You never need `Engine`. Any server that speaks the OpenAI HTTP API — vLLM, SGLang,
llama.cpp, TGI, TEI, something a colleague runs — can be launched however you like and
passed as `endpoint=` its URL. `Engine` is a convenience for the common case where the
model server and the pump share one process/Job: it boots the server in its own process
group, health-gates it, and kills it on exit. SGLang starts with the first Python that has
sglang (this one, else a `python3` on PATH), so a script run with `uv run` on the SGLang image
needs no `cmd=`.
Health checks lie during warm-up, so readiness also sends a trial request — but the default
acceptance is **alive-only**: any response below 500, including 404, counts, because it
proves the API path parses requests. To gate readiness on your actual workload, pass
`ready_route=`/`ready_payload=` (or `ready_method="GET"` for a GET route such as `/models`)
and `ready_accept=lambda r: r.status_code == 200`. For servers whose health endpoint is not
`/health` (such as `/healthz` or `/livez`), pass `health_route=`. On HF Jobs, see
[Lab: compile cache in a Bucket](#lab-keep-the-engines-compile-cache-in-a-bucket) to reuse
vLLM/SGLang startup caches across runs.

## The composable layer (for building on top)

`pump()` is a composition of four small stages. The middle one, `through()`, is **a stream of
completed results**; parquet is just the default place that stream lands.

```python
from datasets import load_dataset

from saturate import AdaptiveClient, Auto, drain, read_output, skip_done, stream, through

rows = stream(load_dataset("...", split="train", streaming=True))  # (id, row) pairs, lazy
rows = skip_done(rows, sink)  # exact resume filter

async with AdaptiveClient(endpoint, window=Auto()) as client:
    async with through(client, rows, to_request, parse) as results:  # finished rows, adaptive
        stats = await drain(results, sink)  # parquet + manifest (pump() adds markers)

# chaining is just more piping — e.g. OCR then judge:
#   pages -> through(ocr_client, ...) -> drain(stage1_out)
#   read_output(stage1_out) -> through(judge_client, ...) -> drain(stage2_out)
# read_output() reads a saturate output dir back as an (id, row) source, applying the
# healing reader rule (the error-IS-NULL record wins) — so stage 2 sees clean rows.
for row_id, row in read_output(stage1_out):  # yields (id, row) tuples, not bare rows
    print(row_id, row["text"])
```

Two rules keep this honest:

1. **Persistence is the composition boundary.** Each `drain()` gives you crash-safety and
   resume for that stage. You *can* chain `through()` calls in memory; a crash then re-pays
   both stages. Pipe through storage when the work is expensive.
2. **This is itertools, not a pipeline framework.** No scheduler, no DAG, no `.compute()`.
   If you want orchestration, datatrove and friends sit naturally on top.

### Bring your own IO — resumably

Resume isn't tied to parquet; it's a tiny contract any sink can satisfy: *an id in
`existing_ids()` means its record is durable; an id absent means re-processing it is safe.*
Two sinks ship with that contract:

- **`ParquetSink`** (what `output="..."` gives you) — the full storage contract: exact
  resume, durable error rows, healing.
- **`FileSink(outdir, ext=".md", key="markdown")`** — one file per row, named by id. The
  filesystem is the manifest, overwrites are idempotent, so OCR→markdown files or
  audio→transcripts get exact resume too. (Failed rows leave no file, so they simply retry
  next run — there's no error record. That's the trade.) A row FileSink cannot write (an id
  that is not a safe filename, or no `key` value) counts as failed and is logged; when the
  first 32 rows all fail that way, the run stops: check `key=`.

```python
from saturate import FileSink

stats = pump(
    pages, to_request, parse, endpoint, output=FileSink("ocr-out/", ext=".md", key="markdown")
)
```

Or skip sinks entirely and consume the stream yourself — no resume, full freedom:

```python
async with through(client, rows, to_request, parse) as results:
    async for done in results:
        my_database.insert(done.id, done.out)
```

Embedding just the adaptive part in your own stack (your IO, your loop, your transport —
the seam a framework like datatrove would use):

```python
from saturate import AdaptiveLimiter, Attempt, Auto

async with AdaptiveLimiter(window=Auto()) as limiter:  # a drop-in for your fixed semaphore
    async with limiter.slot():
        result = await your_send(payload)  # your client, unchanged
    limiter.observe(Attempt(ok=True, tokens=n, latency_s=took))
```

Report every attempt as it ends, retries included (`retry=True`), and set `pressure=True` on a
row's first 429/timeout only: the controller cuts on the share of rows under pressure.

## Scaling: fan out to storage

K Jobs, one output directory, no coordinator. Give every Job the same input and its own rank:

```python
stats = pump(rows, to_request, parse, endpoint, output, shard=(RANK, 4))
```

`shard=(rank, world)` selects the input: the Job processes only the rows whose id hashes to
its rank (`shard_of(id, world) == rank`). The shards are disjoint, and together
they cover the input once. The assignment depends on the id alone, so it does not change
with input order, with resume, or when the input grows.

Selecting in `pump()` happens after the source has produced each row. For images, audio or
large objects, shard the source too, with the same pair, so it skips the other shards' rows
before it fetches or decodes them:

```python
rows = bucket_rows("hf://buckets/org/scans/**/*.png", shard=(RANK, 4))  # fetches 1/4
rows = dataset_rows("org/pages", shard=(RANK, 4))  # decodes 1/4 (each Job still streams all)
stats = pump(rows, to_request, parse, endpoint, output, shard=(RANK, 4))
```

`pump()` then selects again, which keeps every row the source gave it. Use the same pair
on the source and on `pump()`: a source sharded for another rank leaves the Job nothing to
process. `dataset_rows` skips decoding only when it loads the repo itself; a `Dataset` you
pass in is iterated as it is. `limit=` in both sources counts the first N rows of the input
before sharding, so K shards with one limit cover those N rows between them.

To split the input yourself, split it by `shard_of` (or
`shard_select(rows, rank, world)`), so it agrees with `pump(shard=)`. If you split it any other
way (for example `datasets.distributed.split_dataset_by_node`, which splits by position), pass
no `shard` and give each Job its own output.

Each shard adapts to its own node independently and writes `__saturate/completions/shard-{rank}.done`
when finished (datatrove's marker convention — a coordinator can watch the directory).

This is the usual fan-out: each Job serves its own engine. If instead the shards share one
endpoint, each shard's `Auto` sees that endpoint's limits through a hosted API's 429s, or a
self-hosted engine's queue gauges from /metrics. If a shared engine shows neither (blind mode),
the shards cannot see each other's load, and each one grows its window to `max_limit`. Set
`window=Auto(max_limit=...)` to about the engine's request cap divided by the number of shards.

A check for any fan-out: the rows written across all shards must not be more than the
unique rows in the input. If they are, shards overlap.

### Ids that survive fan-out and resume

Resume and sharding both key on the id, so the sources make ids that name the data, not the
query:

- `dataset_rows` index ids are `{repo}[@{revision}]:{config}:{split}:{i:09d}`, for
  example `org/books:en:train:000000012`. Two configs or splits in one output do not share
  ids. The revision is in the id only when you pin one: a position names the same row only
  in one snapshot, so a new pin runs every row again.
- `bucket_rows` ids are the paths fsspec lists, without the scheme: `buckets/org/b/scans/p1.png`
  for `hf://buckets/org/b/scans/p1.png`, `bucket/key` for `s3://`, the absolute path for a
  local file. `vol1/*.png` and `vol2/*.png` do not share ids, and a wider glob keeps the ids a
  narrower one gave. Pass `root=` to drop a prefix: shorter ids, or ids that survive moving a
  local directory.

## Preparing input

Any iterable of dicts works as `rows`. For Hub datasets, `dataset_rows` streams by default: for
one sequential pass, `load_dataset(streaming=True)` reads at about local-SSD speed (see
hf.co/blog/streaming-datasets). For files in a bucket, `bucket_rows("hf://buckets/org/b/**/*.png")`.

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

Each tick of the telemetry names the bottleneck as `bound_by`: `engine`, `source`, `prep`,
`sink` (the output fell behind), or `loop` (`parse` or other work blocked the event loop).
Read it to find which side to scale before you change anything.

## Hosted APIs

Works with HF Inference Providers, OpenAI, OpenRouter, or any OpenAI-compatible API. Pass your
bearer token through `headers=` and set `signal_source="none"` to skip the startup engine probe
and `/metrics` scrapes (`signal_source="auto"` also stays quiet on a 404 from `/metrics`):

```python
import os

from saturate import Auto, dataset_rows, pump

MODEL = "meta-llama/Llama-3.2-3B-Instruct"

stats = pump(
    dataset_rows("databricks/databricks-dolly-15k", columns=["instruction"], limit=100),
    to_request=lambda row: {
        "model": MODEL,
        "messages": [{"role": "user", "content": row["instruction"]}],
        "max_tokens": 128,
    },
    parse=lambda row, body: {
        "instruction": row["instruction"],
        "response": body["choices"][0]["message"]["content"],
    },
    endpoint="https://router.huggingface.co/v1",
    output="out",
    headers={"Authorization": f"Bearer {os.environ['HF_TOKEN']}"},
    window=Auto(initial=16, max_limit=64),
    signal_source="none",
)
print(stats.rows_per_sec, stats.finish_reasons)
```

## Other routes

`route=` sets the path; everything else stays the same. `to_request` returns a dict (sent as
JSON) or a `Request`.

Embeddings — a "row" can be a pre-grouped batch:

```python
stats = pump(
    batches,
    to_request=lambda b: {"model": "m", "input": b["texts"]},
    parse=parse_embeddings,
    endpoint=endpoint,
    output=output,
    route="/embeddings",
)
```

Rerank and classify on vLLM are plain JSON too, but vLLM serves them at the server root, so
the endpoint has no `/v1`:

```python
stats = pump(
    pairs,
    to_request=lambda r: {"model": "m", "query": r["query"], "documents": r["docs"]},
    parse=lambda r, resp: {"scores": [d["relevance_score"] for d in resp["results"]]},
    endpoint="http://localhost:8000",  # no /v1
    output=output,
    route="/rerank",  # or "/classify"
)
```

Transcription (Whisper on vLLM) is a multipart upload. Build it with
`make_multipart_request`; the endpoint keeps `/v1`:

```python
from saturate import make_multipart_request


def to_request(row):
    return make_multipart_request(
        "/audio/transcriptions",
        data={"model": "openai/whisper-large-v3-turbo"},
        files={"file": ("clip.flac", row["audio"]["bytes"], "audio/flac")},
    )
```

A row that holds the raw audio bytes gets a content id by default, so identical clips dedupe:
load the column undecoded (`decode=False`). A multipart request whose files are bytes (or a
`BytesIO`) is retried like any other. One that holds an open file is sent once (the first send reads and
closes the file): a failure becomes an error row, and `retry_errors=True` retries it on the
next run.

## In a notebook or an async function

`pump()` runs its own asyncio event loop, so it cannot start where one is already running: a
Jupyter or Colab cell, or the inside of an `async def`. It raises a `RuntimeError` that says
so. Run it in a thread there:

```python
import asyncio

stats = await asyncio.to_thread(pump, rows, to_request, parse, endpoint, "out/")
```

Interrupting the cell does not stop a run started this way. The cell stays busy until the run
ends, then shows `CancelledError` in place of the stats. The run itself is not affected: it
writes its output and stats as usual. To stop a run, restart the kernel. Do not start a second run on the same output while the
first is still going: both would request the same rows.

With `nest_asyncio` applied, `asyncio.run` nests, and `pump()` runs in a cell as it is.

## Running under an agent

In agent mode (when `AI_AGENT`, `AGENT`, or a supported coding-agent env var such as
`CLAUDECODE`, `CODEX_SANDBOX`, `CODEX_CI`, `PI_CODING_AGENT`, `ANTIGRAVITY_AGENT`,
`GEMINI_CLI`, `OPENCODE_CLIENT`, or `CURSOR_AGENT` is set — see `saturate.AGENT_ENV_VARS`),
stdout carries exactly
one line: the run's stats as JSON. Everything for humans goes to stderr, unless you point a
logging handler at stdout. That includes the run-end advisor (for example "server ceiling:
running pinned at N with a standing queue for 80% of the run — relaunch with --max-num-seqs
2N") and a resume hint. For a Parquet output, a plain re-run skips error rows: inspect the
`error` column, fix the cause, then re-run with `retry_errors=True`.

## Logging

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

## The output contract

Everything on disk is specified in [CONTRACT.md](https://github.com/davanstrien/saturate/blob/main/CONTRACT.md): append-only parts, the
manifest sidecar, error rows (a failed row is a durable record, never a gap), the healing
reader rule, telemetry. Any process that can read parquet and glob a directory can consume
or resume saturate output without importing saturate.

## Lab: keep the engine's compile cache in a Bucket

Lab helpers: not part of the contract; may change or be removed in any release, without
deprecation.

`saturate.labs.compile_cache` keeps vLLM's or SGLang's start-up caches (compiled graphs,
Triton and FlashInfer kernels, autotune results) as one archive in a Bucket, so the next Job
on the same model, engine version and GPU can reuse them:

```python
from saturate.labs.compile_cache import compile_cache

with compile_cache(engine="vllm", model=MODEL) as cache:
    with Engine(MODEL, engine="vllm") as endpoint:
        cache.save()  # keep the boot's compiled kernels even if pump() fails later
        pump(...)
print(cache.report.to_json())  # what was restored, refused, new, saved; errors as text
```

The short form keeps the archive in `hf://buckets/<you>/compile-cache` (`<you>` from the
token) under `default_key(engine, model)`: the engine, the model, the GPUs and the engine
version installed. The long form names both, e.g. to add the image to the key (coarse on
purpose; the engine checks its own hashes):
`compile_cache("hf://buckets/<you>/jobs-cache", engine="vllm", key=default_key("vllm", MODEL, image=IMAGE))`.

It restores the archive before the engine starts (so it goes outside `Engine`; any server
works, and `cache.restore()` / `cache.save()` / `cache.close()` do the same without a with
block). It uploads a new archive only when a cache file is new or changed size; whether the
engine reuses a restored file is the engine's own decision. `skip={"deep_gemm"}` leaves a group of
folders out (groups: `compile`, `triton`, `flashinfer`, `deep_gemm`, and `jit` for SGLang).
The CUDA driver's PTX cache is not archived: restoring it gave no measured gain and it grew
the archive on every run. Archives measured 25–120 MB; the warm runs that saved found
nothing new or one changed file.
Each engine version gets its own archive; delete old ones by hand (`hf buckets rm`), which is
also how to start cold again. One writer per key at a time: the last save wins, with a
warning. A failed download or upload is logged and recorded, never raised, and an archive that
could not be read is never replaced. It needs `saturate[hf]` and a token that can write to the
bucket when saving. Pass `save=False` to restore read-only from an existing bucket with no
write token (for example a shared team or recipe cache). The archive holds code (`.py`, `.so`,
cubins) that the engine runs: only restore from a bucket you trust, and keep writable caches in
your own private bucket.

## Status

Experimental (see the note at the top). Every row has a live receipt — numbers plus
job/endpoint ids — in [spikes/RESULTS.md](https://github.com/davanstrien/saturate/blob/main/spikes/RESULTS.md) or [bench/](https://github.com/davanstrien/saturate/blob/main/bench/README.md):

| surface | live receipt |
|---|---|
| engines | vLLM, SGLang, llama.cpp boot templates + gauge scrapes; TEI: its concurrency limit, no gauges |
| compile cache (lab) | rtx-pro-6000, image cached, cold → warm server ready: Nemotron NVFP4 on vLLM 274 → 156 s (Jobs `6aff1176`, `6aff137c`), Unlimited-OCR-2 on SGLang 161 → 117 s with identical output (`6aff1182`, `6aff137f`; repeat `6aff2212`: 118 s); LightOnOCR-3 on vLLM via `Engine`, a10g-small, 221 → 122 s (`6aff2219`, `6aff23ad`); Qwen3.6-35B-A3B-FP8 on vLLM, h200, 449 → 150 s (`6aff25da`, `6aff27f8`); warm repeats without the PTX cache (as shipped): Nemotron 156 s (`6aff220e`), Unlimited-OCR-2 117 s (`6aff2215`); short form `compile_cache(engine="vllm", model=...)`, no `version=`, Qwen3-0.6B on a10g-small, 99 → 49 s (`6aff56c2`, `6aff58f7`); restore 1–3 s |
| serving arrangements | in-process `Engine` · exposed-Job proxy · laptop→Job · Inference Endpoints **including scale-to-zero cold start** (retry ladder + breaker ride the managed-wake 503s; 100/100 after one healing re-run) |
| routes | `/chat/completions` · `/completions` · `/embeddings` (micro-batch rows) · `/audio/transcriptions` (multipart) · `/rerank` · `/classify` (Whisper, a reranker and a classifier on vLLM: every row ok, [bench/results/routes-*](https://github.com/davanstrien/saturate/tree/main/bench/results)) |
| adaptivity | window self-ranged 8→376 with zero config; 1.2× the delivered tok/s of a hand-tuned fixed-64 bare-httpx client, same 10k rows (it discovered 272 was better than 64) |
| resume | cross-job kill/resume ×4, one an unplanned platform SIGTERM at 4,450/5,000; 0 duplicates at 22k pages across 4 concurrent writers |
| fan-out | 4 Jobs → one output dir, 4,000/4,000/0 dupes, per-shard equilibria, no coordinator |
| sinks | `hf://datasets`, `hf://buckets` (both directions), local, `FileSink` |
| defaults | Auto against the best Fixed window, 14 engine/workload cells on HF Jobs: Auto got 83–100% of its rows/s, 97% median ([bench/results](https://github.com/davanstrien/saturate/tree/main/bench/results)) |
| real-engine checks | complete, 2048 in flight, kill+resume, engine restart: all pass on vLLM and SGLang ([bench/live_checks.py](https://github.com/davanstrien/saturate/blob/main/bench/live_checks.py)) |

Not yet tested / known bounds: hosted-API **rate-limit pacing** (deliberately deferred —
discovering a published quota by backoff is the wrong tool),
**binary response routes** (TTS worked via the documented bring-your-own-transport seam,
not the built-in one), the controller's **queue thresholds** (see docs/design.md; they need more workload traces), and resume id-sets beyond ~10M rows in memory.

Known issue, exit after a stream stopped early: on Python 3.12 with pyarrow 26, a process that
exits soon after a Hub Parquet stream stopped before its end (`dataset_rows(limit=)`) can abort with
`Fatal Python error: PyGILState_Release`, or hang until its Job times out
([datasets#8793](https://github.com/huggingface/datasets/issues/8793),
[arrow#54536](https://github.com/apache/arrow/issues/54536)). A Job can show as failed after `pump`
has returned, so check for the completion marker; a re-run is always safe. To avoid it, make
`sys.stdout.flush()` and `os._exit(0)` the last statements of the success path, after your own
uploads and log finalisers. `os._exit` skips `finally` blocks, `atexit` handlers and buffered file
writes, so never call it in a `finally` or `except` path: exit code 0 would hide a failed run.

## More

- [docs/batch-classification.md](https://github.com/davanstrien/saturate/blob/main/docs/batch-classification.md) — walkthrough: try a sample, extend it and retry failed rows (local or HF Jobs)
- [docs/design.md](https://github.com/davanstrien/saturate/blob/main/docs/design.md) — the architecture
- [docs/pipeline.md](https://github.com/davanstrien/saturate/blob/main/docs/pipeline.md) — how a row moves through `through()` and `drain()`
- [docs/why.md](https://github.com/davanstrien/saturate/blob/main/docs/why.md) — "why not just use X", with receipts
- [CONTRACT.md](https://github.com/davanstrien/saturate/blob/main/CONTRACT.md) — the storage protocol
- [spikes/RESULTS.md](https://github.com/davanstrien/saturate/blob/main/spikes/RESULTS.md) and [bench/README.md](https://github.com/davanstrien/saturate/blob/main/bench/README.md) — benchmark numbers with job ids
- [docs/history/decisions.md](https://github.com/davanstrien/saturate/blob/main/docs/history/decisions.md) — the decision log
