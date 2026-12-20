# saturate

**Data → model → nicer data.** Crash-safe, self-tuning batch inference for any
OpenAI-compatible endpoint — for your own scripts or bulk jobs run by a coding agent.
Writes resumable Parquet you can publish.

<picture>
  <source media="(prefers-reduced-motion: no-preference)" srcset="./docs/assets/saturate.svg">
  <source media="(prefers-reduced-motion: reduce)" srcset="./docs/assets/saturate-static.svg">
  <img src="https://raw.githubusercontent.com/davanstrien/saturate/main/docs/assets/saturate-static.svg"
       alt="saturate cuts the parallel request limit from 5 to 3 when the OCR endpoint is busy. After an interruption it skips 4,450 saved pages and adds the remaining 550 to Parquet without duplicates.">
</picture>

Each blue lane is one request slot — if three deliver the same throughput as five, `saturate`
prefers three. On the
[real OCR rerun](https://github.com/davanstrien/saturate/blob/v0.3.7/spikes/RESULTS.md#L222-L226),
it settled at 58 slots and processed only the remaining 550 pages. Works the same for
[classification](https://github.com/davanstrien/saturate/blob/main/docs/batch-classification.md),
[embeddings, and transcription](#other-routes).

```bash
uv pip install saturate        # or: pip install saturate
uv pip install 'saturate[hf]'  # adds huggingface_hub + datasets for hf:// outputs and dataset_rows
```

> **Experimental (0.x).** APIs can change without deprecation — pin `saturate==0.4.1` and read
> [CHANGELOG.md](https://github.com/davanstrien/saturate/blob/main/CHANGELOG.md) before upgrading.

Jump to: [Quickstart](#quickstart) · [Why saturate](#why-saturate) ·
[Built for coding agents](#built-for-coding-agents) · [What you get](#what-you-get) ·
[Scaling](#scaling-fan-out-to-storage) · [Composable layer](#the-composable-layer) ·
[Guide](https://github.com/davanstrien/saturate/blob/main/docs/guide.md)

## Quickstart

Point `pump()` at any OpenAI-compatible server — vLLM, SGLang, llama.cpp, Ollama, an Inference
Endpoint, or a hosted API — and give it two functions (`to_request` and `parse`):

```python
import json

from saturate import pump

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


stats = pump(
    load_tickets("tickets.jsonl"),  # any iterable of dicts — streams lazily
    to_request,
    parse,
    endpoint="http://localhost:8000/v1",  # vLLM, SGLang, llama.cpp, Ollama, …
    output="labeled/",  # local dir, hf://datasets/..., or hf://buckets/...
)
```

Against a hosted API with no GPU (HF Inference Providers, OpenAI, OpenRouter), pass its URL
and bearer token — see [Hosted APIs](#hosted-apis). For a zero-setup runnable sample against
any running server, try
[examples/classify.py](https://github.com/davanstrien/saturate/blob/main/examples/classify.py)
(`uv run examples/classify.py --endpoint http://localhost:8000/v1 --limit 2`).

**On Hugging Face (or no server running)?** Swap in `dataset_rows` and an `hf://` output, and
let `Engine` boot and health-gate vLLM, SGLang, or llama.cpp in the same Job (e.g. a single GPU
Job on HF Jobs):

```python
from saturate import Engine, dataset_rows, pump

rows = dataset_rows("you/tickets", columns=["text"])  # streams from the Hub

with Engine(MODEL, engine="vllm") as endpoint:  # needs a GPU and `vllm` on PATH
    stats = pump(
        rows,
        to_request,
        parse,
        endpoint,
        output="hf://datasets/you/tickets-labeled/data",  # or hf://buckets/...
    )
```

For a self-contained PEP 723 `uv` script that runs locally or on HF Jobs, see
[examples/quickstart.py](https://github.com/davanstrien/saturate/blob/main/examples/quickstart.py):

```bash
hf jobs uv run --image vllm/vllm-openai:v0.30.0 --flavor a10g-small \
    --secrets HF_TOKEN examples/quickstart.py
```

What a run prints (example from a 20-page LightOnOCR-2-1B smoke run on an A10G):

```
[pump] engine: vllm serve lightonai/LightOnOCR-2-1B --port 8000 --max-model-len 8192 …
[pump] engine ready (health x3 + trial 200)
[pump] done: 20 ok, 0 failed, 0.54 rows/s, 1507.9 tok/s, final window 32
```

At the end of a run, `saturate` also prints an *advisor* line when it measured that something
other than the model limited throughput — slow input, slow request preparation, slow sink
writes, a server cap, or responses truncated at `max_tokens` — with what to change. For full
end-to-end recipes on HF Jobs, see the `-saturate` scripts in
[uv-scripts/ocr](https://huggingface.co/datasets/uv-scripts/ocr) and the
[batch classification walkthrough](https://github.com/davanstrien/saturate/blob/main/docs/batch-classification.md).

What you didn't have to do:

- **Pick a concurrency number.** The window tunes itself to the endpoint
  ([tuning guide](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#tuning-the-window)).
  Cap it for image workloads, because in-flight images live in RAM: `window=Auto(max_limit=48)`.
- **Write checkpointing.** `kill -9` it and re-run the same command: completed ids are skipped
  with zero duplicates, even across separate Jobs. An id names the input row, not the prompt
  or model — write to a new output when changing prompt or model.
- **Add an id column.** Plain dict rows default to a stable content-hash (identical rows dedupe
  automatically; `dataset_rows` uses row position). Or pass `id_key=` / `id_fn=`
  ([ids guide](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#ids-and-output-paths)).
- **Wire up Hub uploads.** Local paths, `hf://buckets/…`, and `hf://datasets/…` all work as
  `output=`. Use a bucket when multiple Jobs write concurrently; use a dataset repo for a single
  writer or final publish.

## Why saturate

Writing the 15 lines of task glue (`to_request` and `parse`) for OCR, classification,
extraction, embeddings, or transcription is easy — especially with a coding agent. `saturate`
owns the parts that break at 10k–1M rows, so every task script stays short and safe to re-run
(full comparisons in [docs/why.md](https://github.com/davanstrien/saturate/blob/main/docs/why.md)).

**Why not just…**

- **a semaphore loop?** You pick the number, a crash loses the work, and failed rows leave gaps.
  `saturate` picks the number, resumes exactly, and records each failure durably in
  `__saturate/errors/`.
- **vLLM's offline `LLM.generate`?** That is one engine library inside one process. `saturate`
  talks HTTP to any OpenAI-compatible server, including one that is shared or already running,
  and resumes across separate Jobs.
- **a provider's Batch API?** Their models, their queue, results within a day. This is your
  endpoint, now.
- **datatrove?** It orchestrates pipelines. `saturate` is the inference step; it can sit inside a
  datatrove stage.

**Measured on live runs** (numbers and job ids in
[bench/](https://github.com/davanstrien/saturate/blob/main/bench/README.md) and
[bench/RESULTS.md](https://github.com/davanstrien/saturate/blob/main/bench/RESULTS.md)):

- **Auto vs best fixed window:** across 14 engine/workload cells on HF Jobs (vLLM, SGLang,
  llama.cpp, TEI), `Auto` reached **83–100% (97% median)** of the best `Fixed` window's rows/s
  with zero tuning ([bench/results](https://github.com/davanstrien/saturate/tree/main/bench/results)).
- **Crash recovery:** across four cross-job kill/resume runs — including an unplanned platform
  SIGTERM at **4,450 / 5,000** OCR pages — identical relaunches processed only the remaining
  rows with **0 duplicates**.
- **Coordinator-free fan-out:** 4 independent GPU Jobs writing to one output directory produced
  **4,000 / 4,000** unique rows with **0 duplicates** and per-shard settled windows (80/80/72/32).

**Not for:** agent loops or multi-turn rollouts (one request per row), DAG authoring, or pacing
to a hosted API's published rate limit — it backs off on saturation-shaped 429s, timeouts, and
5xx, but does not schedule requests against a quota. It records measured tokens and latency and
leaves dollars to you. Scaling is shards writing to storage, not a live cluster. `pump()` is
deliberately the highest level here: task-shaped wrappers ("OCR this dataset with model X")
belong in recipe scripts built out of `pump()`.

## Built for coding agents

A coding agent can use the same `pump()` pattern across any bulk inference task and read
structured diagnostics after each run to catch bottlenecks, truncation, and failures before
scaling up.

When `AI_AGENT`, `AGENT`, or a supported coding-agent env var (`CLAUDECODE`, `CODEX_SANDBOX`,
`CODEX_CI`, `PI_CODING_AGENT`, `ANTIGRAVITY_AGENT`, `GEMINI_CLI`, `OPENCODE_CLIENT`,
`CURSOR_AGENT` — see `saturate.AGENT_ENV_VARS`) is set, stdout carries **one line of `Stats`
JSON** and all human logs and hints go to stderr (unless you attach a logging handler to
stdout). That JSON reports what actually limited or degraded the run:

- **Bottleneck diagnosis (`bound_by` + `hints`):** flags `PREP-BOUND` (with measured ms/row →
  `prepare_workers=4` or `prepare_ahead`), `SOURCE-BOUND`, `SINK-BOUND` (raise `flush_every`
  or write to a bucket instead of a dataset repo), `LOOP-BOUND`, or `server ceiling` (when the
  engine's running count stayed pinned under a standing queue, with the relaunch flag such as
  `--max-num-seqs 2N`).
- **Output quality signals (`finish_reasons` + `hints`):** flags `TRUNCATED` whenever
  responses hit `max_tokens` (`finish_reason="length"`), so an agent can raise `max_tokens`
  or spot output loops on a small sample before running 50k rows.
- **Error & retry guidance (`error_counts`, `rows_errored_prior`, `hints`):** groups failures
  by cause and emits `RETRY-ERRORS` with the exact recovery rule — for Parquet outputs, a
  plain re-run skips saved errors, so inspect them with `read_errors(output)`, fix the cause,
  and re-run with `retry_errors=True` (or switch to a new output directory if the prompt or
  model changed).

Illustrative excerpt of the stdout `Stats` JSON fields an agent reads back:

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
    "RETRY-ERRORS: 3 rows failed this run. Failures are recorded in __saturate/errors/; a plain re-run skips them. Inspect them with read_errors(output), fix the cause, then re-run with retry_errors=True."
  ]
}
```

That supports a safe agent loop: run a small sample first (e.g. `dataset_rows(..., limit=20)`,
`examples/classify.py --limit 20`, or slice your iterable), inspect the JSON and `hints`, adjust
`max_tokens`, `prepare_workers`, or parsing, then run the full dataset against the same output
without re-paying rows that already succeeded.

## What you get

What lands on disk (real rows from a live run):

```
out/
├── part-1785318644693-000000-5b670c82.parquet   # append-only success parts (no error col)
└── __saturate/                                  # saturate's own files; loaders skip them
    ├── errors/err-1785318644693-….jsonl         # failure diagnostics (omitted on clean runs)
    ├── manifest/ids-part-…parquet               # [id] sidecar per part
    ├── completions/shard-0.done                 # marker when a shard finishes
    ├── completions/stats-0.json                 # the shard's exact run summary (Stats)
    └── telemetry/telemetry-shard0-….jsonl       # per-tick controller records
```

`part-*.parquet` holds successes only (`id` plus your output columns — no `error` column).
`read_output("out")` yields `(id, row)` pairs for successful rows, one per id (holding successes
in memory — comfortable to ~1M rows — and raising loudly if a resume-durable part cannot be
decoded). `read_errors("out")` yields `(id, error)` pairs for unresolved failures
(`unresolved_only=False` streams every historical failure attempt). With a declared `schema=`
(including `id: string` and your output fields — non-nullable fields allowed, no `error` column),
every part has the exact same columns so `load_dataset("out")` and `pq.read_table("out")` load
clean success rows directly (see
[Publishing outputs](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#publishing-outputs-buckets-vs-datasets)
for private Bucket → `push_to_hub` and dataset-card `configs:`). Without `schema=`, a column that
first appears in a later success part can break raw loaders. Everything on disk is specified in
[CONTRACT.md](https://github.com/davanstrien/saturate/blob/main/CONTRACT.md): any tool that reads
Parquet and JSONL can consume or resume `saturate` output without importing `saturate`.

```python
# a success row in part-*.parquet and a failure record in __saturate/errors/err-*.jsonl:
{
    "id": "c5c71ae175e872ab",
    "instruction": "Why mobile is bad for human",
    "response": "As an AI language model, I do not have personal opinions or …",
    "prompt_tokens": 35,
    "completion_tokens": 150,
    "category": "brainstorming",
}
# __saturate/errors/err-….jsonl:
{"id": "2d5c520f7b45877e", "error": "http 409: …"}
```

A failed row is a durable record in `__saturate/errors/*.jsonl`, never a gap (one guard: by
default `fail_fast=32` stops a misconfigured run with `FatalTransportError` and writes nothing if
the first 32 completed rows all fail; `fail_fast=0` or `retry_errors=True` disables it). A normal
re-run skips done ids — including prior errors — and `retry_errors=True` retries error-only ids.
When a retry succeeds, the new success lands in `part-*.parquet` and `read_errors()` omits the
healed id (**healing**).

Except for run-fatal errors (`FatalTransportError` on `fail_fast` or a dead circuit breaker, and
`RowsLostError` if row accounting doesn't balance), `pump()` records row failures and returns
normally — so a zero exit does not mean every row succeeded. Check for unresolved errors before
treating an output as complete:

```python
unresolved = stats.rows_failed + stats.rows_errored_prior
if unresolved:
    raise SystemExit(
        f"{unresolved} unresolved error(s); inspect read_errors(output) before retrying"
    )
# or reconcile against expected ids across runs:
missing = expected_ids - existing_ids(output, retry_errors=True)
```

## Scaling: fan out to storage

K Jobs, one output directory, no coordinator. Give every Job the same input and its own rank:

```python
stats = pump(rows, to_request, parse, endpoint, output, shard=(RANK, 4))
```

`shard=(rank, world)` assigns each row by hashing its id (`shard_of(id, world) == rank`), so
shards are disjoint and stable across input order, resume, and dataset growth. Each shard adapts
independently and writes `__saturate/completions/shard-{rank}.done` on finish (datatrove's
marker convention — a coordinator can watch the directory).

For images, audio, or large objects, pass the **same** `shard=` pair to the source: `bucket_rows`
skips fetching other shards' files, and `dataset_rows` skips decoding other shards' rows when
loading a repo with index/column ids and known `features` (it still streams the dataset):

```python
rows = bucket_rows("hf://buckets/org/scans/**/*.png", shard=(RANK, 4))  # fetches 1/4
rows = dataset_rows("org/pages", shard=(RANK, 4))  # decodes 1/4 (each Job still streams all)
stats = pump(rows, to_request, parse, endpoint, output, shard=(RANK, 4))
```

A quick check for any fan-out: total rows written across all shards must not exceed the unique
rows in the input (if they do, shards overlap). For custom splitters, shared-endpoint caps, and
id formatting across configs/globs, see
[Scaling details](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#scaling-details)
and [Ids](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#ids-that-survive-fan-out-and-resume).

## The composable layer

### Drop-in adaptive concurrency (`AdaptiveLimiter`)

To embed only the adaptive controller in your own HTTP client and loop, `AdaptiveLimiter`
drops in where a fixed `asyncio.Semaphore` would sit:

```python
from saturate import AdaptiveLimiter, Attempt, Auto

async with AdaptiveLimiter(window=Auto()) as limiter:  # drop-in for a fixed semaphore
    async with limiter.slot():
        result = await your_send(payload)  # your client, unchanged
    limiter.observe(Attempt(ok=True, tokens=n, latency_s=took))
```

Report every attempt as it ends, retries included (`retry=True`), and set `pressure=True` on a
row's first 429/timeout only: the controller cuts on the share of rows under pressure.

### Composing stages (`stream`, `skip_done`, `through`, `drain`)

`pump()` is a composition of four small stages. `through()` yields a stream of completed results;
Parquet is just the default sink:

```python
from datasets import load_dataset

from saturate import AdaptiveClient, Auto, drain, read_output, skip_done, stream, through

rows = stream(load_dataset("...", split="train", streaming=True))  # (id, row) pairs, lazy
rows = skip_done(rows, sink)  # exact resume filter

async with AdaptiveClient(endpoint, window=Auto()) as client:
    async with through(client, rows, to_request, parse) as results:  # finished rows, adaptive
        stats = await drain(results, sink)  # parquet + manifest (pump() adds markers)

# chain stages through storage — read_output() applies the healing rule and yields (id, row):
for row_id, row in read_output(stage1_out):
    print(row_id, row["text"])
```

Two rules keep this honest: **persistence is the composition boundary** (pipe through storage
between expensive stages so a crash doesn't re-pay stage 1), and **this is itertools, not a
pipeline framework** (no scheduler, no DAG, no `.compute()`).

### Bring your own IO — resumably

Resume isn't tied to Parquet — any sink implementing `existing_ids(retry_errors=False)`,
`append(record)`, and `flush()` gets exact resume. Alongside `ParquetSink`, `saturate` ships
`FileSink` (defaults `ext=".txt"`, `key="text"`): one file per row, named by id. Values must be
`str` (written as UTF-8) or `bytes`/`bytearray`/`memoryview` (written raw — e.g. `.png`, `.wav`,
`.mp4`); other types are rejected rather than converted with `str()`. (If upgrading from an older
release that wrote `str(bytes)` text into a binary output directory, start in a fresh directory
because resume trusts existing filenames.) Failed rows leave no file and retry next run (there is
no error record — that's the trade). If the first 32 rows are all unwritable (an unsafe filename
id, missing `key`, or unsupported value type), the run stops with a `RuntimeError`: check `key=`
and `parse()`.

```python
from saturate import FileSink

stats = pump(
    pages, to_request, parse, endpoint, output=FileSink("ocr-out/", ext=".md", key="markdown")
)
```

Or skip sinks and consume the `through()` stream directly (no built-in resume):

```python
async with through(client, rows, to_request, parse) as results:
    async for done in results:
        my_database.insert(done.id, done.out)
```

## Hosted APIs

Works with HF Inference Providers, OpenAI, OpenRouter, or any OpenAI-compatible API. Pass your
bearer token in `headers=` and set `signal_source="none"` to skip the startup engine probe and
`/metrics` scrapes (`signal_source="auto"`, the default, also falls back quietly on a 404 from
`/metrics`):

```python
import os

from saturate import Auto, dataset_rows, pump

MODEL = "google/gemma-4-26B-A4B-it"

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
```

## Other routes

`route=` sets the path; everything else stays the same. `to_request` returns a dict (sent as
JSON) or a `Request` (built with `make_json_request` or `make_multipart_request`):

```python
# Embeddings (a "row" can be a pre-grouped batch of texts)
stats = pump(
    batches,
    to_request=lambda b: {"model": "Qwen/Qwen3-Embedding-0.6B", "input": b["texts"]},
    parse=parse_embeddings,
    endpoint=endpoint,
    output=output,
    route="/embeddings",
)

# Rerank / classify on vLLM (served at server root, no /v1)
stats = pump(
    pairs,
    to_request=lambda r: {"model": "m", "query": r["query"], "documents": r["docs"]},
    parse=lambda r, resp: {"scores": [d["relevance_score"] for d in resp["results"]]},
    endpoint="http://localhost:8000",
    output=output,
    route="/rerank",  # or "/classify"
)
```

Transcription (Whisper on vLLM) uses `make_multipart_request` (endpoint keeps `/v1`; load audio
undecoded with `load_dataset(...).decode(False)` so raw bytes hash by content):

```python
from saturate import make_multipart_request


def to_request(row):
    return make_multipart_request(
        "/audio/transcriptions",
        data={"model": "openai/whisper-large-v3-turbo"},
        files={"file": ("clip.flac", row["audio"]["bytes"], "audio/flac")},
    )
```

A multipart request whose files are bytes (or a `BytesIO`) is retried like any other; one
holding an open file is sent once, so a closed-circuit failure (or a non-breaker trial response
such as `422`/`429`, which closes the breaker) becomes a durable failure that `retry_errors=True`
retries next run, while a breaker-failing open-circuit recovery trial raises
`FatalTransportError` instead so the consumed row stays resumable.

## Operational guide

Deep dives live in [docs/guide.md](https://github.com/davanstrien/saturate/blob/main/docs/guide.md):

- **[Tuning the window](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#tuning-the-window)** — `Fixed(n)`, `Auto(initial=..., max_limit=...)`, engine gauge detection (vLLM, SGLang, llama.cpp, TensorRT-LLM) and capacity auto-detection (SGLang, llama.cpp, TEI, TensorRT-LLM), `stats.final_limit`, timeouts/`retry_budget_s`/`fail_fast`/`proxy`, and route-agnostic half-open circuit-breaker recovery.
- **[Ids and output paths](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#ids-and-output-paths)** — custom ids vs content-hash bytes, stable ids across shards/revisions, and buckets vs dataset repos.
- **[About `Engine`](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#about-engine)** — optional server helper, `wait_for_health()`, SGLang Python discovery, `health_route=`, and workload-gated `ready_route=`/`ready_accept=`.
- **[Preparing input](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#preparing-input)** — streaming Parquet safely without OOM or PyArrow exit hangs, `prepare_workers=`, `prepare_ahead` with `ProcessPoolExecutor` (`spawn`), and reading `bound_by` telemetry.
- **[Notebooks, async, and logging](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#notebooks-async-and-logging)** — running inside Jupyter/Colab/`async def` via `asyncio.to_thread`, and configuring the `saturate` logger.
- **[Lab: compile cache in a Bucket](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#lab-keep-the-engines-compile-cache-in-a-bucket)** — experimental `saturate.labs.compile_cache` helper to reuse vLLM/SGLang compiled kernels across Jobs (cold → warm boot cut 27–67%).

## Status

Experimental (see the note at the top). Every row has a live receipt — numbers plus
job/endpoint ids — in [bench/RESULTS.md](https://github.com/davanstrien/saturate/blob/main/bench/RESULTS.md)
or [bench/](https://github.com/davanstrien/saturate/blob/main/bench/README.md):

| surface | live receipt |
|---|---|
| engines | vLLM, SGLang, llama.cpp boot templates + gauge scrapes (plus TensorRT-LLM `/prometheus/metrics` scrapes); TEI: concurrency limit, metric names the engine only |
| compile cache (lab) | cuts cold → warm server boot 27–67% across vLLM and SGLang (e.g. 449 → 150 s on H200, 221 → 122 s on A10G); 1–3 s restore ([job ids](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#measured-startup-savings)) |
| serving arrangements | in-process `Engine` · exposed-Job proxy · laptop→Job · Inference Endpoints **including scale-to-zero cold start** (retry ladder + breaker ride the managed-wake 5xx/409s; 100/100 after one healing re-run) |
| routes | `/chat/completions` · `/embeddings` (micro-batch rows, `bench/RESULTS.md`) · `/audio/transcriptions` (multipart), `/rerank`, `/classify` ([bench/results/routes-*](https://github.com/davanstrien/saturate/tree/main/bench/results)) |
| defaults | Auto vs best Fixed window across 14 engine/workload cells on HF Jobs: **83–100% of rows/s, 97% median** ([bench/results](https://github.com/davanstrien/saturate/tree/main/bench/results)) |
| adaptivity | window self-ranged 8→376 with zero config; 1.2× delivered tok/s of a fixed-64 bare-httpx client on 10k rows (discovered 272 > 64) |
| resume | cross-job kill/resume ×4, including unplanned SIGTERM at 4,450/5,000; 0 duplicates at 22k pages across 4 concurrent writers |
| fan-out | 4 Jobs → one output dir, 4,000/4,000/0 dupes, per-shard settled windows (80/80/72/32), no coordinator |
| sinks | `hf://datasets`, `hf://buckets` (both directions), local, `FileSink` |
| real-engine checks | complete, 2048 in flight, kill+resume, engine restart: all pass on vLLM and SGLang ([bench/live_checks.py](https://github.com/davanstrien/saturate/blob/main/bench/live_checks.py)) |

Not yet tested / known bounds: hosted-API **rate-limit pacing** (deliberately deferred —
discovering a published quota by backoff is the wrong tool), live GPU **binary response**
benchmarks on the built-in `Request(response="bytes")` transport (prior TTS receipt used the
`AdaptiveLimiter` seam), the controller's
**queue thresholds** (see [docs/design.md](https://github.com/davanstrien/saturate/blob/main/docs/design.md);
they need more workload traces), and resume id-sets beyond ~10M rows in memory. On Python 3.12
with pyarrow 26, exiting soon after an early-stopped Hub stream (`dataset_rows(limit=)`) can hit
an upstream PyArrow shutdown bug — see the
[workaround](https://github.com/davanstrien/saturate/blob/main/docs/guide.md#known-issue-exit-after-a-stream-stopped-early).

## More

- [docs/batch-classification.md](https://github.com/davanstrien/saturate/blob/main/docs/batch-classification.md) — walkthrough: try a sample, extend it and retry failed rows (local or HF Jobs)
- [docs/design.md](https://github.com/davanstrien/saturate/blob/main/docs/design.md) — the architecture
- [docs/pipeline.md](https://github.com/davanstrien/saturate/blob/main/docs/pipeline.md) — how a row moves through `through()` and `drain()`
- [docs/why.md](https://github.com/davanstrien/saturate/blob/main/docs/why.md) — "why not just use X", with receipts
- [CONTRACT.md](https://github.com/davanstrien/saturate/blob/main/CONTRACT.md) — on-disk output format and stdout JSON schema
- [bench/RESULTS.md](https://github.com/davanstrien/saturate/blob/main/bench/RESULTS.md) and [bench/README.md](https://github.com/davanstrien/saturate/blob/main/bench/README.md) — benchmark numbers with job ids
- [docs/decisions.md](https://github.com/davanstrien/saturate/blob/main/docs/decisions.md) — the decision log
