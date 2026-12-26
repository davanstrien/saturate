# Batch text classification

[examples/classify.py](../examples/classify.py) labels four synthetic reviews `positive` or
`negative`. It uses chat completions, not a special classification route. Start with two rows,
check the labels, then finish the batch without paying for those rows again.

## Start with a running server

From the repo root, with `uv` and an OpenAI-compatible server that needs no API key:

```bash
endpoint=http://localhost:8000/v1
uv run examples/classify.py --endpoint "$endpoint" --limit 2
```

The script requires `saturate[hf]>=0.5.0` and defaults to `Qwen/Qwen2.5-0.5B-Instruct`. If your
server uses another model name, pass it with `--model` on each command. Only send data to a
server you trust.

Look for `r1: positive` and `r2: negative` on stderr. A valid label can still be wrong! With
`AI_AGENT=1`, stdout is just one line of JSON stats for this invocation. Once satisfied, reuse
the same output directory (`saturate-reviews-v1`):

```bash
uv run examples/classify.py --endpoint "$endpoint" --limit 4
```

Only `r3` and `r4` need requests. Re-run after an interruption to resume. To adapt the example,
replace `REVIEWS` with your own `id`/`text` rows and edit `LABELS` and the prompt in `to_request`.
For large Parquet files, stream directly with
`parquet_rows(path, columns=["text"], ids=("column", "id"), limit=args.limit)` (dropping
`id_key="id"` on `pump()` since `parquet_rows` already yields `(id, row)` pairs — see
[Preparing input](guide.md#preparing-input)) rather than loading the whole table into memory.
Keep ids unique and stable. **Use a fresh `--run-name` when the model, prompt, labels or input
snapshot changes**: resume looks only at ids, not at what you asked about them.

## If a label is missing

A truncated reply, missing content or unexpected label is recorded in `__saturate/errors/`. A
normal rerun skips saved errors too. Suppose `r3` was never written and `r4` failed. Here's what
each command sends to the model, starting from the same output:

```text
                           r1      r2      r3       r4
Saved on disk              label   label   no row   error sidecar
                           ─────   ─────   ──────   ─────────────
--limit 4                  skip    skip    send     skip
--limit 4 --retry-errors   skip    skip    send     retry
```

The script exits nonzero if any id in the requested sample lacks a successful label, even if
this run had no new failures. (If every row fails before any succeeds — e.g. wrong model name or
bad credentials — `fail_fast` aborts with zero error sidecars written so fixing the bug and
re-running retries them automatically without `--retry-errors`.) Inspect unresolved errors with
`read_errors()` (or read `saturate-reviews-v1/__saturate/errors/err-*.jsonl` directly):

```bash
uv run python -c '
from saturate import read_errors
for row_id, err in read_errors("saturate-reviews-v1"):
    print(row_id, err)
'
```

Fix the cause, then add `--retry-errors` to the same command. **Keep the same `--limit`**:
a two-row retry won't visit a failed fourth row. For a failure in the four-row run:

```bash
uv run examples/classify.py --endpoint "$endpoint" --limit 4 --retry-errors
```

This passes `retry_errors=True` to `pump`. If the retry succeeds, the new label lands in
`part-*.parquet` while the historical error stays in `__saturate/errors/` (and `read_errors()`
omits healed ids by default). Once an ID has a successful result, subsequent runs skip it, even
with `--retry-errors`.

The example declares a clean success-only schema (`id` + `label`, no `error` column) so every
Parquet part has identical columns and loads directly with `datasets` or PyArrow. Both local and
Hub runs use `read_output`, which yields one successful row per id.

## Instead, run on HF Jobs

Preview the configuration with the `hf` CLI. Set a write-capable `HF_TOKEN` in your environment,
not in the command:

```bash
hf jobs uv run --dry-run --image vllm/vllm-openai:v0.30.0 --flavor a10g-small \
    --timeout 20m --secrets HF_TOKEN examples/classify.py --job --limit 2
```

The dry run doesn't test the image, model or permissions. **Remove `--dry-run` only when you're
ready to pay for a GPU Job.** For four rows, starting the server can take longer than inference.

`--job` uses `Engine` to start vLLM inside the Job. Before starting the server, the script creates
a private dataset if needed and refuses to proceed unless the Hub confirms it is private. Output
lives at `hf://datasets/<you>/saturate-reviews-v1/data`, independent of your local run. Check the
labels in the Job logs before deciding whether to submit a second Job with `--limit 4`.
