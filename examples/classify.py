# /// script
# requires-python = ">=3.10"
# dependencies = ["saturate[hf]==0.3.5"]
# ///
"""Classify a sample, then raise --limit to resume. See docs/batch-classification.md.

uv run examples/classify.py --endpoint http://localhost:8000/v1 --limit 2
"""

import argparse
import re
import sys
from contextlib import nullcontext

import pyarrow as pa
import pyarrow.parquet as pq

from saturate import Engine, pump, read_output

REVIEWS = [
    {"id": "r1", "text": "Great sound and easy to set up."},
    {"id": "r2", "text": "Broke on the first day."},
    {"id": "r3", "text": "The battery won't charge."},
    {"id": "r4", "text": "So comfortable I bought another pair."},
]
LABELS = ("positive", "negative")
SCHEMA = pa.schema({"id": pa.string(), "error": pa.string(), "label": pa.string()})


def parse(body: dict) -> dict:
    (choice,) = body["choices"]
    if choice["finish_reason"] != "stop":
        raise ValueError("incomplete answer: expected finish_reason='stop'")
    label = choice["message"]["content"].strip().lower()
    if label not in LABELS:
        raise ValueError(f"expected one of {LABELS}")
    return {"label": label}


def main() -> None:
    args = arguments()
    rows = REVIEWS[: args.limit]
    expected = {str(row["id"]) for row in rows}
    if len(expected) != len(rows) or any(row["id"] in (None, "") for row in rows):
        raise SystemExit("Review ids must be non-empty and unique.")

    def to_request(row: dict) -> dict:
        prompt = f"Review sentiment? Reply with just {' or '.join(LABELS)}.\n\n{row['text']}"
        return {
            "model": args.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0,
            "max_tokens": 8,
        }

    output = private_output(args.run_name) if args.job else args.run_name
    server = Engine(args.model, engine="vllm") if args.job else nullcontext(args.endpoint)
    with server as endpoint:
        pump(
            rows,
            to_request,
            parse,
            endpoint=endpoint,
            output=output,
            id_key="id",
            schema=SCHEMA,
            retry_errors=args.retry_errors,
        )

    # A successful retry leaves both records on disk. Only count successes, one per id.
    if args.job:
        results = dict(read_output(output))
    else:
        # Read the local path directly: some PyArrow builds hang on exit after reading a file object.
        results = {r["id"]: r for r in pq.read_table(output).to_pylist() if r["error"] is None}
    for row_id in sorted(expected & results.keys()):
        label = results[row_id].get("label")
        if label not in LABELS:
            raise SystemExit(f"Unexpected stored label for {row_id}. Use a new --run-name.")
        print(f"{row_id}: {label}", file=sys.stderr)
    missing = expected - results.keys()
    if missing:
        raise SystemExit(
            f"Missing labels for {sorted(missing)} in {output}. Check errors, then repeat the same "
            f"command with --limit {args.limit} and --retry-errors."
        )
    print(f"Found labels for all {len(expected)} requested ids in {output}", file=sys.stderr)


def private_output(name: str) -> str:
    from huggingface_hub import HfApi

    api = HfApi()
    repo = f"{api.whoami()['name']}/{name}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    # exist_ok doesn't change an existing repo's visibility.
    if api.dataset_info(repo).private is not True:
        raise SystemExit(f"Cannot confirm {repo} is private; choose a new --run-name.")
    return f"hf://datasets/{repo}/data"


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("--endpoint", help="OpenAI-compatible base URL; write locally")
    target.add_argument("--job", action="store_true", help="start vLLM here; write a private Hub dataset")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--run-name", default="saturate-reviews-v1", help="output directory or dataset name")
    parser.add_argument("--limit", type=int, required=True, help="first N reviews, including prior results")
    parser.add_argument("--retry-errors", action="store_true", help="retry failures within the same limit")
    args = parser.parse_args()
    if not 1 <= args.limit <= len(REVIEWS):
        parser.error(f"--limit must be between 1 and {len(REVIEWS)}")
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_name):
        parser.error("use only letters, digits, underscores and hyphens in --run-name")
    return args


if __name__ == "__main__":
    main()
