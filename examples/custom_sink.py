# /// script
# requires-python = ">=3.11"
# dependencies = ["saturate>=0.5.0"]
# ///
"""Custom resumable Sink + ErrorSink backed by SQLite (zero pyarrow/fsspec/datasets).

uv run examples/custom_sink.py --endpoint http://localhost:8000/v1 --db replies.sqlite
"""

import argparse
import sqlite3
import sys
from pathlib import Path
from typing import Any

from saturate import RowRejected, pump

PROMPTS = [
    {"id": "p1", "prompt": "Name one prime number."},
    {"id": "p2", "prompt": "Name one noble gas."},
    {"id": "p3", "prompt": "Name one continent."},
]


class SqliteSink:
    """3-method Sink + 2-method ErrorSink over SQLite.

    Do not add threads or locks: saturate runs append/append_error/flush sequentially
    on its own dedicated writer thread. Pass check_same_thread=False for SQLite, and
    close the connection yourself (pump() calls flush(), never close()).
    """

    def __init__(self, path: str | Path) -> None:
        self.con = sqlite3.connect(path, check_same_thread=False)
        self.con.execute("CREATE TABLE IF NOT EXISTS results (id TEXT PRIMARY KEY, reply TEXT NOT NULL)")
        self.con.execute("CREATE TABLE IF NOT EXISTS errors (id TEXT PRIMARY KEY, error TEXT NOT NULL)")
        self.con.commit()

    def success_ids(self) -> set[str]:
        return {row[0] for row in self.con.execute("SELECT id FROM results")}

    def error_ids(self) -> set[str]:
        return {row[0] for row in self.con.execute("SELECT id FROM errors")}

    def append(self, id: str, row: dict[str, Any], /) -> None:
        reply = row.get("reply")
        if not isinstance(reply, str) or not reply:
            raise RowRejected(f"expected non-empty str reply, got {reply!r}")
        self.con.execute("INSERT OR REPLACE INTO results (id, reply) VALUES (?, ?)", (id, reply))

    def append_error(self, id: str, error: str, /) -> None:
        self.con.execute("INSERT OR REPLACE INTO errors (id, error) VALUES (?, ?)", (id, error))

    def flush(self) -> None:
        self.con.commit()

    def close(self) -> None:
        self.con.commit()
        self.con.close()

    def __enter__(self) -> "SqliteSink":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL")
    parser.add_argument("--db", default="replies.sqlite", help="SQLite database path")
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--retry-errors", action="store_true", help="retry previously failed ids")
    args = parser.parse_args()

    def to_request(row: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": args.model,
            "messages": [{"role": "user", "content": row["prompt"]}],
            "max_tokens": 32,
        }

    def parse(body: dict[str, Any]) -> dict[str, Any]:
        return {"reply": body["choices"][0]["message"]["content"].strip()}

    with SqliteSink(args.db) as sink:
        stats = pump(
            PROMPTS,
            to_request,
            parse,
            endpoint=args.endpoint,
            output=sink,
            id_key="id",
            retry_errors=args.retry_errors,
        )
        rows = dict(sink.con.execute("SELECT id, reply FROM results ORDER BY id"))
        unresolved = dict(
            sink.con.execute("SELECT id, error FROM errors WHERE id NOT IN (SELECT id FROM results)")
        )

    print(f"stored {len(rows)} rows in {args.db} (this run: {stats.rows_processed} ok)", file=sys.stderr)
    if unresolved:
        raise SystemExit(f"{len(unresolved)} unresolved error(s) in {args.db}; re-run with --retry-errors.")


if __name__ == "__main__":
    main()
