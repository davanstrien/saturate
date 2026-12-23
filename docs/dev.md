# Developing

Python ≥3.11; CI tests every supported version (3.14t, free-threaded, is informational). On pushes
to `main` and pull requests CI runs these (plus a check that `uv.lock` names only public PyPI, an
installed-wheel consumer type-check under `mypy` and `basedpyright`, and an `[hf]` import check):

```bash
UV_NO_CONFIG=1 uv sync --locked
UV_NO_CONFIG=1 uv run ruff check . && UV_NO_CONFIG=1 uv run ruff format --check .   # `ruff format .` fixes formatting
UV_NO_CONFIG=1 uv run ty check saturate tests          # types: the package and the tests
UV_NO_CONFIG=1 uv run pytest tests/ -q                 # unit + regression tests; -k name for one test
UV_NO_CONFIG=1 uv run --with blacken-docs blacken-docs -l 100 README.md CONTRACT.md docs/*.md && git diff --exit-code
```

CI also runs the suite at the declared dependency floors (`--resolution lowest-direct`, Python
3.11, plus a core-only `lowest-core` job without `[hf]`). The slow tier (`pytest --runslow`,
`SATURATE_DEEP=1`) runs on demand or on a PR labelled `slow`.

`uv.lock` is committed and CI refuses a stale one, or one that names any index other than public
PyPI. Lock and run with user config off (`UV_NO_CONFIG=1 uv lock`, and the same for `uv run` and
`uv sync`, which re-lock on their own): a user-level `index-url` (a private mirror) or
`exclude-newer` otherwise lands in the lock.

### Test suites & formal models

- **Contract tests** (`tests/test_contract.py`, `tests/test_sink_contract.py`) pin what each
  failure mode does to a run and what the concurrency and sink protocols (`Sink` / `ErrorSink`)
  guarantee, through public entry points. Tests marked `internals` reach into plumbing that is
  expected to change; `pytest -m 'not internals'` is the suite a refactor must pass unchanged.
- **Cold-import & typing tests** (`tests/test_imports.py`, `tests/typing/consumer.py`) verify
  that importing core inference (`AdaptiveClient`, `Auto`, `through`, `drain`, `pump`,
  `JsonlSink`, `FileSink`) never imports `pyarrow`, `fsspec`, or `datasets`, and that the built
  wheel type-checks cleanly under `mypy` and `basedpyright`.
- **Storage, schema, and typed-source tests** (`tests/test_sinks.py`, `tests/test_jsonl_sink.py`,
  `tests/test_error_sidecar.py`, `tests/test_arrow_oracle.py`, `tests/test_rows.py`,
  `tests/test_bucket_rows.py`, `tests/test_sources.py`) cover fixed-schema validation, direct
  manifest-free resume, error sidecars and healing, `JsonlSink`, `FileSink`, `Rows` /
  `schema_with()`, `parquet_rows()`, and `bucket_rows()`.
- **Controller & DES fuzzing** (`tests/test_controller.py`, `tests/test_controller_properties.py`,
  `tests/des_sim.py`, `tests/test_des_fuzz.py`) exercise `Auto`'s pure `step()` transitions across
  property tests and discrete-event simulations.
- **End-to-end & example tests** (`tests/test_pump_e2e.py`, `tests/test_quickstart_example.py`,
  `tests/test_classify_example.py`, `tests/test_custom_sink_example.py`) run `pump()` and the
  scripts in `examples/` over real HTTP against a local stub inference server
  (`tests/stub_server.py`: stdlib asyncio, keep-alive HTTP/1.1, serving `/v1/chat/completions`,
  `/v1/embeddings`, and `/health`). They cover the storage CONTRACT (parts, error sidecars,
  markers, stats, telemetry keys), exact resume and healing, agent-mode stdout, circuit-breaker
  recovery, and adaptive concurrency.
- **Lean 4 transition-model proofs** (`formal/`): hand-written abstract state-machine models for
  `Auto`, `Breaker`, and Parquet/JSONL sink crash/restart/resume convergence (see
  [formal/README.md](https://github.com/davanstrien/saturate/blob/v0.5.0/formal/README.md)).

**The acceptance oracle** is a differential test suite in a separate, currently-private repo:
nine end-to-end scenarios (kill/resume, breaker behavior, fan-out uniqueness, …) run against fake
engines, written so that any implementation of the pump API can sit behind its adapter. External
contributors can't run it yet; the tests in `tests/` plus CI are the visible bar, and a core PR
will get an oracle run from the maintainer.

**Contribution posture**: this is a proof of concept shared for feedback — issues and design
comments are the most useful contribution right now; small PRs are welcome, big ones deserve an
issue first. New public surface needs a recorded decision in [decisions.md](decisions.md) (the
scope rule; there is no numeric LOC ceiling). Real-workload claims go in `bench/RESULTS.md` with
job ids.

**Where each fact lives (single source of truth)**: public storage layout, sink protocols,
telemetry ticks, and agent stdout JSON live in [CONTRACT.md](../CONTRACT.md); API behaviour and
parameters live in the code docstrings; public-surface decisions live in
[decisions.md](decisions.md); historical proposals are archived at
[v0.4.0](https://github.com/davanstrien/saturate/tree/v0.4.0/docs/history) (`docs/history/`).

**Releasing**: one PR. Bump `version` in `pyproject.toml` (and the `saturate` entry in
`uv.lock`), and change the CHANGELOG heading from `## [X.Y.Z] - unreleased` to the release date.
When the PR merges, `.github/workflows/release.yml` runs the full suite (slow tier too), publishes
to PyPI by trusted publishing, then creates the `vX.Y.Z` tag and the GitHub release, with the
CHANGELOG section as its notes and the built files attached. It fails before the tests if the
CHANGELOG section is missing or undated. A version that already has a GitHub release is not
released again. To finish a run that stopped part-way, use "Re-run failed jobs" on that run: it
keeps the same commit, and PyPI skips the files it already has. A new manual run builds from the
current main, which may differ.
