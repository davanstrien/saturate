# Developing

Python ≥3.10; CI tests every supported version (3.14t, free-threaded, is informational). On pushes
to `main` and pull requests CI runs these (plus a check that `uv.lock` names only public PyPI, and
an `[hf]` import check):

```bash
uv sync --locked
uv run ruff check . && uv run ruff format --check .   # `ruff format .` fixes the format
uv run ty check saturate tests           # types: the package and the tests
uv run pytest tests/ -q                  # unit + regression tests; -k name for one test
uv run --with blacken-docs blacken-docs -l 100 README.md CONTRACT.md docs/*.md && git diff --exit-code
```

CI also runs the suite at the declared dependency floors (`--resolution lowest-direct`, Python
3.10). The slow tier (`pytest --runslow`, `SATURATE_DEEP=1`) runs on demand or on a PR labelled
`slow`.

`uv.lock` is committed and CI refuses a stale one, or one that names any index other than public
PyPI. Lock and run with user config off (`UV_NO_CONFIG=1 uv lock`, and the same for `uv run` and
`uv sync`, which re-lock on their own): a user-level `index-url` (a private mirror) or
`exclude-newer` otherwise lands in the lock.

**Contract tests** (`tests/test_contract.py`) pin what each kind of failure does to a run and what
the concurrency primitives guarantee, through public entry points plus a marked transitional-seams
section (and a few `internals`-marked tests). Tests marked `internals`
reach into plumbing that is expected to change; `pytest -m 'not internals'` is the suite a
refactor must pass unchanged.

**End-to-end tests** (`tests/test_pump_e2e.py`) run `pump()` over real HTTP against a local
stub inference server (`tests/stub_server.py`: stdlib asyncio, keep-alive HTTP/1.1, serves
`/v1/chat/completions` with OpenAI-shaped JSON and `usage`, `/v1/embeddings`, `/health`, and `/metrics` with
vLLM-shaped gauges, so the scrape path and the gauge-mode controller run too). They cover the
happy path against the storage CONTRACT (parts, manifests, markers, stats, telemetry keys),
exact resume, error rows and healing via `retry_errors`, the agent-mode stdout line, the
breaker giving up on a dead server, and the adaptive window widening as seen from the endpoint.
The whole file runs in a few seconds (`saturate.core.TICK_S` is patched to 0.1 s); per-request
behaviour is a `status_for(request) -> int` attribute on the stub, so a test can flip an endpoint
between healthy and failing mid-scenario.

**The acceptance oracle** is a differential test suite in a separate, currently-private
repo: nine end-to-end scenarios (kill/resume, breaker behavior, fan-out uniqueness, …) run
against fake engines, written so that any implementation of the pump API can sit behind its
adapter — the original POC and this package both pass it, which is how the clean rewrite
was verified against the validated prototype. It is the review gate for core changes (9/9
before and after). External contributors can't run it yet; the tests in `tests/` plus CI
are the visible bar, and a core PR will get an oracle run from the maintainer.

```bash
cd ../pumpjack-oracle            # local dir keeps the pre-rename codename
ORACLE_ADAPTER=clean uv run pytest -q    # "clean" = this package; "poc" = the frozen prototype
```

**Contribution posture**: this is a proof of concept shared for feedback — issues and
design comments are the most useful contribution right now; small PRs are welcome, big
ones deserve an issue first. New public surface needs a recorded decision in
[decisions.md](decisions.md) (the scope rule; there is no numeric LOC ceiling). Real-workload
claims go in `bench/RESULTS.md` with job ids.

**Where each fact lives (single source of truth)**: public storage layout, telemetry ticks, and
agent stdout JSON live in [CONTRACT.md](../CONTRACT.md); API behaviour and parameters live in
the code docstrings; engine metric/capacity tables live in `saturate/signals.py` (docs refer to
those symbols rather than copying the tables); public-surface decisions live in
[decisions.md](decisions.md); historical proposals are archived at
[v0.4.0](https://github.com/davanstrien/saturate/tree/v0.4.0/docs/history) (`docs/history/`).

**Releasing**: one PR. Bump `version` in `pyproject.toml` (and the `saturate` entry in
`uv.lock`), and change the CHANGELOG heading from `## [X.Y.Z] - unreleased` to the release
date. When the PR merges, `.github/workflows/release.yml` runs the full suite (slow tier
too), publishes to PyPI by trusted publishing, then creates the `vX.Y.Z` tag and the GitHub
release, with the CHANGELOG section as its notes and the built files attached. It fails
before the tests if the CHANGELOG section is missing or undated. A version that already has
a GitHub release is not released again. To finish a run that stopped part-way, use "Re-run
failed jobs" on that run: it keeps the same commit, and PyPI skips the files it already has.
A new manual run builds from the current main, which may differ.
