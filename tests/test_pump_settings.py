"""pump() refuses a setting outside its range before the run starts (no request is sent, no
output is written), and runs every setting that works: 0 and inf where they mean "no limit",
and numbers of any kind (Decimal, Fraction, NumPy), converted to Python's own before use."""

import asyncio
import math
import re
from decimal import Decimal
from fractions import Fraction
from types import MappingProxyType, SimpleNamespace
from typing import Any, cast

import numpy as np
import pytest
from stub_server import StubServer

import saturate
import saturate.core
from saturate import AdaptiveClient, Fixed, ParquetSink, drain, pump, through
from saturate.core import Done
from saturate.http import Timeouts


def call(output, endpoint="http://127.0.0.1:9/v1", rows=1, *, create=True, **settings):
    rows_in = [{"text": f"row {i}"} for i in range(rows)]
    return pump(
        rows_in,
        lambda row: {"messages": [{"role": "user", "content": row["text"]}]},
        lambda row, body: {"ok": True},
        endpoint=endpoint,
        output=ParquetSink(output, {"ok": bool}, create=create),
        window=Fixed(2),
        **settings,
    )


@pytest.mark.parametrize(
    "settings,words",
    [
        (dict(backlog=0), "backlog >= 1, a whole number or None, not 0"),
        (dict(backlog=-1), "backlog >= 1, a whole number or None, not -1"),
        (dict(backlog=2.5), "backlog"),
        (dict(backlog=True), "backlog"),
        (dict(read_timeout=-1.0), "0 <= read_timeout < inf, a number or None, not -1.0"),
        (dict(read_timeout=math.inf), "read_timeout"),
        (dict(timeouts={"write": math.inf}), "0 <= timeouts['write'] < inf"),
        (dict(read_timeout=math.nan), "read_timeout"),
        (dict(read_timeout="30"), "read_timeout"),
        (dict(read_timeout=None), "retry_budget_s when read_timeout is None"),
        (dict(retry_budget_s=-0.5), "retry_budget_s"),
        (dict(prepare_workers=-1), "prepare_workers >= 0, a whole number, not -1"),
        (dict(prepare_workers=4.0), "prepare_workers"),
        (dict(read_timeout=Fraction(1, 10**400)), "rounds to 0.0 as a float"),
        (dict(read_timeout=Decimal("1e400")), "becomes inf as a float"),
        (dict(read_timeout=Fraction(10**400)), "too large"),
        (dict(read_timeout=10**400), "too large"),
        (dict(retry_budget_s=Decimal("1e400")), "becomes inf as a float"),
        (dict(timeouts={"read": 30}), "unknown phase"),
        (dict(timeouts={"connect": -1}), "0 <= timeouts['connect'] < inf"),
        (dict(timeouts={"pool": "5"}), "timeouts['pool']"),
        (dict(timeouts=[("connect", 5)]), "timeouts to be a dict or None"),
    ],
)
def test_a_setting_outside_its_range_is_refused_before_the_run(tmp_path, monkeypatch, settings, words):
    def never(*args, **kwargs):
        raise AssertionError("the run started")

    monkeypatch.setattr(saturate, "_pump", never)
    with pytest.raises(ValueError, match=r"^pump\(\).*" + re.escape(words)):
        call(tmp_path / "out", create=False, **settings)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    "settings",
    [
        dict(backlog=1),
        dict(backlog=np.int64(4)),
        dict(read_timeout=0),
        dict(read_timeout=Decimal("30")),
        dict(read_timeout=None, retry_budget_s=60),
        dict(retry_budget_s=0),
        dict(retry_budget_s=math.inf),
        dict(retry_budget_s=Decimal("60")),
        dict(prepare_workers=np.int64(2)),
        dict(prepare_workers=2000),
        dict(fail_fast=0),
        dict(fail_fast=-1),
        dict(timeouts={"connect": Decimal("5"), "write": Fraction(5), "pool": np.float64(5.0)}),
        dict(timeouts={"connect": 0, "write": None}),
        dict(timeouts=MappingProxyType({"connect": 5})),
    ],
)
def test_a_setting_that_works_runs(tmp_path, settings):
    """Through the code that uses each setting: the run completes every row."""
    with StubServer() as stub:
        stats = call(tmp_path / "out", endpoint=stub.endpoint, rows=6, **settings)
    assert (stats.rows_processed, stats.rows_failed) == (6, 0)


@pytest.mark.parametrize("window", [5, "auto"])
def test_pump_refuses_an_invalid_window_before_creating_the_output(tmp_path, window):
    """An invalid window is refused in pump() preflight, before the run starts."""
    out = tmp_path / "never_created"
    with pytest.raises(ValueError, match=r"^pump\(\) requires window to be Fixed, Auto"):
        pump(
            [{"text": "row 0"}],
            lambda row: {"messages": [{"role": "user", "content": row["text"]}]},
            lambda row, body: {"ok": True},
            endpoint="http://127.0.0.1:9/v1",
            output=ParquetSink(out, {"ok": bool}, create=False),
            window=cast(Any, window),
        )
    assert not out.exists()


def test_pump_requires_explicit_sink_before_starting(tmp_path, monkeypatch):
    """Bare str/Path or non-Sink outputs fail upfront with a crisp TypeError before _pump/rows."""

    def never(*args, **kwargs):
        raise AssertionError("the run started")

    def unread_rows():
        raise AssertionError("rows should not be scanned")
        yield {}  # pragma: no cover

    monkeypatch.setattr(saturate, "_pump", never)
    for raw in (str(tmp_path / "out"), tmp_path / "out"):
        with pytest.raises(
            TypeError,
            match=(
                r"pump\(output=\.\.\.\) requires an explicit sink in saturate 0\.5\+"
                r".*ParquetSink.*FileSink"
            ),
        ):
            pump(
                unread_rows(),
                lambda row: row,
                lambda row, body: {"ok": True},
                endpoint="http://127.0.0.1:9/v1",
                output=cast(Any, raw),
            )
    assert not (tmp_path / "out").exists()

    class PartialSink:
        def success_ids(self) -> set[str]:
            return set()

    with pytest.raises(TypeError, match=r"missing append, flush on PartialSink.*ParquetSink.*FileSink"):
        pump(
            unread_rows(),
            lambda row: row,
            lambda row, body: {"ok": True},
            endpoint="http://127.0.0.1:9/v1",
            output=cast(Any, PartialSink()),
        )

    # A path-like custom Sink implementing all three methods is accepted.
    class PathLikeSink:
        def __fspath__(self) -> str:
            return str(tmp_path / "custom")

        def success_ids(self) -> set[str]:
            return set()

        def append(self, id: str, row: dict[str, Any], /) -> None:
            pass

        def flush(self) -> None:
            pass

    assert saturate._check_sink(PathLikeSink()) is not None

    # ParquetSink validates flush_every (whole number >= 1 or None).
    for bad_flush in (0, -1, 1.5, True, "10"):
        with pytest.raises(ValueError, match="flush_every"):
            ParquetSink(tmp_path / "bad_flush", {"text": str}, flush_every=cast(Any, bad_flush))


@pytest.mark.parametrize("phases", [dict(read=0), dict(read=None), dict(read=0, write=0), dict(pool=None)])
def test_a_phase_of_0_or_none_leaves_no_total_limit(phases):
    """aiohttp reads 0 as no limit for a phase; the request's total limit (pool + write + read)
    must then be off too, or a long generation would still time out at the sum of the others."""
    timeouts = Timeouts(**phases)
    assert timeouts.for_aiohttp().total is None
    assert timeouts.capped(5.0).for_aiohttp().total == 15.0  # a capped retry still has a total
    assert timeouts.capped(math.inf) == timeouts
    assert timeouts.capped(math.inf).for_aiohttp().total is None


def test_infinite_retry_budget_with_no_read_timeout_retries_cleanly(tmp_path, monkeypatch):
    """pump(read_timeout=None, retry_budget_s=math.inf) must not hand inf to aiohttp on retry."""
    import saturate.transport as transport

    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.01)
    seen = 0

    def fail_first(body):
        nonlocal seen
        seen += 1
        return 503 if seen == 1 else 200

    with StubServer(status_for=fail_first) as stub:
        stats = call(
            tmp_path / "out",
            endpoint=stub.endpoint,
            rows=2,
            read_timeout=None,
            retry_budget_s=math.inf,
        )
    assert (stats.rows_processed, stats.rows_failed, stats.retries) == (2, 0, 1)


def test_adaptive_client_requires_retry_budget_when_read_timeout_is_none():
    """AdaptiveClient matches pump(): read_timeout=None needs an explicit retry_budget_s
    instead of crashing with TypeError on 2 * None."""
    with pytest.raises(ValueError, match="retry_budget_s when read_timeout is None"):
        AdaptiveClient("http://localhost:8000/v1", read_timeout=None)
    client = AdaptiveClient("http://localhost:8000/v1", read_timeout=None, retry_budget_s=60.0)
    assert client.retry_budget_s == 60.0


@pytest.mark.parametrize("n", [0, -1, True, 2.5, math.nan, math.inf, "3", None])
def test_fixed_refuses_anything_but_a_whole_count_at_least_one(n):
    with pytest.raises(ValueError, match=r"^Fixed requires n >= 1, a whole number, not "):
        Fixed(n)


def test_fixed_coerces_whole_counts_to_python_int():
    n = Fixed(cast(Any, np.int64(3))).n
    assert n == 3 and type(n) is int
    assert Fixed(1).initial == 1


@pytest.mark.parametrize(
    "settings,words",
    [
        (dict(read_timeout=-1.0), "0 <= read_timeout < inf, a number or None, not -1.0"),
        (dict(read_timeout=math.inf), "read_timeout"),
        (dict(read_timeout=math.nan), "read_timeout"),
        (dict(read_timeout="30"), "read_timeout"),
        (dict(read_timeout=None), "retry_budget_s when read_timeout is None"),
        (dict(retry_budget_s=-0.5), "retry_budget_s"),
        (dict(retry_budget_s=math.nan), "retry_budget_s"),
        (dict(timeouts={"write": math.inf}), "0 <= timeouts['write'] < inf"),
        (dict(timeouts={"connect": -1}), "0 <= timeouts['connect'] < inf"),
        (dict(timeouts={"pool": "5"}), "timeouts['pool']"),
        (dict(timeouts={"read": 30}), "unknown phase"),
        (dict(timeouts=[("connect", 5)]), "timeouts to be a dict or None"),
        (dict(on_tick="none"), "on_tick to be callable or None"),
        (dict(window=5), "window"),
        (dict(window="auto"), "window"),
    ],
)
def test_adaptive_client_refuses_settings_like_pump(settings, words):
    with pytest.raises(ValueError, match=r"^AdaptiveClient.*" + re.escape(words)):
        AdaptiveClient("http://127.0.0.1:9/v1", **settings)


def test_removed_signal_args_cannot_silently_shift_positionally():
    """Removing signal_source/signals/target_waiting/waiting/running must never silently bind
    stale positional arguments to on_tick, initial, or backpressure."""
    from saturate import AdaptiveLimiter, Auto, Obs

    with pytest.raises(TypeError):
        cast(Any, AdaptiveClient)("http://127.0.0.1:9/v1", Fixed(4), None, 60.0, "none")
    with pytest.raises(TypeError):
        cast(Any, AdaptiveLimiter)(Fixed(4), None)
    with pytest.raises(TypeError):
        cast(Any, Auto)(8)
    with pytest.raises(TypeError):
        cast(Any, Obs)(0, 64, 64)


@pytest.mark.parametrize(
    "settings",
    [
        dict(read_timeout=0),
        dict(read_timeout=Decimal("30")),
        dict(read_timeout=None, retry_budget_s=60),
        dict(retry_budget_s=0),
        dict(retry_budget_s=math.inf),
        dict(retry_budget_s=Decimal("60")),
        dict(timeouts={"connect": Decimal("5"), "write": Fraction(5), "pool": np.float64(5.0)}),
        dict(timeouts={"connect": 0, "write": None}),
        dict(timeouts=MappingProxyType({"connect": 5})),
    ],
)
def test_adaptive_client_accepts_the_settings_pump_accepts(settings):
    AdaptiveClient("http://127.0.0.1:9/v1", **settings)


def test_adaptive_client_coerces_timeouts_and_keeps_omitted_defaults():
    client = AdaptiveClient(
        "http://127.0.0.1:9/v1",
        read_timeout=Decimal("30"),
        timeouts={"connect": Decimal("5")},
    )
    timeouts = client._client.timeouts
    assert (timeouts.read, timeouts.connect, timeouts.write, timeouts.pool) == (30.0, 5.0, 30.0, 30.0)


@pytest.mark.parametrize(
    "settings,words",
    [
        (dict(prepare_workers=-1), "prepare_workers >= 0, a whole number, not -1"),
        (dict(prepare_workers=4.0), "prepare_workers"),
        (dict(prepare_workers=True), "prepare_workers"),
        (dict(backlog=0), "backlog >= 1, a whole number or None, not 0"),
        (dict(backlog=-1), "backlog >= 1, a whole number or None, not -1"),
        (dict(backlog=2.5), "backlog >= 1, a whole number or None"),
        (dict(backlog=True), "backlog >= 1, a whole number or None"),
    ],
)
def test_through_refuses_settings_outside_their_range(settings, words):
    async def go():
        class Limiter:
            running = True

        client = SimpleNamespace(limiter=Limiter())
        async with through(
            cast(Any, client), iter(()), lambda row: row, lambda row, body: {"ok": 1}, **settings
        ):
            pass

    with pytest.raises(ValueError, match=r"^through\(\).*" + re.escape(words)):
        asyncio.run(go())


@pytest.mark.parametrize("bad_fail_fast", [2.5, True, math.nan, "32"])
def test_drain_refuses_invalid_fail_fast(bad_fail_fast):
    class NullSink:
        def success_ids(self) -> set[str]:
            return set()

        def append(self, id: str, row: dict[str, Any], /) -> None:
            pass

        def flush(self) -> None:
            pass

    async def empty():
        if False:
            yield Done("x", {}, {}, None)

    with pytest.raises(ValueError, match=r"^drain\(\).*fail_fast, a whole number"):
        asyncio.run(drain(empty(), NullSink(), fail_fast=cast(Any, bad_fail_fast)))


@pytest.mark.parametrize("fail_fast", [0, -1])
def test_drain_treats_non_positive_fail_fast_as_disabled(fail_fast):
    """drain(fail_fast <= 0) disables fail_fast, storing all failures just as pump() does."""

    class RecordingSink:
        def __init__(self) -> None:
            self.errors: list[tuple[str, str]] = []

        def success_ids(self) -> set[str]:
            return set()

        def error_ids(self) -> set[str]:
            return {rid for rid, _ in self.errors}

        def append(self, id: str, row: dict[str, Any], /) -> None:
            pass

        def append_error(self, id: str, error: str, /) -> None:
            self.errors.append((id, error))

        def flush(self) -> None:
            pass

    with StubServer(status_for=lambda request: 400) as stub:

        async def go():
            sink = RecordingSink()
            async with AdaptiveClient(stub.endpoint, window=Fixed(1)) as client:
                async with through(
                    client,
                    [("r0", {"text": "row 0"}), ("r1", {"text": "row 1"})],
                    lambda row: {"messages": [{"role": "user", "content": row["text"]}]},
                    lambda row, body: {"ok": True},
                    backlog=8,
                ) as results:
                    stats = await drain(results, sink, fail_fast=fail_fast)
            return [rid for rid, _ in sink.errors], stats.rows_failed

        assert asyncio.run(go()) == (["r0", "r1"], 2)
