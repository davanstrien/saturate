"""Admitted rows (`inflight`) versus active wire POSTs (`active`): parked quota/backoff sleeps
must not cause false stall cuts, pollute throughput samples, judge trials early, or leak tokens."""

import asyncio
import dataclasses
from collections import defaultdict
from collections.abc import Mapping

import aiohttp
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import saturate.core as core
import saturate.transport as transport
from saturate import AdaptiveClient, AdaptiveLimiter, Fixed
from saturate.controller import Auto, Obs, Reading, Settling, Steady, Trial, as_obs
from saturate.core import _EngineBudget
from saturate.http import HttpClient, Reply, Timeouts
from saturate.signals import Capacity
from saturate.transport import make_json_request


def healthy(limit, **over):
    """A saturated, well-served window; override anything to shape the tick."""
    obs = dict(
        waiting=0,
        running=limit,
        inflight=limit,
        backpressure=0,
        successes=limit * 4,
        input_bound=False,
        kv=0.2,
        hits=0.9,
        tok_s=limit * 100.0,
        latency_s=1.0,
    )
    obs.update(over)
    return obs


def _ok_reply() -> Reply:
    return Reply(
        200,
        {"content-type": "application/json"},
        b'{"usage":{"prompt_tokens":1,"completion_tokens":1},"ok":true}',
    )


class _StubHttp(HttpClient):
    """Deterministic stand-in for HttpClient: the surface call_endpoint/AdaptiveClient use."""

    def __init__(self, respond):
        super().__init__()
        self.respond = respond
        self.posts = 0
        self.limiter: AdaptiveLimiter | None = None
        self.active_at_post: list[int] = []

    async def post(
        self,
        url: str,
        *,
        json=None,
        form: aiohttp.FormData | None = None,
        timeouts: Timeouts | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Reply:
        self.posts += 1
        if self.limiter is not None:
            assert self.limiter.active <= self.limiter.inflight
            self.active_at_post.append(self.limiter.active)
        return await self.respond(self, url, json)


def _stub_client(window, respond) -> tuple[AdaptiveClient, _StubHttp]:
    client = AdaptiveClient("http://stub", window=window, signal_source="none")
    stub = _StubHttp(respond)
    stub.limiter = client.limiter
    client._client = stub
    return client, stub


# --- controller unit tests -------------------------------------------------------------------


def test_parked_rows_hold_without_stall_cut_samples_or_pause(monkeypatch):
    """Fully parked quota sleeps keep the window, search state, samples and anchor intact;
    note_pause is not called."""
    paused: list[int] = []
    monkeypatch.setattr(Auto, "note_pause", lambda self: paused.append(1))
    ctrl = Auto(target_waiting=8, initial=8, min_limit=2, max_limit=32, step=8, seed=0)
    limit = 8
    for _ in range(2):
        limit = ctrl.decide(healthy(limit, waiting=4, active=limit), limit)
        assert (limit, ctrl.last_reason) == (8, "hold")
    # give the steady state an anchor too, so its preservation is explicit
    ctrl.state = dataclasses.replace(
        ctrl.state, phase=Steady(move=4, anchor=Reading(tok_s=800.0, rows_s=8.0))
    )
    before = ctrl.state
    before_phase = before.phase
    assert isinstance(before_phase, Steady)
    assert before.stall_armed and len(before.samples) == 2

    parked = Obs(
        waiting=0,
        running=8,
        inflight=8,
        backpressure=0,
        successes=0,
        input_bound=False,
        kv=0.2,
        hits=0.9,
        tok_s=0.0,
        latency_s=1.0,
        oldest_s=30.0,
        active=0,
        oldest_active_s=None,
    )
    for _ in range(12):
        limit = ctrl.decide(parked, limit)
        assert (limit, ctrl.last_reason) == (8, "hold")
    after = ctrl.state
    assert paused == []
    after_phase = after.phase
    assert isinstance(after_phase, Steady) and after_phase == before_phase
    assert after_phase.anchor == before_phase.anchor and before_phase.anchor is not None
    assert after.samples == before.samples
    assert after.silent_s == 0.0 and after.clock > before.clock


def test_parked_rows_do_not_advance_or_judge_an_open_trial(monkeypatch):
    """Parked ticks do not count toward Trial.ticks or settled_by(), and never judge on stale
    evidence; real completions afterwards still settle and judge the trial normally."""
    paused: list[int] = []
    monkeypatch.setattr(Auto, "note_pause", lambda self: paused.append(1))
    ctrl = Auto(target_waiting=8, initial=8, min_limit=2, max_limit=32, step=8, seed=0)
    limit = 8
    for _ in range(2):
        limit = ctrl.decide(healthy(limit, waiting=4, active=limit), limit)
    limit = ctrl.decide(healthy(limit, waiting=0, active=limit), limit)
    assert (limit, ctrl.last_reason) == (16, "trial:up")
    trial = ctrl.state.phase
    assert isinstance(trial, Trial) and trial.ticks == 0
    assert trial.opened == 6 and trial.settled_by() == 10
    elapsed = ctrl.state.clock - trial.opened

    parked = Obs(
        waiting=0,
        running=16,
        inflight=16,
        backpressure=0,
        successes=0,
        input_bound=False,
        kv=0.2,
        hits=0.9,
        tok_s=0.0,
        latency_s=1.0,
        active=0,
    )
    for _ in range(10):
        limit = ctrl.decide(parked, limit)
        phase = ctrl.state.phase
        assert (limit, ctrl.last_reason) == (16, "hold")
        assert isinstance(phase, Trial)
        assert phase.ticks == 0
        assert ctrl.state.clock - phase.opened == elapsed
        assert ctrl.state.clock < phase.settled_by()
    assert paused == []

    # flat throughput at the trial window: two holds (ticks 1, 2, or evidence still missing),
    # then the settled trial reverts on the third real tick
    flat = healthy(16, active=16, tok_s=800.0)
    reasons = []
    for _ in range(3):
        limit = ctrl.decide(flat, limit)
        reasons.append(ctrl.last_reason)
    assert reasons == ["hold:ack", "hold:ack", "revert"]
    assert limit == 8


def test_fast_endpoint_completions_before_tick_are_not_parked():
    """active == 0 with successes > 0 delivered real completions: samples record and trials
    advance normally."""
    ctrl = Auto(target_waiting=8, initial=8, min_limit=2, max_limit=32, step=8, seed=0)
    limit = 8
    fast = healthy(8, waiting=4, active=0, successes=4, tok_s=400.0)
    for _ in range(2):
        limit = ctrl.decide(fast, limit)
        assert (limit, ctrl.last_reason) == (8, "hold")
    assert len(ctrl.state.samples) == 2 and ctrl.state.stall_armed
    limit = ctrl.decide(healthy(8, waiting=0, active=0, successes=4, tok_s=400.0), limit)
    assert (limit, ctrl.last_reason) == (16, "trial:up")
    limit = ctrl.decide(healthy(limit, waiting=0, active=0, successes=4, tok_s=400.0), limit)
    assert ctrl.last_reason == "hold:ack"
    phase = ctrl.state.phase
    assert isinstance(phase, Trial) and phase.ticks == 1


def test_overloaded_tick_while_all_rows_parked_still_cuts():
    """Real backpressure still cuts before the parked hold rule runs."""
    ctrl = Auto(target_waiting=8, initial=64, min_limit=2, max_limit=64, step=8, seed=0)
    obs = Obs(inflight=64, backpressure=4, successes=0, active=0, latency_s=1.0)
    assert (ctrl.decide(obs, 64), ctrl.last_reason) == (32, "cut:bp")


def test_brief_active_retries_never_false_cut_stall():
    """Repeated brief on-wire retries over more than the stall patience never trigger cut:stall."""
    ctrl = Auto(target_waiting=8, initial=8, min_limit=2, max_limit=8, step=8, stall_ticks=3, seed=0)
    limit = ctrl.decide(healthy(8, active=8), 8)
    assert limit == 8 and ctrl.state.stall_armed
    patience = ctrl.patience_s(Obs(latency_s=1.0), ctrl.state.latency_s)
    assert patience == 6.0
    retry = Obs(
        inflight=8,
        active=2,
        oldest_active_s=0.1,
        active_retries=2,
        successes=0,
        tok_s=0.0,
        latency_s=1.0,
        waiting=0,
    )
    for _ in range(10):  # 20 s of ticks, well past patience
        limit = ctrl.decide(retry, limit)
        assert limit == 8 and not ctrl.last_reason.startswith("cut")


def test_brief_active_retries_do_not_contaminate_trial_evidence():
    """Brief retry probes (few active slots, 0 completions) never enter throughput samples, so
    a trial opened after them references the healthy 800 tok/s reading and a real 50% drop at
    the trial window reverts instead of being masked by polluted evidence."""
    ctrl = Auto(target_waiting=8, initial=8, min_limit=2, max_limit=32, step=8, seed=0)
    limit = 8
    healthy_obs = healthy(8, waiting=4, active=8)
    for _ in range(2):
        limit = ctrl.decide(healthy_obs, limit)
        assert (limit, ctrl.last_reason) == (8, "hold")
    before_samples = ctrl.state.samples
    retry = Obs(
        waiting=4,
        running=8,
        inflight=8,
        backpressure=0,
        successes=0,
        input_bound=False,
        kv=0.2,
        hits=0.9,
        tok_s=0.0,
        latency_s=1.0,
        active=2,
        oldest_active_s=0.1,
        active_retries=2,
    )
    for _ in range(10):
        limit = ctrl.decide(retry, limit)
        assert (limit, ctrl.last_reason) == (8, "hold")
    assert ctrl.state.samples == before_samples
    limit = ctrl.decide(healthy(8, waiting=0, active=8, tok_s=800.0), limit)
    assert (limit, ctrl.last_reason) == (16, "trial:up")
    trial = ctrl.state.phase
    assert isinstance(trial, Trial)
    assert trial.ref.tok_s == pytest.approx(800.0)
    reasons = []
    for _ in range(3):
        limit = ctrl.decide(healthy(16, waiting=0, active=16, tok_s=400.0), limit)
        reasons.append(ctrl.last_reason)
    assert reasons == ["hold:ack", "hold:ack", "revert"]
    assert limit == 8


def test_brief_active_retries_do_not_advance_or_settle_an_open_trial():
    """Brief retry probes during an open trial neither increment Trial.ticks nor consume the
    trial's settle time."""
    ctrl = Auto(target_waiting=8, initial=8, min_limit=2, max_limit=32, step=8, seed=0)
    limit = 8
    for _ in range(2):
        limit = ctrl.decide(healthy(limit, waiting=4, active=limit), limit)
    limit = ctrl.decide(healthy(limit, waiting=0, active=limit), limit)
    assert (limit, ctrl.last_reason) == (16, "trial:up")
    trial = ctrl.state.phase
    assert isinstance(trial, Trial) and trial.ticks == 0
    elapsed = ctrl.state.clock - trial.opened
    retry = Obs(
        waiting=0,
        running=16,
        inflight=16,
        backpressure=0,
        successes=0,
        input_bound=False,
        kv=0.2,
        hits=0.9,
        tok_s=0.0,
        latency_s=1.0,
        active=2,
        oldest_active_s=0.1,
        active_retries=2,
    )
    for _ in range(10):
        limit = ctrl.decide(retry, limit)
        phase = ctrl.state.phase
        assert (limit, ctrl.last_reason) == (16, "hold")
        assert isinstance(phase, Trial)
        assert phase.ticks == 0
        assert ctrl.state.clock - phase.opened == elapsed
        assert ctrl.state.clock < phase.settled_by()
    assert ctrl.state.samples == ()


@pytest.mark.parametrize("active", [3, 8], ids=["partial", "full"])
def test_genuine_hang_cuts_stall_for_partial_and_full_active_windows(active):
    """A genuinely hung on-wire request older than patience cuts even when other rows are retrying
    or the full window is hung."""
    ctrl = Auto(target_waiting=8, initial=8, min_limit=2, max_limit=8, step=8, stall_ticks=3, seed=0)
    ctrl.decide(healthy(8, active=8), 8)
    patience = ctrl.patience_s(Obs(latency_s=1.0), ctrl.state.latency_s)
    hung = Obs(
        inflight=8,
        active=active,
        oldest_active_s=patience + 1,
        successes=0,
        tok_s=0.0,
        latency_s=1.0,
        waiting=0,
    )
    limit = 8
    reasons = []
    for _ in range(3):
        limit = ctrl.decide(hung, limit)
        reasons.append(ctrl.last_reason)
    assert reasons == ["hold:ack", "hold:ack", "cut:stall"]
    assert limit == 4


@pytest.mark.parametrize(
    ("second_oldest_s", "active_retries"),
    [
        (2.1, 0),
        (1.999, 0),
        (1.999, 1),
    ],
    ids=["older_than_tick", "fresh_just_under_tick", "mixed_fresh_and_retry"],
)
def test_engine_budget_constrained_trial_retains_genuine_zero_ticks(second_oldest_s, active_retries):
    """When an engine budget caps active wire concurrency below 80% of the admitted window
    (e.g. 4 admitted rows, 2 active on TEI permits), genuine zero-completion ticks must stay in
    the sample window whenever at least one active attempt is a fresh first attempt (even if
    younger than one tick or alongside an active retry) so throughput is not biased upward and a
    losing trial reverts."""
    ctrl = Auto(target_waiting=8, initial=2, min_limit=1, max_limit=8, step=2, seed=0)
    limit = 2
    # establish 200 tok/s reference at limit=2 and open a 2 -> 4 trial
    for waiting in (4, 4, 0):
        limit = ctrl.decide(
            Obs(
                waiting=waiting,
                inflight=2,
                active=2,
                oldest_active_s=0.1,
                successes=2,
                tok_s=200.0,
                latency_s=0.2,
            ),
            limit,
        )
    assert (limit, ctrl.last_reason) == (4, "trial:up")
    assert isinstance(ctrl.state.phase, Trial)
    assert ctrl.state.phase.ref.tok_s == pytest.approx(200.0)

    # At least one active attempt is a fresh first attempt (active_retries < active): tick 2 has
    # 0 completions (even with oldest_active_s=1.999 and active_retries=1) and is NOT parked.
    # After dropping sample 0, mean is (0 + 220)/2 = 110 -> reverts to 2.
    first_obs = (
        Obs(waiting=0, inflight=3, active=0, oldest_active_s=None, successes=2, tok_s=200.0, latency_s=0.2)
        if second_oldest_s < 2.0
        else Obs(
            waiting=0, inflight=4, active=2, oldest_active_s=0.1, successes=2, tok_s=200.0, latency_s=0.2
        )
    )
    ticks = [
        first_obs,
        Obs(
            waiting=0,
            inflight=4,
            active=2,
            oldest_active_s=second_oldest_s,
            active_retries=active_retries,
            successes=0,
            tok_s=0.0,
            latency_s=0.2,
        ),
        Obs(waiting=0, inflight=4, active=2, oldest_active_s=0.1, successes=2, tok_s=220.0, latency_s=0.2),
    ]
    reasons = []
    for obs in ticks:
        limit = ctrl.decide(obs, limit)
        reasons.append(ctrl.last_reason)
    assert reasons == ["hold:ack", "hold:ack", "revert"]
    assert limit == 2


def _cut_auto() -> Auto:
    ctrl = Auto(target_waiting=8, initial=64, min_limit=2, max_limit=64, step=8, seed=0)
    ctrl.decide(healthy(64, waiting=4, active=64), 64)
    new = ctrl.decide(healthy(64, waiting=4, active=64, backpressure=64, successes=5), 64)
    assert (new, ctrl.last_reason) == (32, "cut:bp")
    assert isinstance(ctrl.state.phase, Settling)
    return ctrl


def test_settling_drain_uses_oldest_active_when_tracked():
    """Sleeping retries with a stale oldest_s do not block settling when oldest_active_s is None,
    while an active pre-cut POST (oldest_active_s > age) does block settling."""
    cooldown = Obs(
        **healthy(32, waiting=0, active=0, oldest_s=1000.0, oldest_active_s=None, successes=0, tok_s=0.0)
    )
    ctrl = _cut_auto()
    for _ in range(2):  # until clock=8: still inside Settling.until
        new = ctrl.decide(cooldown, 32)
        assert (new, ctrl.last_reason) == (32, "hold:cooldown")
    # clock=10, age=6: until has passed; oldest_active_s is None, so stale oldest_s is ignored
    new = ctrl.decide(cooldown, 32)
    assert (new, ctrl.last_reason) == (32, "hold")
    assert isinstance(ctrl.state.phase, Steady)

    ctrl = _cut_auto()
    for _ in range(2):
        assert ctrl.decide(cooldown, 32) == 32 and ctrl.last_reason == "hold:cooldown"
    # an older on-wire POST predating the cut blocks draining (age 6 <= patience 6)
    active_old = dataclasses.replace(cooldown, active=1, oldest_active_s=7.0)
    assert (ctrl.decide(active_old, 32), ctrl.last_reason) == (32, "hold:cooldown")
    assert isinstance(ctrl.state.phase, Settling)
    # an on-wire POST no older than the cut does not count as pre-cut work
    ctrl = _cut_auto()
    for _ in range(2):
        assert ctrl.decide(cooldown, 32) == 32 and ctrl.last_reason == "hold:cooldown"
    active_fresh = dataclasses.replace(cooldown, active=1, oldest_active_s=6.0)
    assert ctrl.decide(active_fresh, 32) == 32 and ctrl.last_reason != "hold:cooldown"
    assert isinstance(ctrl.state.phase, Steady)


@pytest.mark.internals
def test_standalone_limiter_and_untracked_obs_keep_inflight_fallback():
    """Standalone AdaptiveLimiter stays untracked (active=None) and Auto's untracked behavior is
    unchanged for stall and settling drain."""
    ctrl = Auto(target_waiting=8, initial=8, min_limit=2, max_limit=8, step=8, stall_ticks=3, seed=0)
    ctrl.decide(healthy(8, active=None), 8)
    hang = Obs(
        inflight=8,
        active=None,
        oldest_s=1000.0,
        successes=0,
        tok_s=0.0,
        latency_s=1.0,
        waiting=0,
    )
    limit = 8
    reasons = []
    for _ in range(3):
        limit = ctrl.decide(hang, limit)
        reasons.append(ctrl.last_reason)
    assert reasons == ["hold:ack", "hold:ack", "cut:stall"]
    assert limit == 4

    ctrl = Auto(target_waiting=8, initial=64, min_limit=2, max_limit=64, step=8, seed=0)
    ctrl.decide(healthy(64, waiting=4, active=None), 64)
    ctrl.decide(healthy(64, waiting=4, active=None, backpressure=64, successes=5), 64)
    assert isinstance(ctrl.state.phase, Settling)
    stuck = healthy(32, waiting=0, active=None, oldest_s=1000.0, successes=0, tok_s=0.0)
    for _ in range(2):
        assert ctrl.decide(stuck, 32) == 32 and ctrl.last_reason == "hold:cooldown"
    # untracked fallback: old oldest_s keeps holding cooldown past Settling.until
    assert (ctrl.decide(stuck, 32), ctrl.last_reason) == (32, "hold:cooldown")

    async def go():
        lim = AdaptiveLimiter(Fixed(4))
        assert lim.active == 0 and lim.oldest_active_s is None
        with lim._active_attempt():
            assert lim.active == 1 and lim.oldest_active_s is not None
        assert lim.active == 0 and lim.oldest_active_s is None

        class Recorder(Fixed):
            def __init__(self):
                super().__init__(4)
                self.seen: list[Obs] = []

            def decide(self, obs, limit):
                self.seen.append(as_obs(obs))
                return super().decide(obs, limit)

        untracked = Recorder()
        lim = AdaptiveLimiter(untracked)
        await lim._tick()
        assert untracked.seen[-1].active is None and untracked.seen[-1].oldest_active_s is None

        tracked = Recorder()
        lim = AdaptiveLimiter(tracked, _track_active=True)
        with lim._active_attempt():
            await lim._tick()
        assert tracked.seen[-1].active == 1 and tracked.seen[-1].oldest_active_s is not None

    asyncio.run(go())


# --- transport + AdaptiveClient + _EngineBudget integration tests ----------------------------


@pytest.mark.internals
def test_paced_429_retry_after_sleeps_are_not_stall_cut(monkeypatch):
    """Rows returning paced 429 Retry-After longer than patience, then 200: all rows are parked
    in the gated retry sleep (active == 0) while explicit ticks past patience see no cut:stall,
    and the window is not falsely halved."""
    monkeypatch.setattr(core, "TICK_S", 3600.0)  # drive ticks explicitly, not from the loop
    attempts: dict[str, int] = defaultdict(int)
    sleepers = 0
    all_sleeping = asyncio.Event()
    release_sleep = asyncio.Event()

    async def gated_sleep(breaker, seconds):
        nonlocal sleepers
        sleepers += 1
        if sleepers == 4:
            all_sleeping.set()
        await release_sleep.wait()

    monkeypatch.setattr(transport.Breaker, "sleep", gated_sleep)

    class RecordingAuto(Auto):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.seen_obs: list[Obs] = []

        def decide(self, obs, limit):
            self.seen_obs.append(as_obs(obs))
            return super().decide(obs, limit)

    async def respond(stub, url, body):
        row = (body or {}).get("text", "?")
        attempts[row] += 1
        if row == "warmup":
            return _ok_reply()
        if attempts[row] == 1:
            return Reply(429, {"retry-after": "0.15"}, b"quota")
        return _ok_reply()

    auto = RecordingAuto(initial=4, min_limit=2, max_limit=4, stall_ticks=2, seed=0)
    client, stub = _stub_client(auto, respond)

    async def go():
        async with client:
            resp, fail = await client.send(make_json_request("/r", {"text": "warmup"}))
            assert fail is None and resp is not None
            await client.limiter._tick()  # arms the stall detector and records the warmup completion
            rows = [
                asyncio.create_task(client.send(make_json_request("/r", {"text": f"row-{i}"})))
                for i in range(4)
            ]
            await all_sleeping.wait()
            assert client.limiter.active == 0 and client.limiter.oldest_active_s is None
            assert client.limiter.inflight == 4
            # explicit ticks well past the stall patience while every row is parked in retry sleep
            for _ in range(4):
                await asyncio.sleep(0.05)
                await client.limiter._tick()
                assert client.limiter.active == 0 and client.limiter.oldest_active_s is None
            reasons = [t["reason"] for t in client.limiter.ticks]
            assert "cut:stall" not in reasons
            assert set(reasons) <= {"hold", "hold:ack"}
            assert all(t["limit"] == 4 for t in client.limiter.ticks)
            release_sleep.set()
            results = await asyncio.gather(*rows)
            assert all(f is None and r is not None for r, f in results)
            assert client.limiter.limit == 4
            assert client.limiter.active == 0 and client.limiter.oldest_active_s is None

    asyncio.run(go())
    assert attempts["warmup"] == 1
    assert all(attempts[f"row-{i}"] == 2 for i in range(4))
    assert stub.active_at_post and all(a >= 1 for a in stub.active_at_post)
    parked = [o for o in auto.seen_obs if o.active == 0 and o.inflight == 4 and o.successes == 0]
    assert len(parked) >= 4, "explicit ticks did not observe the parked retry sleep"


@pytest.mark.internals
def test_reentry_does_not_attribute_queued_send_to_new_limiter():
    """A send queued on the old limiter before re-entry keeps using the old limiter's registry:
    the replacement limiter's active count stays 0 while the old send is on the wire."""

    async def go():
        first_started, first_release = asyncio.Event(), asyncio.Event()
        second_started, second_release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def respond(stub, url, body):
            nonlocal calls
            calls += 1
            if calls == 1:
                first_started.set()
                await first_release.wait()
            else:
                second_started.set()
                await second_release.wait()
            return _ok_reply()

        client, old_stub = _stub_client(Fixed(1), respond)
        old_limiter = client.limiter
        old_stub.limiter = old_limiter

        async with client:
            first = asyncio.create_task(client.send(make_json_request("/r", {"text": "first"})))
            await first_started.wait()
            queued = asyncio.create_task(client.send(make_json_request("/r", {"text": "queued"})))
            for _ in range(5):
                await asyncio.sleep(0)
            assert old_limiter.inflight == 1  # the queued send waits on the old limiter's slot

        # re-entering the client rebuilds its HTTP client, breaker and limiter
        async with client:
            assert client.limiter is not old_limiter
            new_calls = 0

            async def fail_if_called(stub, url, body):
                nonlocal new_calls
                new_calls += 1
                second_started.set()  # wake waiter immediately so a regression fails fast, never by timeout
                raise AssertionError("stale queued send must not dispatch on replacement HTTP client")

            new_stub = _StubHttp(fail_if_called)
            client._client = new_stub
            first_release.set()
            _, fail = await first
            assert fail is None
            await second_started.wait()
            assert calls == 2
            assert new_calls == 0
            assert client.limiter.active == 0
            assert old_limiter.active == 1
            second_release.set()
            _, fail = await queued
            assert fail is None
            assert calls == 2 and new_calls == 0
            assert old_limiter.active == 0 and client.limiter.active == 0
            assert old_limiter.inflight == 0 and client.limiter.inflight == 0

    asyncio.run(go())


@pytest.mark.internals
def test_cancelling_inflight_uncapped_send_leaks_no_active_token():
    async def go():
        started, never = asyncio.Event(), asyncio.Event()

        async def respond(stub, url, body):
            started.set()
            await never.wait()

        client, _ = _stub_client(Fixed(4), respond)
        async with client:
            task = asyncio.create_task(client.send(make_json_request("/r", {})))
            await started.wait()
            assert client.limiter.active == 1
            assert client.limiter.active_retries == 0
            assert client.limiter.oldest_active_s is not None
            assert client.limiter.inflight == 1
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert client.limiter.active == 0
            assert client.limiter.oldest_active_s is None
            assert client.limiter.inflight == 0

    asyncio.run(go())


@pytest.mark.internals
def test_cancelling_inflight_capped_retry_leaks_no_active_token(monkeypatch):
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.0)

    async def go():
        started, never = asyncio.Event(), asyncio.Event()
        calls = 0

        async def respond(stub, url, body):
            nonlocal calls
            calls += 1
            if calls == 1:
                return Reply(503, {}, b"down")
            started.set()
            await never.wait()

        client, _ = _stub_client(Fixed(4), respond)
        client.retry_budget_s = 60.0
        async with client:
            task = asyncio.create_task(client.send(make_json_request("/r", {})))
            await started.wait()
            assert calls == 2
            assert client.limiter.active == 1
            assert client.limiter.active_retries == 1
            assert client.limiter.oldest_active_s is not None
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert client.limiter.active == 0
            assert client.limiter.active_retries == 0
            assert client.limiter.oldest_active_s is None
            assert client.limiter.inflight == 0

    asyncio.run(go())


@pytest.mark.internals
def test_attempt_timeout_leaks_no_active_token(monkeypatch):
    """The retry attempt's capped timeout cancels and drains it without leaking an active token.
    An event confirms attempt 2 is on the wire before the cap fires; a fake transport clock
    leaves a deterministic remaining budget for the retry cap without wall-clock races."""
    monkeypatch.setattr(transport, "BACKOFF_BASE_S", 0.0)
    budget = 10.0
    remaining = 0.05

    class FakeClock:
        def __init__(self):
            self.t = 0.0

        def monotonic(self):
            return self.t

        def time(self):
            return self.t

    clock = FakeClock()
    monkeypatch.setattr(transport, "time", clock)

    async def go():
        attempt2_started, attempt2_block = asyncio.Event(), asyncio.Event()
        calls = 0

        async def respond(stub, url, body):
            nonlocal calls
            calls += 1
            if calls == 1:
                clock.t = budget - remaining  # attempt 1 spends the budget but leaves the retry cap
                return Reply(503, {}, b"down")
            attempt2_started.set()
            try:
                await attempt2_block.wait()  # hangs until the retry cap cancels it
            except asyncio.CancelledError:
                clock.t = budget  # the cap consumed the remaining budget
                raise

        client, _ = _stub_client(Fixed(4), respond)
        client.retry_budget_s = budget
        async with client:
            task = asyncio.create_task(client.send(make_json_request("/r", {})))
            await attempt2_started.wait()
            assert calls == 2
            assert client.limiter.active == 1
            assert client.limiter.oldest_active_s is not None
            resp, fail = await task
            assert resp is None and fail is not None
            assert client.limiter.active == 0
            assert client.limiter.oldest_active_s is None
            assert client.limiter.inflight == 0

    asyncio.run(go())


@pytest.mark.internals
def test_engine_budget_wait_is_inflight_not_active():
    """Rows waiting in _EngineBudget.hold() before posting hold a slot (inflight) but are not
    active until on the wire; normal exit leaks nothing."""

    async def go():
        started, release = asyncio.Event(), asyncio.Event()
        calls = 0

        async def respond(stub, url, body):
            nonlocal calls
            calls += 1
            if calls == 1:
                started.set()
                await release.wait()
            return _ok_reply()

        client, stub = _stub_client(Fixed(4), respond)
        budget = _EngineBudget(Capacity(2, False, "tei"))
        async with client:
            client._budget = budget
            first = asyncio.create_task(client.send(make_json_request("/embed", {"inputs": ["a", "b"]})))
            await started.wait()
            second = asyncio.create_task(client.send(make_json_request("/embed", {"inputs": ["c"]})))
            for _ in range(5):
                await asyncio.sleep(0)
            assert client.limiter.inflight == 2
            assert client.limiter.active == 1
            assert stub.posts == 1
            release.set()
            results = await asyncio.gather(first, second)
            assert all(f is None and r is not None for r, f in results)
            assert client.limiter.inflight == 0
            assert client.limiter.active == 0
            assert client.limiter.oldest_active_s is None
            assert budget.free == 2

    asyncio.run(go())


@pytest.mark.internals
def test_engine_budget_wait_cancellation_leaks_nothing():
    async def go():
        started, never = asyncio.Event(), asyncio.Event()

        async def respond(stub, url, body):
            started.set()
            await never.wait()

        client, stub = _stub_client(Fixed(4), respond)
        budget = _EngineBudget(Capacity(2, False, "tei"))
        async with client:
            client._budget = budget
            on_wire = asyncio.create_task(client.send(make_json_request("/embed", {"inputs": ["a", "b"]})))
            await started.wait()
            waiting = asyncio.create_task(client.send(make_json_request("/embed", {"inputs": ["c"]})))
            for _ in range(5):
                await asyncio.sleep(0)
            assert client.limiter.inflight == 2
            assert client.limiter.active == 1
            assert stub.posts == 1
            waiting.cancel()
            with pytest.raises(asyncio.CancelledError):
                await waiting
            assert client.limiter.inflight == 1
            assert client.limiter.active == 1
            assert client.limiter.oldest_active_s is not None
            on_wire.cancel()
            with pytest.raises(asyncio.CancelledError):
                await on_wire
            assert client.limiter.inflight == 0
            assert client.limiter.active == 0
            assert client.limiter.oldest_active_s is None
            assert budget.free == 2

    asyncio.run(go())


@pytest.mark.internals
@given(
    n_rows=st.integers(2, 8),
    cancel_mask=st.integers(0, 255),
    units=st.lists(st.integers(1, 3), min_size=8, max_size=8),
    seed=st.integers(0, 2**16),
)
@settings(max_examples=25, deadline=None)
def test_active_attempts_never_exceed_inflight_and_drain_on_finish_or_cancel(
    n_rows, cancel_mask, units, seed
):
    """Randomized concurrency check over AdaptiveLimiter._active_attempt() + _EngineBudget +
    slot(): active <= inflight always, and active drops to 0 when all tasks finish or cancel."""

    async def go():
        gate = asyncio.Event()
        entered = 0

        async def respond(stub, url, body):
            nonlocal entered
            entered += 1
            await gate.wait()
            return _ok_reply()

        client, _ = _stub_client(Fixed(n_rows), respond)
        budget = _EngineBudget(Capacity(3, False, "tei"))
        async with client:
            client._budget = budget
            tasks = [
                asyncio.create_task(
                    client.send(make_json_request("/embed", {"inputs": [f"x{j}" for j in range(units[i])]}))
                )
                for i in range(n_rows)
            ]
            for _ in range(8):
                await asyncio.sleep(0)
                assert client.limiter.active <= client.limiter.inflight
            assert entered >= 1
            for i, task in enumerate(tasks):
                if cancel_mask >> i & 1:
                    task.cancel()
            for _ in range(5):
                await asyncio.sleep(0)
                assert client.limiter.active <= client.limiter.inflight
            gate.set()
            outcomes = await asyncio.gather(*tasks, return_exceptions=True)
            for i, outcome in enumerate(outcomes):
                if cancel_mask >> i & 1:
                    assert isinstance(outcome, asyncio.CancelledError), (i, outcome)
                else:
                    assert isinstance(outcome, tuple), outcome
                    resp, fail = outcome
                    assert fail is None and resp is not None
            assert client.limiter.active == 0
            assert client.limiter.oldest_active_s is None
            assert client.limiter.inflight == 0
            assert budget.free == budget.total

    asyncio.run(go())
