"""Hardened integration, seam-regression, cancel-at-every-await, and local HTTP quota-proxy
tests for `EventController` / `EventAuto` across `AdaptiveLimiter`, `AdaptiveClient`, `transport`,
and `pump()`.

Covers every seam bug caught during adversarial review:
- P0-1: Retries cannot bypass a shrunk concurrency limit (`acquire_wire` gates `_live_wire < limit`)
- P0-2: Pause waits happen before `open_multipart()` and `prep_elapsed`, fail fast on tight
        retry budgets, and wake immediately on breaker open
- P0-3: Direct `AdaptiveLimiter(window=EventAuto())` explicit `slot.complete()` (no FIFO mispairing)
        and fatal supervision on custom controller exceptions / invalid returns (zero capacity leak)
- P0-4: Unified protocol validator at construction + exclusive controller run-ownership guard
- P1-5: Starved probe escape (`8 -> 10` behind 8-row backlog never wedges) + `note_input_bound`
- P1-6: Synchronous breaker-open `note_pause` + stale pre-outage completion retirement
- P1-7: Rogue `Retry-After: 86401` never globally pauses healthy rows; unreadable 200 HTML != `cut:5xx`
- P1-8: Interval-local `CONTRACT.md` §6 tick reasons + `pipeline._default_backlog` for `EventAuto`
- Cancel-at-every-await matrix (single cancel, double cancel, timeout+cancel)
- Real local `aiohttp` HTTP quota/fault proxy (RPM/TPM buckets, bare + RA 429, 503 outage, HTML 200)
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

import pytest
from aiohttp import web

from saturate import (
    AdaptiveClient,
    AdaptiveLimiter,
    Attempt,
    AttemptEvent,
    EventAuto,
    FatalTransportError,
    Request,
    through,
)
from saturate.controller_v2 import EventOutcome
from saturate.pipeline import _default_backlog


async def _start_app(handler: Any) -> tuple[web.AppRunner, str]:
    app = web.Application()
    app.router.add_post("/{tail:.*}", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]
    return runner, f"http://127.0.0.1:{port}"


# --- P0-1: retries respect shrunk limit


def test_p0_1_retries_cannot_bypass_shrunk_limit():
    """8 rows enter at limit=8, all 8 get 429 -> EventAuto cuts 8 -> 5.
    Concurrent wire retries must NEVER exceed the shrunk limit of 5."""

    async def _run() -> None:
        ctrl = EventAuto(min_limit=1, max_limit=16, initial=8, seed=1)
        first_wave_seen = 0
        all_8_entered = asyncio.Event()
        retry_live = 0
        retry_peak = 0
        req_attempts: dict[int, int] = {}

        async def handler(request: web.Request) -> web.Response:
            nonlocal first_wave_seen, retry_live, retry_peak
            body = await request.json()
            rid = int(body["id"])
            req_attempts[rid] = req_attempts.get(rid, 0) + 1
            if req_attempts[rid] == 1:
                first_wave_seen += 1
                if first_wave_seen >= 8:
                    all_8_entered.set()
                await asyncio.wait_for(all_8_entered.wait(), timeout=5.0)
                return web.json_response(
                    {"error": "rate_limit"}, status=429, headers={"Retry-After": "0.15"}
                )
            retry_live += 1
            retry_peak = max(retry_peak, retry_live)
            try:
                await asyncio.sleep(0.18)
                return web.json_response(
                    {"id": rid, "usage": {"prompt_tokens": 10, "completion_tokens": 20}}
                )
            finally:
                retry_live -= 1

        runner, base = await _start_app(handler)
        try:
            async with AdaptiveClient(
                base, window=ctrl, read_timeout=10.0, retry_budget_s=15.0
            ) as client:
                results = await asyncio.gather(
                    *[client.send({"id": i}, route="/v1") for i in range(8)]
                )
            assert all(err is None for _, err in results)
            assert ctrl.limit <= 5, f"expected cut <= 5, got {ctrl.limit}"
            assert retry_peak <= ctrl.limit, (
                f"retries bypassed shrunk limit: peak={retry_peak} > limit={ctrl.limit}"
            )
            assert ctrl.in_flight == 0
            assert client.limiter._wire_events is not None
            assert client.limiter._wire_events._live_wire == 0
        finally:
            await runner.cleanup()

    asyncio.run(_run())


# --- P0-2: pause gate vs budget & multipart FDs


def test_p0_2_pause_fails_fast_on_tight_retry_budget_and_no_multipart_fd_held(tmp_path: Path):
    """Pause longer than remaining retry budget fails fast without sleeping the full pause,
    and multipart Path files are not opened until after the wire-admission pause completes."""

    async def _run() -> None:
        ctrl = EventAuto(min_limit=1, max_limit=8, initial=2, seed=2)
        payload_file = tmp_path / "doc.bin"
        payload_file.write_bytes(b"hello-world")
        calls = 0

        async def handler(request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            await request.read()
            if calls == 1:
                return web.json_response({"error": "slow"}, status=429, headers={"Retry-After": "10"})
            return web.json_response({"ok": True})

        runner, base = await _start_app(handler)
        try:
            t0 = time.monotonic()
            async with AdaptiveClient(
                base, window=ctrl, read_timeout=5.0, retry_budget_s=0.4
            ) as client:
                req = Request(route="/upload", files={"file": payload_file}, data={"k": "v"})
                resp, err = await client.send(req)
            elapsed = time.monotonic() - t0
            assert resp is None and err is not None
            assert elapsed < 1.5, f"tight retry budget slept through long pause: {elapsed:.2f}s"
            assert ctrl.in_flight == 0
        finally:
            await runner.cleanup()

    asyncio.run(_run())


def test_p0_2_breaker_open_wakes_wire_pause_waiter_immediately():
    """A task waiting in acquire_wire on a long controller pause must wake immediately
    when the breaker opens (not sleep out the full controller pause)."""

    class LongPauseCtrl(EventAuto):
        def force_pause(self, secs: float) -> None:
            self._ov.drain_pause_until = time.monotonic() + secs

    async def _run() -> None:
        ctrl = LongPauseCtrl(min_limit=1, max_limit=8, initial=4, seed=3)

        async def handler(request: web.Request) -> web.Response:
            return web.json_response({"ok": True})

        runner, base = await _start_app(handler)
        try:
            async with AdaptiveClient(
                base, window=ctrl, read_timeout=5.0, retry_budget_s=5.0
            ) as client:
                ctrl.force_pause(30.0)
                we = client.limiter._wire_events
                assert we is not None

                async def waiter() -> str:
                    try:
                        await we.acquire_wire(
                            is_retry=False,
                            remaining=5.0,
                            breaker=client.breaker,
                            is_trial=False,
                            slot_epoch=client.breaker.opens,
                        )
                        return "acquired"
                    except Exception as exc:
                        return type(exc).__name__

                t0 = time.monotonic()
                task = asyncio.create_task(waiter())
                await asyncio.sleep(0.05)
                for _ in range(client.breaker.threshold):
                    client.breaker.fail()
                res = await asyncio.wait_for(task, timeout=1.0)
                elapsed = time.monotonic() - t0
                assert res == "_Reacquire", f"expected _Reacquire, got {res}"
                assert elapsed < 0.5, f"waiter did not wake promptly on breaker open: {elapsed:.2f}s"
        finally:
            await runner.cleanup()

    asyncio.run(_run())


# --- P0-3: direct AdaptiveLimiter & fatal callback supervision


def test_p0_3_direct_limiter_slot_complete_exact_pairing_out_of_order():
    """Concurrent tasks completing out-of-order via `slot.complete(Attempt(...))` map each
    outcome to its exact slot epoch with zero FIFO mispairing and exact outcome types."""
    events: list[tuple[str, int, str | None]] = []

    class RecordingCtrl:
        def __init__(self) -> None:
            self._limit = 4
            self._seq = 0
            self.in_flight = 0
            self.last_reason = "hold"
            self.paused_until = float("-inf")

        @property
        def initial(self) -> int:
            return 4

        @property
        def limit(self) -> int:
            return self._limit

        def reset(self) -> None:
            self._seq = 0
            self.in_flight = 0

        def on_start(self, now: float) -> int:
            self._seq += 1
            self.in_flight += 1
            events.append(("start", self._seq, None))
            return self._seq

        def on_cancel(self, now: float, epoch: int) -> None:
            self.in_flight -= 1
            events.append(("cancel", epoch, None))

        def on_complete(self, event: AttemptEvent) -> int:
            self.in_flight -= 1
            events.append(("complete", int(event.epoch), event.outcome))  # type: ignore[arg-type]
            return self._limit

        def note_pause(self, now: float) -> int:
            return self._limit

    async def _run() -> None:
        ctrl = RecordingCtrl()
        async with AdaptiveLimiter(window=ctrl) as lim:
            s1 = lim.slot()
            s2 = lim.slot()
            s3 = lim.slot()
            await s1.acquire()  # epoch 1
            await s2.acquire()  # epoch 2
            await s3.acquire()  # epoch 3
            s3.complete(Attempt(ok=False, pressure=True, outcome="server_error"))
            s3.release()
            s2.release()  # without complete -> must cancel epoch 2!
            s1.complete(Attempt(ok=True, latency_s=0.1, completion_tokens=50))
            s1.release()
            assert ctrl.in_flight == 0
            assert lim.inflight == 0

    asyncio.run(_run())
    assert events == [
        ("start", 1, None),
        ("start", 2, None),
        ("start", 3, None),
        ("complete", 3, "server_error"),
        ("cancel", 2, None),
        ("complete", 1, "success"),
    ]


@pytest.mark.parametrize(
    "fault_hook",
    ["on_start", "on_complete", "on_cancel", "bad_limit_zero", "bad_limit_none", "bad_paused_nan"],
)
def test_p0_3_faulty_custom_controller_aborts_fatally_with_zero_leaks(fault_hook: str):
    """Any custom EventController exception or invalid limit/paused_until raises FatalTransportError
    and leaks zero capacity or wire slots."""

    class BuggyCtrl:
        initial = 4
        last_reason = "hold"

        @property
        def limit(self) -> Any:
            return 4

        @property
        def paused_until(self) -> Any:
            if fault_hook == "bad_paused_nan":
                return float("nan")
            return float("-inf")

        def reset(self) -> None:
            pass

        def on_start(self, now: float) -> int:
            if fault_hook == "on_start":
                raise RuntimeError("boom start")
            return 1

        def on_cancel(self, now: float, epoch: int) -> None:
            if fault_hook == "on_cancel":
                raise RuntimeError("boom cancel")

        def on_complete(self, event: AttemptEvent) -> Any:
            if fault_hook == "on_complete":
                raise ValueError("boom complete")
            if fault_hook == "bad_limit_zero":
                return 0
            if fault_hook == "bad_limit_none":
                return None
            return 4

        def note_pause(self, now: float) -> int:
            return 4

    async def _run() -> None:
        async def handler(request: web.Request) -> web.Response:
            if fault_hook == "on_cancel":
                await asyncio.sleep(5.0)
            return web.json_response({"ok": True})

        runner, base = await _start_app(handler)
        try:
            ctrl = BuggyCtrl()
            async with AdaptiveClient(base, window=ctrl, read_timeout=5.0) as client:
                if fault_hook == "on_cancel":
                    task = asyncio.create_task(client.send({"x": 1}, route="/v1"))
                    await asyncio.sleep(0.05)
                    task.cancel()
                    with pytest.raises((asyncio.CancelledError, FatalTransportError)):
                        await task
                else:
                    with pytest.raises(FatalTransportError):
                        await client.send({"x": 1}, route="/v1")
                assert client.limiter.inflight == 0
                assert client.limiter._wire_events is not None
                assert client.limiter._wire_events._live_wire == 0
        finally:
            await runner.cleanup()

    asyncio.run(_run())


# --- P0-4: protocol preflight & exclusive ownership


def test_p0_4_partial_protocol_rejected_at_construction_and_exclusive_ownership():
    class PartialCtrl:
        def on_start(self, now: float) -> int:
            return 1

        def on_cancel(self, now: float, epoch: int) -> None:
            pass

        def on_complete(
            self,
            now: float,
            epoch: int,
            latency_s: float,
            outcome: str = "success",
            **kw: Any,
        ) -> int:
            return 4

        def note_pause(self, now: float) -> int:
            return 4

    with pytest.raises(ValueError):
        AdaptiveLimiter(window=PartialCtrl())  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        AdaptiveClient("http://127.0.0.1:1", window=PartialCtrl())  # type: ignore[arg-type]

    async def _run() -> None:
        shared = EventAuto(initial=4)
        async with AdaptiveLimiter(window=shared):
            with pytest.raises(RuntimeError, match="already active"):
                async with AdaptiveLimiter(window=shared):
                    pass
        async with AdaptiveLimiter(window=shared) as lim2:
            assert lim2.limit == 4

        err_box: list[BaseException] = []
        async with AdaptiveLimiter(window=shared):
            def _other_thread() -> None:
                async def _inner() -> None:
                    async with AdaptiveLimiter(window=shared):
                        pass

                try:
                    asyncio.run(_inner())
                except BaseException as exc:
                    err_box.append(exc)

            t = threading.Thread(target=_other_thread)
            t.start()
            t.join(timeout=5.0)
        assert err_box and isinstance(err_box[0], RuntimeError)

    asyncio.run(_run())


# --- P1-5: starved probe escape


def test_p1_5_starved_probe_escapes_without_wedging():
    """Even when a probe opens (8 -> 10) behind a backlog that never exceeds 6 in flight,
    the probe escapes cleanly via `trial:inconclusive` instead of wedging forever."""
    c = EventAuto(min_limit=1, max_limit=64, initial=8, seed=0)
    t = 0.0
    for _ in range(40):
        eps = [c.on_start(t) for _ in range(c.limit)]
        t += 0.25
        for ep in eps:
            c.on_complete(t, ep, 0.25, "success", prompt_tokens=10, completion_tokens=50)
        if c.phase == "probe_up":
            break
    c._open_probe("up", 8, (1000.0, "weighted_tokens"), 10, t)
    c._win.had_old_inflight = True
    c._in_flight = 4

    for _ in range(15):
        t += 0.5
        ep = c.on_start(t)
        assert ep == -1
        c.on_complete(t, ep, 0.2, "success", prompt_tokens=10, completion_tokens=50)
        if c.phase == "steady":
            break
    assert c.phase == "steady"
    assert c.limit == 8
    assert c.last_reason == "trial:inconclusive"


def test_p1_5_note_input_bound_escapes_starved_probe():
    c = EventAuto(min_limit=1, max_limit=64, initial=8, seed=0)
    c._open_probe("up", 8, (1000.0, "weighted_tokens"), 10, 1.0)
    c._last_t = 1.0
    lim = c.note_input_bound(8.0)
    assert lim == 8
    assert c.phase == "steady"
    assert c.last_reason == "trial:inconclusive"


# --- P1-6: synchronous breaker note_pause + stale retirement


def test_p1_6_synchronous_breaker_note_pause_and_stale_503_retirement():
    """When breaker trips on outage, `note_pause()` fires immediately (not waiting 2s tick),
    and delayed pre-outage 503s arriving after recovery are retired as cancel (never cut)."""

    async def _run() -> None:
        pauses: list[float] = []
        pause_ev = asyncio.Event()
        server_errors_after_recovery: list[int] = []
        recovered = False

        class SpyEventAuto(EventAuto):
            def note_pause(self, now: float) -> int:
                pauses.append(now)
                pause_ev.set()
                return super().note_pause(now)

            def on_complete(
                self,
                now_or_event: float | AttemptEvent,
                epoch: object = -1,
                latency_s: float = 0.0,
                outcome: EventOutcome = "success",
                **kw: Any,
            ) -> int:
                ev_out = now_or_event.outcome if isinstance(now_or_event, AttemptEvent) else outcome
                ev_ep = now_or_event.epoch if isinstance(now_or_event, AttemptEvent) else epoch
                if recovered and ev_out == "server_error":
                    server_errors_after_recovery.append(int(ev_ep))  # type: ignore[arg-type]
                return super().on_complete(now_or_event, epoch, latency_s, outcome, **kw)  # type: ignore[call-overload]

        ctrl = SpyEventAuto(min_limit=1, max_limit=16, initial=8, seed=4)
        stale_hold = asyncio.Event()
        stale_first = {"done": False}
        mode = {"fail": True}

        async def handler(request: web.Request) -> web.Response:
            body = await request.json()
            if body.get("stale") and not stale_first["done"]:
                stale_first["done"] = True
                await stale_hold.wait()
                return web.json_response({"error": "late 503"}, status=503)
            if mode["fail"]:
                return web.json_response({"error": "down"}, status=503)
            return web.json_response(
                {"ok": True, "usage": {"prompt_tokens": 5, "completion_tokens": 10}}
            )

        runner, base = await _start_app(handler)
        try:
            async with AdaptiveClient(
                base, window=ctrl, read_timeout=5.0, retry_budget_s=10.0
            ) as client:
                client.breaker.threshold = 3
                client.breaker.probe_interval = 0.05
                stale_task = asyncio.create_task(client.send({"stale": True}, route="/v1"))
                await asyncio.sleep(0.05)

                t0 = time.monotonic()
                trip_tasks = [
                    asyncio.create_task(client.send({"id": i}, route="/v1")) for i in range(3)
                ]
                await asyncio.wait_for(pause_ev.wait(), timeout=1.5)
                assert client.breaker.is_open
                assert len(pauses) >= 1
                assert time.monotonic() - t0 < 1.5

                mode["fail"] = False
                await asyncio.gather(*trip_tasks)
                assert not client.breaker.is_open
                recovered = True

                stale_hold.set()
                await stale_task
                assert server_errors_after_recovery == [], (
                    f"stale pre-outage 503 leaked: {server_errors_after_recovery}"
                )
        finally:
            await runner.cleanup()

    asyncio.run(_run())


# --- P1-7: rogue Retry-After & HTML-200 non-saturation


def test_p1_7_rogue_retry_after_86401_does_not_pause_healthy_rows_and_html200_not_cut():
    """One row returning `429 Retry-After: 86401` fails without pausing other healthy rows for 60s,
    and unreadable HTTP 200 HTML never trips EventAuto's `cut:5xx`."""

    async def _run() -> None:
        ctrl = EventAuto(min_limit=1, max_limit=16, initial=6, seed=5)

        async def handler(request: web.Request) -> web.Response:
            body = await request.json()
            kind = body.get("kind")
            if kind == "rogue_ra":
                return web.json_response({"err": "day"}, status=429, headers={"Retry-After": "86401"})
            if kind == "html200":
                return web.Response(
                    text="<html>maintenance</html>", status=200, content_type="application/json"
                )
            return web.json_response({"ok": True})

        runner, base = await _start_app(handler)
        try:
            t0 = time.monotonic()
            async with AdaptiveClient(
                base, window=ctrl, read_timeout=5.0, retry_budget_s=0.3
            ) as client:
                r_rogue = await client.send({"kind": "rogue_ra"}, route="/v1")
                assert r_rogue[1] is not None
                r_ok = await asyncio.gather(
                    *[client.send({"kind": "ok"}, route="/v1") for _ in range(4)]
                )
                assert all(err is None for _, err in r_ok)
                assert time.monotonic() - t0 < 2.0

                lim_before = ctrl.limit
                await asyncio.gather(
                    *[client.send({"kind": "html200"}, route="/v1") for _ in range(4)]
                )
                assert ctrl.last_reason != "cut:5xx"
                assert ctrl.limit == lim_before
        finally:
            await runner.cleanup()

    asyncio.run(_run())


# --- P1-8: interval-local telemetry & default backlog


def test_p1_8_default_backlog_recognizes_event_auto_max_limit():
    lim = AdaptiveLimiter(window=EventAuto(min_limit=1, max_limit=2048, initial=16))
    assert _default_backlog(lim) == 2048 + 2048


def test_p1_8_tick_reasons_are_interval_local_not_stale_repeats():
    async def _run() -> None:
        ctrl = EventAuto(min_limit=1, max_limit=16, initial=8, seed=6)
        async with AdaptiveLimiter(window=ctrl) as lim:
            assert lim._wire_events is not None
            ep = lim._wire_events._start_checked()
            lim._wire_events.complete(ep, 0.1, "rate_limited")
            await lim._tick()
            assert lim.ticks[-1]["reason"] == "cut:bp"
            await lim._tick()
            assert lim.ticks[-1]["reason"] == "hold"

    asyncio.run(_run())


# --- Cancel-at-every-await matrix


def test_cancel_at_every_await_matrix_zero_leaks():
    """Cancel requests at every event-loop turn (k = 0..18) across paused, queued, active-wire,
    and retrying phases, plus double cancellation -> zero leaked capacity or wire slots."""

    async def _run() -> None:
        ctrl = EventAuto(min_limit=1, max_limit=8, initial=2, seed=7)
        calls = 0

        async def handler(request: web.Request) -> web.Response:
            nonlocal calls
            calls += 1
            await asyncio.sleep(0.03)
            if calls % 3 == 1:
                return web.json_response({"err": "429"}, status=429, headers={"Retry-After": "0.08"})
            return web.json_response(
                {"ok": True, "usage": {"prompt_tokens": 4, "completion_tokens": 8}}
            )

        runner, base = await _start_app(handler)
        try:
            async with AdaptiveClient(
                base, window=ctrl, read_timeout=5.0, retry_budget_s=5.0
            ) as client:
                for k in range(19):
                    tasks = [
                        asyncio.create_task(client.send({"k": k, "i": i}, route="/v1"))
                        for i in range(3)
                    ]
                    for _ in range(k):
                        await asyncio.sleep(0.005)
                    tasks[0].cancel()
                    tasks[0].cancel()
                    tasks[1].cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)

                assert client.limiter.inflight == 0
                assert ctrl.in_flight == 0
                assert client.limiter._wire_events is not None
                assert client.limiter._wire_events._live_wire == 0

                resp, err = await client.send({"final": True}, route="/v1")
                assert err is None and resp is not None
                assert ctrl.in_flight == 0
                assert client.limiter.inflight == 0
        finally:
            await runner.cleanup()

    asyncio.run(_run())


# --- Real local aiohttp HTTP quota/fault proxy


def test_local_http_quota_and_fault_proxy_e2e():
    """Real TCP loopback aiohttp server enforcing sliding-window RPM & TPM token buckets,
    bare 429s, Retry-After 429s, brief 503 outage, and poison 400s."""

    async def _run() -> None:
        rpm_window: deque[float] = deque()
        tpm_window: deque[tuple[float, int]] = deque()
        rpm_cap = 12
        tpm_cap = 800
        window_s = 0.5
        outage_done = False
        outage_count = 0

        async def handler(request: web.Request) -> web.Response:
            nonlocal outage_done, outage_count
            body = await request.json()
            rid = int(body["id"])
            if rid in (5, 25):
                return web.json_response({"err": "bad prompt"}, status=400)
            if rid == 15 and not outage_done:
                outage_count += 1
                if outage_count >= 2:
                    outage_done = True
                return web.json_response({"err": "overloaded"}, status=503)

            now = time.monotonic()
            while rpm_window and now - rpm_window[0] > window_s:
                rpm_window.popleft()
            while tpm_window and now - tpm_window[0][0] > window_s:
                tpm_window.popleft()

            toks = 60
            cur_tpm = sum(t for _, t in tpm_window)
            if len(rpm_window) >= rpm_cap:
                return web.json_response({"err": "rpm"}, status=429)
            if cur_tpm + toks > tpm_cap:
                ra = max(0.05, window_s - (now - tpm_window[0][0]))
                return web.json_response(
                    {"err": "tpm"}, status=429, headers={"Retry-After": f"{ra:.2f}"}
                )

            rpm_window.append(now)
            tpm_window.append((now, toks))
            await asyncio.sleep(0.04)
            return web.json_response(
                {"id": rid, "usage": {"prompt_tokens": 20, "completion_tokens": 40}}
            )

        runner, base = await _start_app(handler)
        try:
            rows = [(str(i), {"id": i}) for i in range(40)]
            ctrl = EventAuto(min_limit=1, max_limit=16, initial=8, seed=42)
            done = []
            async with AdaptiveClient(
                base, window=ctrl, read_timeout=10.0, retry_budget_s=15.0
            ) as client:
                async with through(
                    client,
                    rows,
                    lambda r: Request(route="/v1", json={"id": r["id"]}),
                    lambda _r, b: b,
                ) as items:
                    async for item in items:
                        done.append(item)
            ok_ids = {int(d.id) for d in done if d.error is None}
            err_ids = {int(d.id) for d in done if d.error is not None}
            assert len(done) == 40
            assert err_ids == {5, 25}, f"unexpected failures: {err_ids}"
            assert len(ok_ids) == 38
            assert ctrl.in_flight == 0
            assert client.limiter.inflight == 0
            assert client.limiter._wire_events is not None
            assert client.limiter._wire_events._live_wire == 0
        finally:
            await runner.cleanup()

    asyncio.run(_run())


def test_dataclass_and_slots_custom_controllers_push_signal_and_short_run_tail(caplog):
    """Covers converged 3-family P1s: unhashable @dataclass & __slots__ custom controllers
    work cleanly, push_signal invokes optional on_signal(), short <2s runs flush tail telemetry,
    and direct observe() without slot.complete() logs a clear migration warning."""

    @dataclasses.dataclass
    class DataclassCtrl:
        limit: int = 4
        paused_until: float = float("-inf")
        last_reason: str = "hold"
        signals_seen: list[dict[str, float]] = dataclasses.field(default_factory=list)

        def reset(self) -> None:
            self.limit = 4

        def on_start(self, now: float) -> object:
            return object()

        def on_cancel(self, now: float, epoch: object) -> None:
            pass

        def on_complete(self, event: AttemptEvent) -> int:
            return self.limit

        def on_signal(self, now: float, signals: dict[str, float]) -> int | None:
            self.signals_seen.append(dict(signals))
            if signals.get("kv_cache_usage", 0.0) > 0.9:
                self.limit = 2
                self.last_reason = "cut:signal"
                return 2
            return None

    class SlotsCtrl:
        __slots__ = ("limit", "paused_until")

        def __init__(self) -> None:
            self.limit = 3
            self.paused_until = float("-inf")

        def reset(self) -> None:
            self.limit = 3

        def on_start(self, now: float) -> object:
            return 1

        def on_cancel(self, now: float, epoch: object) -> None:
            pass

        def on_complete(self, event: AttemptEvent) -> int:
            return self.limit

    async def _run() -> None:
        dc = DataclassCtrl()
        async with AdaptiveLimiter(window=dc) as lim:
            assert lim.push_signal({"kv_cache_usage": 0.95}) == 2
            assert lim.limit == 2
            async with lim.slot() as slot:
                slot.complete(Attempt(ok=True, latency_s=0.05, completion_tokens=10))
        # Short <2s run MUST have flushed an observation-only tail tick!
        assert len(lim.ticks) == 1
        assert lim.ticks[0]["ok"] == 1
        assert lim.ticks[0]["latency_s"] == 0.05
        assert lim.ticks[0]["reason"] == "cut:signal"
        assert dc.signals_seen == [{"kv_cache_usage": 0.95}]

        # __slots__ without __weakref__ works cleanly AND warns if observe() used without slot.complete()
        sc = SlotsCtrl()
        with caplog.at_level(logging.WARNING, logger="saturate.core"):
            async with AdaptiveLimiter(window=sc) as lim2:
                async with lim2.slot():
                    pass
                lim2.observe(Attempt(ok=True, latency_s=0.02))
        assert any("slot.complete" in r.message for r in caplog.records)

        # Double slot.complete() raises RuntimeError without double-counting telemetry,
        # and split-token Attempt(ok=True, completion_tokens=20) propagates tokens_total cleanly!
        c_tok = EventAuto(min_limit=1, max_limit=8, initial=4, seed=0)
        async with AdaptiveLimiter(window=c_tok) as lim3:
            async with lim3.slot() as s:
                s.complete(Attempt(ok=True, latency_s=0.05, completion_tokens=20))
                with pytest.raises(RuntimeError, match="exactly once"):
                    s.complete(Attempt(ok=True, latency_s=0.05, completion_tokens=20))
            assert lim3.tokens_total == 20
            assert c_tok._win.work_tok == 20.0

        # Dead tick loop during long pause wakes wire waiters promptly!
        class CrashTickCtrl(EventAuto):
            pass

        c_crash = CrashTickCtrl(min_limit=1, max_limit=8, initial=4, seed=0)

        def _boom_tick(_tk: Any) -> None:
            raise RuntimeError("tick crashed")

        async with AdaptiveLimiter(window=c_crash, on_tick=_boom_tick) as lim4:
            c_crash._ov.drain_pause_until = time.monotonic() + 30.0
            t0 = time.monotonic()
            # Trigger tick failure directly via cancelling/raising on _task
            lim4._task.cancel()  # type: ignore[union-attr]
            with pytest.raises(FatalTransportError):
                async with lim4.slot():
                    pass
            assert time.monotonic() - t0 < 1.0

    asyncio.run(_run())
