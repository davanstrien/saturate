"""Virtual-clock discrete-event simulated server below `AdaptiveClient.send()`.

Drives the REAL `AdaptiveClient` + `AdaptiveLimiter` + `Breaker` + `call_endpoint` + `Auto`
stack on a deterministic virtual-clock `SelectorEventLoop` (Trio `MockClock` semantics:
auto-jumps whenever the event loop would sleep, executing 30 minutes of simulated GPU time in
~100 ms of real CPU time with zero real sockets or wall-clock flakiness).

Every arm (`Auto` vs `Fixed(n)`) runs on the exact same pre-generated keyed request trace with
seeded retry jitter so throughput, tail latency, time-weighted queue depth, retries, and tick
trajectories are 100% deterministic and directly comparable.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import math
import random
import selectors
import statistics
import types
from collections import deque
from collections.abc import Callable, Coroutine, Mapping
from typing import Any, TypeVar, cast

import aiohttp

import saturate.core as core_mod
import saturate.transport as transport_mod
from saturate.controller import Auto, Fixed
from saturate.controller_v2 import EventController
from saturate.core import AdaptiveClient
from saturate.http import HttpClient, Reply, Timeouts, TransportError
from saturate.telemetry import Tick
from saturate.transport import Request

_T = TypeVar("_T")


class VirtualClock:
    """Deterministic monotonic/wall clock shared by the event loop, core, and transport."""

    def __init__(self, start: float = 1000.0) -> None:
        self.now: float = start

    def monotonic(self) -> float:
        return self.now

    def time(self) -> float:
        return self.now

    def advance(self, delta: float) -> None:
        if delta > 0:
            self.now += delta


class _VirtualSelector(selectors.BaseSelector):
    """Socket-free selector that advances `VirtualClock` by asyncio's computed wait timeout."""

    def __init__(self, clock: VirtualClock) -> None:
        self._clock = clock
        self._map: dict[Any, selectors.SelectorKey] = {}

    def register(self, fileobj: Any, events: int, data: Any = None) -> selectors.SelectorKey:
        key = selectors.SelectorKey(fileobj, id(fileobj), events, data)
        self._map[fileobj] = key
        return key

    def unregister(self, fileobj: Any) -> selectors.SelectorKey:
        return self._map.pop(fileobj)

    def select(self, timeout: float | None = None) -> list[tuple[selectors.SelectorKey, int]]:
        if timeout is not None and timeout > 0:
            self._clock.advance(timeout)
        return []

    def get_map(self) -> Mapping[Any, selectors.SelectorKey]:
        return self._map

    def close(self) -> None:
        self._map.clear()


class VirtualClockLoop(asyncio.SelectorEventLoop):
    """SelectorEventLoop backed by `VirtualClock` with auto-jump on idle waits."""

    def __init__(self, clock: VirtualClock) -> None:
        self._clock = clock
        super().__init__(_VirtualSelector(clock))
        self._clock_resolution = 1e-9

    def time(self) -> float:
        return self._clock.now


def run_virtual(coro_fn: Callable[[VirtualClock], Coroutine[Any, Any, _T]], *, seed: int = 0) -> _T:
    """Run `coro_fn(clock)` with `core.time`, `transport.time`, and `transport.next_wait` jitter
    bound deterministically to one shared `VirtualClock` and seeded PRNG."""
    clock = VirtualClock()
    rng = random.Random(seed)
    fake_time = types.SimpleNamespace(monotonic=clock.monotonic, time=clock.time)
    orig_core_time = core_mod.time
    orig_core_run_id = core_mod._new_run_id
    orig_transport_time = transport_mod.time
    orig_next_wait = transport_mod.next_wait
    run_seq = [0]

    def _seeded_run_id() -> str:
        run_seq[0] += 1
        return f"des-{seed}-{run_seq[0]}"

    def _seeded_next_wait(
        delay: float,
        retry_after: float | None = None,
        uniform: Callable[[float, float], float] | None = None,
    ) -> tuple[float, float]:
        return orig_next_wait(delay, retry_after, uniform=rng.uniform if uniform is None else uniform)

    cast(Any, core_mod).time = fake_time
    cast(Any, core_mod)._new_run_id = _seeded_run_id
    cast(Any, transport_mod).time = fake_time
    cast(Any, transport_mod).next_wait = _seeded_next_wait
    try:
        with asyncio.Runner(loop_factory=lambda: VirtualClockLoop(clock)) as runner:
            return runner.run(coro_fn(clock))
    finally:
        cast(Any, core_mod).time = orig_core_time
        cast(Any, core_mod)._new_run_id = orig_core_run_id
        cast(Any, transport_mod).time = orig_transport_time
        cast(Any, transport_mod).next_wait = orig_next_wait


@dataclasses.dataclass(frozen=True, slots=True)
class TraceItem:
    """One deterministic request's intrinsic work and token profile."""

    idx: int
    work: float  # intrinsic GPU work units (seconds at 1x per-slot service rate)
    prompt_tokens: int
    completion_tokens: int
    kv_blocks: int = 1
    include_usage: bool = True
    tokens_reported: bool = True  # False omits `usage` entirely (tokenless wire shape)
    status_override: int | None = None  # non-2xx status returned instead of serving (e.g. poison)
    drop_connection: bool = False  # raise a transport error instead of serving
    drop_times: int = 1  # attempts dropped when drop_connection is set; >=5 fails the row


@dataclasses.dataclass(slots=True)
class _ActiveReq:
    item: TraceItem
    remaining: float
    started_at: float
    fut: asyncio.Future[Reply]


@dataclasses.dataclass
class ServerSpec:
    """Mechanistic serving model for a discrete-event simulated engine."""

    name: str
    max_seqs: int
    # Throughput multiplier `speed(n_active)`: total GPU work units retired per simulated second.
    speed_fn: Callable[[int], float]
    kv_budget: int | None = None  # finite KV block admission pool
    rate_limit: int | None = None  # hard concurrency wall returning 429
    rate_limit_schedule: tuple[tuple[float, int], ...] = ()  # (elapsed_s, new_rate_limit)
    retry_after_s: float | None = None  # if set, 429s carry Retry-After header
    outages: tuple[tuple[float, float], ...] = ()  # (start_elapsed_s, end_elapsed_s) -> 503
    route: str = "/chat/completions"


class SimulatedServer(HttpClient):
    """Event-driven continuous-batching fake `HttpClient` sitting directly below `AdaptiveClient.send`."""

    def __init__(self, spec: ServerSpec, trace: list[TraceItem], clock: VirtualClock) -> None:
        super().__init__()
        self.spec = dataclasses.replace(spec)  # isolate live mutations from caller's ServerSpec
        self.trace = trace
        self.clock = clock
        self.t0 = clock.now
        self._waiting: deque[_ActiveReq] = deque()
        self._active: list[_ActiveReq] = []
        self._last_t = clock.now
        self._timer: asyncio.TimerHandle | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._dynamic_outages: list[tuple[float, float]] = list(spec.outages)
        self._live_rate_override: tuple[float, int | None] | None = None  # (elapsed_s, limit)
        self._speed_scale = 1.0
        self._drop_attempts: dict[int, int] = {}
        # Observability counters
        self.posts = 0
        self.ok_200 = 0
        self.status_429 = 0
        self.status_503 = 0
        self.status_poison = 0
        self.dropped = 0
        self.timed_out = 0
        self.cancelled = 0
        self._queue_area = 0.0  # time-integrated waiting queue depth (req * s)

    @property
    def active_count(self) -> int:
        return len(self._active)

    @property
    def waiting_count(self) -> int:
        return len(self._waiting)

    @property
    def timer_pending(self) -> bool:
        return self._timer is not None and not self._timer.cancelled()

    def _cancel_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None

    async def aclose(self) -> None:
        self._cancel_timer()
        await super().aclose()

    def inject_outage(self, start_elapsed_s: float, end_elapsed_s: float) -> None:
        """Schedule an additional 503 outage window dynamically (e.g. upon observing trial:up).
        Multiple (including overlapping or out-of-order) windows all apply independently."""
        if end_elapsed_s > start_elapsed_s:
            self._dynamic_outages.append((start_elapsed_s, end_elapsed_s))

    def set_capacity(
        self, max_seqs: int, rate_limit: int | None = None, retry_after_s: float | None = None
    ) -> None:
        """Live-mutate engine slots and the hosted rate-limit wall (None clears that wall)."""
        if max_seqs < 1:
            raise ValueError(f"max_seqs must be >= 1, got {max_seqs}")
        if rate_limit is not None and rate_limit < 0:
            raise ValueError(f"rate_limit must be >= 0 or None, got {rate_limit}")
        if retry_after_s is not None and retry_after_s < 0:
            raise ValueError(f"retry_after_s must be >= 0 or None, got {retry_after_s}")
        self._advance_work()
        elapsed = self.clock.now - self.t0
        self.spec.max_seqs = int(max_seqs)
        rl = None if rate_limit is None else int(rate_limit)
        self.spec.rate_limit = rl
        # Live override takes precedence over any past/current scheduled rate changes.
        self._live_rate_override = (elapsed, rl)
        self.spec.retry_after_s = None if retry_after_s is None else float(retry_after_s)
        self._admit_waiting()
        self._reschedule()

    def set_speed_scale(self, scale: float) -> None:
        """Scale total GPU throughput up or down from now on (capacity drop / recovery)."""
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"speed scale must be finite and positive, got {scale}")
        self._advance_work()
        self._speed_scale = float(scale)
        self._reschedule()

    def _speed(self, n_active: int) -> float:
        return self.spec.speed_fn(n_active) * self._speed_scale

    def _current_rate_limit(self) -> int | None:
        elapsed = self.clock.now - self.t0
        if self._live_rate_override is not None:
            override_at, rl = self._live_rate_override
            for at_s, new_rl in self.spec.rate_limit_schedule:
                if override_at < at_s <= elapsed:
                    rl = new_rl
            return rl
        rl = self.spec.rate_limit
        for at_s, new_rl in self.spec.rate_limit_schedule:
            if elapsed >= at_s:
                rl = new_rl
        return rl

    def _in_outage(self) -> bool:
        elapsed = self.clock.now - self.t0
        return any(lo <= elapsed < hi for lo, hi in self._dynamic_outages)

    def _kv_used(self) -> int:
        return sum(r.item.kv_blocks for r in self._active)

    def time_weighted_queue_mean(self) -> float:
        self._advance_work()
        elapsed = self.clock.now - self.t0
        return self._queue_area / elapsed if elapsed > 0 else 0.0

    def _advance_work(self) -> None:
        now = self.clock.now
        dt = now - self._last_t
        self._last_t = now
        if dt > 0:
            self._queue_area += len(self._waiting) * dt
            if self._active:
                n = len(self._active)
                per_req = (self._speed(n) / n) * dt
                still: list[_ActiveReq] = []
                done: list[_ActiveReq] = []
                for r in self._active:
                    r.remaining -= per_req
                    if r.remaining <= 1e-9:
                        done.append(r)
                    else:
                        still.append(r)
                self._active = still
                for r in done:
                    if not r.fut.done():
                        self.ok_200 += 1
                        body: dict[str, Any] = {"ok": True}
                        if r.item.include_usage and r.item.tokens_reported:
                            usage: dict[str, int] = {"prompt_tokens": r.item.prompt_tokens}
                            if r.item.completion_tokens > 0 or self.spec.route == "/chat/completions":
                                usage["completion_tokens"] = r.item.completion_tokens
                            usage["total_tokens"] = r.item.prompt_tokens + r.item.completion_tokens
                            body["usage"] = usage
                        r.fut.set_result(
                            Reply(
                                200,
                                {"content-type": "application/json"},
                                json.dumps(body).encode("utf-8"),
                            )
                        )
        self._admit_waiting()
        self._reschedule()

    def _admit_waiting(self) -> None:
        while self._waiting and self._waiting[0].fut.done():
            self._waiting.popleft()
        while self._waiting and len(self._active) < self.spec.max_seqs:
            head = self._waiting[0]
            if head.fut.done():
                self._waiting.popleft()
                continue
            if self.spec.kv_budget is not None and self._active:
                if self._kv_used() + head.item.kv_blocks > self.spec.kv_budget:
                    break
            self._waiting.popleft()
            self._active.append(head)

    def _reschedule(self) -> None:
        self._cancel_timer()
        self._active = [r for r in self._active if not r.fut.done()]
        if not self._active:
            return
        n = len(self._active)
        per_req_rate = self._speed(n) / n
        if per_req_rate <= 0:
            raise ValueError(f"SimulatedServer speed_fn({n}) must be positive, got {per_req_rate}")
        min_rem = min(r.remaining for r in self._active)
        delay = max(1e-6, min_rem / per_req_rate)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            if self._loop is None:
                raise
            loop = self._loop
        self._loop = loop
        self._timer = loop.call_at(self.clock.now + delay, self._advance_work)

    def _remove(self, req: _ActiveReq) -> None:
        self._advance_work()
        if req in self._active:
            self._active.remove(req)
        try:
            self._waiting.remove(req)
        except ValueError:
            pass
        self._admit_waiting()
        self._reschedule()

    async def post(
        self,
        url: str,
        *,
        json: Any = None,
        form: aiohttp.FormData | None = None,
        timeouts: Timeouts | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Reply:
        self._loop = asyncio.get_running_loop()
        self._advance_work()
        self.posts += 1
        if self._in_outage():
            self.status_503 += 1
            return Reply(503, {"content-type": "text/plain"}, b"server restarting")

        rl = self._current_rate_limit()
        in_server = len(self._active) + len(self._waiting)
        if rl is not None and in_server >= rl:
            self.status_429 += 1
            hdrs: dict[str, str] = {"content-type": "text/plain"}
            if self.spec.retry_after_s is not None:
                hdrs["retry-after"] = f"{self.spec.retry_after_s:g}"
            return Reply(429, hdrs, b"rate limited")

        idx = int(json["idx"])
        item = self.trace[idx]
        if item.drop_connection:
            dropped = self._drop_attempts.get(idx, 0)
            if dropped < item.drop_times:
                self._drop_attempts[idx] = dropped + 1
                self.dropped += 1
                cause = ConnectionResetError(f"simulated connection drop for idx {idx}")
                raise TransportError(f"ConnectionResetError: {cause}") from cause
        if item.status_override is not None:
            self.status_poison += 1
            return Reply(
                item.status_override,
                {"content-type": "text/plain"},
                f"status override {item.status_override}".encode(),
            )
        loop = self._loop
        assert loop is not None
        fut: asyncio.Future[Reply] = loop.create_future()
        req = _ActiveReq(item=item, remaining=item.work, started_at=self.clock.now, fut=fut)
        self._waiting.append(req)
        self._admit_waiting()
        self._reschedule()

        eff_timeouts = timeouts or self.timeouts
        read_cap = eff_timeouts.read if eff_timeouts.read is not None and eff_timeouts.read > 0 else None
        try:
            if read_cap is not None and math.isfinite(read_cap):
                async with asyncio.timeout(read_cap):
                    return await fut
            return await fut
        except TimeoutError:
            self.timed_out += 1
            self._remove(req)
            raise
        except asyncio.CancelledError:
            self.cancelled += 1
            self._remove(req)
            raise


@dataclasses.dataclass(frozen=True)
class SimResult:
    scenario: str
    arm: str
    rows: int
    ok: int
    failed: int
    wall_s: float
    rps: float
    tok_s: float
    wire_p50_s: float  # admitted-to-done request latency (server + retry wait)
    wire_p95_s: float
    wire_max_s: float
    limit_min: int
    limit_mean: float
    limit_max: int
    final_limit: int
    queue_mean: float  # time-weighted waiting queue depth
    retries: int
    breaker_opens: int
    cut_reasons: dict[str, int]
    reason_counts: dict[str, int]
    metrics_seen: tuple[str, ...]
    status_429: int
    status_503: int
    status_poison: int = 0
    dropped: int = 0
    timed_out: int = 0
    ticks: tuple[Tick, ...] = ()
    final_inflight: int = 0
    final_active: int = 0
    server_active: int = 0
    server_waiting: int = 0
    server_timer_pending: bool = False


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(p * len(s))) - 1))
    return s[idx]


def run_trace(
    spec: ServerSpec,
    trace: list[TraceItem],
    window: Auto | Fixed | EventController,
    *,
    arm: str,
    seed: int = 0,
    read_timeout: float = 300.0,
    backlog: int | None = None,
    sink_wait_s: float = 0.0,
    on_tick_hook: Callable[[Tick, SimulatedServer, VirtualClock], None] | None = None,
) -> SimResult:
    """Run `trace` through a real `AdaptiveClient` against `SimulatedServer` on virtual time."""

    async def _go(clock: VirtualClock) -> SimResult:
        t0 = clock.now
        server = SimulatedServer(spec, trace, clock)
        server.timeouts = Timeouts(read=read_timeout)
        metrics_seen: list[str] = []

        # Tap Auto.decide (read-only) so tests can verify the real Obs.tok_metric seen by Auto.
        orig_decide = window.decide if isinstance(window, Auto) else None
        if orig_decide is not None:

            def _tapped_decide(obs: Any, limit: int) -> int:
                m = obs.get("tok_metric") if isinstance(obs, dict) else getattr(obs, "tok_metric", None)
                if m is not None:
                    metrics_seen.append(str(m))
                return orig_decide(obs, limit)

            cast(Any, window).decide = _tapped_decide

        def _tick_cb(rec: Tick) -> None:
            if on_tick_hook is not None:
                on_tick_hook(rec, server, clock)

        client = AdaptiveClient(
            "http://sim.local/v1", window=window, read_timeout=read_timeout, on_tick=_tick_cb
        )
        client._client = server
        lats: list[float] = []
        ok_n = 0
        fail_n = 0
        total_tokens = 0
        final_inflight = 0
        final_active = 0
        server_active = 0
        server_waiting = 0
        server_timer_pending = False

        try:
            async with client:

                async def one(item: TraceItem) -> None:
                    nonlocal ok_n, fail_n, total_tokens
                    admit_t = [clock.now]

                    def _mark_admit() -> None:
                        admit_t[0] = clock.now

                    req = Request(route=spec.route, json={"idx": item.idx})
                    resp, fail = await client.send(req, on_admit=_mark_admit)
                    if resp is not None:
                        ok_n += 1
                        lats.append(clock.now - admit_t[0])
                        if isinstance(resp.body, dict):
                            u = resp.body.get("usage")
                            if isinstance(u, dict):
                                total_tokens += int(u.get("prompt_tokens", 0)) + int(
                                    u.get("completion_tokens", 0)
                                )
                    else:
                        fail_n += 1
                    if sink_wait_s > 0.0:
                        t_w = clock.now
                        await asyncio.sleep(sink_wait_s)
                        client.limiter.note_sink_wait(clock.now - t_w)

                feed_cap = backlog if backlog is not None else max(1024, getattr(window, "max", 512) + 64)
                in_flight: set[asyncio.Task[None]] = set()
                for item in trace:
                    while len(in_flight) >= feed_cap:
                        done, in_flight = await asyncio.wait(in_flight, return_when=asyncio.FIRST_COMPLETED)
                        for t in done:
                            t.result()
                    in_flight.add(asyncio.create_task(one(item)))
                if in_flight:
                    await asyncio.gather(*in_flight)
                final_inflight = client.limiter.inflight
                final_active = client.limiter.active
                server_active = server.active_count
                server_waiting = server.waiting_count
                server_timer_pending = server.timer_pending
        finally:
            if orig_decide is not None:
                cast(Any, window).decide = orig_decide

        wall_s = max(1e-6, clock.now - t0)
        ticks = tuple(client.limiter.ticks)
        all_limits = [v for t in ticks for v in (t["limit"], t["next_limit"])] or [client.limiter.limit]
        pre_limits = [t["limit"] for t in ticks] or [client.limiter.limit]
        cuts: dict[str, int] = {}
        reasons: dict[str, int] = {}
        for t in ticks:
            r = str(t["reason"])
            reasons[r] = reasons.get(r, 0) + 1
            if r.startswith("cut:"):
                cuts[r] = cuts.get(r, 0) + 1
        return SimResult(
            scenario=spec.name,
            arm=arm,
            rows=len(trace),
            ok=ok_n,
            failed=fail_n,
            wall_s=round(wall_s, 2),
            rps=round(ok_n / wall_s, 2),
            tok_s=round(total_tokens / wall_s, 1),
            wire_p50_s=round(_pct(lats, 0.50), 2),
            wire_p95_s=round(_pct(lats, 0.95), 2),
            wire_max_s=round(max(lats, default=0.0), 2),
            limit_min=min(all_limits),
            limit_mean=round(statistics.mean(pre_limits), 1),
            limit_max=max(all_limits),
            final_limit=client.limiter.limit,
            queue_mean=round(server.time_weighted_queue_mean(), 1),
            retries=client.limiter.retries_total,
            breaker_opens=client.breaker.opens,
            cut_reasons=cuts,
            reason_counts=reasons,
            metrics_seen=tuple(dict.fromkeys(metrics_seen)),
            status_429=server.status_429,
            status_503=server.status_503,
            status_poison=server.status_poison,
            dropped=server.dropped,
            timed_out=server.timed_out,
            ticks=ticks,
            final_inflight=final_inflight,
            final_active=final_active,
            server_active=server_active,
            server_waiting=server_waiting,
            server_timer_pending=server_timer_pending,
        )

    return run_virtual(_go, seed=seed)


# --- Standard benchmark scenario suite (mirrors our 6 live GPU Jobs + hosted/outage/backlog) ----


def _concave(max_seqs: int, peak_speed: float, knee: float) -> Callable[[int], float]:
    def speed(n: int) -> float:
        m = min(n, max_seqs)
        return peak_speed * (1.0 - math.exp(-m / knee)) / (1.0 - math.exp(-max_seqs / knee))

    return speed


def build_scenarios(seed: int = 42) -> list[tuple[ServerSpec, list[TraceItem], dict[str, Any]]]:
    out: list[tuple[ServerSpec, list[TraceItem], dict[str, Any]]] = []

    rng1 = random.Random(seed + 1)
    tr1 = [
        TraceItem(i, rng1.uniform(16.0, 26.0), rng1.randint(400, 900), rng1.randint(250, 450), kv_blocks=1)
        for i in range(400)
    ]
    spec1 = ServerSpec(
        "vllm_kv_tight",
        max_seqs=11,
        speed_fn=lambda n: min(n, 11) * (1.0 - 0.01 * max(0, n - 8)),
        kv_budget=11,
    )
    out.append((spec1, tr1, {"fixed": (8, 12, 16, 32, 64)}))

    rng2 = random.Random(seed + 2)
    tr2: list[TraceItem] = []
    idx = 0
    for _ in range(6):
        for _ in range(60):
            tr2.append(TraceItem(idx, rng2.uniform(1.0, 2.2), 200, rng2.randint(20, 40)))
            idx += 1
        for _ in range(35):
            tr2.append(TraceItem(idx, rng2.uniform(22.0, 36.0), 800, rng2.randint(400, 700)))
            idx += 1
    spec2 = ServerSpec("vllm_bimodal_waves", max_seqs=48, speed_fn=_concave(48, 36.0, 22.0))
    out.append((spec2, tr2, {"fixed": (16, 32, 48, 64)}))

    rng3 = random.Random(seed + 3)
    tr3 = [
        TraceItem(i, rng3.uniform(2.5, 5.5), rng3.randint(100, 400), rng3.randint(80, 220))
        for i in range(4000)
    ]
    spec3 = ServerSpec("sglang_steady_128", max_seqs=128, speed_fn=_concave(128, 120.0, 64.0))
    out.append((spec3, tr3, {"fixed": (64, 128, 160, 256)}))

    rng4 = random.Random(seed + 4)
    tr4 = [TraceItem(i, rng4.uniform(0.35, 0.70), 150, rng4.randint(40, 120)) for i in range(6000)]
    spec4 = ServerSpec("llamacpp_small8", max_seqs=8, speed_fn=lambda n: float(min(n, 8)))
    out.append((spec4, tr4, {"fixed": (4, 8, 12, 16, 64)}))

    rng5 = random.Random(seed + 5)
    tr5 = [TraceItem(i, rng5.uniform(0.6, 1.4), 150, 100) for i in range(600)]
    spec5 = ServerSpec(
        "hosted_429_retry_after",
        max_seqs=24,
        speed_fn=lambda n: float(min(n, 24)),
        rate_limit=24,
        retry_after_s=2.0,
    )
    out.append((spec5, tr5, {"fixed": (16, 24, 32)}))

    rng6 = random.Random(seed + 6)
    tr6 = [TraceItem(i, rng6.uniform(0.8, 1.4), 150, 100) for i in range(1500)]
    spec6 = ServerSpec(
        "hosted_429_drop_80_to_24",
        max_seqs=256,
        speed_fn=lambda n: float(min(n, 256)),
        rate_limit=80,
        rate_limit_schedule=((15.0, 24),),
    )
    out.append((spec6, tr6, {"fixed": (24, 64, 80)}))

    rng7 = random.Random(seed + 7)
    tr7 = [TraceItem(i, rng7.uniform(0.05, 0.12), rng7.randint(50, 500), 0) for i in range(3000)]
    spec7 = ServerSpec(
        "embeddings_prompt_only",
        max_seqs=32,
        speed_fn=_concave(32, 30.0, 12.0),
        route="/embeddings",
    )
    out.append((spec7, tr7, {"fixed": (16, 32, 64)}))

    rng8 = random.Random(seed + 8)
    tr8 = [TraceItem(i, rng8.uniform(0.8, 1.4), 150, 100) for i in range(800)]
    spec8 = ServerSpec(
        "outage_503_recovery",
        max_seqs=48,
        speed_fn=_concave(48, 44.0, 20.0),
        outages=((12.0, 32.0),),
    )
    out.append((spec8, tr8, {"fixed": (32, 48)}))

    rng9 = random.Random(seed + 9)
    tr9 = [TraceItem(i, rng9.uniform(0.8, 1.2), 150, 100) for i in range(1000)]
    spec9 = ServerSpec("backlog_capped_32", max_seqs=64, speed_fn=lambda n: float(min(n, 64)))
    out.append((spec9, tr9, {"fixed": (32,), "backlog": 32}))

    return out


def main() -> None:
    print(
        f"{'scenario':26} {'arm':12} {'rps':>6} {'p50':>6} {'p95':>6} {'max':>6} "
        f"{'lim(min/avg/fin/max)':>21} {'q_avg':>6} {'fail':>4} {'ret':>4} {'cuts'}"
    )
    print("-" * 124)
    for spec, trace, meta in build_scenarios():
        backlog = meta.get("backlog")
        arms: list[tuple[str, Auto | Fixed]] = [("auto", Auto(seed=0))]
        for n in meta["fixed"]:
            arms.append((f"fixed_{n}", Fixed(n)))
        for name, win in arms:
            r = run_trace(spec, trace, win, arm=name, seed=0, backlog=backlog)
            lim_str = f"{r.limit_min}/{r.limit_mean:.0f}/{r.final_limit}/{r.limit_max}"
            print(
                f"{r.scenario:26} {r.arm:12} {r.rps:6.2f} {r.wire_p50_s:6.1f} {r.wire_p95_s:6.1f} "
                f"{r.wire_max_s:6.1f} {lim_str:>21} {r.queue_mean:6.1f} {r.failed:4d} {r.retries:4d} "
                f"{r.cut_reasons}"
            )
        print()


if __name__ == "__main__":
    main()
