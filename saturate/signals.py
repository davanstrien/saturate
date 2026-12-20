"""SignalSource seam: where controller observations come from.

Implementations: HttpScrape (poll the engine's /metrics — MVP), Null (blind
mode: hosted APIs, opaque LBs), and post-v1 an in-process source reading
engine internals directly. The controller never knows which one fed it.

The scrape table (METRICS: one row per engine metric) is keyed on the GAIE
model-server-protocol semantics (queued / running / kv-util) rather than exact
strings, and matches BOTH prefix spellings per engine (`sglang:` and `sglang_`). The exporters
themselves emit colons today; the dual spelling costs one character and
absorbs a collector that normalises them away (Prometheus relabelling,
OpenTelemetry) or a future rename. Neither engine has actually flipped:
sgl-project/sglang#12618 was a collector-side dashboard fix, and vLLM's
proposed flip was rejected (vllm-project/vllm#33824).

Not every engine exposes the full set. TEI publishes queue depth only
(`te_queue_size`) — no running/in-flight gauge, no KV — and that queue is where every text
waits for a GPU batch, not a sign of overload. So the metric names the engine and its value is
not read: on TEI the controller runs on throughput and rejections.

Not every engine publishes its gauges at /metrics either. trtllm-serve answers /metrics with
JSON iteration stats and clears them on each read, so polling it would take them from every
other reader; its Prometheus gauges are at /prometheus/metrics. The startup `probe` names the
engine where it can, so the scrape reads the right path from the first tick.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple, Protocol, TypedDict, cast

from saturate.http import HttpClient, Timeouts, TransportError, server_root

log = logging.getLogger(__name__)

# the gauges' fields, and how the values of a field's series (one per engine or label set)
# combine. "sum": a count, summed as an int. "max": the hottest finite series (a multi-rank
# or data-parallel exporter publishes one per rank; the last line would hide a saturated
# rank); `kv` is the max. "last": a ratio gauge, where the last line wins if several label
# sets publish it; `hits` is last when its label sets share none with `kv` (a global gauge),
# but when kv and hits are published per rank (their label sets overlap), hits is read only
# from the hottest rank(s) — never borrowed from a cooler rank. "series": kept per label set
# under the metric's `key`, for HttpScrape to difference series by series.
FIELDS: dict[str, str] = {
    "waiting": "sum",
    "running": "sum",
    "preempts": "sum",
    "kv": "max",
    "hits": "last",
    "prefix_counts": "series",
}


class Gauges(TypedDict, total=False):
    """One reading of an engine's gauges. A key that is absent or None is a gauge the engine
    does not publish (TEI has none the controller reads); FIELDS says how the series of
    each one combine (`kv` is the hottest finite series reported: max over ranks; `hits` is
    correlated to that rank when the two share label sets)."""

    waiting: int | None  # requests queued in the engine
    running: int | None  # requests the engine is working on
    preempts: int | None  # cumulative preemptions (SGLang: retractions)
    kv: float | None  # KV-cache use, 0 to 1: the hottest reported rank (max over finite series)
    hits: float | None  # prefix-cache hit rate, 0 to 1: hottest rank's when shared with kv labels
    prefix_counts: dict[str, dict[str, float]] | None  # vLLM's counters: label set -> {queries, hits}
    dialect: str | None  # the engine whose metric names matched


class SignalSource(Protocol):
    """Where the controller's gauges come from: anything with this `read`. None means no gauges
    this tick, and the controller then runs on throughput and backpressure alone."""

    async def read(self) -> Gauges | None: ...


class Metric(NamedTuple):
    """One engine metric the scrape reads, and the field of the gauges it feeds (see FIELDS).
    A "series" field's metrics name their `key` within each series."""

    engine: str
    name: str  # without the engine prefix; matched as `prefix:name` and `prefix_name`
    field: str | None  # None: the metric names the engine, and its value is not read
    key: str | None = None


METRICS: tuple[Metric, ...] = (
    Metric("vllm", "num_requests_waiting", "waiting"),
    Metric("vllm", "num_requests_running", "running"),
    Metric("vllm", "kv_cache_usage_perc", "kv"),
    Metric("vllm", "gpu_cache_usage_perc", "kv"),  # before 0.12
    Metric("vllm", "gpu_prefix_cache_hit_rate", "hits"),  # V0; V1 has the counters below
    Metric("vllm", "num_preemptions_total", "preempts"),
    Metric("vllm", "prefix_cache_queries_total", "prefix_counts", "queries"),
    Metric("vllm", "prefix_cache_hits_total", "prefix_counts", "hits"),
    Metric("vllm", "gpu_prefix_cache_queries_total", "prefix_counts", "queries"),  # 0.8-0.9
    Metric("vllm", "gpu_prefix_cache_hits_total", "prefix_counts", "hits"),
    Metric("sglang", "num_queue_reqs", "waiting"),
    Metric("sglang", "num_running_reqs", "running"),
    Metric("sglang", "token_usage", "kv"),
    Metric("sglang", "cache_hit_rate", "hits"),
    Metric("sglang", "num_retracted_requests_total", "preempts"),
    Metric("llamacpp", "requests_deferred", "waiting"),
    Metric("llamacpp", "requests_processing", "running"),
    Metric("trtllm", "num_requests_waiting", "waiting"),
    Metric("trtllm", "num_requests_running", "running"),
    # TEI's queue is not a sign of overload: every text waits in it for a GPU batch, so it is
    # in the hundreds on a healthy server, and it counts texts, not requests. Read as `waiting`
    # it cut the window in each measured run (20,000 single texts, live TEI 1.9.4, bge-m3 on one
    # A10G, 2 to 3 runs each: 268 texts/s against 297 without it). The metric still names the engine.
    Metric("tei", "queue_size", None),
)

# the metric-name prefix of an engine whose prefix is not its name
_PREFIX = {"tei": "te"}

# every accepted spelling of every metric's full name -> its Metric
_BY_NAME = {f"{_PREFIX.get(m.engine, m.engine)}{sep}{m.name}": m for m in METRICS for sep in (":", "_")}


def _label_end(line: str, start: int) -> int:
    """The index of the `}` that closes the label block opening at `line[start]`, skipping
    braces inside quoted label values (and escaped quotes in them); -1 if it never closes."""
    quoted = False
    i = start + 1
    while i < len(line):
        char = line[i]
        if quoted and char == "\\":
            i += 2  # an escaped character: \" \\ \n
            continue
        if char == '"':
            quoted = not quoted
        elif char == "}" and not quoted:
            return i
        i += 1
    return -1


def _samples(text: str) -> Iterator[tuple[str, str, float]]:
    """(name, labels, value) for each sample line of a Prometheus text body, `labels` being the
    raw label block, braces included and order kept, or "": a name at the start
    of the line, an optional label block, whitespace (spaces or tabs), the value, then an
    optional timestamp or exemplar, which are ignored. Lines split on newlines only (a label
    value may hold other line separators). Comments, blank lines, lines that do not start with
    a name, and a value that is not a finite number (NaN, +Inf) are skipped."""
    for line in text.split("\n"):
        line = line.rstrip("\r")
        if not line or line[0] in "# \t":
            continue
        end = 0
        while end < len(line) and line[end] not in "{ \t":
            end += 1
        name, labels = line[:end], ""
        if end < len(line) and line[end] == "{":
            close = _label_end(line, end)
            if close == -1:
                continue
            labels, end = line[end : close + 1], close + 1
        rest = line[end:]
        if not rest[:1].isspace():  # the value must follow whitespace
            continue
        try:
            value = float(rest.split()[0])
        except (ValueError, IndexError):
            continue
        if math.isfinite(value):
            yield name, labels, value


# boot-frozen server-side ceilings: the client can only diagnose them and hand
# back the exact relaunch flag (advisor, not tuner)
CEILING_FLAG = {
    "vllm": "--max-num-seqs {n}",
    "sglang": "--max-running-requests {n}",
    "llamacpp": "-np {n} (per-slot context halves unless -c is raised too)",
    "trtllm": "--max_batch_size {n}",
    "tei": "--max-concurrent-requests {n} (rejects with 429 above the cap — TEI does not queue)",
}


# where an engine publishes its Prometheus gauges, when not at /metrics
METRICS_PATH = {"trtllm": "/prometheus/metrics"}

# what turns an engine's gauges on: the blind-mode warning names it
METRICS_FLAG = {
    "vllm": "vLLM publishes them unless started with --disable-log-stats",
    "sglang": "start SGLang with --enable-metrics",
    "llamacpp": "start llama-server with --metrics",
    "trtllm": (
        "set return_perf_metrics: true and enable_iter_perf_stats: true in the "
        "--extra_llm_api_options YAML (the queue gauges need TensorRT-LLM 1.3 or later)"
    ),
    "tei": "TEI publishes them on its main port",
}


def _canonical_labels(labels: str) -> tuple[tuple[str, str], ...]:
    """Parse a Prometheus label block (`{k="v", ...}` or `""`) into sorted `(key, raw_value)`
    pairs so equivalent label sets match regardless of label order, spacing, or trailing commas.
    Falls back to a raw sentinel tuple if the block is malformed."""
    inner = labels[1:-1].strip() if labels.startswith("{") and labels.endswith("}") else labels.strip()
    if not inner:
        return ()
    pairs: list[tuple[str, str]] = []
    i, n = 0, len(inner)
    while i < n:
        while i < n and inner[i] in " \t":
            i += 1
        if i >= n:
            break
        eq = inner.find("=", i)
        if eq == -1:
            return ((labels, ""),)
        key = inner[i:eq].strip(" \t")
        if not key:
            return ((labels, ""),)
        i = eq + 1
        while i < n and inner[i] in " \t":
            i += 1
        if i >= n or inner[i] != '"':
            return ((labels, ""),)
        start = i
        i += 1
        escaped = False
        while i < n:
            ch = inner[i]
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                break
            i += 1
        if i >= n or inner[i] != '"':
            return ((labels, ""),)
        pairs.append((key, inner[start : i + 1]))
        i += 1
        while i < n and inner[i] in " \t":
            i += 1
        if i < n:
            if inner[i] != ",":
                return ((labels, ""),)
            i += 1
    return tuple(sorted(pairs))


def parse_gauges(text: str) -> Gauges | None:
    """Extract waiting/running/kv/hits/preempts + dialect from a /metrics body, as METRICS
    says. `preempts` is the engine's cumulative preemption count (SGLang: retractions), summed
    over its series. `kv` is the hottest finite series (`_samples` drops NaN and Inf, so they
    never poison the max). `hits` is correlated to `kv` when their canonical label sets overlap
    (both published per rank, regardless of label ordering): it is the minimum over the hottest
    rank(s), tied ranks included, and None when any hottest rank lacks a hits sample — a cooler
    rank's hit rate is never borrowed. When their label sets are disjoint (per-rank kv plus an
    unlabeled global hit rate), `hits` is the last sample. `prefix_counts` is vLLM's cumulative
    prefix-cache token counts per series (label set -> {"queries": n, "hits": n}): vLLM
    publishes no hit-rate gauge, so HttpScrape derives `hits` from two readings, series by
    series, so that one engine's reset is not hidden in a sum. None when no line is a known
    metric."""
    out: dict[str, Any] = {field: None for field in FIELDS} | {"dialect": None}
    kv_by_label: dict[tuple[tuple[str, str], ...], float] = {}
    hits_by_label: dict[tuple[tuple[str, str], ...], float] = {}
    seen = False
    for name, labels, value in _samples(text):
        metric = _BY_NAME.get(name)
        if metric is None:
            continue
        seen = True
        out["dialect"] = metric.engine
        if metric.field is None:
            continue
        combine = FIELDS[metric.field]
        if combine == "sum":
            out[metric.field] = (out[metric.field] or 0) + int(value)
        elif combine == "max":
            kv_by_label[_canonical_labels(labels)] = value  # last finite sample per label set
        elif combine == "last":
            hits_by_label[_canonical_labels(labels)] = value  # last finite sample per label set
            out[metric.field] = value
        else:
            series = out[metric.field] = out[metric.field] or {}
            series.setdefault(labels, {})[metric.key] = value
    if kv_by_label:
        max_kv = max(kv_by_label.values())
        out["kv"] = max_kv
        hottest = [label for label, value in kv_by_label.items() if value == max_kv]
        if hits_by_label and any(label in hits_by_label for label in kv_by_label):
            if any(label not in hits_by_label for label in hottest):
                out["hits"] = None  # unknown reuse on a hottest rank: do not borrow a cooler one
            else:
                out["hits"] = min(hits_by_label[label] for label in hottest)
    return cast(Gauges, out) if seen else None  # the keys are FIELDS' and `dialect`: Gauges' own


class Null:
    """Blind mode: no gauges — the controller runs on throughput + backpressure."""

    dialect: str | None = None

    async def read(self) -> Gauges | None:
        return None


SCRAPE_TIMEOUTS = Timeouts(read=5.0, connect=5.0, pool=5.0)


class HttpScrape:
    """Poll the engine's metrics path (/metrics, or its own: METRICS_PATH). After `max_fails`
    consecutive misses the controller runs blind (metrics are opt-in on SGLang, llama.cpp and
    TRT-LLM, and an exporter can come up after /health does), but one probe every `retry_every`
    reads keeps the door open; the skipped reads cost no request. The blind-mode warning says
    why the last read missed and, for a known engine, the flag that turns its gauges on. A 404
    from a server that no probe or gauge has named is what a hosted API gives: that case is
    logged at info level, as no fault."""

    def __init__(self, client: HttpClient, endpoint: str, max_fails: int = 5, retry_every: int = 30):
        self.base = server_root(endpoint)
        self.url = f"{self.base}/metrics"
        self.client = client
        self.max_fails = max_fails
        self.retry_every = retry_every
        self._fails = 0
        self._blind = False
        self._skipped = 0
        self._off = False  # the engine reported its metrics endpoint off: no read can succeed
        self.engine: str | None = None
        self.reason: str | None = None  # why the last read had no gauges
        self.dialect: str | None = None
        # vLLM's prefix-cache counters at the last good read
        self._prefix: dict[str, dict[str, float]] | None = None

    def identify(self, probe: Probe) -> None:
        """Scrape the probed engine's own metrics path. An engine that reports its metrics
        endpoint off (llama.cpp) is never scraped: the run is blind from the start."""
        self.engine = probe.engine
        self.dialect = self.dialect or probe.engine
        self.url = self.base + METRICS_PATH.get(probe.engine or "", "/metrics")
        if probe.metrics_on is False:
            self._off = True
            self.reason = "the engine reports its metrics endpoint off"

    async def read(self) -> Gauges | None:
        if self._off:
            if not self._blind:
                self._blind = True
                log.warning(
                    f"{self.engine} reports its metrics endpoint off — running blind; "
                    f"{self._hint().removesuffix('; ')}"
                )
            return None
        if self._fails >= self.max_fails:
            if not self._blind:
                self._blind = True
                self._skipped = 0
                if self.reason == "HTTP 404" and self.engine is None and self.dialect is None:
                    # no engine named and no metrics path: what a hosted API looks like
                    log.info(
                        f"no engine metrics at {self.url} (HTTP 404), as on a hosted API: "
                        "running on throughput and backpressure alone "
                        '(signal_source="none" skips this check); will retry periodically'
                    )
                else:
                    log.warning(
                        f"metrics scrape unavailable at {self.url} ({self.reason}) — "
                        f"running blind; {self._hint()}will retry periodically"
                    )
            self._skipped += 1
            if self._skipped < self.retry_every:
                return None
            self._skipped = 0
        try:
            r = await self.client.get(self.url, timeouts=SCRAPE_TIMEOUTS)
        except TransportError:
            return self._miss("unreachable")
        if r.status_code != 200:
            return self._miss(f"HTTP {r.status_code}")
        if self.dialect is None and r.text.lstrip()[:1] == "[":
            # a JSON list at /metrics from a server not yet named: trtllm-serve's iteration
            # stats (a release without /server_info for the probe), which each read clears.
            # Never read them again. A JSON object (a gateway's error body) is an ordinary miss,
            # and so is any JSON once the probe or the gauges have named the engine.
            self.engine = self.dialect = "trtllm"
            self.url = self.base + METRICS_PATH["trtllm"]
            log.info(f"JSON at {self.base}/metrics: TensorRT-LLM; scraping {self.url} instead")
            return self._miss("TensorRT-LLM's /metrics is not Prometheus")
        gauges = parse_gauges(r.text)
        if gauges is None:  # a 200 that is not one of the engines' gauges
            return self._miss("no engine gauges in the reply")
        self._fails = 0
        self.reason = None
        rate = self._hit_rate(gauges["prefix_counts"])  # every read, so the baseline never goes stale
        if gauges["hits"] is None:
            gauges["hits"] = rate
        if gauges["dialect"] is not None and gauges["dialect"] != "":
            self.dialect = gauges["dialect"]
        if self._blind:
            self._blind = False
            log.info(f"metrics scrape recovered ({self.dialect})")
        return gauges

    def _hit_rate(self, counts: dict[str, dict[str, float]] | None) -> float | None:
        """vLLM's prefix-cache hit rate since the last good read: new hit tokens over new query
        tokens, over every series. None (counted as no evidence of reuse) on the first reading,
        after a missed read, when no query arrived since the last one, and when the readings do
        not pair up: a series appeared, vanished or lacks one of its two counters, or a counter
        went down (an engine restarted). vLLM 0.12 or later: before it, the counters also count
        the recompute of preempted requests, which reads as reuse."""
        last, self._prefix = self._prefix, counts
        if counts is None or last is None or counts.keys() != last.keys():
            return None
        queries = hits = 0.0
        for labels, now in counts.items():
            then = last[labels]
            if len(now) != 2 or len(then) != 2:
                return None
            dq, dh = now["queries"] - then["queries"], now["hits"] - then["hits"]
            if dq < 0 or dh < 0:
                return None
            queries, hits = queries + dq, hits + dh
        return min(hits / queries, 1.0) if queries > 0 else None

    def _miss(self, reason: str) -> None:
        self._fails += 1
        self._prefix = None  # no rate across a gap: the next good read is a new baseline
        self.reason = reason

    def _hint(self) -> str:
        flag = METRICS_FLAG.get(self.engine or self.dialect or "")  # probed, else named by gauges
        return f"{flag}; " if flag is not None else ""


@dataclasses.dataclass(frozen=True)
class Capacity:
    """How many requests an engine runs at once, and whether it queues the rest (else it
    rejects them, as TEI does with 429s). An engine that counts something smaller than a
    request has an entry in REQUEST_UNITS: TEI's number is a count of inputs."""

    requests: int
    queues: bool
    engine: str


def _sglang_loads(body) -> int | None:
    """SGLang /v1/loads: one entry per data-parallel rank (under "loads", or the body itself);
    the engine's capacity is their sum."""
    entries = body.get("loads", [body]) if isinstance(body, dict) else body
    if not isinstance(entries, list) or not entries:
        return None
    caps = [e.get("max_running_requests") for e in entries if isinstance(e, dict) and "num_running_reqs" in e]
    return sum(caps) if caps and len(caps) == len(entries) and all(_count(c) for c in caps) else None


def _count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _top_level(key: str, *signature: str) -> Callable[[object], int | None]:
    """A count under `key` at the top level of a JSON object that also has every `signature` key:
    the shape that names the engine, so another server's /info or /props does not pass for it."""

    def read(body) -> int | None:
        if not isinstance(body, dict) or not all(k in body for k in signature):
            return None
        value = body.get(key)
        return value if _count(value) else None

    return read


def _trtllm_server_info(body) -> int | None:
    """trtllm-serve /server_info (from 1.3; it always carries disaggregated_params): its
    max_batch_size, past which it queues."""
    if not isinstance(body, dict) or "disaggregated_params" not in body:
        return None
    value = body.get("max_batch_size")
    return value if _count(value) else None


# where each engine reports its capacity, in order of preference: (path from the server root,
# reader, engine, queues past it). Checked on live servers 2026-10-28 (trtllm-serve /server_info
# from its source); vLLM reports none.
CAPACITY_SOURCES: tuple[tuple[str, Callable[[object], int | None], str, bool], ...] = (
    ("/v1/loads", _sglang_loads, "sglang", True),
    ("/get_server_info", _top_level("max_running_requests", "max_prefill_tokens"), "sglang", True),
    ("/props", _top_level("total_slots", "default_generation_settings"), "llamacpp", True),
    ("/info", _top_level("max_concurrent_requests", "max_batch_tokens", "model_id"), "tei", False),
    ("/server_info", _trtllm_server_info, "trtllm", True),
)


def tei_inputs(route: str, body: object) -> int:
    """How many of TEI's `max_concurrent_requests` permits a request takes: one per input, not
    one per request, and TEI rejects the whole request with a 429 when one is missing
    (router/src/http/server.rs; seen on a live 1.9.4). An input list is under `input`
    (/embeddings), `inputs` (/embed, /predict) or `texts` (/rerank); a list of token ids is one
    text, and so is one /predict pair `["query", "text"]` (the route may carry a query string
    or fragment, as in `/predict?truncate=true`). Not covered: /similarity and the Vertex
    route, which count as one."""
    if not isinstance(body, dict):
        return 1
    for key in ("input", "inputs", "texts"):
        value = body.get(key)
        if not isinstance(value, list | tuple) or not value:  # a tuple is sent as a JSON list
            continue
        if all(type(item) is int for item in value):
            return 1  # token ids
        # transport appends routes literally to the base URL, so `//predict` is valid too;
        # strip fragment and query (and one trailing slash) rather than URL-parsing the path
        path = route.split("#", 1)[0].split("?", 1)[0].rstrip("/")
        if path.endswith("/predict") and len(value) == 2 and all(isinstance(v, str) for v in value):
            return 1  # one pair
        return len(value)
    return 1


# engines whose reported capacity counts something smaller than a request: (route, JSON body)
# -> how many units of that capacity the request takes. An engine not listed counts requests.
REQUEST_UNITS: dict[str, Callable[[str, object], int]] = {"tei": tei_inputs}

PROBE_TIMEOUTS = Timeouts(read=2.0, connect=2.0, pool=2.0, write=2.0)  # a one-off read: fail fast


@dataclasses.dataclass(frozen=True)
class Probe:
    """What the engine says about itself before the first request: which engine it is, its
    capacity, and whether its metrics endpoint is on. None where it does not say."""

    engine: str | None = None
    capacity: Capacity | None = None
    metrics_on: bool | None = None


async def _get_json(client: HttpClient, url: str) -> object:
    try:
        reply = await client.get(url, timeouts=PROBE_TIMEOUTS)
        return reply.json() if reply.status_code == 200 else None
    except (TransportError, ValueError):  # unreachable, or not JSON
        return None


# the keys that name an engine in a probe body, whether or not it reports a capacity there
ENGINE_SIGNATURES: tuple[tuple[str, tuple[str, ...], str], ...] = (
    ("/get_server_info", ("max_prefill_tokens",), "sglang"),
    ("/props", ("default_generation_settings",), "llamacpp"),
    ("/info", ("model_id", "max_batch_tokens"), "tei"),
    ("/server_info", ("disaggregated_params",), "trtllm"),
)


def _engine(bodies: dict[str, object]) -> str | None:
    """The engine a probe body's shape names, even when it reports no capacity."""
    for path, keys, engine in ENGINE_SIGNATURES:
        body = bodies[path]
        if isinstance(body, dict) and all(k in body for k in keys):
            return engine
    return None


async def probe(client: HttpClient, endpoint: str) -> Probe:
    """Ask the engine what it is, once, before the first request. The capacity comes from the
    first source (in CAPACITY_SOURCES order) that reports one; llama.cpp's /props also says
    whether its metrics endpoint is on. Every path is asked at once, with short timeouts, so the
    probe costs one round trip, two seconds at most. vLLM, a hosted API or a proxy: Probe()."""
    import asyncio

    base = server_root(endpoint)
    paths = [path for path, _, _, _ in CAPACITY_SOURCES]
    bodies = dict(
        zip(paths, await asyncio.gather(*(_get_json(client, f"{base}{p}") for p in paths)), strict=True)
    )
    capacity = None
    for path, reader, engine, queues in CAPACITY_SOURCES:
        requests = reader(bodies[path])
        if requests is not None:
            capacity = Capacity(requests, queues, engine)
            break
    engine = capacity.engine if capacity is not None else _engine(bodies)
    props = bodies["/props"]
    metrics_on = props.get("endpoint_metrics") if engine == "llamacpp" and isinstance(props, dict) else None
    return Probe(engine, capacity, metrics_on if isinstance(metrics_on, bool) else None)


async def read_capacity(client: HttpClient, endpoint: str) -> Capacity | None:
    """The engine's capacity (see `probe`), or None."""
    return (await probe(client, endpoint)).capacity
