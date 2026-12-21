"""A local stand-in for an OpenAI-compatible inference server, stdlib only.

Speaks enough HTTP/1.1 (keep-alive, Content-Length bodies) for an HTTP client to treat
it as a real endpoint: `POST /v1/chat/completions` answers OpenAI-shaped JSON
with `usage`, `POST /v1/embeddings` answers an embeddings list, `GET /health`
answers 200, and `GET /metrics` publishes vLLM-shaped gauges so the scrape path
and gauge-mode controller are exercised too.

Runs on its own event loop in a daemon thread, so a test can drive `pump()`
(which owns the main thread's loop via asyncio.run) against it. Behaviour is
set through plain attributes read on every request: `latency_s` (or
`latency_for(request_json) -> seconds` to make it depend on the body) and
`status_for(request_json) -> int` may be changed between runs; `raw_for(request_json)`
returning bytes replaces the body (a non-JSON page under any status). Counters
(`requests`, `probes`, `peak_inflight`, token totals) are what the endpoint
observed, for asserting against the client's own accounting; `probe_log` keeps
the (path, body) of every readiness probe (identified by the
`x-saturate-probe` header sent by `engine.wait_for_health`).

    python tests/stub_server.py [latency_ms]   # serve until Ctrl-C, for manual runs
"""

from __future__ import annotations

import asyncio
import json
import sys
import threading
import time
from collections.abc import Callable

_HEAD_LIMIT = 1 << 20  # header bytes before we give up on a connection


def always_ok(request: dict) -> int:
    return 200


class StubLimiter:
    """Stand-in for AdaptiveLimiter where a test drives through() or _pump() without HTTP:
    records what the pipeline reports (source waits, to_request times, prepare workers)."""

    def __init__(self, limit: int = 4):
        self.limit = limit
        self.ticks: list[dict] = []
        self.prep_workers = 0
        self.source_waits: list[float] = []
        self.preps: list[float] = []

    def note_source_wait(self, seconds: float) -> None:
        self.source_waits.append(seconds)

    def note_sink_wait(self, seconds: float) -> None:
        pass

    def note_prep(self, seconds: float) -> None:
        self.preps.append(seconds)


class StubServer:
    def __init__(self, latency_s: float = 0.0, status_for: Callable[[dict], int] = always_ok):
        self.latency_s = latency_s
        self.latency_for: Callable[[dict], float] | None = None  # overrides latency_s per body
        self.status_for = status_for
        self.drop_for: Callable[[dict], bool] | None = None  # True: close without answering
        self.raw_for: Callable[[dict], bytes | None] | None = None  # a raw body for this status, e.g. HTML
        self.body_for: Callable[[dict], dict | None] | None = None  # custom JSON body for a 2xx response
        self.json_routes: dict[str, dict] = {}  # extra GET paths answered with JSON (capacity reads)
        self.port = 0
        self.requests = 0  # completion requests served (any status), probes excluded
        self.probe_log: list[tuple[str, dict]] = []  # (path, body) of every x-saturate-probe request
        self.get_paths: list[str] = []  # paths of every GET request received (health, /metrics, probes)
        self.inflight = 0
        self.peak_inflight = 0
        # diagnostics for a slow test (conftest.py): requests being handled (any kind), the longest
        # stretch with none, and the longest a single request took from its head to its answer
        self.busy = 0
        self.idle_since: float | None = None
        self.longest_idle_s = 0.0
        self.longest_service_s = 0.0
        self.prompt_tokens = 0  # usage reported on 200 responses only
        self.completion_tokens = 0
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._ready = threading.Event()
        self._stop: asyncio.Event | None = None

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    @property
    def probes(self) -> int:
        return len(self.probe_log)

    # -- lifecycle -----------------------------------------------------------------------
    def start(self) -> StubServer:
        self._thread = threading.Thread(target=self._run, name="stub-server", daemon=True)
        self._thread.start()
        if not self._ready.wait(5):
            raise RuntimeError("stub server did not start")
        return self

    def stop(self) -> None:
        if self._loop and self._stop:
            self._loop.call_soon_threadsafe(self._stop.set)
        if self._thread:
            self._thread.join(5)

    def __enter__(self) -> StubServer:
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()

    def _run(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._serve())
        finally:
            self._loop.close()

    async def _serve(self) -> None:
        self._stop = asyncio.Event()
        server = await asyncio.start_server(self._handle, "127.0.0.1", 0, limit=_HEAD_LIMIT)
        self.port = server.sockets[0].getsockname()[1]
        self._ready.set()
        async with server:
            await self._stop.wait()
            server.close()  # no new connection from here: every handler is one of those ended below
            await self._end_open_connections()

    async def _end_open_connections(self) -> None:
        """Cancel the connection handlers still running and wait for them, so each closes its
        connection while the loop is open. A handler left behind is closed by the garbage
        collector after the loop has closed, which fails with "Event loop is closed". Called
        once the server has stopped listening, so no handler starts after this; every other task
        on this loop is a handler, because the loop is the stub's own."""
        handlers = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
        for task in handlers:
            task.cancel()
        await asyncio.gather(*handlers, return_exceptions=True)

    # -- protocol ------------------------------------------------------------------------
    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        """One connection: serve requests until the client closes it (keep-alive)."""
        try:
            while True:
                try:
                    head = await reader.readuntil(b"\r\n\r\n")
                except (asyncio.IncompleteReadError, asyncio.LimitOverrunError, ConnectionError):
                    return
                started = self._request_started()
                request_line, _, header_block = head.decode("latin-1").partition("\r\n")
                method, path, _ = request_line.split(" ", 2)
                headers = {
                    k.strip().lower(): v.strip()
                    for k, _, v in (line.partition(":") for line in header_block.split("\r\n") if line)
                }
                body = await reader.readexactly(int(headers.get("content-length", 0)))
                if self.drop_for is not None and self.drop_for(json.loads(body or b"{}")):
                    return  # the connection closes with no answer, as when a server dies mid-request
                status, ctype, payload = await self._respond(method, path.split("?", 1)[0], body, headers)
                writer.write(
                    f"HTTP/1.1 {status} {_REASON.get(status, 'OK')}\r\n"
                    f"Content-Type: {ctype}\r\nContent-Length: {len(payload)}\r\n"
                    "Connection: keep-alive\r\n\r\n".encode()
                    + payload
                )
                await writer.drain()
                self._request_finished(started)
                if headers.get("connection", "").lower() == "close":
                    return
        except (ConnectionError, asyncio.IncompleteReadError):
            pass
        finally:
            writer.close()
            try:
                await writer.wait_closed()
            except (ConnectionError, OSError):
                pass

    def _request_started(self) -> float:
        now = time.monotonic()
        if self.busy == 0 and self.idle_since is not None:
            self.longest_idle_s = max(self.longest_idle_s, now - self.idle_since)
        self.busy += 1
        return now

    def _request_finished(self, started: float) -> None:
        now = time.monotonic()
        self.longest_service_s = max(self.longest_service_s, now - started)
        self.busy -= 1
        if self.busy == 0:
            self.idle_since = now

    async def _respond(self, method: str, path: str, body: bytes, headers: dict) -> tuple[int, str, bytes]:
        if method == "GET":
            self.get_paths.append(path)
        if method == "GET" and path == "/health":
            return 200, "text/plain", b"ok"
        if method == "GET" and path in self.json_routes:
            return 200, "application/json", json.dumps(self.json_routes[path]).encode()
        if method == "GET" and path == "/metrics":
            text = (
                f'vllm:num_requests_waiting{{model="stub"}} 0\n'
                f'vllm:num_requests_running{{model="stub"}} {self.inflight}\n'
                f'vllm:kv_cache_usage_perc{{model="stub"}} 0.1\n'
            )
            return 200, "text/plain", text.encode()
        if method != "POST":
            return 404, "text/plain", b"not found"
        request = json.loads(body or b"{}")
        if "x-saturate-probe" in headers:
            self.probe_log.append((path, request))
        else:
            self.requests += 1
        self.inflight += 1
        self.peak_inflight = max(self.peak_inflight, self.inflight)
        try:
            latency = self.latency_for(request) if self.latency_for else self.latency_s
            if latency:
                await asyncio.sleep(latency)
        finally:
            self.inflight -= 1
        status = self.status_for(request)
        raw = self.raw_for(request) if self.raw_for else None
        if raw is not None:  # what a proxy or a maintenance page sends: not JSON, whatever the status
            return status, "text/html", raw
        if not 200 <= status < 300:
            err = json.dumps({"error": {"message": f"stub returned {status}", "type": "stub"}})
            return status, "application/json", err.encode()
        custom = self.body_for(request) if self.body_for else None
        if custom is not None:
            return status, "application/json", json.dumps(custom).encode()
        if path == "/v1/embeddings":
            texts = request.get("input") or []
            texts = [texts] if isinstance(texts, str) else texts
            usage = {"prompt_tokens": sum(len(t) for t in texts), "completion_tokens": 0}
            self.prompt_tokens += usage["prompt_tokens"]
            resp = {
                "object": "list",
                "model": request.get("model", "stub"),
                "data": [
                    {"object": "embedding", "index": i, "embedding": [float(len(t)), 0.0]}
                    for i, t in enumerate(texts)
                ],
                "usage": {**usage, "total_tokens": usage["prompt_tokens"]},
            }
            return status, "application/json", json.dumps(resp).encode()
        content = str((request.get("messages") or [{}])[-1].get("content", ""))
        reply = f"echo: {content}"
        usage = {"prompt_tokens": len(content), "completion_tokens": len(reply)}
        self.prompt_tokens += usage["prompt_tokens"]
        self.completion_tokens += usage["completion_tokens"]
        resp = {
            "id": "stub-cmpl",
            "object": "chat.completion",
            "model": request.get("model", "stub"),
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
            ],
            "usage": {**usage, "total_tokens": sum(usage.values())},
        }
        return status, "application/json", json.dumps(resp).encode()


_REASON = {
    200: "OK",
    201: "Created",
    202: "Accepted",
    400: "Bad Request",
    404: "Not Found",
    429: "Too Many Requests",
    500: "Internal Server Error",
    503: "Service Unavailable",
}


if __name__ == "__main__":
    latency = float(sys.argv[1]) / 1000 if len(sys.argv) > 1 else 0.0
    with StubServer(latency_s=latency) as srv:
        print(
            f"stub endpoint: {srv.endpoint}  (latency {latency * 1000:.0f} ms) — Ctrl-C to stop",
            file=sys.stderr,
            flush=True,
        )
        try:
            threading.Event().wait()
        except KeyboardInterrupt:
            pass
