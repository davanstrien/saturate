"""HTTP for saturate: one pooled aiohttp session per client.

Everything else talks HTTP through this module: `HttpClient` sends a request and returns a
`Reply` read in full (except 2xx non-204 `text/event-stream` responses, which close early with
`b""` so open SSE streams fail fast instead of hanging until `read_timeout`); a request that
gets no complete answer raises `TransportError`. The retry ladder, the breaker and the metrics
scrape decide what a reply or a failure means. Why aiohttp: bench/README.md, "The HTTP client".
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import io
import json as jsonlib
import math
import os
import urllib.request
from collections.abc import Generator, Mapping
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import aiohttp
from multidict import CIMultiDict, CIMultiDictProxy

# The pool's size. The window limits requests in flight; a window above this queues the rest on
# the pool, where each waits at most the `pool` limit (a timeout there counts as a failure).
MAX_CONNECTIONS = 1024
KEEPALIVE_S = 4.0  # below the usual server idle timeout (uvicorn: 5 s), so a reused connection is open


class TransportError(Exception):
    """The request got no complete answer: the connection was refused or dropped, the body was
    cut off, or a phase timed out."""


class TimedOut(TransportError):
    """A phase of the request took longer than its limit."""


@dataclasses.dataclass(frozen=True, slots=True)
class Timeouts:
    """Per-phase limits in seconds; None or 0 means no limit (as in aiohttp).

    `read` is the longest wait for the next part of the reply, so a long generation is one long
    wait for its first byte. `connect` is opening a socket and completing TLS (`sock_connect`).
    `pool` is the whole wait for a connection to send on — pool wait plus DNS/TCP/TLS combined
    (aiohttp's `connect`), so raising `connect` above `pool` also requires raising `pool` (or
    setting `pool=None`, which also removes the request `total` limit). `write` is sending the
    request body; aiohttp cannot time sending on its own, so when all three of `pool`, `write`,
    and `read` are set, `total = pool + write + read` bounds the whole request."""

    read: float | None = 1800.0
    connect: float | None = 30.0
    pool: float | None = 30.0
    write: float | None = 30.0

    def capped(self, cap: float) -> Timeouts:
        """Each phase limited to `cap` seconds, a phase without a limit included. An infinite
        `cap` leaves every phase untouched (aiohttp raises OverflowError on `inf`)."""
        if math.isinf(cap):
            return self

        def phase(limit: float | None) -> float:
            return cap if limit is None or limit == 0 else min(limit, cap)

        return Timeouts(
            read=phase(self.read), connect=phase(self.connect), pool=phase(self.pool), write=phase(self.write)
        )

    def for_aiohttp(self) -> aiohttp.ClientTimeout:
        limits = [
            limit for limit in (self.pool, self.write, self.read) if limit is not None and limit != 0
        ]  # None or 0: no limit
        total = sum(limits) if len(limits) == 3 else None  # a phase without a limit: no total
        # aiohttp's `connect` bounds pool wait + DNS/TCP/TLS combined; `sock_connect` bounds TCP+TLS connect
        return aiohttp.ClientTimeout(
            total=total, connect=self.pool, sock_connect=self.connect, sock_read=self.read
        )


@dataclasses.dataclass(frozen=True, slots=True)
class Reply:
    """A response read in full (or closed early with `b""` on 2xx non-204 `text/event-stream`);
    its connection is back in the pool or closed. `headers` ignores case."""

    status_code: int
    headers: Mapping[str, str]
    body: bytes

    def __post_init__(self) -> None:
        if not isinstance(self.headers, CIMultiDictProxy):
            object.__setattr__(self, "headers", CIMultiDictProxy(CIMultiDict(self.headers)))

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self):
        """The body parsed as JSON; raises ValueError when it is not JSON."""
        return jsonlib.loads(self.body)


class HttpClient:
    """A pool of connections, and the defaults every request starts from.

    `proxy`: None uses the proxy the environment sets for each host (HTTPS_PROXY, NO_PROXY and
    the like, looked up once per host; localhost is never proxied); False uses none; a URL is
    used for every request. The session opens on the first request, inside the running loop."""

    def __init__(
        self,
        headers: Mapping[str, str] | None = None,
        timeouts: Timeouts | None = None,
        proxy: str | bool | None = None,
        max_connections: int = MAX_CONNECTIONS,
    ):
        self.timeouts = timeouts or Timeouts()
        self._headers = dict(headers or {})
        self._proxy = proxy
        self._max_connections = max_connections
        self._session: aiohttp.ClientSession | None = None
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    async def aclose(self) -> None:
        self._closed = True
        if self._session is not None:
            await self._session.close()

    async def __aenter__(self) -> HttpClient:
        return self

    async def __aexit__(self, *exc) -> None:
        await self.aclose()

    async def post(
        self,
        url: str,
        *,
        json=None,
        form: aiohttp.FormData | None = None,
        timeouts: Timeouts | None = None,
        headers: Mapping[str, str] | None = None,
    ) -> Reply:
        """POST a JSON body or a multipart form."""
        return await self._request("POST", url, timeouts, headers, json=json, data=form)

    async def get(
        self, url: str, *, timeouts: Timeouts | None = None, headers: Mapping[str, str] | None = None
    ) -> Reply:
        return await self._request("GET", url, timeouts, headers)

    async def _request(
        self, method: str, url: str, timeouts: Timeouts | None, headers: Mapping[str, str] | None, **body
    ) -> Reply:
        session = self._open()
        limits = (timeouts or self.timeouts).for_aiohttp()
        try:
            # no redirects: a 3xx is the server's answer, which the retry ladder rejects as poison
            async with session.request(
                method,
                url,
                timeout=limits,
                headers=headers,
                proxy=self._proxy_for(url),
                allow_redirects=False,
                **body,
            ) as r:
                ct = r.headers.get("content-type", "").split(";", 1)[0].strip().lower()
                if 200 <= r.status < 300 and r.status != 204 and ct == "text/event-stream":
                    # Never buffer an open SSE stream until read_timeout: close the streaming
                    # transport and let transport._read() return a non-retryable stream=false error.
                    r.close()
                    return Reply(r.status, r.headers, b"")
                return Reply(r.status, r.headers, await r.read())
        except aiohttp.InvalidURL:
            raise  # a caller's mistake, not the server's
        except TimeoutError as e:  # aiohttp's own timeout errors are TimeoutErrors too
            raise TimedOut(f"{method} {url} timed out ({type(e).__name__})") from e
        except aiohttp.ClientError as e:  # refused, dropped, cut off, or not HTTP
            raise TransportError(f"{type(e).__name__}: {e}") from e

    def _open(self) -> aiohttp.ClientSession:
        if self._closed:
            raise RuntimeError("the HTTP client is closed")
        if self._session is None:
            connector = aiohttp.TCPConnector(
                limit=self._max_connections, limit_per_host=0, keepalive_timeout=KEEPALIVE_S
            )
            # no trust_env: it reads the proxy settings and ~/.netrc on every request, which cost
            # more CPU than the rest of a request; _proxy_for looks the proxy up once per host
            self._session = aiohttp.ClientSession(connector=connector, headers=self._headers)
        return self._session

    def _proxy_for(self, url: str) -> str | None:
        if self._proxy is False:
            return None
        if isinstance(self._proxy, str):
            return self._proxy
        parts = urlsplit(url)
        return environment_proxy(parts.scheme, parts.hostname or "", parts.port)


def server_root(endpoint: str) -> str:
    """The server an OpenAI-style endpoint belongs to: the endpoint without a final `/v1` path
    segment, e.g. "http://host:8000" for "http://host:8000/v1". The server's own paths (/health,
    /metrics, the engines' info paths) are read from here. Only a whole last segment counts:
    a host named v1-gpu, or /v1 earlier in the path, is left as it is. A query or fragment is
    dropped."""
    parts = urlsplit(endpoint)
    path = parts.path.rstrip("/").removesuffix("/v1")
    return urlunsplit((parts.scheme, parts.netloc, path, "", ""))


@functools.cache
def environment_proxy(scheme: str, host: str, port: int | None = None) -> str | None:
    """The proxy the environment sets for this host and port (the scheme's proxy, else
    ALL_PROXY), or None: always None for localhost, and None when NO_PROXY names the host."""
    if host in ("localhost", "127.0.0.1", "::1"):
        return None
    if urllib.request.proxy_bypass(host if port is None else f"{host}:{port}"):
        return None
    proxies = urllib.request.getproxies()
    return proxies.get(scheme) or proxies.get("all")


def _file_parts(name: str, value) -> tuple[str | None, Any, str | None]:
    """(filename, content, content type) of the entry `name` of a request's `files`. A
    (filename, content[, content type]) tuple says them itself. A bare Path or file object goes
    by its base name, else by `name` (never the local directory path), with no content type.
    A BytesIO is read here, whole: its content is in memory already, and as bytes it can be
    sent again. A local `PathLike` is normalized to `Path` so every retry opens it fresh."""
    if isinstance(value, tuple):
        filename, content = value[0], value[1]
        content_type = value[2] if len(value) > 2 else None
    else:
        content, content_type = value, None
        if isinstance(content, os.PathLike):
            filename = os.path.basename(os.fsdecode(os.fspath(content)))
        else:
            path = getattr(content, "name", None)
            filename = os.path.basename(path) if isinstance(path, str) else name
    if isinstance(content, os.PathLike):
        content = Path(os.fsdecode(os.fspath(content)))
    elif isinstance(content, io.BytesIO):
        content = content.getvalue()
    return filename, content, content_type


def resendable(files: Mapping) -> bool:
    """Whether a multipart body with these files can go on the wire a second time: every file is
    bytes held in memory (bytes, bytearray, BytesIO) or a local Path (opened fresh per attempt).
    Any other open file object cannot: the first send reads it, and closes it."""
    return all(
        isinstance(_file_parts(name, value)[1], bytes | bytearray | os.PathLike)
        for name, value in files.items()
    )


def _add_form_fields(form: aiohttp.FormData, data: Mapping | None) -> None:
    for name, value in (data or {}).items():
        if isinstance(value, list | tuple):
            for item in value:
                form.add_field(name, str(item))
        else:
            form.add_field(name, str(value))


@contextlib.contextmanager
def open_multipart(data: Mapping | None, files: Mapping) -> Generator[aiohttp.FormData, None, None]:
    """Form fields and files as one multipart body, opening any local `PathLike` files for the
    duration of the context and closing every opened handle cleanly on exit."""
    with contextlib.ExitStack() as stack:
        form = aiohttp.FormData()
        _add_form_fields(form, data)
        for name, value in files.items():
            filename, fileobj, content_type = _file_parts(name, value)
            if isinstance(fileobj, os.PathLike):
                fileobj = stack.enter_context(open(fileobj, "rb"))
            elif getattr(fileobj, "seekable", lambda: False)():
                fileobj.seek(0)
            form.add_field(name, fileobj, filename=filename, content_type=content_type)
        yield form


def multipart(data: Mapping | None, files: Mapping) -> aiohttp.FormData:
    """Form fields and files as one multipart body. A list or tuple form value sends one field
    per item (matching httpx/requests). A file is bytes or a file object, or a
    (filename, file[, content type]) tuple. A BytesIO is sent whole and a seekable file from its
    start, wherever either was left (a BytesIO just written to sits at its end). For `Path`
    files, use `open_multipart()` so file handles close deterministically."""
    form = aiohttp.FormData()
    _add_form_fields(form, data)
    for name, value in files.items():
        filename, fileobj, content_type = _file_parts(name, value)
        if isinstance(fileobj, os.PathLike):
            raise TypeError(
                "multipart() does not own Path file handles; use open_multipart() as a context manager"
            )
        if getattr(fileobj, "seekable", lambda: False)():
            fileobj.seek(0)
        form.add_field(name, fileobj, filename=filename, content_type=content_type)
    return form
