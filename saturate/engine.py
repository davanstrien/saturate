"""Engine: optional in-job server lifecycle (boot templates, readiness gate,
process-group kill). Only used when saturate launches the server; pointing at
an already-running endpoint bypasses this module entirely.

GGUF rule: download weights to local disk first — mmap-over-FUSE-mount stalls.
"""

from __future__ import annotations

import http.client
import json
import logging
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Mapping
from urllib.parse import urlsplit

from multidict import CIMultiDict  # aiohttp's case-insensitive headers (installed with it)

from saturate.http import Reply, environment_proxy, server_root

log = logging.getLogger(__name__)

PROBE_HEADERS = {"x-saturate-probe": "breaker"}  # identifies readiness probes in logs/stubs


def probe_body(model: str | None) -> dict[str, object]:
    """Tiny OpenAI-style payload for boot-time readiness trials (`Engine` / `wait_for_health`).
    A chat server answers in milliseconds; an embeddings or other route rejects extra fields
    with 4xx — alive either way under the default `< 500` rule."""
    return {
        "model": model or "readiness-probe",
        "messages": [{"role": "user", "content": "hi"}],
        "input": "hi",
        "max_tokens": 1,
    }


_HAS_MODULE = "import importlib.util, sys; sys.exit(importlib.util.find_spec(sys.argv[1]) is None)"


def _has_module(python: str, module: str, env: Mapping[str, str] | None = None) -> bool:
    """Whether the interpreter `python` has `module` installed, asked without importing it. An
    interpreter that cannot be started, or does not answer in 30 s (a broken shim), has not."""
    try:
        asked = subprocess.run(
            [python, "-c", _HAS_MODULE, module],
            check=False,
            capture_output=True,
            stdin=subprocess.DEVNULL,
            timeout=30,
            env=env,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return asked.returncode == 0


def python_with(
    module: str,
    *,
    path: str | None = None,
    env: Mapping[str, str] | None = None,
) -> str:
    """The Python to start a server that needs `module` with: this process's own if the module
    is installed there, else the first `python3` on PATH where it is. An engine image keeps its
    server in an environment of its own, and a script started with `uv run` runs in another,
    which comes first on PATH. When the module is installed nowhere, this process's own: the
    server's import error then says so.

    `path` overrides the search order: when given, the directories in `path` are searched
    first, and this process's own interpreter is only the fallback (so a child `PATH` can
    select another environment over this one). `env` is the environment module discovery runs
    under, and supplies PATH when `path` is None."""
    if path is None:
        candidates = [sys.executable]
        search_path = env.get("PATH", "") if env is not None else os.environ.get("PATH", "")
    else:
        candidates = []
        search_path = path
    for directory in search_path.split(os.pathsep):
        if not directory:  # explicit empty PATH segments must not probe the current directory
            continue
        python = shutil.which("python3", path=directory)
        if python is not None:
            candidates.append(python)
    if path is not None:
        candidates.append(sys.executable)
    for python in candidates:
        if _has_module(python, module, env=env):
            return python
    return sys.executable


# boot templates per engine
def _boot(
    engine: str,
    model: str,
    port: int,
    extra: list[str],
    *,
    env: Mapping[str, str] | None = None,
    path_override: bool = False,
) -> list[str]:
    if engine == "vllm":
        return ["vllm", "serve", model, "--port", str(port), *extra]
    if engine == "sglang":
        if env is None:
            python = python_with("sglang")  # one positional arg: monkeypatch-compatible
        elif path_override:
            python = python_with("sglang", path=env.get("PATH", ""), env=env)
        else:
            python = python_with("sglang", env=env)
        return [
            python,
            "-m",
            "sglang.launch_server",
            "--model-path",
            model,
            "--port",
            str(port),
            "--enable-metrics",
            *extra,
        ]
    if engine == "llamacpp":
        return ["llama-server", "-m", model, "--port", str(port), "--metrics", *extra]
    raise ValueError(f"no boot template for engine {engine!r} — pass cmd= instead")


def _check_env(env: Mapping[str, str | None] | None) -> dict[str, str | None] | None:
    """Validate a child-only environment mapping and return an eager copy (or None). Keys are
    non-empty strings without '=' or NUL; values are strings without NUL, or None to unset."""
    if env is None:
        return None
    if not isinstance(env, Mapping):
        raise ValueError(f"env must be a mapping of str to str | None, got {env!r}")
    checked: dict[str, str | None] = {}
    for key, value in env.items():
        if not isinstance(key, str) or key == "" or "\0" in key or "=" in key:
            raise ValueError(f"env key must be a non-empty str without NUL or '=', got {key!r}")
        if value is not None and not isinstance(value, str):
            raise ValueError(f"env[{key!r}] must be a str or None, got {value!r}")
        if isinstance(value, str) and "\0" in value:
            raise ValueError(f"env[{key!r}] must not contain a NUL byte")
        checked[key] = value
    return checked


def _check_route(name: str, route: str) -> None:
    if not route.startswith("/") or any(ord(c) <= 0x20 or ord(c) >= 0x7F for c in route):
        raise ValueError(f"{name} must be a printable ASCII path starting with '/', got {route!r}")


def _check_readiness_args(
    health_route: str,
    route: str,
    method: str,
    payload: dict | None,
    *,
    route_name: str,
    method_name: str,
) -> str:
    """Validate readiness probe settings and return the normalised HTTP method ('GET' or 'POST')."""
    _check_route("health_route", health_route)
    _check_route(route_name, route)
    normalized = method.upper()
    if normalized not in ("GET", "POST"):
        raise ValueError(f"{method_name} must be 'GET' or 'POST', got {method!r}")
    if normalized == "GET" and payload is not None:
        raise ValueError(f"payload cannot be sent with {method_name}='GET'")
    return normalized


class Engine:
    """Start a local server and stop its process group on exit.

    `with Engine(model) as endpoint:` yields the base URL to pass to pump() after
    wait_for_health() succeeds. The default readiness probe accepts even a 4xx response;
    use `ready_route`, `ready_payload` and `ready_accept` to check your workload.
    If the server is already running, pass its URL to pump() directly.
    """

    def __init__(
        self,
        model: str,
        engine: str = "vllm",
        port: int = 8000,
        extra_args: list[str] | None = None,
        boot_timeout: int = 1800,
        cmd: list[str] | None = None,
        ready_route: str = "/chat/completions",
        ready_payload: dict | None = None,
        ready_accept=None,
        health_route: str = "/health",
        ready_method: str = "POST",
        env: Mapping[str, str | None] | None = None,
    ):
        self.ready_method = _check_readiness_args(
            health_route,
            ready_route,
            ready_method,
            ready_payload,
            route_name="ready_route",
            method_name="ready_method",
        )
        self.model, self.engine, self.port = model, engine, port
        self.extra_args = extra_args or []
        self.boot_timeout = boot_timeout
        self.cmd = cmd  # full command override (e.g. sgl-omni, vendor images)
        self.health_route = health_route
        self.ready_route, self.ready_payload = ready_route, ready_payload  # workload probe
        self.ready_accept = ready_accept  # response validator, e.g. lambda r: r.status_code == 200
        self.env: dict[str, str | None] | None = _check_env(env)  # child-only; os.environ untouched
        self.proc: subprocess.Popen | None = None

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def __enter__(self) -> str:
        if _port_in_use(self.port):  # readiness would be answered by that server, not ours
            raise RuntimeError(
                f"engine: port {self.port} is already in use — another server would answer "
                "the readiness checks for this one; stop it or pass port="
            )
        child_env: dict[str, str] | None = None
        if self.env is not None:
            child_env = dict(os.environ)
            for key, value in self.env.items():
                if value is None:
                    child_env.pop(key, None)
                else:
                    child_env[key] = value
        cmd = self.cmd or _boot(
            self.engine,
            self.model,
            self.port,
            self.extra_args,
            env=child_env,
            path_override=self.env is not None and "PATH" in self.env,
        )
        log.info(f"engine: {' '.join(cmd)}")
        # own process group; stdout=2 -> engine chatter to stderr, protecting the CONTRACT §7 stdout line
        if child_env is None:
            self.proc = subprocess.Popen(cmd, start_new_session=True, stdout=2)
        else:
            self.proc = subprocess.Popen(cmd, start_new_session=True, stdout=2, env=child_env)
        try:
            trial_payload = (
                None
                if self.ready_method == "GET"
                else (self.ready_payload if self.ready_payload is not None else probe_body(self.model))
            )
            wait_for_health(
                self.endpoint,
                self.boot_timeout,
                proc=self.proc,
                route=self.ready_route,
                payload=trial_payload,
                accept=self.ready_accept,
                health_route=self.health_route,
                method=self.ready_method,
            )
        except BaseException:
            self.__exit__()  # a failed boot must not orphan the server process group
            raise
        return self.endpoint

    def __exit__(self, *exc) -> None:
        if not self.proc:
            return
        try:  # own session => pgid == leader pid; resolve while the leader is still in the table
            pgid = os.getpgid(self.proc.pid)
        except ProcessLookupError:
            pgid = self.proc.pid
        interrupted: BaseException | None = None
        if self.proc.poll() is None:
            log.info("engine: stopping the server; shutdown may produce engine error logs")
            try:
                os.killpg(pgid, signal.SIGTERM)
                self.proc.wait(timeout=30)
            except (ProcessLookupError, PermissionError):
                # the group exited between poll() and the signal (macOS raises EPERM on an
                # unreaped zombie leader); wait() and the sweep below finish teardown
                pass
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            except BaseException as e:
                # a second Ctrl-C during the graceful SIGTERM wait must still kill the group
                interrupted = e
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
        try:
            self.proc.wait()  # reap the leader so a zombie can't hold the group open below
            for _ in range(50):  # the GROUP is the teardown unit: a leader that exited on
                try:  # SIGTERM can leave children behind; kill and confirm they're gone
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    return  # group empty: teardown verified
                except PermissionError:
                    # macOS raises EPERM on an unreaped zombie process group; stop sweeping and
                    # warn below rather than crashing teardown or claiming verified emptiness
                    break
                time.sleep(0.1)
            log.warning(
                f"engine: process group {pgid} still has members after SIGKILL sweep; "
                "usually zombies waiting for PID 1 to reap them, which are harmless"
            )
        finally:
            if interrupted is not None:
                raise interrupted


def _port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def wait_for_health(
    endpoint: str,
    timeout_s: int = 1800,
    proc: subprocess.Popen | None = None,
    consecutive: int = 3,
    headers: dict | None = None,
    poll_interval: float = 1.0,
    route: str = "/chat/completions",
    payload: dict | None = None,
    accept=None,
    health_route: str = "/health",
    method: str = "POST",
) -> None:
    """Readiness = N consecutive 200s on `health_route` (under `server_root(endpoint)`, without
    `/v1`) + one server-generated response on `route` (appended to `endpoint`). The default
    acceptance (<500) means ALIVE, deliberately not "this workload works" — a 404/400 is a live
    server. To gate on the workload itself, pass route=/payload= (or method="GET") AND accept= (a
    response predicate, e.g. `lambda r: r.status_code == 200`) — readiness then requires YOUR route
    to answer the way you expect."""
    trial_method = _check_readiness_args(
        health_route, route, method, payload, route_name="route", method_name="method"
    )
    base = server_root(endpoint)
    health_label = "health" if health_route == "/health" else health_route
    deadline = time.monotonic() + timeout_s
    ok_streak = 0
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"engine died during boot (exit {proc.returncode})")
        try:
            if _get(f"{base}{health_route}", timeout=5, headers=headers).status_code == 200:
                ok_streak += 1
            else:
                ok_streak = 0
        except http.client.InvalidURL:
            raise
        except _UNANSWERED:
            ok_streak = 0
        if ok_streak >= consecutive:
            try:  # trial request: even a 400 proves the API path is alive
                trial_url = f"{endpoint.rstrip('/')}{route}"
                trial_headers = {**(headers or {}), **PROBE_HEADERS}
                if trial_method == "GET":
                    r = _get(trial_url, timeout=30, headers=trial_headers)
                else:
                    r = _post(
                        trial_url,
                        payload if payload is not None else probe_body(None),
                        timeout=30,
                        headers=trial_headers,
                    )
                if accept(r) if accept is not None else r.status_code < 500:
                    log.info(f"engine ready ({health_label} x{consecutive} + trial {r.status_code})")
                    return
            except http.client.InvalidURL:
                raise
            except _UNANSWERED:
                pass
            ok_streak = 0  # trial failed: not actually ready
        time.sleep(poll_interval)
    raise TimeoutError(f"engine not ready after {timeout_s}s")


# Boot-time checks are a few synchronous requests: the standard library is enough. They follow
# the same rules as HttpClient: the environment's proxy (never for localhost), no redirects.
_UNANSWERED = (OSError, http.client.HTTPException)  # refused, timed out, dropped, not HTTP


def _get(url: str, timeout: float, headers: dict | None = None) -> Reply:
    return _send(urllib.request.Request(url, headers=headers or {}), timeout)


def _post(url: str, body: dict, timeout: float, headers: dict | None = None) -> Reply:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        method="POST",
        headers={"content-type": "application/json", **(headers or {})},
    )
    return _send(request, timeout)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None  # urllib then raises HTTPError for the 3xx, which _send returns as a reply


def _send(request: urllib.request.Request, timeout: float) -> Reply:
    """The server's reply; an error status is a reply too, not an exception."""
    parts = urlsplit(request.full_url)
    proxy = environment_proxy(parts.scheme, parts.hostname or "", parts.port)
    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({parts.scheme: proxy} if proxy is not None and proxy != "" else {}),
        _NoRedirect,
    )
    try:
        with opener.open(request, timeout=timeout) as r:
            return Reply(r.status, CIMultiDict(r.headers.items()), r.read())
    except urllib.error.HTTPError as e:
        return Reply(e.code, CIMultiDict(e.headers.items()), e.read())
