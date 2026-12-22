"""A readiness failure inside Engine.__enter__ tears down the spawned server: Python does not
call __exit__ when __enter__ raises, so __enter__ calls it itself (the server runs in its own
session). The GROUP is the teardown unit: teardown kills every member of the process group,
not only the leader."""

import os
import socket
import sys
from typing import Any

import pytest

from saturate import Engine


def test_failed_boot_kills_process_group():
    eng = Engine(model="x", cmd=["sleep", "60"], boot_timeout=1, port=59999)
    with pytest.raises(TimeoutError):
        eng.__enter__()
    assert eng.proc is not None
    assert eng.proc.poll() is not None  # reaped, not orphaned
    with pytest.raises(ProcessLookupError):
        os.killpg(eng.proc.pid, 0)  # whole group gone (own session => pgid == leader pid)


def test_accept_validator_gates_readiness(monkeypatch):
    """route=/payload= alone accepts a 404 as ready. The accept= predicate makes readiness
    require the workload's expected answer; the default keeps the alive-only semantics."""
    import saturate.engine as engmod
    from saturate import wait_for_health

    class R:
        def __init__(self, code):
            self.status_code = code

    monkeypatch.setattr(engmod, "_get", lambda *a, **k: R(200))
    monkeypatch.setattr(engmod, "_post", lambda *a, **k: R(404))
    with pytest.raises(TimeoutError):  # strict: 404 on the workload route is NOT ready
        wait_for_health(
            "http://x/v1",
            timeout_s=1,
            poll_interval=0.05,
            route="/embeddings",
            payload={"input": "hi"},
            accept=lambda r: r.status_code == 200,
        )
    # default readiness: a live server answering 404 counts as alive
    wait_for_health("http://x/v1", timeout_s=5, poll_interval=0.05)


def test_engine_readiness_probe_uses_configured_model(monkeypatch):
    """Engine passes its model to the default readiness probe (so a healthy vLLM server answers
    200 instead of logging a 404 for 'readiness-probe'), while honoring an explicit ready_payload."""
    import saturate.engine as engmod

    seen = []

    class DummyProc:
        pid = 12345

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(engmod, "_port_in_use", lambda port: False)
    monkeypatch.setattr(engmod.subprocess, "Popen", lambda *a, **k: DummyProc())
    monkeypatch.setattr(engmod, "wait_for_health", lambda *a, **k: seen.append(k["payload"]))

    eng = Engine(model="org/my-model", cmd=["true"], port=59997)
    eng.__enter__()
    assert seen[-1]["model"] == "org/my-model"

    custom = {"input": "hi"}
    eng_custom = Engine(model="org/my-model", cmd=["true"], port=59997, ready_payload=custom)
    eng_custom.__enter__()
    assert seen[-1] is custom


def test_group_members_killed_when_leader_exits():
    """The leader exits immediately, leaving a SIGTERM-ignoring child in the
    group — teardown must sweep the group, not just wait on the leader."""
    eng = Engine(model="x", cmd=["sh", "-c", "(trap '' TERM; sleep 60) & exit 0"], boot_timeout=5, port=59998)
    with pytest.raises(RuntimeError, match="died during boot"):
        eng.__enter__()
    assert eng.proc is not None
    with pytest.raises(ProcessLookupError):
        os.killpg(eng.proc.pid, 0)  # the child is gone too


def test_keyboard_interrupt_during_sigterm_wait_still_sigkills_group(monkeypatch):
    """A second Ctrl-C during the 30 s graceful SIGTERM wait must still SIGKILL and reap
    the process group instead of leaving the server orphaned."""
    import subprocess

    cmd = ["sh", "-c", "trap '' TERM; echo ready; exec sleep 60"]
    eng = Engine(model="x", cmd=cmd, boot_timeout=5, port=59995)
    proc = subprocess.Popen(cmd, start_new_session=True, stdout=subprocess.PIPE)
    eng.proc = proc
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == b"ready"
    finally:
        if proc.stdout is not None:
            proc.stdout.close()
    real_wait = proc.wait

    def interrupt_on_graceful_wait(timeout=None):
        if timeout == 30:
            raise KeyboardInterrupt
        return real_wait(timeout=timeout)

    monkeypatch.setattr(proc, "wait", interrupt_on_graceful_wait)
    with pytest.raises(KeyboardInterrupt):
        eng.__exit__(None, None, None)
    assert proc.poll() is not None  # reaped, not orphaned
    with pytest.raises(ProcessLookupError):
        os.killpg(proc.pid, 0)  # whole group gone


def test_keyboard_interrupt_ignores_macos_zombie_eperm_and_reaps(monkeypatch):
    """On macOS, killpg on a group whose only remaining member is an unreaped zombie leader
    raises PermissionError (EPERM). __exit__ must still reap and propagate KeyboardInterrupt."""
    import signal

    import saturate.engine as engmod

    reaped = False

    class DummyProc:
        pid = 42424

        def poll(self):
            return None

        def wait(self, timeout=None):
            nonlocal reaped
            if timeout == 30:
                raise KeyboardInterrupt
            reaped = True
            return 0

    def fake_killpg(pgid, sig):
        if sig == signal.SIGTERM:
            return None
        if not reaped:
            raise PermissionError(1, "Operation not permitted")
        raise ProcessLookupError

    monkeypatch.setattr(engmod.os, "getpgid", lambda pid: pid)
    monkeypatch.setattr(engmod.os, "killpg", fake_killpg)

    eng = Engine(model="x", cmd=["true"], boot_timeout=5, port=59994)
    monkeypatch.setattr(eng, "proc", DummyProc())
    with pytest.raises(KeyboardInterrupt):
        eng.__exit__(None, None, None)
    assert reaped


def test_a_port_already_in_use_is_refused_before_anything_is_spawned():
    """Another server on the port would answer the readiness checks for this one (a stale
    vLLM from an earlier run), and the run would talk to it."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        eng = Engine(model="x", cmd=["sleep", "60"], boot_timeout=5, port=port)
        with pytest.raises(RuntimeError, match="already in use"):
            eng.__enter__()
        assert eng.proc is None  # nothing was spawned


def _fake_python(directory, has_module: bool) -> str:
    """A `python3` in `directory` that answers the has-module check with yes or no."""
    directory.mkdir()
    python = directory / "python3"
    python.write_text(f"#!/bin/sh\nexit {0 if has_module else 1}\n")
    python.chmod(0o755)
    return str(python)


def test_python_with_is_this_python_when_it_has_the_module():
    from saturate.engine import python_with

    assert python_with("json") == sys.executable


def test_a_real_interpreter_answers_the_has_module_check(tmp_path):
    """The check as it is sent, against this interpreter; one that cannot be started, or that
    does not answer in time, counts as not having the module."""
    import saturate.engine as engine

    assert engine._has_module(sys.executable, "json")
    assert not engine._has_module(sys.executable, "no_such_module_here")
    assert not engine._has_module(sys.executable, "no_such_parent.child")
    assert not engine._has_module(str(tmp_path / "no-python-here"), "json")


def test_python_with_finds_the_first_python_on_path_that_has_the_module(tmp_path, monkeypatch):
    """The script's own environment has no sglang (as under `uv run` on the SGLang image): the
    SGLang boot command uses the first python3 on PATH that has it, past one that has not."""
    from saturate.engine import _boot, python_with

    _fake_python(tmp_path / "script-env", has_module=False)
    image_python = _fake_python(tmp_path / "image-env", has_module=True)
    monkeypatch.setenv("PATH", os.pathsep.join([str(tmp_path / "script-env"), str(tmp_path / "image-env")]))
    assert python_with("no_such_module_here") == image_python

    monkeypatch.setattr("saturate.engine.python_with", lambda module: image_python)
    assert _boot("sglang", "org/model", 8000, ["--x"])[:3] == [image_python, "-m", "sglang.launch_server"]


def test_python_with_falls_back_to_this_python(tmp_path, monkeypatch):
    from saturate.engine import python_with

    _fake_python(tmp_path / "script-env", has_module=False)
    monkeypatch.setenv("PATH", str(tmp_path / "script-env"))
    assert python_with("no_such_module_here") == sys.executable


def test_engine_rejects_invalid_env():
    bad_envs: list[tuple[Any, str]] = [
        (["FOO=1"], "mapping"),
        ("FOO=1", "mapping"),
        ({"": "x"}, "key"),
        ({"A=B": "x"}, "key"),
        ({"A\0B": "x"}, "key"),
        ({"A": 123}, "str or None"),
        ({"A": b"bytes"}, "str or None"),
        ({"A": "x\0y"}, "NUL"),
    ]
    for env, match in bad_envs:
        with pytest.raises(ValueError, match=match):
            Engine(model="x", cmd=["true"], env=env)


def test_engine_env_is_child_only_copied_eagerly_and_default_omits_env(monkeypatch):
    import saturate.engine as engmod

    captured: list[dict] = []

    class DummyProc:
        pid = 12345

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def fake_popen(cmd, **kwargs):
        captured.append({"cmd": cmd, **kwargs})
        return DummyProc()

    monkeypatch.setattr(engmod, "_port_in_use", lambda port: False)
    monkeypatch.setattr(engmod.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(engmod, "wait_for_health", lambda *a, **k: None)
    monkeypatch.setenv("FOO", "parent")
    monkeypatch.setenv("UNSET_ME", "parent-value")

    env = {"FOO": "bar", "UNSET_ME": None}
    eng = Engine(model="x", cmd=["true"], port=59991, env=env)
    env["FOO"] = "mutated-after-init"
    eng.__enter__()

    child_env = captured[-1]["env"]
    assert child_env["FOO"] == "bar"
    assert "UNSET_ME" not in child_env
    assert "PATH" in child_env  # the rest of os.environ is inherited
    assert os.environ["FOO"] == "parent"
    assert os.environ["UNSET_ME"] == "parent-value"

    eng_none = Engine(model="x", cmd=["true"], port=59991)
    eng_none.__enter__()
    assert "env" not in captured[-1]  # env=None leaves Popen's default environment inheritance


def test_python_with_explicit_path_searches_path_first_and_ignores_empty_segments(tmp_path, monkeypatch):
    from saturate.engine import python_with

    _fake_python(tmp_path / "wrong-env", has_module=False)
    override = _fake_python(tmp_path / "override-env", has_module=True)
    wrong_dir = tmp_path / "wrong-env"
    assert python_with("no_such_module_here", path=str(wrong_dir)) == sys.executable
    # an explicit path overrides sys.executable even when sys.executable has the module
    assert python_with("json", path=str(tmp_path / "override-env")) == override

    cwd = tmp_path / "cwd"
    _fake_python(cwd, has_module=True)
    monkeypatch.chdir(cwd)
    assert python_with("no_such_module_here", path="") == sys.executable
    assert python_with("no_such_module_here", path=os.pathsep) == sys.executable


def test_python_with_passes_env_to_the_module_check(tmp_path, monkeypatch):
    import saturate.engine as engine

    fake = _fake_python(tmp_path / "env-python", has_module=True)
    seen: list[tuple[str, dict | None]] = []
    real = engine._has_module

    def recording(python, module, env=None):
        seen.append((python, dict(env) if env is not None else None))
        return real(python, module, env=env)

    monkeypatch.setattr(engine, "_has_module", recording)
    env = {"PATH": str(tmp_path / "env-python")}
    assert engine.python_with("no_such_module_here", env=env) == fake
    assert seen[-1] == (fake, env) and all(e == env for _, e in seen)


def test_has_module_env_reaches_the_check(tmp_path):
    import saturate.engine as engine

    (tmp_path / "saturate_env_probe_mod.py").write_text("x = 1\n")
    assert not engine._has_module(sys.executable, "saturate_env_probe_mod")
    assert engine._has_module(
        sys.executable, "saturate_env_probe_mod", env={**os.environ, "PYTHONPATH": str(tmp_path)}
    )


def test_engine_sglang_boot_respects_child_path(tmp_path, monkeypatch):
    import saturate.engine as engmod

    image_python = _fake_python(tmp_path / "image-env", has_module=True)
    monkeypatch.setattr(engmod, "_port_in_use", lambda port: False)
    monkeypatch.setattr(engmod, "wait_for_health", lambda *a, **k: None)

    eng = Engine(
        model="org/model",
        engine="sglang",
        port=59992,
        env={"PATH": str(tmp_path / "image-env")},
    )
    with eng:
        assert eng.proc is not None
        args = eng.proc.args
        assert isinstance(args, list)
        assert args[:3] == [image_python, "-m", "sglang.launch_server"]


def test_engine_env_real_subprocess_resolves_from_child_path_and_receives_child_env(tmp_path, monkeypatch):
    import shlex
    import time

    import saturate.engine as engmod

    out_file = tmp_path / "child-env.txt"
    srv = tmp_path / "custom-srv"
    srv.write_text(
        f'#!/bin/sh\nprintf \'%s\\n%s\\n\' "$FOO" "${{UNSET_ME-<unset>}}" > {shlex.quote(str(out_file))}\n'
    )
    srv.chmod(0o755)
    monkeypatch.setenv("FOO", "parent")
    monkeypatch.setenv("UNSET_ME", "parent-value")
    monkeypatch.setattr(engmod, "_port_in_use", lambda port: False)

    def wait_for_child(*args, **kwargs):
        deadline = time.monotonic() + 10
        proc = kwargs.get("proc")
        while time.monotonic() < deadline:
            if out_file.exists() and out_file.stat().st_size > 0:
                return
            if proc is not None and proc.poll() is not None:
                return
            time.sleep(0.01)

    monkeypatch.setattr(engmod, "wait_for_health", wait_for_child)
    with Engine(
        model="x",
        cmd=["custom-srv"],
        port=59993,
        env={"PATH": str(tmp_path), "FOO": "from-child", "UNSET_ME": None},
    ) as endpoint:
        assert endpoint.endswith(":59993/v1")
        assert out_file.exists()

    assert out_file.read_text().splitlines() == ["from-child", "<unset>"]
    assert os.environ["FOO"] == "parent"
    assert os.environ["UNSET_ME"] == "parent-value"


def test_wait_for_health_supports_custom_health_route_and_get_trial_over_http(caplog):
    """A server exposing /livez (not /health) and GET /v1/models (returning 405 on POST) passes
    readiness over real HTTP with health_route='/livez' and method='GET'."""
    import http.server
    import threading

    from saturate import wait_for_health

    seen: list[tuple[str, str, str | None, str | None, str | None]] = []

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(
                (
                    "GET",
                    self.path,
                    self.headers.get("x-saturate-probe"),
                    self.headers.get("authorization"),
                    self.headers.get("content-type"),
                )
            )
            if self.path in ("/livez", "/v1/models"):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"ok": true}')
            else:
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            seen.append(
                (
                    "POST",
                    self.path,
                    self.headers.get("x-saturate-probe"),
                    self.headers.get("authorization"),
                    self.headers.get("content-type"),
                )
            )
            self.send_response(405)
            self.end_headers()

        def log_message(self, format, *args):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    endpoint = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        with pytest.raises(TimeoutError):
            wait_for_health(endpoint, timeout_s=1, poll_interval=0.05)

        seen.clear()
        caplog.clear()
        with caplog.at_level("INFO", logger="saturate.engine"):
            wait_for_health(
                endpoint,
                timeout_s=5,
                consecutive=2,
                poll_interval=0.02,
                headers={"Authorization": "Bearer tok"},
                health_route="/livez",
                route="/models",
                method="get",
                accept=lambda r: r.status_code == 200,
            )
    finally:
        server.shutdown()
        server.server_close()

    assert seen == [
        ("GET", "/livez", None, "Bearer tok", None),
        ("GET", "/livez", None, "Bearer tok", None),
        ("GET", "/v1/models", "breaker", "Bearer tok", None),
    ]
    assert "engine ready (/livez x2 + trial 200)" in caplog.text


def test_engine_forwards_health_route_and_get_ready_method(monkeypatch):
    """Engine forwards health_route and ready_method, and omits the default POST body on GET."""
    import saturate.engine as engmod

    seen: list[dict] = []

    class DummyProc:
        pid = 12345

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(engmod, "_port_in_use", lambda port: False)
    monkeypatch.setattr(engmod.subprocess, "Popen", lambda *a, **k: DummyProc())
    monkeypatch.setattr(engmod, "wait_for_health", lambda *a, **k: seen.append(k))

    eng = Engine(
        model="org/my-model",
        cmd=["true"],
        port=59996,
        health_route="/healthz",
        ready_route="/models",
        ready_method="get",
    )
    eng.__enter__()
    assert seen[-1]["health_route"] == "/healthz"
    assert seen[-1]["route"] == "/models"
    assert seen[-1]["method"] == "GET"
    assert seen[-1]["payload"] is None


@pytest.mark.parametrize(
    ("kwargs", "engine_match", "wfh_match"),
    [
        (
            {"health_route": "healthz"},
            "health_route must be a printable ASCII path starting with '/'",
            "health_route must be a printable ASCII path starting with '/'",
        ),
        (
            {"health_route": ""},
            "health_route must be a printable ASCII path starting with '/'",
            "health_route must be a printable ASCII path starting with '/'",
        ),
        (
            {"health_route": "/healthz "},
            "health_route must be a printable ASCII path starting with '/'",
            "health_route must be a printable ASCII path starting with '/'",
        ),
        (
            {"health_route": "/héalth"},
            "health_route must be a printable ASCII path starting with '/'",
            "health_route must be a printable ASCII path starting with '/'",
        ),
        (
            {"ready_route": "models"},
            "ready_route must be a printable ASCII path starting with '/'",
            "route must be a printable ASCII path starting with '/'",
        ),
        (
            {"ready_route": "/models\n"},
            "ready_route must be a printable ASCII path starting with '/'",
            "route must be a printable ASCII path starting with '/'",
        ),
        (
            {"ready_method": "DELETE"},
            "ready_method must be 'GET' or 'POST'",
            "method must be 'GET' or 'POST'",
        ),
        (
            {"ready_method": "GET", "ready_payload": {"a": 1}},
            "payload cannot be sent with ready_method='GET'",
            "payload cannot be sent with method='GET'",
        ),
        (
            {"ready_method": "get", "ready_payload": {}},
            "payload cannot be sent with ready_method='GET'",
            "payload cannot be sent with method='GET'",
        ),
    ],
)
def test_engine_and_wait_for_health_reject_invalid_readiness_args(kwargs, engine_match, wfh_match):
    from saturate import wait_for_health

    with pytest.raises(ValueError, match=engine_match):
        Engine(model="x", cmd=["true"], **kwargs)

    rename = {"ready_method": "method", "ready_payload": "payload", "ready_route": "route"}
    wfh_kwargs = {rename.get(k, k): v for k, v in kwargs.items()}
    with pytest.raises(ValueError, match=wfh_match):
        wait_for_health("http://127.0.0.1:1/v1", timeout_s=1, **wfh_kwargs)


def test_wait_for_health_fails_fast_on_malformed_endpoint():
    """A malformed endpoint raises InvalidURL immediately instead of polling until timeout_s."""
    import http.client

    from saturate import wait_for_health

    with pytest.raises(http.client.InvalidURL):
        wait_for_health("http://127.0.0.1:1/v 1", timeout_s=60, poll_interval=1.0)


def test_engine_exit_handles_permission_error_in_sigkill_sweep(monkeypatch, caplog):
    """macOS raises EPERM when killpg targets a zombie process group in the final sweep;
    Engine.__exit__ must log and exit cleanly instead of raising PermissionError."""
    import logging
    from typing import Any, cast

    class _DummyProc:
        pid = 424242

        def poll(self):
            return 0  # leader already exited

        def wait(self, timeout=None):
            return 0

    eng = Engine(model="x", cmd=["true"])
    eng.proc = cast(Any, _DummyProc())
    kill_calls: list[tuple[int, int]] = []

    def fake_killpg(pgid: int, sig: int) -> None:
        kill_calls.append((pgid, sig))
        raise PermissionError("Operation not permitted")

    monkeypatch.setattr("saturate.engine.os.getpgid", lambda pid: pid)
    monkeypatch.setattr("saturate.engine.os.killpg", fake_killpg)
    with caplog.at_level(logging.WARNING, logger="saturate.engine"):
        eng.__exit__(None, None, None)
    assert len(kill_calls) == 1
    assert "still has members after SIGKILL sweep" in caplog.text
