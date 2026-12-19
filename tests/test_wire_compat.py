"""Wire-protocol, canonical Response/Failure exchange, ResponseParser, strict charset decoding,
RFC 9110 retry rules, generic headers, sticky-token fix, and Done.row retention tests."""

from __future__ import annotations

import asyncio
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import MappingProxyType
from typing import Any, cast

import pytest
from multidict import CIMultiDictProxy
from stub_server import StubLimiter

import saturate.transport as transport
from saturate import (
    AdaptiveClient,
    AdaptiveLimiter,
    Attempt,
    Failure,
    FileSink,
    Fixed,
    ParquetSink,
    Request,
    Response,
    ResponseParser,
    make_json_request,
    make_multipart_request,
    pump,
    read_output,
    through,
)
from saturate.controller import Obs
from saturate.core import Done
from saturate.http import HttpClient, Reply, Timeouts
from saturate.sink import drain
from saturate.transport import (
    Breaker,
    _content_type,
    _read,
    call_endpoint,
    classify,
    request_model,
    response_finish_reasons,
    response_usage,
)

# --- Request / Response / Failure / ResponseParser contracts ----------------------------------


def test_request_xor_and_response_mode_validation():
    req_j = make_json_request("/v1/audio/speech", MappingProxyType({"model": "tts"}), response="bytes")
    assert (req_j.kind, req_j.response, req_j.json) == ("json", "bytes", {"model": "tts"})
    assert request_model(req_j) == "tts"

    req_m = make_multipart_request(
        "/v1/audio/transcriptions",
        MappingProxyType({"model": "whisper-v3"}),
        MappingProxyType({"file": ("a.wav", b"RIFF")}),
        response="text",
    )
    assert (req_m.kind, req_m.response) == ("multipart", "text")
    assert request_model(req_m) == "whisper-v3"

    with pytest.raises(ValueError, match="Request.kind"):
        Request(cast(Any, "xml"), "/r")
    with pytest.raises(ValueError, match="Request.response"):
        Request("json", "/r", json={}, response=cast(Any, "xml"))
    with pytest.raises(ValueError, match="cannot set data or files"):
        Request("json", "/r", json={}, data={"a": 1})
    with pytest.raises(ValueError, match="cannot set data or files"):
        Request("json", "/r", json={}, files={"f": b"x"})
    with pytest.raises(ValueError, match="cannot set json"):
        Request("multipart", "/r", json={"a": 1}, files={"f": b"x"})


def test_response_headers_always_case_insensitive_and_response_parser_non_callable():
    resp = Response(b"RIFF", {"X-Sample-Rate": "24000", "Content-Type": "audio/wav"}, 200)
    assert isinstance(resp.headers, CIMultiDictProxy)
    assert resp.headers["x-sample-rate"] == "24000"
    assert resp.headers["CONTENT-TYPE"] == "audio/wav"

    fail = Failure("http 408", "http 408 after retries: timeout")
    assert str(fail) == fail.message

    rp = ResponseParser(lambda row, r: {"sr": r.headers["x-sample-rate"]})
    assert not callable(rp)
    with pytest.raises(TypeError, match="callable"):
        ResponseParser(cast(Any, "not-callable"))


def test_transport_has_zero_vendor_headers_or_mime_prefix_lists():
    src = Path(transport.__file__).read_text(encoding="utf-8").lower()
    for forbidden in ("x-sglang-omni", "x-vllm-omni", "_binary_type_prefixes", "audio/", "video/", "image/"):
        assert forbidden not in src


# --- Strict MIME / charset & response-mode decoding -------------------------------------------


@pytest.mark.parametrize(
    "raw_ct, expected_ct, expected_charset",
    [
        ("", "", None),
        ("   ", "", None),
        ("invalid-no-slash", "", None),
        ("; charset=utf-8", "", "utf-8"),
        ("application/json", "application/json", None),
        ("application/problem+json; charset=UTF-8", "application/problem+json", "UTF-8"),
        ('text/plain; charset="ISO-8859-1"', "text/plain", "ISO-8859-1"),
        ("text/plain; charset*=utf-8''iso-8859-1", "text/plain", "iso-8859-1"),
        ("application/json; charset=", "application/json", None),
    ],
)
def test_content_type_parser_handles_edge_cases(raw_ct, expected_ct, expected_charset):
    assert _content_type({"Content-Type": raw_ct}) == (expected_ct, expected_charset)


@pytest.mark.parametrize(
    "fixture, body, headers, expected",
    [
        (
            "openai-chat",
            b'{"choices": [{"message": {"content": "hi"}}]}',
            {"content-type": "application/json"},
            {"choices": [{"message": {"content": "hi"}}]},
        ),
        (
            "tei-embed-array",
            b"[[0.1, 0.2], [0.3, 0.4]]",
            {"content-type": "application/json"},
            [[0.1, 0.2], [0.3, 0.4]],
        ),
        (
            "tei-rerank-array",
            b'[{"index": 0, "score": 0.9}]',
            {"content-type": "application/json"},
            [{"index": 0, "score": 0.9}],
        ),
        ("json-null", b"null", {"content-type": "application/json"}, None),
        ("json-scalar", b"42", {"content-type": "application/json"}, 42),
        ("json-utf8-bom", b'\xef\xbb\xbf{"ok": true}', {"content-type": "application/json"}, {"ok": True}),
        ("json-utf16", '{"ok": true}'.encode("utf-16"), {"content-type": "application/json"}, {"ok": True}),
        ("json-mislabelled-octet", b'{"ok": 1}', {"content-type": "application/octet-stream"}, {"ok": 1}),
    ],
)
def test_read_json_accepts_any_valid_json_value(fixture, body, headers, expected):
    res = _read(Reply(200, headers, body), "json")
    assert isinstance(res, Response), fixture
    assert res.body == expected and res.status_code == 200


def test_read_204_no_content_across_all_modes():
    r = Reply(204, {}, b"")
    rj = _read(r, "json")
    rt = _read(r, "text")
    rb = _read(r, "bytes")
    assert isinstance(rj, Response) and rj.body is None and rj.status_code == 204
    assert isinstance(rt, Response) and rt.body == "" and rt.status_code == 204
    assert isinstance(rb, Response) and rb.body == b"" and rb.status_code == 204


def test_read_empty_200_and_html_and_sse_and_mismatch():
    # Empty 200 fails (retry + breaker) in json and bytes, succeeds in text (silent audio clip).
    empty = Reply(200, {}, b"")
    ej = _read(empty, "json")
    eb = _read(empty, "bytes")
    et = _read(empty, "text")
    assert not isinstance(ej, Response) and (ej.retry, ej.breaker_fail, ej.kind) == (
        True,
        True,
        "http 200 (not json)",
    )
    assert not isinstance(eb, Response) and (eb.retry, eb.breaker_fail, eb.kind) == (
        True,
        True,
        "http 200 (not bytes)",
    )
    assert isinstance(et, Response) and et.body == ""

    # HTML proxy page fails (retry + breaker) across all three modes.
    html = Reply(200, {"Content-Type": "text/html; charset=utf-8"}, b"<html>maintenance</html>")
    for mode in ("json", "text", "bytes"):
        res = _read(html, mode)
        assert not isinstance(res, Response) and (res.retry, res.breaker_fail) == (True, True)
        assert res.kind == f"http 200 (not {mode})"

    # Mislabelled text/plain HTML page in json mode still trips unreadable_body (retry + breaker).
    sniff = _read(Reply(200, {"content-type": "text/plain"}, b"  <!DOCTYPE html><html>err</html>"), "json")
    assert not isinstance(sniff, Response) and (sniff.retry, sniff.breaker_fail) == (True, True)

    # SSE stream fails non-retryably without tripping breaker and hints stream=false in all modes.
    sse = Reply(200, {"content-type": "text/event-stream"}, b"data: {}\n\n")
    for mode in ("json", "text", "bytes"):
        res = _read(sse, mode)
        assert not isinstance(res, Response) and (res.retry, res.pressure, res.breaker_fail) == (
            False,
            False,
            False,
        )
        assert "stream=false" in res.error and res.kind == "http 200 (content-type)"

    # Explicit binary Content-Type on json route is a non-retryable config mismatch, never breaker fail.
    wav = _read(Reply(200, {"content-type": "audio/wav"}, b"RIFF\x24\x00\x00\x00WAVE"), "json")
    assert not isinstance(wav, Response) and (wav.retry, wav.pressure, wav.breaker_fail) == (
        False,
        False,
        False,
    )
    assert wav.kind == "http 200 (content-type)" and "response='bytes'" in wav.error

    # Malformed Content-Type without '/' falls back to missing CT -> unreadable_body (retry + breaker).
    bad_ct = _read(Reply(200, {"content-type": "not-a-mime-type"}, b"not json"), "json")
    assert not isinstance(bad_ct, Response) and (bad_ct.retry, bad_ct.breaker_fail) == (True, True)


def test_read_text_strict_charset_decoding_and_transform_codec_rejection():
    latin = _read(Reply(200, {"Content-Type": "text/plain; charset=iso-8859-1"}, b"caf\xe9"), "text")
    assert isinstance(latin, Response) and latin.body == "café"

    utf16 = _read(
        Reply(200, {"Content-Type": "text/plain; charset=utf-16"}, "héllo".encode("utf-16")), "text"
    )
    assert isinstance(utf16, Response) and utf16.body == "héllo"

    # Invalid UTF-8 bytes fail cleanly instead of inserting U+FFFD replacement characters.
    png = _read(Reply(200, {"Content-Type": "text/plain"}, b"\x89PNG\r\n\x1a\n"), "text")
    assert not isinstance(png, Response)
    assert (png.retry, png.pressure, png.breaker_fail, png.kind) == (
        False,
        False,
        False,
        "http 200 (not text)",
    )

    # Transform, escape, IDNA, and unknown codecs are all rejected cleanly.
    for bad_charset in (
        "unicode_escape",
        "raw_unicode_escape",
        "rot_13",
        "base64",
        "hex",
        "bz2",
        "zlib",
        "uu",
        "quopri",
        "idna",
        "punycode",
        "undefined",
        "charmap",
        "bogus-charset-999",
    ):
        res = _read(Reply(200, {"Content-Type": f"text/plain; charset={bad_charset}"}, b"hello"), "text")
        assert not isinstance(res, Response), bad_charset
        assert (res.retry, res.pressure, res.breaker_fail, res.kind) == (
            False,
            False,
            False,
            "http 200 (not text)",
        ), bad_charset


# --- RFC 9110 408 + 5xx Retry-After -----------------------------------------------------------


@pytest.mark.internals
def test_rfc_408_and_5xx_retry_after_honored_while_preserving_pressure_and_breaker(monkeypatch):
    waits: list[float] = []

    async def record_sleep(seconds: float) -> None:
        waits.append(seconds)

    monkeypatch.setattr(transport.asyncio, "sleep", record_sleep)

    # 408 with Retry-After retries, reports pressure + breaker_fail, and waits Retry-After.
    out_408 = classify(408, "3", "request timeout")
    assert (out_408.retry, out_408.pressure, out_408.breaker_fail, out_408.retry_after, out_408.kind) == (
        True,
        True,
        True,
        3.0,
        "http 408",
    )

    # 503 with Retry-After sleeps 4..4.8s while still signalling pressure + breaker_fail.
    replies = [
        Reply(503, {"Retry-After": "4"}, b"overloaded"),
        Reply(408, {"Retry-After": "2"}, b"timed out"),
        Reply(200, {"Content-Type": "application/json"}, b'{"ok": true}'),
    ]

    class _Seq:
        timeouts = Timeouts()

        async def post(self, url, **kwargs):
            return replies.pop(0)

    observed: list[Attempt] = []
    breaker = Breaker()
    resp, fail = asyncio.run(
        call_endpoint(
            cast(HttpClient, _Seq()),
            "http://x",
            make_json_request("/chat/completions", {}),
            breaker,
            observed.append,
            budget_s=60.0,
        )
    )
    assert fail is None and resp is not None and resp.body == {"ok": True}
    assert len(waits) == 2 and 4.0 <= waits[0] <= 4.8 and 2.0 <= waits[1] <= 2.4
    assert sum(a.pressure for a in observed) == 1  # once per row
    assert sum(a.retry for a in observed) == 2
    assert breaker.consecutive == 0


# --- Generic headers & sticky-token fix -------------------------------------------------------


def test_generic_header_usage_and_finish_reason_precedence():
    # Body usage wins over headers; explicit 0 is reported=True.
    r1 = Response(
        {"usage": {"prompt_tokens": 0, "completion_tokens": 0}, "choices": [{"finish_reason": "stop"}]},
        {"X-Prompt-Tokens": "99", "X-Completion-Tokens": "88", "X-Finish-Reason": "length"},
        200,
    )
    assert response_usage(r1) == (0, 0, True)
    assert response_finish_reasons(r1) == ("stop",)

    # Null/empty body usage or binary body falls back to generic headers.
    r2 = Response(
        {"usage": {"prompt_tokens": None}},
        {"X-Prompt-Tokens": "12", "X-Completion-Tokens": "34", "X-Finish-Reason": "length"},
        200,
    )
    assert response_usage(r2) == (12, 34, True)
    assert response_finish_reasons(r2) == ("length",)

    r3 = Response(b"RIFF", {"x-completion-tokens": "50"}, 200)
    assert response_usage(r3) == (0, 50, True)
    assert response_finish_reasons(r3) == ()

    # Malformed header tokens and missing usage return reported=False.
    r4 = Response(b"RIFF", {"x-prompt-tokens": "-5", "x-completion-tokens": "abc"}, 200)
    assert response_usage(r4) == (0, 0, False)


@pytest.mark.internals
def test_sticky_token_fix_clears_when_tokenless_completions_arrive():
    """After a token-reporting tick, a tick with only tokenless completions must emit
    tok_s=None (falling back to rows/s) instead of freezing at tok_s=0.0; explicit 0-token
    reports still emit 0.0."""

    class _Recorder:
        initial = 2
        last_reason = "hold"

        def __init__(self) -> None:
            self.seen: list[Obs] = []

        def decide(self, obs: Obs, limit: int) -> int:
            self.seen.append(obs)
            return limit

    ctrl = _Recorder()

    async def go():
        lim = AdaptiveLimiter(window=cast(Fixed, ctrl))
        async with lim.slot():
            lim.observe(Attempt(ok=True, tokens=100, tokens_reported=True))
            await lim._tick()  # tick 0: tokens > 0
            await lim._tick()  # tick 1: stalled in-flight -> 0.0
            lim.observe(Attempt(ok=True, tokens=0, tokens_reported=False))
            lim.observe(Attempt(ok=True, tokens=0, tokens_reported=False))
            await lim._tick()  # tick 2: all completions tokenless -> None (not stuck at 0.0!)
            await lim._tick()  # tick 3: still tokenless while in-flight -> None
            lim.observe(Attempt(ok=True, tokens=0, tokens_reported=True))
            await lim._tick()  # tick 4: explicit 0-token report -> 0.0

    asyncio.run(go())
    assert ctrl.seen[0].tok_s is not None and ctrl.seen[0].tok_s > 0
    assert ctrl.seen[1].tok_s == 0.0
    assert ctrl.seen[2].tok_s is None and ctrl.seen[2].successes == 2
    assert ctrl.seen[3].tok_s is None
    assert ctrl.seen[4].tok_s == 0.0


# --- End-to-end local HTTP server: ResponseParser, TEI arrays, audio bytes, SRT text, 204 -----


class _MultiModalServer:
    """Tiny local HTTP/1.1 server speaking JSON arrays, null, 204, text/srt, binary audio, and errors."""

    def __init__(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), self._make_handler())
        self._server = server
        self.port = server.server_address[1]
        self._thread = threading.Thread(target=server.serve_forever, daemon=True)

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def _make_handler(self):
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", 0))
                raw = self.rfile.read(length)
                if self.path == "/v1/audio/speech":
                    payload = json.loads(raw)
                    wav = b"RIFF" + payload["input"].encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "audio/wav")
                    self.send_header("X-Sample-Rate", "24000")
                    self.send_header("X-Prompt-Tokens", "10")
                    self.send_header("X-Completion-Tokens", "20")
                    self.send_header("X-Finish-Reason", "length")
                    self.send_header("Content-Length", str(len(wav)))
                    self.end_headers()
                    self.wfile.write(wav)
                    return
                if self.path == "/embed":
                    payload = json.loads(raw)
                    vec = [[float(len(payload["inputs"])), 1.0]]
                    out = json.dumps(vec).encode()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if self.path == "/srt":
                    out = "1\n00:00:00,000 --> 00:00:01,000\ncafé\n".encode("iso-8859-1")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/plain; charset=iso-8859-1")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if self.path == "/null":
                    out = b"null"
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                if self.path == "/nocontent":
                    self.send_response(204)
                    self.send_header("X-Empty", "yes")
                    self.end_headers()
                    return
                if self.path == "/sse":
                    out = b'data: {"ok": true}\n\n'
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Content-Length", str(len(out)))
                    self.end_headers()
                    self.wfile.write(out)
                    return
                self.send_response(404)
                self.end_headers()

        return Handler

    def __enter__(self) -> _MultiModalServer:
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(5)


def test_end_to_end_audio_bytes_tei_array_srt_text_null_204_and_sse(tmp_path):
    with _MultiModalServer() as srv:
        # 1. Binary audio + ResponseParser + generic headers + FileSink
        audio_dir = tmp_path / "audio"
        seen_sr: list[int] = []

        def parse_audio(row: dict[str, Any], resp: Response) -> dict[str, Any]:
            assert resp.status_code == 200
            seen_sr.append(int(resp.headers["x-sample-rate"]))
            return {"audio": resp.body}

        s_audio = pump(
            [{"id": "c1", "text": "hello"}, {"id": "c2", "text": "world"}],
            lambda r: make_json_request("/v1/audio/speech", {"input": r["text"]}, response="bytes"),
            ResponseParser(parse_audio),
            endpoint=srv.endpoint,
            output=FileSink(audio_dir, ext=".wav", key="audio"),
            window=Fixed(2),
            id_key="id",
            signal_source="none",
        )
        assert (s_audio.rows_processed, s_audio.rows_failed) == (2, 0)
        assert (s_audio.prompt_tokens, s_audio.completion_tokens) == (20, 40)
        assert s_audio.finish_reasons == {"length": 2}
        assert seen_sr == [24000, 24000]
        assert (audio_dir / "c1.wav").read_bytes() == b"RIFFhello"
        assert (audio_dir / "c2.wav").read_bytes() == b"RIFFworld"

        # 2. TEI bare JSON array -> ParquetSink
        tei_dir = tmp_path / "tei"
        s_tei = pump(
            [{"id": "e1", "text": "abcd"}],
            lambda r: make_json_request("/embed", {"inputs": r["text"]}),
            lambda row, arr: {"vec": arr[0]},
            endpoint=srv.endpoint,
            output=tei_dir,
            window=Fixed(1),
            id_key="id",
            signal_source="none",
        )
        assert (s_tei.rows_processed, s_tei.rows_failed) == (1, 0)
        assert dict(read_output(tei_dir)) == {"e1": {"vec": [4.0, 1.0]}}

        # 3. ISO-8859-1 SRT text -> FileSink
        srt_dir = tmp_path / "srt"
        s_srt = pump(
            [{"id": "s1"}],
            lambda r: make_multipart_request(
                "/srt", {"model": "w"}, {"file": ("a.wav", b"RIFF")}, response="text"
            ),
            lambda text: {"srt": text},
            endpoint=srv.endpoint,
            output=FileSink(srt_dir, ext=".srt", key="srt"),
            window=Fixed(1),
            id_key="id",
            signal_source="none",
        )
        assert (s_srt.rows_processed, s_srt.rows_failed) == (1, 0)
        assert (srt_dir / "s1.srt").read_text(encoding="utf-8").endswith("café\n")

        # 4. JSON null and 204 No Content succeed cleanly (never collide with failure).
        null_dir = tmp_path / "null_and_204"
        s_null = pump(
            [{"id": "n1", "path": "/null"}, {"id": "n2", "path": "/nocontent"}],
            lambda r: make_json_request(r["path"], {}),
            ResponseParser(lambda row, resp: {"status": resp.status_code, "was_none": resp.body is None}),
            endpoint=srv.endpoint,
            output=null_dir,
            window=Fixed(2),
            id_key="id",
            signal_source="none",
        )
        assert (s_null.rows_processed, s_null.rows_failed) == (2, 0)
        assert dict(read_output(null_dir)) == {
            "n1": {"status": 200, "was_none": True},
            "n2": {"status": 204, "was_none": True},
        }

        # 5. SSE response on json mode fails cleanly with structured error_counts (no retries).
        sse_dir = tmp_path / "sse"
        s_sse = pump(
            [{"id": "x1"}],
            lambda r: make_json_request("/sse", {}),
            lambda row, body: {"ok": True},
            endpoint=srv.endpoint,
            output=sse_dir,
            window=Fixed(1),
            id_key="id",
            fail_fast=0,
            signal_source="none",
        )
        assert (s_sse.rows_processed, s_sse.rows_failed) == (0, 1)
        assert s_sse.error_counts == {"http 200 (content-type)": 1}

        # 6. AdaptiveClient.send() vs post() compat on JSON null & 204.
        async def check_client():
            async with AdaptiveClient(srv.endpoint, window=Fixed(1), signal_source="none") as client:
                r_null, f_null = await client.send(make_json_request("/null", {}))
                assert (
                    r_null is not None
                    and f_null is None
                    and r_null.body is None
                    and r_null.status_code == 200
                )
                body_null, err_null = await client.post(make_json_request("/null", {}))
                assert body_null is None and err_null is None
                r_204, f_204 = await client.send(make_json_request("/nocontent", {}))
                assert r_204 is not None and f_204 is None and r_204.status_code == 204
                assert r_204.headers["x-empty"] == "yes"

        asyncio.run(check_client())


# --- Legacy post()-only subclasses, ResponseParser rejection, and Done.row dropping -----------


def test_legacy_post_subclass_works_and_rejects_response_parser(tmp_path):
    class PostOnlySubclass(AdaptiveClient):
        def __init__(self) -> None:
            super().__init__("http://localhost:9", window=Fixed(1), signal_source="none")
            self.calls = 0

        async def post(self, request, route="/chat/completions", on_admit=None):
            if on_admit is not None:
                on_admit()
            self.calls += 1
            return {"val": self.calls, "usage": {"prompt_tokens": 3, "completion_tokens": 4}}, None

    async def go():
        sub = PostOnlySubclass()
        async with sub as client:
            # Legacy parse works through overridden post()
            async with through(
                client, [("r1", {"x": 1})], lambda r: r, lambda row, body: {"v": body["val"]}
            ) as results:
                items = [d async for d in results]
            assert len(items) == 1 and items[0].out == {"v": 1} and items[0].row == {"x": 1}
            assert sub.calls == 1

            # ResponseParser explicitly refused instead of fabricating HTTP 200
            with pytest.raises(TypeError, match="ResponseParser requires a client implementing send"):
                async with through(
                    client,
                    [("r2", {"x": 2})],
                    lambda r: r,
                    ResponseParser(lambda row, resp: {"s": resp.status_code}),
                ):
                    pass

    asyncio.run(go())


def test_instance_monkeypatched_post_is_honored_and_rejects_response_parser(monkeypatch):
    async def go():
        async with AdaptiveClient("http://localhost:9", window=Fixed(1), signal_source="none") as client:

            async def fake_post(request, route="/chat/completions", on_admit=None):
                if on_admit is not None:
                    on_admit()
                return None, None  # valid JSON null through legacy post()

            monkeypatch.setattr(client, "post", fake_post)
            async with through(
                client, [("r1", {"x": 1})], lambda r: r, lambda row, body: {"was_none": body is None}
            ) as results:
                items = [d async for d in results]
            assert len(items) == 1 and items[0].error is None and items[0].out == {"was_none": True}

            with pytest.raises(TypeError, match="ResponseParser requires"):
                async with through(client, [("r2", {})], lambda r: r, ResponseParser(lambda row, resp: {})):
                    pass

    asyncio.run(go())


def test_done_row_preserved_in_through_and_dropped_on_pump_path(tmp_path):
    """Direct through() keeps Done.row; pump() passes _keep_row=False so queued Done objects
    drop input payload references before entering drain()."""
    seen_rows: list[dict[str, Any]] = []

    class SendClient:
        limiter = StubLimiter()

        async def send(self, request, route="/chat/completions", on_admit=None):
            if on_admit is not None:
                on_admit()
            return Response({"ok": 1}, {}, 200), None

    async def check_direct():
        client = cast(AdaptiveClient, SendClient())
        async with through(client, [("a", {"big": b"payload"})], lambda r: r, lambda r, b: {"ok": 1}) as res:
            items = [d async for d in res]
        assert items[0].row == {"big": b"payload"}

        async with through(
            client, [("b", {"big": b"payload"})], lambda r: r, lambda r, b: {"ok": 1}, _keep_row=False
        ) as res:
            async for d in res:
                seen_rows.append(d.row)
        assert seen_rows == [{}]

    asyncio.run(check_direct())

    # Also verify pump() wires _keep_row=False while parse() still receives the full input row.
    parsed_inputs: list[bytes] = []
    with _MultiModalServer() as srv:
        stats = pump(
            [{"id": "p1", "blob": b"hello"}],
            lambda r: make_json_request("/null", {}),
            lambda row, body: parsed_inputs.append(row["blob"]) or {"ok": True},
            endpoint=srv.endpoint,
            output=ParquetSink(tmp_path / "pq"),
            window=Fixed(1),
            id_key="id",
            signal_source="none",
        )
    assert stats.rows_processed == 1 and parsed_inputs == [b"hello"]


def test_writer_uses_structured_error_kind_directly():
    """drain() records Done.error_kind directly into Stats.error_counts without parsing prose."""

    class _NoopSink:
        def existing_ids(self, retry_errors: bool = False) -> set[str]:
            return set()

        def append(self, record: dict[str, Any], /) -> None:
            pass

        def flush(self) -> None:
            pass

    async def feed():
        yield Done("1", {}, None, "opaque custom message", error_kind="http 408")
        yield Done("2", {}, None, "another message", error_kind="http 200 (not text)")
        yield Done("3", {}, None, "http 400: legacy without error_kind")

    stats = asyncio.run(drain(feed(), _NoopSink()))
    assert stats.rows_failed == 3
    assert stats.error_counts == {"http 408": 1, "http 200 (not text)": 1, "http 400": 1}
