"""rcdl.llm.serve's handling of a request, with tests/test_llm_vision.py's stub model (no NPU): the
server's sampling defaults (--temperature and the like) under the fields a request sets itself, OpenAI's
developer role, and a client that breaks off. Runs anywhere numpy is installed.
"""
import http.client
import json
import socket
import threading
import time

from test_llm_vision import _import_llm_with_stub, _make_stub_model, _serve

USER = [{"role": "user", "content": "hi"}]


def _post(srv, body):
    """(status, the raw reply) of a POST: to /v1/completions with a prompt, else /v1/chat/completions."""
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
    c.request("POST", "/v1/completions" if "prompt" in body else "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read()


def _main(monkeypatch, serve, argv, load=lambda *a, **kw: None):
    """serve.main with these options, without a model or a socket."""

    class Server:
        def __init__(self, *a):
            pass

        def serve_forever(self):
            raise KeyboardInterrupt

    for k in ("MODEL", "BATCHER", "NAME", "API_KEY", "DEFAULTS"):
        monkeypatch.setattr(serve, k, getattr(serve, k))  # (put back after the test)
    monkeypatch.setattr(serve, "load", load)
    monkeypatch.setattr(serve, "ThreadingHTTPServer", Server)
    serve.main(["model"] + argv)


def _sampling_seen(m):
    """The sampling each generation of the stub model starts with: (temperature, top_k, top_p, min_p,
    repetition_penalty, presence_penalty, frequency_penalty)."""
    seen, make = [], m._sampler

    def sampler(*a, **kw):
        seen.append(tuple(a[:7]))
        return make(*a, **kw)

    m._sampler = sampler
    return seen


def _post_all(monkeypatch, serve, m, bodies):
    srv = _serve(monkeypatch, serve, m)
    try:
        return [_post(srv, dict(b, max_tokens=4)) for b in bodies]
    finally:
        srv.shutdown()
        srv.server_close()


def test_the_server_s_sampling_options_are_defaults_a_request_overrides(tmp_path, monkeypatch):
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    _main(monkeypatch, serve, ["--temperature", "1.0", "--top-k", "20", "--presence-penalty", "2.0"])
    assert serve.DEFAULTS == {"temperature": 1.0, "top_k": 20, "presence_penalty": 2.0}
    m = _make_stub_model(llm, tmp_path, sequences=1)
    seen = _sampling_seen(m)
    replies = _post_all(monkeypatch, serve, m, [
        {"messages": USER},
        {"messages": USER, "temperature": 0, "top_p": 0.9, "presence_penalty": 0.5},
        {"prompt": "hi"}])
    assert [status for status, _ in replies] == [200, 200, 200], replies
    assert seen == [(1.0, 20, 1.0, 0.0, 1.0, 2.0, 0.0),
                    (0.0, 20, 0.9, 0.0, 1.0, 0.5, 0.0),
                    (1.0, 20, 1.0, 0.0, 1.0, 2.0, 0.0)]


def test_without_the_options_a_request_without_sampling_fields_is_greedy(tmp_path, monkeypatch):
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    _main(monkeypatch, serve, [])
    assert serve.DEFAULTS == {}
    m = _make_stub_model(llm, tmp_path, sequences=1)
    seen = _sampling_seen(m)
    replies = _post_all(monkeypatch, serve, m, [{"messages": USER}])
    assert replies[0][0] == 200, replies
    assert seen == [(0.0, 0, 1.0, 0.0, 1.0, 0.0, 0.0)]


def test_the_model_is_loaded_with_the_options(monkeypatch):
    _, _, serve = _import_llm_with_stub(monkeypatch)
    seen = []
    monkeypatch.setattr(serve, "load", lambda *a, **kw: seen.append((a, kw)))
    main = {"max_context": 8192, "prefix_cache": 8, "front": "", "sequences": 1, "address_space_split": 0}
    for argv, want in (([], main), (["--space-split", "18"], {**main, "address_space_split": 18})):
        _main(monkeypatch, serve, argv, load=serve.load)
        assert seen.pop() == (("model",), want)


def test_a_developer_message_is_taken_as_the_system_message(tmp_path, monkeypatch):
    """The same prompt as with a system message; a developer message after the question is the
    request's error, as a system message there is (the Qwen3.5 template's rule)."""
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=1)
    texts, encode = [], m.encode
    m.encode = lambda text: texts.append(text) or encode(text)
    rendered = []
    for role in ("developer", "system"):
        texts.clear()
        status, raw = _post_all(monkeypatch, serve, m, [{"messages": [{"role": role, "content": "Be brief."}] + USER}])[0]
        assert status == 200, raw
        rendered.append(list(texts))
    assert rendered[0] == rendered[1] and any("<|im_start|>system\nBe brief." in t for t in rendered[0])
    status, raw = _post_all(monkeypatch, serve, m, [{"messages": USER + [{"role": "developer", "content": "Be brief."}]}])[0]
    assert status == 400 and b"must come first" in raw, raw


def test_a_chat_request_without_messages_is_the_request_s_error(tmp_path, monkeypatch):
    """(It used to drop the connection: the image check read the messages before anything checked them.)"""
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=1)
    for status, raw in _post_all(monkeypatch, serve, m, [{}, {"messages": []}, {"messages": "hi"}, {"messages": ["hi"]}]):
        assert status == 400 and b"messages" in raw, raw


def test_a_stream_broken_off_is_ended_while_its_request_has_the_model(tmp_path, monkeypatch):
    """Ending a generation saves the context. Behind the request's turn, that save would run beside the next
    request, and could keep that one's state under this one's text."""
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    m = _make_stub_model(llm, tmp_path, sequences=1, steps=1000)
    step, save, lock = m._m.feed_sample, m.save_context, threading.RLock()
    steps = []
    m._m.feed_sample = lambda ids, sampler, **kw: steps.append(time.sleep(0.002)) or step(ids, sampler, **kw)
    m.decode = lambda ids, skip_special_tokens=False: "x" * len(ids)  # (every token is a piece to send)
    owned = []  # (per save: does the thread that saves have the model?)
    m.save_context = lambda **kw: owned.append(lock._is_owned()) or save(**kw)
    monkeypatch.setattr(serve, "LOCK", lock)
    srv = _serve(monkeypatch, serve, m)
    reported = []
    monkeypatch.setattr(srv, "handle_error", lambda request, address: reported.append(address))
    try:
        body = json.dumps({"prompt": "hi", "max_tokens": 900, "stream": True}).encode()
        first = socket.create_connection(srv.server_address, timeout=30)
        first.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        got = b""
        while b"data: " not in got:
            got += first.recv(1000)
        second = []
        t = threading.Thread(target=lambda: second.append(_post(srv, {"prompt": "other", "max_tokens": 4})))
        t.start()  # (waits for the first one's end)
        time.sleep(0.05)
        assert not second and not owned
        first.close()
        t.join(30)
        assert second and second[0][0] == 200, second
        deadline = time.monotonic() + 5
        while len(owned) < 2 and time.monotonic() < deadline:
            time.sleep(0.01)
    finally:
        srv.shutdown()
        srv.server_close()
    assert len(steps) < 800  # (the first one was broken off, not run to its end)
    assert owned == [True, True]
    assert not reported


def test_nonreading_client_releases_generation_before_next_request(tmp_path, monkeypatch):
    """Force TCP backpressure without closing the first connection."""
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    model = _make_stub_model(llm, tmp_path, sequences=1)
    entered, closed = threading.Event(), threading.Event()
    lock = threading.RLock()
    ownership = []
    real_run = serve.TextRun

    class LargeStream:
        def __iter__(self):
            try:
                entered.set()
                while True:
                    yield "x" * (1 << 20), []
            finally:
                ownership.append(lock._is_owned())
                closed.set()

    def run(*args):
        return real_run(*args) if entered.is_set() else LargeStream()

    monkeypatch.setattr(serve, "TextRun", run)
    monkeypatch.setattr(serve, "LOCK", lock)
    srv = _serve(monkeypatch, serve, model)
    srv.write_timeout = 0.15
    first = socket.socket()
    first.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    first.settimeout(5)
    try:
        first.connect(srv.server_address)
        body = json.dumps({"prompt": "first", "stream": True, "max_tokens": 10}).encode()
        first.sendall(b"POST /v1/completions HTTP/1.1\r\nHost: test\r\nContent-Length: %d\r\n\r\n" % len(body) + body)
        assert entered.wait(5)
        assert closed.wait(4), "generation held by a non-reading client"
        assert ownership == [True]
        assert _post(srv, {"prompt": "second", "max_tokens": 2})[0] == 200
    finally:
        first.close()
        srv.shutdown()
        srv.server_close()


def test_write_timeout_setting(monkeypatch):
    import argparse
    import pytest
    _, _, serve = _import_llm_with_stub(monkeypatch)
    assert serve._write_timeout("0.25") == 0.25
    for bad in ("0", "-1", "nan", "inf", "1e100"):
        with pytest.raises(argparse.ArgumentTypeError):
            serve._write_timeout(bad)
