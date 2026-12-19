"""rcdl.llm.serve's handling of a request, with tests/test_llm_vision.py's stub model (no NPU): the
server's sampling defaults (--temperature and the like) under the fields a request sets itself, and
OpenAI's developer role. Runs anywhere numpy is installed.
"""
import http.client
import json

from test_llm_vision import _import_llm_with_stub, _make_stub_model, _serve

USER = [{"role": "user", "content": "hi"}]


def _post(srv, body):
    """(status, the raw reply) of a POST: to /v1/completions with a prompt, else /v1/chat/completions."""
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
    c.request("POST", "/v1/completions" if "prompt" in body else "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, r.read()


def _main(monkeypatch, serve, argv):
    """serve.main with these options, without a model or a socket."""

    class Server:
        def __init__(self, *a):
            pass

        def serve_forever(self):
            raise KeyboardInterrupt

    for k in ("MODEL", "BATCHER", "NAME", "API_KEY", "DEFAULTS"):
        monkeypatch.setattr(serve, k, getattr(serve, k))  # (put back after the test)
    monkeypatch.setattr(serve, "load", lambda *a, **kw: None)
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
