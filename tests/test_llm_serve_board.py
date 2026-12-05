"""rcdl.llm.serve on the board: the OpenAI-compatible endpoints over a converted model.

Needs the model directory in RCDL_LLM_MODEL (python -m rcdl.llm.convert); skips without it.
The server runs in a thread on a free local port; replies are greedy, so they must equal what
rcdl.llm.Model.chat gives for the same messages.
"""
import json
import os
import threading
import urllib.request

import pytest

MODEL = os.environ.get("RCDL_LLM_MODEL", "")
MSGS = [{"role": "user", "content": "Name three primary colours, comma separated."}]


@pytest.fixture(scope="module")
def server():
    if not MODEL or not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted language model: set RCDL_LLM_MODEL to its directory")
    pytest.importorskip("tokenizers")
    serve = pytest.importorskip("rcdl.llm.serve", reason="rcdl not importable (build on the board first)")
    from http.server import ThreadingHTTPServer
    serve.MODEL = serve.load(MODEL, max_context=1024)
    serve.NAME = "test-model"
    serve.API_KEY = None
    srv = ThreadingHTTPServer(("127.0.0.1", 0), serve.Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", serve.MODEL
    srv.shutdown()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode()


def test_models_lists_the_model(server):
    base, _ = server
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        data = json.loads(r.read())
    assert [m["id"] for m in data["data"]] == ["test-model"]


def test_a_chat_reply_is_the_model_s_greedy_reply(server):
    base, model = server
    out = json.loads(_post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 24}))
    msg = out["choices"][0]["message"]
    assert msg["role"] == "assistant"
    assert msg["content"] == model.chat(MSGS, max_new_tokens=24)
    assert out["usage"]["completion_tokens"] <= 24 and out["usage"]["prompt_tokens"] > 0


def test_streaming_gives_the_same_text(server):
    base, _ = server
    whole = json.loads(_post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 24}))
    text = _post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 24, "stream": True})
    events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    parts = [json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1]]
    assert "".join(parts) == whole["choices"][0]["message"]["content"]


def test_a_stop_string_ends_the_reply_before_it(server):
    base, _ = server
    whole = json.loads(_post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 24}))
    content = whole["choices"][0]["message"]["content"]
    if "," not in content:
        pytest.skip("the reply has no comma to stop at")
    out = json.loads(_post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 24, "stop": [","]}))
    assert out["choices"][0]["message"]["content"] == content[:content.index(",")]
    assert out["choices"][0]["finish_reason"] == "stop"
