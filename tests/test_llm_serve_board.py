"""rcdl.llm.serve on the board: the OpenAI-compatible endpoints over a converted model.

Needs the model directory in RCDL_LLM_MODEL (python -m rcdl.llm.convert), or the published one in
models/qwen3.5-0.8b-w8 (scripts/fetch_models.sh); skips without it.
The server runs in a thread on a free local port; replies are greedy, so they must equal what
rcdl.llm.Model.chat gives for the same messages.
"""
import json
import os
import threading
import urllib.error
import urllib.request

import pytest

MODEL = os.environ.get("RCDL_LLM_MODEL") or os.path.join(
    os.environ.get("RCDL_MODELS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")),
    "qwen3.5-0.8b-w8")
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
    yield f"http://127.0.0.1:{srv.server_address[1]}", serve
    srv.shutdown()
    srv.server_close()
    # Free the model's NPU memory for the tests after these: the server module would hold it
    # (with its vision encoder) to the end of the session.
    serve.MODEL = None
    import gc
    gc.collect()


def _post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read().decode()


def _status(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
            return r.status
    except urllib.error.HTTPError as e:
        return e.code


def test_models_lists_the_model(server):
    base, _ = server
    with urllib.request.urlopen(base + "/v1/models", timeout=30) as r:
        data = json.loads(r.read())
    assert [m["id"] for m in data["data"]] == ["test-model"]


def test_a_chat_reply_is_the_model_s_greedy_reply(server):
    base, serve = server
    model = serve.MODEL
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


def test_an_image_url_is_described_as_the_model_does(server):
    base, serve = server
    model = serve.MODEL
    if model.vision is None:
        pytest.skip("the model has no vision encoder (python -m rcdl.llm.vision attach)")
    pytest.importorskip("PIL")
    import base64
    import pathlib
    img = pathlib.Path(__file__).resolve().parent.parent / "data" / "images" / "bird.jpg"
    url = "data:image/jpeg;base64," + base64.b64encode(img.read_bytes()).decode()
    ask = {"type": "text", "text": "Describe this image."}
    out = json.loads(_post(base + "/v1/chat/completions", {
        "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}, ask]}],
        "max_tokens": 16}))
    want = model.chat([{"role": "user", "content": [{"type": "image", "image": str(img)}, ask]}], max_new_tokens=16)
    assert out["choices"][0]["message"]["content"] == want
    assert out["usage"]["prompt_tokens"] == 148  # 130 of them the image's rows


def test_penalties_and_logit_bias_reach_the_model(server):
    base, serve = server
    model = serve.MODEL
    out = json.loads(_post(base + "/v1/chat/completions", {
        "messages": MSGS, "max_tokens": 24, "presence_penalty": 1.5, "frequency_penalty": 0.5,
        "logit_bias": {"11": -100}}))
    assert out["choices"][0]["message"]["content"] == model.chat(
        MSGS, max_new_tokens=24, presence_penalty=1.5, frequency_penalty=0.5, logit_bias={11: -100})


def test_a_stream_reports_its_usage_when_asked(server):
    base, _ = server
    text = _post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 8, "stream": True,
                                                 "stream_options": {"include_usage": True}})
    events = [line[6:] for line in text.splitlines() if line.startswith("data: ")]
    assert events[-1] == "[DONE]"
    last = json.loads(events[-2])
    assert last["choices"] == [] and 0 < last["usage"]["completion_tokens"] <= 8


@pytest.mark.parametrize("extra", [{"n": 2}, {"logprobs": True}, {"response_format": {"type": "json_object"}},
                                   {"max_tokens": 5000}, {"logit_bias": {"999999999": 1}},
                                   {"temperature": "warm"}])
@pytest.mark.parametrize("stream", [False, True])
def test_what_it_cannot_do_is_refused_before_a_reply(server, extra, stream):
    base, _ = server
    assert _status(base + "/v1/chat/completions", dict({"messages": MSGS, "stream": stream}, **extra)) == 400


def test_a_tool_call_through_the_server_is_the_model_s(server):
    base, serve = server
    tools = [{"type": "function", "function": {
        "name": "get_weather", "description": "Get the current weather in a city",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    msgs = [{"role": "user", "content": "What's the weather like in Beijing right now?"}]
    out = json.loads(_post(base + "/v1/chat/completions", {"messages": msgs, "tools": tools, "max_tokens": 64}))
    choice = out["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    calls = choice["message"]["tool_calls"]
    ref = serve.MODEL.chat_message(msgs, tools=tools, max_new_tokens=64)["tool_calls"]
    assert [c["function"] for c in calls] == [c["function"] for c in ref]
    stream = _post(base + "/v1/chat/completions", {"messages": msgs, "tools": tools, "max_tokens": 64, "stream": True})
    deltas = [json.loads(line[6:])["choices"][0]["delta"] for line in stream.splitlines()
              if line.startswith("data: {")]
    streamed = [c for d in deltas for c in d.get("tool_calls", [])]
    assert [c["function"] for c in streamed] == [c["function"] for c in ref]
