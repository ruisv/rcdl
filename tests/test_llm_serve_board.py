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


@pytest.mark.parametrize("extra", [{"n": 2}, {"top_logprobs": 3}, {"logprobs": True, "top_logprobs": 21},
                                   {"response_format": {"type": "xml"}},
                                   {"response_format": {"type": "json_schema", "json_schema": {}}},
                                   {"grammar": "root ::= ("}, {"grammar": "root ::= \"a\"",
                                                               "response_format": {"type": "json_object"}},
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


SCHEMA = {"type": "object", "properties": {
    "colours": {"type": "array", "items": {"type": "string", "enum": ["red", "green", "blue", "yellow"]}},
    "count": {"type": "integer"}}, "required": ["colours", "count"]}


@pytest.mark.parametrize("fmt", [{"type": "json_object"}, {"type": "json_schema", "json_schema": {"schema": SCHEMA}}])
@pytest.mark.parametrize("stream", [False, True])
def test_a_response_format_gives_json_that_fits_it(server, fmt, stream):
    """response_format: the reply is JSON (an object; for a schema, the schema's shape), streamed
    or not, and the server's reply is the model's own under the same grammar."""
    base, serve = server
    msgs = [{"role": "user", "content": "List the primary colours of light as JSON, with how many there are."}]
    body = {"messages": msgs, "max_tokens": 96, "response_format": fmt, "stream": stream}
    if stream:
        events = [line[6:] for line in _post(base + "/v1/chat/completions", body).splitlines()
                  if line.startswith("data: ")]
        text = "".join(json.loads(e)["choices"][0]["delta"].get("content", "") for e in events[:-1])
        finish = [json.loads(e)["choices"][0]["finish_reason"] for e in events[:-1]][-1]
    else:
        out = json.loads(_post(base + "/v1/chat/completions", body))
        text, finish = out["choices"][0]["message"]["content"], out["choices"][0]["finish_reason"]
    assert finish == "stop", text
    doc = json.loads(text)
    assert isinstance(doc, dict)
    if fmt["type"] == "json_schema":
        assert list(doc) == ["colours", "count"] and isinstance(doc["count"], int)
        assert all(c in ("red", "green", "blue", "yellow") for c in doc["colours"])
    gbnf = serve._grammar({"response_format": fmt})
    assert text == serve.MODEL.chat(msgs, max_new_tokens=96, grammar=gbnf)


def test_a_grammar_after_thinking_leaves_the_thinking_free(server):
    """With thinking on, the grammar starts after the thinking block: the reasoning is prose, the
    content matches the grammar."""
    base, _ = server
    msgs = [{"role": "user", "content": "Is 7 a prime number? Answer yes or no."}]
    out = json.loads(_post(base + "/v1/chat/completions", {
        "messages": msgs, "max_tokens": 400, "enable_thinking": True,
        "grammar": 'root ::= "yes" | "no"'}))
    msg = out["choices"][0]["message"]
    if out["choices"][0]["finish_reason"] == "length":
        pytest.skip("the thinking ran past max_tokens")
    assert msg["content"].strip() in ("yes", "no")
    assert msg.get("reasoning_content")


def test_logprobs_are_the_model_s_own(server):
    """logprobs with top_logprobs: one entry a token, each with its bytes; greedy, so each token
    is the most likely one and its logprob the first alternative's; the probabilities are the
    softmax of the model's logits after the tokens before it."""
    base, serve = server
    import numpy as np
    out = json.loads(_post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 12,
                                                         "logprobs": True, "top_logprobs": 3}))
    choice = out["choices"][0]
    entries = choice["logprobs"]["content"]
    assert len(entries) == out["usage"]["completion_tokens"]
    assert b"".join(bytes(e["bytes"]) for e in entries).decode().strip() == choice["message"]["content"].strip()
    for e in entries:
        assert len(e["top_logprobs"]) == 3 and e["logprob"] <= 0
        assert e["top_logprobs"][0]["token"] == e["token"]
        assert abs(e["top_logprobs"][0]["logprob"] - e["logprob"]) < 1e-6
        assert e["top_logprobs"][0]["logprob"] >= e["top_logprobs"][1]["logprob"] >= e["top_logprobs"][2]["logprob"]
    # the first token's against the logits after the prompt
    m = serve.MODEL
    m.reset()
    logits = m.native.feed(m.chat_ids(MSGS)).astype(np.float64)
    ref = logits - logits.max() - np.log(np.exp(logits - logits.max()).sum())
    first = int(np.argmax(ref))
    assert abs(ref[first] - entries[0]["logprob"]) < 1e-4
    assert m.token_bytes(first) == bytes(entries[0]["bytes"])
    # the same text as without logprobs (decoded a token a step instead of speculatively)
    plain = json.loads(_post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 12}))
    assert plain["choices"][0]["message"]["content"] == choice["message"]["content"]


def test_streamed_logprobs_cover_every_token(server):
    base, _ = server
    whole = json.loads(_post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 12, "logprobs": True}))
    text = _post(base + "/v1/chat/completions", {"messages": MSGS, "max_tokens": 12, "logprobs": True, "stream": True})
    events = [json.loads(line[6:]) for line in text.splitlines() if line.startswith("data: {")]
    got = [e["token"] for ev in events for e in (ev["choices"][0].get("logprobs") or {}).get("content", [])]
    assert got == [e["token"] for e in whole["choices"][0]["logprobs"]["content"]]


def test_completion_logprobs(server):
    base, _ = server
    out = json.loads(_post(base + "/v1/completions", {"prompt": "The capital of France is", "max_tokens": 6,
                                                    "logprobs": 2}))
    lp = out["choices"][0]["logprobs"]
    assert "".join(lp["tokens"]) == out["choices"][0]["text"]
    assert len(lp["token_logprobs"]) == len(lp["tokens"]) == len(lp["top_logprobs"]) == len(lp["text_offset"])
    assert all(len(t) == 2 for t in lp["top_logprobs"]) and lp["text_offset"][0] == 0
