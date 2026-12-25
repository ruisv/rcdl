"""rcdl.llm.serve's answers, byte for byte, against recorded ones (their hashes, llm_serve_replies.txt): a stub model writes a
given reply, and every way a reply can go out is asked for: whole and streamed, thinking, tool calls,
stop strings, cut off, logprobs, errors; one request at a time and with the batcher. Needs numpy only.

After a change of the answers that is meant to be one:  python tests/test_llm_serve_replies.py
"""
import hashlib
import http.client
import json
import os
import re
import sys

import pytest

np = pytest.importorskip("numpy")

from test_llm_vision import _import_llm_with_stub, _make_stub_model, _serve  # noqa: E402

RECORDED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "llm_serve_replies.txt")
USER = [{"role": "user", "content": "hi"}]
TOOLS = [{"type": "function", "function": {"name": "go_to", "description": "Drive to a place",
                                           "parameters": {"type": "object", "properties": {"place": {"type": "string"},
                                                                                           "n": {"type": "integer"}}}}}]
CALL = "<tool_call>\n<function=go_to>\n<parameter=place>\nthe dock\n</parameter>\n<parameter=n>\n2\n</parameter>\n</function>\n</tool_call>"

REPLIES = {
    "plain": "Hello there, how are you?\n",
    "chinese": "你好，我是机器人。🙂 好的",
    "thinks": "Let me see.\n\nThe sky.\n</think>\n\nIt is blue.\n",
    "opens": "<think>\nHm.\n</think>\n\nYes.",
    "only thinks": "Still at it, and on, and on",
    "call": "I go.\n\n" + CALL,
    "two calls": CALL + "\n" + CALL,
    "thinks and calls": "To the dock.\n</think>\n\n" + CALL,
    "broken call": "Well <tool_call>\n<function=go_to\nthe dock",
    "almost a call": "a < b and <tool or not",
    "empty": "",
}
REQUESTS = {
    "chat": {"messages": USER},
    "thinking": {"messages": USER, "enable_thinking": True},
    "template thinking": {"messages": USER, "chat_template_kwargs": {"enable_thinking": True}},
    "tools": {"messages": USER, "tools": TOOLS},
    "tools, thinking": {"messages": USER, "tools": TOOLS, "enable_thinking": True},
    "stop": {"messages": USER, "stop": "how"},
    "stops": {"messages": USER, "stop": ["blue", "机器", "the dock", "on, and", "zzzz"], "enable_thinking": True, "tools": TOOLS},
    "short": {"messages": USER, "max_tokens": 5},
    "short, thinking": {"messages": USER, "max_completion_tokens": 9, "enable_thinking": True},
    "logprobs": {"messages": USER, "logprobs": True, "top_logprobs": 2, "enable_thinking": True, "tools": TOOLS},
    "logprobs, stop": {"messages": USER, "logprobs": True, "stop": ["are", "blue"]},
    "logprobs, stop at once": {"messages": USER, "logprobs": True, "stop": ["Hel", "你好", "a < b", "Let"]},
    "completion": {"prompt": "hi"},
    "completion, all": {"prompt": "hi", "logprobs": 1, "stop": "are", "max_tokens": 20},
    "completion, short": {"prompt": "hi", "max_tokens": 3, "logprobs": 0},
}
ERRORS = [
    {}, {"messages": USER, "n": 2}, {"messages": USER, "temperature": "warm"}, {"messages": USER, "max_tokens": 100000},
    {"messages": USER, "top_logprobs": 3}, {"prompt": 3}, {"messages": USER, "logit_bias": {"999999": 1}},
    {"messages": USER, "grammar": "root ::= [a-z]+", "tools": TOOLS},
    {"messages": USER, "grammar": 'root ::= "a"', "enable_thinking": True},
    {"messages": USER, "grammar": 'root ::= "a"', "tools": TOOLS, "n": 3},
    {"messages": [{"role": "user", "content": [{"type": "image", "image": "/etc/hostname"}]}],
     "grammar": 'root ::= "a"', "tools": TOOLS},
    {"messages": [{"role": "wizard", "content": "x"}], "max_tokens": 100000},
    {"messages": USER, "response_format": {"type": "yaml"}}, {"messages": USER, "stream": True, "max_tokens": 9999},
]


def pieces(text):
    """The reply as tokens: bytes, two or three at a time, so that a character may take several."""
    raw, out, k = text.encode(), [], 0
    while raw:
        n = 2 + k % 2
        out.append(raw[:n])
        raw, k = raw[n:], k + 1
    return out


def model(llm, tmp_path, sequences):
    m = _make_stub_model(llm, tmp_path, sequences=sequences)
    m.vocabulary = {}
    m.script = []

    class Sampler:
        def __init__(self, *a, **kw):
            self.left = list(m.script)

        def pick(self, row=None):
            return self.left.pop(0) if self.left else 2

    m._sampler = Sampler
    m.grammar = lambda text: object()
    m.decode = lambda ids, skip_special_tokens=False: b"".join(m.vocabulary[i] for i in ids).decode("utf-8", "replace")
    m.token_bytes = lambda i: m.vocabulary.get(i, b"?")
    table = [(7, -1.25), (8, -2.5), (9, -3.75)]
    m._m.logprobs = lambda token, n: (-0.5 - token / 1024, table[:n])
    m._m.decode_sample = lambda token, sampler: sampler.pick()
    m._m.decode = lambda token: None
    m._tok = type("T", (), {"token_to_id": staticmethod(lambda t: None), "id_to_token": staticmethod(str)})()

    def say(text):
        m.vocabulary = {10 + i: p for i, p in enumerate(pieces(text))}
        m.vocabulary.update({7: b"x", 8: "é".encode()[:1], 9: b""})
        m.script = [10 + i for i in range(len(pieces(text)))]
    m.say = say
    return m


def post(srv, body):
    c = http.client.HTTPConnection("127.0.0.1", srv.server_address[1], timeout=30)
    c.request("POST", "/v1/completions" if "prompt" in body else "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse()
    text = r.read().decode()
    c.close()
    text = re.sub(r'"(chatcmpl|cmpl)-[0-9a-f]{24}"', r'"\1"', text)
    text = re.sub(r'"call_[0-9a-f]+"', '"call"', text)
    return [r.status, r.getheader("Content-Type"), re.sub(r'"created": \d+', '"created": 0', text)]


def digest(answer):
    return hashlib.sha256(json.dumps(answer, ensure_ascii=False).encode()).hexdigest()[:16]


def gathered(answer):
    """A streamed answer with its logprobs taken out of the chunks and put together. (With the batcher the
    model runs ahead of the stream: which chunk an entry goes out with is a matter of timing.)"""
    chunks, entries = [], []
    for line in answer[2].split("\n\n"):
        if line.startswith("data: {"):
            c = json.loads(line[6:])
            for choice in c["choices"]:
                lp = choice.pop("logprobs", None) or {}
                entries += lp.get("content") or list(zip(lp.get("tokens", []), lp.get("token_logprobs", []),
                                                         lp.get("top_logprobs", [])))
            chunks.append(c)
    return answer[:2] + [chunks, entries]


def answers(monkeypatch, tmp_path, batched):
    llm, batch, serve = _import_llm_with_stub(monkeypatch)
    monkeypatch.setattr(serve, "DEFAULTS", {})
    if batched:  # (its logprobs come from the extension: the same table)
        monkeypatch.setattr(batch, "_native", lambda: type("N", (), {
            "llm_logprobs": staticmethod(lambda row, token, n: m._m.logprobs(token, n))}))
    m = model(llm, tmp_path, 2 if batched else 1)
    batcher = batch.Batcher(m) if batched else None
    srv = _serve(monkeypatch, serve, m, batcher)
    out = {}
    try:
        for reply, text in REPLIES.items():
            m.say(text)
            for name, body in REQUESTS.items():
                if batched and "logprobs" in body and "stop" in body:
                    continue  # (entries of tokens past the stop string may be among them: timing again)
                out[f"{reply} | {name}"] = post(srv, body)
                streamed = post(srv, dict(body, stream=True))
                if "logprobs" in body:
                    out[f"{reply} | {name} | stream, gathered"] = gathered(streamed)
                if not (batched and "logprobs" in body):
                    out[f"{reply} | {name} | stream"] = streamed
                if name in ("chat", "stops", "completion"):
                    out[f"{reply} | {name} | stream, usage"] = post(
                        srv, dict(body, stream=True, stream_options={"include_usage": True}))
        m.say(REPLIES["plain"])
        for k, body in enumerate(ERRORS):
            out[f"error {k}"] = post(srv, body)
    finally:
        srv.shutdown()
        srv.server_close()
        if batcher:
            batcher.close()
    return out


@pytest.mark.parametrize("batched", [False, True])
def test_the_answers_are_the_recorded_ones(monkeypatch, tmp_path, batched):
    with open(RECORDED, encoding="utf-8") as f:
        want = dict(reversed(line.rstrip("\n").split(" ", 1)) for line in f)
    got = answers(monkeypatch, tmp_path, batched)
    assert len(got) > 300 and (batched or set(got) == set(want))
    for name in got:
        assert digest(got[name]) == want[name], (name, got[name])


if __name__ == "__main__":
    import tempfile
    with pytest.MonkeyPatch.context() as mp, tempfile.TemporaryDirectory() as d:
        import pathlib
        recorded = answers(mp, pathlib.Path(d), False)
    with open(RECORDED, "w", encoding="utf-8") as f:
        for name, answer in recorded.items():
            f.write(f"{digest(answer)} {name}\n")
    sys.exit(0)
