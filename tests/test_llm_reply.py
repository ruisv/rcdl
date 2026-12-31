"""Model.reply and client.reply (rcdl.llm.reply): the split text, stop strings, tool calls and counts, with
test_llm_serve_replies.py's stub model, which writes a given reply. Needs numpy only."""
import json

import pytest

np = pytest.importorskip("numpy")

from test_llm_serve_replies import CALL, REPLIES, TOOLS, USER, model  # noqa: E402
from test_llm_vision import _import_llm_with_stub, _serve  # noqa: E402

STOPS = ["blue", "机器", "the dock", "on, and", "zzzz"]


@pytest.fixture
def stub(monkeypatch, tmp_path):
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    m = model(llm, tmp_path, 1)
    m.serve = serve
    return m


def run(r):
    return list(r), r


@pytest.fixture(params=["here", "server"])
def ask(request, stub, monkeypatch):
    """reply() of the model in this process, and of the same model behind the server."""
    if request.param == "here":
        yield lambda **kw: stub.reply(USER, **kw)
        return
    from rcdl.llm import client
    monkeypatch.setattr(stub.serve, "DEFAULTS", {})
    srv = _serve(monkeypatch, stub.serve, stub)

    def over(max_new_tokens=None, **kw):
        if max_new_tokens:
            kw["max_tokens"] = max_new_tokens
        return client.reply(f"http://127.0.0.1:{srv.server_address[1]}", USER, **kw)
    yield over
    srv.shutdown()
    srv.server_close()


@pytest.mark.parametrize("reply", REPLIES)
@pytest.mark.parametrize("kw", [{}, {"enable_thinking": True}, {"enable_thinking": True, "tools": TOOLS, "stop": STOPS},
                                {"max_new_tokens": 7, "enable_thinking": True}], ids=["", "thinking", "all", "short"])
def test_the_pieces_are_the_message(ask, stub, reply, kw):
    """What is iterated is the message; and the message is what the chat format reads in the whole text."""
    text = REPLIES[reply]
    stub.say(text)
    pieces, r = run(ask(**kw))
    m = r.message
    for kind, key in (("content", "content"), ("reasoning", "reasoning_content")):
        assert "".join(t for k, t in pieces if k == kind) == m.get(key, "")
    assert all(t for _, t in pieces)
    cut = min((text.index(s) for s in kw.get("stop", []) if s in text), default=None)
    whole = len(stub.script)
    if "max_new_tokens" in kw:
        text = b"".join(stub.vocabulary[i] for i in stub.script[:7]).decode("utf-8", "replace")
    want = stub.chat_format.parse_reply(text[:cut], enable_thinking=kw.get("enable_thinking", False), tools=kw.get("tools"))
    assert (m["content"] or "").strip() == (want.get("content") or "").strip()
    assert m.get("reasoning_content", "").strip() == (want.get("reasoning_content") or "").strip()
    names = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in m.get("tool_calls", [])]
    assert names == [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in want.get("tool_calls") or []]
    assert r.finish_reason == ("tool_calls" if names else "length" if whole >= kw.get("max_new_tokens", 512) else "stop")
    assert r.prompt_tokens == 1 and r.new_tokens <= whole
    if cut is None:
        assert r.new_tokens == min(whole, kw.get("max_new_tokens", 512))


def test_tool_calls(ask, stub):
    stub.say("To the dock.\n</think>\n\nI go.\n\n" + CALL)
    pieces, r = run(ask(enable_thinking=True, tools=TOOLS))
    call, = r.message["tool_calls"]
    assert call["id"] and call["function"]["name"] == "go_to"
    assert json.loads(call["function"]["arguments"]) == {"place": "the dock", "n": 2}
    assert [k for k, _ in pieces if k == "reasoning"] and "tool_call" not in "".join(t for _, t in pieces)


def test_thinking_tokens_are_counted_to_the_end_of_the_block(stub):
    END = 900
    stub._tok = type("T", (), {"token_to_id": staticmethod(lambda t: END if t == "</think>" else None)})()
    stub.say("")
    stub.vocabulary.update({10: b"Hm", 11: b"m.", END: b"</think>", 12: b"\n\n", 13: b"Yes"})
    stub.script = [10, 11, END, 12, 13]
    _, r = run(stub.reply(USER, enable_thinking=True))
    assert (r.thinking_tokens, r.new_tokens) == (3, 5) and r.message == {
        "role": "assistant", "content": "Yes", "reasoning_content": "Hmm."}
    _, r = run(stub.reply(USER, enable_thinking=True, max_new_tokens=2))
    assert (r.thinking_tokens, r.new_tokens, r.finish_reason) == (2, 2, "length")
    stub.script = [13]
    _, r = run(stub.reply(USER))
    assert (r.thinking_tokens, r.new_tokens) == (0, 1)


def test_cached_tokens_are_the_ones_a_saved_context_held(stub):
    stub.prefix_cache = 4
    stub.encode = lambda text: list(range(100, 100 + len(text)))  # (a longer prompt starts with the shorter)
    stub.turn_length = stub.system_length = lambda *a, **kw: 0
    stub.say("Yes")
    first = run(stub.reply(USER))[1]
    assert first.cached_tokens == 0 and first.prompt_tokens > 10
    stub._ctx = list(range(100, 100 + first.prompt_tokens))  # what a turn's saved context is
    again = run(stub.reply([{"role": "user", "content": "hi, once more"}]))[1]
    assert 0 < again.cached_tokens == first.prompt_tokens < again.prompt_tokens


def test_closing_it_ends_the_generation(stub):
    stub.say("one two three four five six")
    r = stub.reply(USER)
    kind, text = next(r)
    r.close()
    assert r.finish_reason == "" and r.message["content"] == text and r.new_tokens < len(stub.script)
    with pytest.raises(StopIteration):
        next(r)
    with stub.reply(USER) as r:
        pass  # (never started)
    assert list(r) == [] and r.new_tokens == 0


@pytest.mark.parametrize("during", [False, True], ids=["before-start", "during-prefill"])
def test_local_cancel_before_the_first_piece(stub, monkeypatch, during):
    """A sample still in flight when the caller cancels must not start a reply."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    entered, resume = threading.Event(), threading.Event()
    pick = stub._m.feed_sample

    def paused(ids, sampler, **kw):
        entered.set()
        assert resume.wait(5)
        return pick(ids, sampler, **kw)

    stub.say("One sentence.")
    r = stub.reply(USER)
    with monkeypatch.context() as patch:
        patch.setattr(stub._m, "feed_sample", paused)
        if during:
            with ThreadPoolExecutor(max_workers=1) as pool:
                pieces = pool.submit(list, r)
                try:
                    assert entered.wait(5)
                    r.cancel()
                finally:
                    resume.set()
                assert pieces.result(timeout=5) == []
        else:
            r.cancel()
            resume.set()
            assert list(r) == [] and not entered.is_set()
    assert r.message["content"] == "" and r.finish_reason == "" and r.new_tokens == 0
    stub.say("Next.")
    assert "".join(t for _, t in stub.reply(USER)) == "Next."


def test_cancel_from_another_thread(ask, stub):
    """Also while a tool call is held back, when nothing comes out."""
    import threading
    import time
    pick = stub._m.feed_sample
    stub._m.feed_sample = lambda ids, sampler, **kw: time.sleep(0.02) or pick(ids, sampler, **kw)
    for reply, first in (("one two three " * 40, "one"), ("go " + CALL * 20, "go")):
        stub.say(reply)
        r = ask(tools=TOOLS)
        out = []
        t = threading.Thread(target=lambda: out.extend(r))
        t.start()
        time.sleep(0.4)
        r.cancel()
        t.join(1.0)
        assert not t.is_alive() and r.finish_reason == "" and "tool_calls" not in r.message
        assert r.message["content"].startswith(first) and "".join(x for _, x in out) == r.message["content"]


def test_cancel_before_the_server_answers(stub, monkeypatch):
    """The server is busy with another request, or not even connected to: the caller does not wait for it."""
    import socket
    import threading
    import time
    from rcdl.llm import client
    monkeypatch.setattr(stub.serve, "DEFAULTS", {})
    lock = threading.Lock()
    monkeypatch.setattr(stub.serve, "LOCK", lock)
    srv = _serve(monkeypatch, stub.serve, stub)
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    stub.say("one two three " * 40)
    fed, pick = [], stub._m.feed_sample
    stub._m.feed_sample = lambda ids, sampler, **kw: fed.append(1) or pick(ids, sampler, **kw)

    def cancelled_after(seconds):
        r, out, errors = client.reply(url, USER), [], []

        def read():
            try:
                out.extend(r)
            except Exception as e:  # noqa: BLE001
                errors.append(e)
        t = threading.Thread(target=read)
        t.start()
        time.sleep(seconds)
        assert t.is_alive()
        r.cancel()
        t0 = time.monotonic()
        t.join(10)
        assert not out and not errors and r.finish_reason == "" and r.message["content"] == ""
        return time.monotonic() - t0

    try:
        with lock:
            assert cancelled_after(0.3) < 0.3
        connect = socket.create_connection
        with monkeypatch.context() as slow:
            slow.setattr(socket, "create_connection", lambda *a, **kw: time.sleep(0.5) or connect(*a, **kw))
            sent = len(fed)
            assert cancelled_after(0.1) < 1.0
            assert len(fed) == sent  # (nothing was asked)
        r = client.reply(url, USER)
        r.cancel()
        assert list(r) == []
        assert run(client.reply(url, USER))[1].finish_reason == "stop"  # (the server is as good as before)
    finally:
        srv.shutdown()
        srv.server_close()


def test_a_prompt_that_does_not_fit(ask, stub):
    from rcdl.llm.client import ServerError
    from rcdl.llm.reply import TooLong
    stub.say("Yes")
    stub._m.max_context = 6
    assert run(ask())[1].finish_reason == "stop"  # (what is left is enough)
    with pytest.raises((TooLong, ServerError), match=r"the prompt \(1 tokens\) and max_tokens \(6\) exceed the context \(6\)"):
        run(ask(max_new_tokens=6))
    stub._m.max_context = 1
    with pytest.raises((TooLong, ServerError), match=r"the prompt \(1 tokens\) does not fit"):
        run(ask())


def test_a_server_that_breaks_off_is_an_error(monkeypatch):
    _import_llm_with_stub(monkeypatch)
    from rcdl.llm import client
    whole = [{"choices": [{"delta": {"content": "a"}}]},
             {"choices": [{"delta": {"tool_calls": [{"index": 0, "id": "x", "function": {"name": "f", "arguments": '{"a"'}}]}}]},
             {"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"arguments": ": 1}"}}]}}]},
             {"choices": [{"delta": {}, "finish_reason": "tool_calls"}]}]
    monkeypatch.setattr(client, "_chunks", lambda *a: (c for c in whole))
    r = client.reply("x", USER)
    assert list(r) == [("content", "a")] and r.message["tool_calls"][0]["function"] == {"name": "f", "arguments": '{"a": 1}'}
    assert r.new_tokens == r.cached_tokens == -1
    monkeypatch.setattr(client, "_chunks", lambda *a: (c for c in whole[:2]))
    with pytest.raises(client.ServerError, match="broke off"):
        list(client.reply("x", USER))
