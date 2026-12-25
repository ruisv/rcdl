"""rcdl.llm.router and rcdl.llm.client against stand-in boards.

Pure Python (the standard library): runs anywhere. Each stand-in answers the chat endpoint the
way rcdl.llm.serve does (JSON, or server-sent events), naming itself in the reply.
"""
import importlib.util
import json
import pathlib
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent


def _load(name):
    # By file: `import rcdl` needs the compiled extension, these modules do not.
    spec = importlib.util.spec_from_file_location(f"rcdl_llm_{name}", ROOT / "python" / "rcdl" / "llm" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


router = _load("router")
client = _load("client")


class Board:
    """A stand-in for rcdl.llm.serve: replies "<name>:<number of messages>"."""

    def __init__(self, name, delay=0.0):
        board = self
        self.name, self.delay, self.seen, self.auth = name, delay, [], []
        self.active = self.peak = 0
        self.lock = threading.Lock()

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                data = json.dumps({"status": "ok"} if self.path == "/health" else {"data": [{"id": board.name}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                board.auth.append(self.headers.get("Authorization"))
                with board.lock:
                    board.active += 1
                    board.peak = max(board.peak, board.active)
                    board.seen.append(body.get("messages"))
                try:
                    time.sleep(board.delay)
                    text = f"{board.name}:{len(body.get('messages') or [])}"
                    if body.get("messages") == "bad":
                        data = json.dumps({"error": {"message": "messages must be a list", "type": "x"}}).encode()
                        self.send_response(400)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                    elif body.get("stream"):
                        self.send_response(200)
                        self.send_header("Content-Type", "text/event-stream")
                        self.send_header("Connection", "close")
                        self.end_headers()
                        self.close_connection = True
                        for piece in (text[:2], text[2:]):
                            self.wfile.write(b"data: " + json.dumps(
                                {"choices": [{"index": 0, "delta": {"content": piece}}]}).encode() + b"\n\n")
                            self.wfile.flush()
                            time.sleep(0.01)
                        self.wfile.write(b"data: [DONE]\n\n")
                    else:
                        data = json.dumps({"choices": [{"message": {"role": "assistant", "content": text}}]}).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                finally:
                    with board.lock:
                        board.active -= 1

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def stop(self):
        self.srv.shutdown()
        self.srv.server_close()


_held = []


def _dead_url():
    # A port that is bound but not listening refuses connections. (A port merely free could be
    # picked as the connecting socket's own port, and the connection would then succeed.)
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    _held.append(s)
    return f"http://127.0.0.1:{s.getsockname()[1]}"


@pytest.fixture
def boards():
    made = []

    def make(*specs, retry_after=10.0):
        bs = [n if n.startswith("http://") else Board(n, d) for n, d in specs]  # (an address: nobody there)
        made.extend(b for b in bs if isinstance(b, Board))
        srv = router.serve([b.url if isinstance(b, Board) else b for b in bs], port=0, retry_after=retry_after)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        made.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}", bs

    yield make
    for x in made:
        (x.stop if isinstance(x, Board) else x.shutdown)()


def _post(url, body, headers=None):
    req = urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=dict({"Content-Type": "application/json"}, **(headers or {})))
    with urllib.request.urlopen(req, timeout=10) as r:
        return r.read().decode()


def _reply(url, messages):
    return json.loads(_post(url, {"messages": messages}))["choices"][0]["message"]["content"]


def test_a_conversation_stays_on_its_board(boards):
    url, _ = boards(("a", 0), ("b", 0))
    for start in ("one", "two", "three"):
        msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": start}]
        first = _reply(url, msgs).split(":")[0]
        for turn in range(3):
            msgs += [{"role": "assistant", "content": f"r{turn}"}, {"role": "user", "content": f"q{turn}"}]
            assert _reply(url, msgs).split(":")[0] == first


@pytest.mark.parametrize("stream", [False, True])
def test_the_next_turn_may_come_as_soon_as_the_reply_is_read(boards, monkeypatch, stream):
    # The router's thread is held back after the reply's last byte: a client that is faster than it
    # must still get the board that has the conversation.
    relay = router.Handler._relay

    def slow(self, resp):
        ok = relay(self, resp)
        time.sleep(0.2)
        return ok

    monkeypatch.setattr(router.Handler, "_relay", slow)
    url, _ = boards(("a", 0), ("b", 0))

    def ask(msgs):
        return ("".join(client.stream_chat(url, msgs)) if stream else client.chat(url, msgs)).split(":")[0]

    msgs = [{"role": "user", "content": "one"}]
    first = ask(msgs)
    for turn in range(3):
        msgs += [{"role": "assistant", "content": f"r{turn}"}, {"role": "user", "content": f"q{turn}"}]
        assert ask(msgs) == first


def test_new_conversations_spread_and_run_at_once(boards):
    url, (a, b) = boards(("a", 0.6), ("b", 0.6))
    out = []
    ts = [threading.Thread(target=lambda i=i: out.append(_reply(url, [{"role": "user", "content": str(i)}])))
          for i in range(2)]
    t0 = time.monotonic()
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(o.split(":")[0] for o in out) == ["a", "b"]
    assert time.monotonic() - t0 < 1.1  # side by side (0.6 s), not one after the other (1.2 s)
    assert a.peak == 1 and b.peak == 1


def test_a_shared_system_prompt_does_not_pin_conversations(boards):
    url, _ = boards(("a", 0), ("b", 0))
    sys_msg = {"role": "system", "content": "the same for everyone"}
    names = {_reply(url, [sys_msg, {"role": "user", "content": f"q{i}"}]).split(":")[0] for i in range(4)}
    assert names == {"a", "b"}


def test_a_stream_passes_through_unchanged(boards):
    url, (a,) = boards(("a", 0))
    body = {"messages": [{"role": "user", "content": "hi"}], "stream": True}
    assert _post(url, body) == _post(a.url, body)
    assert "".join(client.stream_chat(url, body["messages"])) == "a:1"
    assert client.chat(url + "/v1", body["messages"], max_tokens=5) == "a:1"


def test_a_board_that_is_down_is_skipped(boards):
    url, (dead, b) = boards((_dead_url(), 0), ("b", 0))
    for i in range(4):
        assert _reply(url, [{"role": "user", "content": str(i)}]) == "b:1"
    h = json.loads(urllib.request.urlopen(url + "/health", timeout=10).read())
    assert h["status"] == "ok" and [x["ok"] for x in h["backends"]] == [False, True]


def test_a_conversation_moves_when_its_board_goes_down(boards):
    url, (a, b) = boards(("a", 0), ("b", 0))
    msgs = [{"role": "user", "content": "hello"}]
    first = _reply(url, msgs).split(":")[0]
    (a if first == "a" else b).stop()
    msgs += [{"role": "assistant", "content": "r"}, {"role": "user", "content": "again"}]
    assert _reply(url, msgs).split(":")[0] == ("b" if first == "a" else "a")


def test_no_board_left(boards):
    url, _ = boards((_dead_url(), 0), (_dead_url(), 0))
    with pytest.raises(urllib.error.HTTPError) as e:
        _reply(url, [{"role": "user", "content": "x"}])
    assert e.value.code == 503
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(url + "/health", timeout=10)
    assert e.value.code == 503
    with pytest.raises(client.ServerError):
        client.chat(url, [{"role": "user", "content": "x"}])


def test_a_down_board_is_tried_again_later(boards):
    port_url = _dead_url()
    url, _ = boards((port_url, 0), retry_after=0.2)
    with pytest.raises(urllib.error.HTTPError):
        _reply(url, [{"role": "user", "content": "x"}])
    late = Board("late")
    late.srv.shutdown()
    late.srv.server_close()
    port = int(port_url.rsplit(":", 1)[1])
    _held.pop().close()
    time.sleep(0.25)
    late.srv = type(late.srv)(("127.0.0.1", port), late.srv.RequestHandlerClass)
    threading.Thread(target=late.srv.serve_forever, daemon=True).start()
    try:
        assert _reply(url, [{"role": "user", "content": "x"}]) == "late:1"
    finally:
        late.stop()


def test_authorization_and_errors_pass_through(boards):
    url, (a,) = boards(("a", 0))
    _post(url, {"messages": [{"role": "user", "content": "x"}]}, {"Authorization": "Bearer k"})
    assert a.auth[-1] == "Bearer k"
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(url, {"messages": "bad"})
    assert e.value.code == 400 and "must be a list" in e.value.read().decode()
    with pytest.raises(client.ServerError, match="must be a list"):
        client.chat(url, "bad")
    models = json.loads(urllib.request.urlopen(url + "/v1/models", timeout=10).read())
    assert models["data"][0]["id"] == "a"
