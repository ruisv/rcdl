"""Cancel a long prompt while the first block is still in flight, before any text can be sent."""
import json
import socket
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from test_llm_serve_replies import USER, model, post
from test_llm_vision import _import_llm_with_stub, _serve


class Blocks:
    """A native prefill that pauses just once. Each 64 positions are one block."""

    def __init__(self, m):
        self.entered, self.resume = threading.Event(), threading.Event()
        self.done = []
        self.m = m
        self.pick = m._m.feed_sample
        m._m.feed_sample = self.feed_sample

    def feed_sample(self, ids, sampler, cancelled=None):
        if len(ids) <= 64:
            return self.pick(ids, sampler)
        for i in range(0, len(ids), 64):
            if not i:
                self.entered.set()
                assert self.resume.wait(5)
            self.done.append(len(ids[i:i + 64]))
            if cancelled and cancelled():
                self.m.native.reset()
                return None
        return self.pick(ids, sampler)


def _long(m):
    m.encode = lambda text: [1] * 257 if "hi" in text else [7, 8]
    m.system_length = m.turn_length = lambda *a, **kw: 0
    m.say("OK")
    m.prefix_cache = 4
    return Blocks(m)


def test_cancel_local_in_second_feed_preserves_complete_prefix(tmp_path, monkeypatch):
    llm, _, _ = _import_llm_with_stub(monkeypatch)
    m = model(llm, tmp_path, 1)
    blocks = _long(m)
    m.system_length = lambda *a, **kw: 3
    r = m.reply(USER)
    with ThreadPoolExecutor(max_workers=1) as pool:
        answer = pool.submit(list, r)
        try:
            assert blocks.entered.wait(5)
            r.cancel()
        finally:
            blocks.resume.set()
        assert answer.result(timeout=5) == []
    assert blocks.done == [64]
    assert not r.finish_reason and r.new_tokens == 0
    assert m._ctx == [] and m.native.rope_position == 0
    assert list(m._saved) == [(1, 1, 1)]
    assert list(m.generate_ids([1] * 6)) == m.script and m.last_cached == 3


def test_close_during_batched_prompt_frees_the_sequence(tmp_path, monkeypatch):
    llm, batch, _ = _import_llm_with_stub(monkeypatch)
    m = model(llm, tmp_path, 2)
    blocks = _long(m)
    with batch.Batcher(m) as b:
        first = b.submit([1] * 257)
        try:
            assert blocks.entered.wait(5)
            first.close()
        finally:
            blocks.resume.set()
        assert list(first.tokens()) == []
        assert blocks.done == [64] and not m._saved and not m._ctx_of(first.seq)
        assert list(b.submit([7, 8]).tokens()) == m.script


@pytest.mark.parametrize("batched", [False, True])
@pytest.mark.parametrize("chat,stream", [(True, True), (False, False), (True, False), (False, True)])
def test_disconnect_during_prefill(tmp_path, monkeypatch, batched, chat, stream):
    llm, batch, serve = _import_llm_with_stub(monkeypatch)
    m = model(llm, tmp_path, 2 if batched else 1)
    blocks = _long(m)
    batcher = batch.Batcher(m) if batched else None
    srv = _serve(monkeypatch, serve, m, batcher)
    try:
        path = b"chat/completions" if chat else b"completions"
        data = {"messages": USER} if chat else {"prompt": "hi"}
        body = json.dumps(dict(data, stream=stream, max_tokens=4)).encode()
        with socket.create_connection(srv.server_address, timeout=5) as c:
            c.sendall(b"POST /v1/%s HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n\r\n" % (path, len(body)) + body)
            assert blocks.entered.wait(5)
            c.shutdown(socket.SHUT_RDWR)
        blocks.resume.set()
        status, _, reply = post(srv, {"prompt": "other", "max_tokens": 4})
        assert status == 200 and json.loads(reply)["choices"][0]["text"] == "OK"
        assert blocks.done == [64]
        assert all(key[0] == 7 for key in m._saved)
    finally:
        blocks.resume.set()
        srv.shutdown()
        srv.server_close()
        if batcher:
            batcher.close()


def test_cancel_before_a_save_keeps_it_out_of_the_cache(tmp_path, monkeypatch):
    """An interrupted prefix must neither be saved nor reach the sampling feed."""
    llm, _, _ = _import_llm_with_stub(monkeypatch)
    m = model(llm, tmp_path, 1)
    _long(m)
    calls = []
    stop = threading.Event()

    def interrupt(ids, cancelled=None):
        calls.append(len(ids))
        stop.set()
        if cancelled and cancelled():
            m.native.reset()
            return None
        return [0.0]

    with monkeypatch.context() as patch:
        patch.setattr(m.native, "feed", interrupt)
        assert list(m.generate_ids([1] * 257, save_at=128, keep_at=172, cancelled=stop.is_set)) == []
    assert calls == [128] and not m._ctx and not m._saved and not m._system
    assert list(m.generate_ids([7, 8])) == m.script


def test_disconnect_check_preserves_pipelined_requests(tmp_path, monkeypatch):
    """A readable socket can also mean more data, not EOF."""
    llm, _, serve = _import_llm_with_stub(monkeypatch)
    m = model(llm, tmp_path, 1)
    m.say("OK")
    srv = _serve(monkeypatch, serve, m)
    body = json.dumps({"prompt": "one", "max_tokens": 4}).encode()
    header = b"POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Length: %d\r\n" % len(body)
    try:
        with socket.create_connection(srv.server_address, timeout=5) as c:
            c.sendall(header + b"\r\n" + body + header + b"Connection: close\r\n\r\n" + body)
            data = b"".join(iter(lambda: c.recv(4096), b""))
        assert data.count(b"HTTP/1.1 200") == 2
    finally:
        srv.shutdown()
        srv.server_close()
