# SPDX-License-Identifier: Apache-2.0
"""An OpenAI-compatible HTTP server for a converted model (Python standard library only).

    python -m rcdl.llm.serve MODEL_DIR [--host 0.0.0.0] [--port 8000] [--api-key KEY]
                                       [--max-context 8192] [--front HOST:PORT]

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (streaming with
"stream": true; thinking with "enable_thinking": true or chat_template_kwargs; tools, returned as
tool_calls; images as image_url parts with data: URLs, for a model with a vision encoder),
POST /v1/completions. One request runs at a time; the others wait. A conversation's
next turn continues from the context saved before its last reply (it reads that reply and the new
message, not the conversation again); the last --prefix-cache contexts are kept (a chat's turns
and system prompt, a completion's end), so conversations that share a system prompt, or several
that take turns, do not feed theirs again.

Request fields: messages / prompt, max_tokens (or max_completion_tokens), temperature, top_p,
top_k, min_p, repetition_penalty, presence_penalty, frequency_penalty, logit_bias, seed, stop (a
string or a list), stream (with stream_options.include_usage), tools. Refused: n > 1, logprobs,
a response_format other than text.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

from . import _chatfmt as chatfmt
from . import load

MODEL = None
NAME = ""
API_KEY: Optional[str] = None
LOCK = threading.Lock()


def _sampling(body: dict) -> dict:
    if int(body.get("n") or 1) != 1:
        raise ValueError("n: one choice per request")
    if body.get("logprobs") or body.get("top_logprobs"):
        raise ValueError("logprobs are not supported")
    fmt = body.get("response_format")
    if fmt and (not isinstance(fmt, dict) or fmt.get("type", "text") != "text"):
        raise ValueError("response_format: only text")
    out = {"max_new_tokens": int(body.get("max_completion_tokens") or body.get("max_tokens") or 512)}
    for key, kind in (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float),
                      ("repetition_penalty", float), ("presence_penalty", float), ("frequency_penalty", float),
                      ("seed", int)):
        if body.get(key) is not None:
            try:
                out[key] = kind(body[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key}: not a number") from None
    bias = body.get("logit_bias")
    if bias:
        if not isinstance(bias, dict):
            raise ValueError("logit_bias: an object of token ids and values")
        vocab = MODEL.native.vocab
        try:
            out["logit_bias"] = {int(k): float(v) for k, v in bias.items()}
        except (TypeError, ValueError):
            raise ValueError("logit_bias: an object of token ids and values") from None
        if any(not 0 <= k < vocab for k in out["logit_bias"]):
            raise ValueError(f"logit_bias: a token id outside the vocabulary (0..{vocab - 1})")
    out.setdefault("temperature", 0.0)
    return out


def _fit(sampling: dict, body: dict, prompt_tokens: int) -> None:
    """The reply's room in the context: max_tokens when it fits, else an error; without max_tokens,
    up to 512 tokens or what is left."""
    room = MODEL.native.max_context - prompt_tokens
    if room < 1:
        raise ValueError(f"the prompt ({prompt_tokens} tokens) does not fit the context "
                         f"({MODEL.native.max_context})")
    if body.get("max_completion_tokens") or body.get("max_tokens"):
        if sampling["max_new_tokens"] > room:
            raise ValueError(f"the prompt ({prompt_tokens} tokens) and max_tokens ({sampling['max_new_tokens']}) "
                             f"exceed the context ({MODEL.native.max_context})")
    else:
        sampling["max_new_tokens"] = min(sampling["max_new_tokens"], room)


def _stops(body: dict) -> list:
    s = body.get("stop")
    if s is None:
        return []
    return [s] if isinstance(s, str) else [x for x in s if isinstance(x, str) and x]


class _StopText:
    """Holds back text that could be the start of a stop string; reports when one appears."""

    def __init__(self, stops: list):
        self.stops = stops
        self.buf = ""
        self.done = False

    def feed(self, piece: str) -> str:
        if not self.stops:
            return piece
        self.buf += piece
        for s in self.stops:
            i = self.buf.find(s)
            if i >= 0:
                out, self.buf, self.done = self.buf[:i], "", True
                return out
        keep = max((len(s) - 1 for s in self.stops), default=0)
        cut = len(self.buf) - keep
        out, self.buf = (self.buf[:cut], self.buf[cut:]) if cut > 0 else ("", self.buf)
        return out

    def flush(self) -> str:
        out, self.buf = self.buf, ""
        return out


def _include_usage(body: dict) -> bool:
    opts = body.get("stream_options")
    return isinstance(opts, dict) and bool(opts.get("include_usage"))


def _usage(prompt_tokens: int, completion_tokens: int) -> dict:
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):  # quiet
        pass

    def _json(self, code: int, obj: dict):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _error(self, code: int, msg: str, kind: str = "invalid_request_error"):
        self._json(code, {"error": {"message": msg, "type": kind}})

    def _authorized(self) -> bool:
        if not API_KEY:
            return True
        if self.headers.get("Authorization", "") == f"Bearer {API_KEY}":
            return True
        self._error(401, "invalid API key", "authentication_error")
        return False

    def do_GET(self):
        if self.path == "/health":
            return self._json(200, {"status": "ok"})
        if not self._authorized():
            return
        if self.path == "/v1/models":
            return self._json(200, {"object": "list", "data": [
                {"id": NAME, "object": "model", "created": 0, "owned_by": "rcdl"}]})
        self._error(404, f"no route {self.path}")

    def do_POST(self):
        if not self._authorized():
            return
        try:
            n = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(n) or b"{}")
        except (ValueError, json.JSONDecodeError):
            return self._error(400, "the body is not JSON")
        self._sse_open = False
        try:
            # One request at a time, from its messages (images included) to the end of its reply.
            if self.path == "/v1/chat/completions":
                with LOCK:
                    return self._chat(body)
            if self.path == "/v1/completions":
                with LOCK:
                    return self._completion(body)
        except chatfmt.ChatError as e:
            return self._error(400, str(e))
        except ValueError as e:
            return self._error(400, str(e))
        except RuntimeError as e:
            # The engine failed (a front board that went away says so): an error the client can
            # read, in the stream when one has started.
            if not self._sse_open:
                return self._error(500, str(e), "server_error")
            self._sse({"error": {"message": str(e), "type": "server_error"}})
            self._sse(b"[DONE]")
            return
        self._error(404, f"no route {self.path}")

    # ── shared ──────────────────────────────────────────────────────────────────────
    def _run(self, ids: list, sampling: dict, on_text, stops: list, save_at: int = 0, keep_at: int = 0) -> tuple:
        """Generates; on_text(piece) for each piece of text. Returns (tokens, finish_reason)."""
        st = _StopText(stops)
        n = [0]

        def counted(it):
            for t in it:
                n[0] += 1
                yield t

        finish = "stop"
        for piece in MODEL._text(counted(MODEL.generate_ids(ids, save_at=save_at, keep_at=keep_at, **sampling))):
            out = st.feed(piece)
            if out:
                on_text(out)
            if st.done:
                break
        if not st.done:
            rest = st.flush()
            if rest:
                on_text(rest)
            if n[0] >= sampling["max_new_tokens"]:
                finish = "length"
        return n[0], finish

    def _sse_start(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self._sse_open = True

    def _sse(self, obj):
        self.wfile.write(b"data: " + (obj if isinstance(obj, bytes) else json.dumps(obj, ensure_ascii=False).encode())
                         + b"\n\n")
        self.wfile.flush()

    # ── /v1/chat/completions ────────────────────────────────────────────────────────
    def _chat(self, body: dict):
        sampling = _sampling(body)  # (its errors before a stream starts)
        messages = body.get("messages")
        tools = body.get("tools") or None
        kw = body.get("chat_template_kwargs") or {}
        thinking = bool(body.get("enable_thinking", kw.get("enable_thinking", False)))
        ids = MODEL.chat_ids(messages, enable_thinking=thinking, tools=tools)  # (images: data: URLs)
        _fit(sampling, body, len(ids))
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        rs = MODEL.chat_format.reply_stream(enable_thinking=thinking, tools=tools)
        save_at = MODEL.system_length(messages, ids, tools=tools)
        keep_at = MODEL.turn_length(messages, ids, enable_thinking=thinking, tools=tools)
        stream = bool(body.get("stream"))

        def chunk(delta: dict, finish=None):
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": NAME,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}

        if stream:
            self._sse_start()
            self._sse(chunk({"role": "assistant", "content": ""}))

            def on_text(piece):
                for kind, text in rs.feed(piece):
                    if text:
                        self._sse(chunk({"reasoning_content" if kind == "reasoning" else "content": text}))

            n, finish = self._run(ids, sampling, on_text, _stops(body), save_at, keep_at)
            for kind, text in rs.finish():
                if text:
                    self._sse(chunk({"reasoning_content" if kind == "reasoning" else "content": text}))
            if rs.tool_calls:
                self._sse(chunk({"tool_calls": [dict(c, index=i) for i, c in enumerate(rs.tool_calls)]}))
                finish = "tool_calls"
            self._sse(chunk({}, finish))
            if _include_usage(body):
                self._sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": NAME,
                           "choices": [], "usage": _usage(len(ids), n)})
            self._sse(b"[DONE]")
            return
        parts = []
        n, finish = self._run(ids, sampling, parts.append, _stops(body), save_at, keep_at)
        msg = MODEL.chat_format.parse_reply("".join(parts), enable_thinking=thinking, tools=tools)
        if msg.get("tool_calls"):
            finish = "tool_calls"
        self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": NAME,
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                         "usage": _usage(len(ids), n)})

    # ── /v1/completions ─────────────────────────────────────────────────────────────
    def _completion(self, body: dict):
        sampling = _sampling(body)
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        ids = MODEL.encode(prompt)
        _fit(sampling, body, len(ids))
        cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
        if body.get("stream"):
            self._sse_start()
            n, finish = self._run(ids, sampling, lambda t: self._sse(
                {"id": cid, "object": "text_completion", "created": created, "model": NAME,
                 "choices": [{"index": 0, "text": t, "finish_reason": None}]}), _stops(body))
            self._sse({"id": cid, "object": "text_completion", "created": created, "model": NAME,
                       "choices": [{"index": 0, "text": "", "finish_reason": finish}]})
            if _include_usage(body):
                self._sse({"id": cid, "object": "text_completion", "created": created, "model": NAME,
                           "choices": [], "usage": _usage(len(ids), n)})
            self._sse(b"[DONE]")
            return
        parts = []
        n, finish = self._run(ids, sampling, parts.append, _stops(body))
        self._json(200, {"id": cid, "object": "text_completion", "created": created, "model": NAME,
                         "choices": [{"index": 0, "text": "".join(parts), "finish_reason": finish}],
                         "usage": _usage(len(ids), n)})


def main(argv=None):
    global MODEL, NAME, API_KEY
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("model_dir")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--api-key", default=os.environ.get("RCDL_LLM_API_KEY"))
    ap.add_argument("--max-context", type=int, default=8192)
    ap.add_argument("--prefix-cache", type=int, default=8, help="contexts kept to continue from (0: none)")
    ap.add_argument("--name", default=None, help="the model id to report (default: the directory's name)")
    ap.add_argument("--front", default="", metavar="HOST:PORT",
                    help="the model's first layers run on another board (python -m rcdl.llm.front there)")
    a = ap.parse_args(argv)
    MODEL = load(a.model_dir, max_context=a.max_context, prefix_cache=a.prefix_cache, front=a.front)
    NAME = a.name or os.path.basename(os.path.normpath(a.model_dir))
    API_KEY = a.api_key
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"serving {NAME} on http://{a.host}:{a.port}/v1", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
