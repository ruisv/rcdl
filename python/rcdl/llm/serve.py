# SPDX-License-Identifier: Apache-2.0
"""An OpenAI-compatible HTTP server for a converted model (Python standard library only).

    python -m rcdl.llm.serve MODEL_DIR [--host 0.0.0.0] [--port 8000] [--api-key KEY]
                                       [--max-context 8192] [--front HOST:PORT] [--sequences 4]
                                       [--temperature X] [--top-p X] [--top-k N] [--presence-penalty X] ...

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (streaming with
"stream": true; thinking with "enable_thinking": true or chat_template_kwargs; tools, returned as
tool_calls; images as image_url parts with data: URLs, for a model with a vision encoder),
POST /v1/completions. One request runs at a time and the others wait, unless --sequences N lets N
generate together (rcdl.llm.batch: each step takes a token of each through the model at once). A
conversation's
next turn continues from the context saved before its last reply (it reads that reply and the new
message, not the conversation again); the last --prefix-cache contexts are kept (a chat's turns
and system prompt, a completion's end), so conversations that share a system prompt, or several
that take turns, do not feed theirs again.

Request fields: messages / prompt, max_tokens (or max_completion_tokens), temperature, top_p,
top_k, min_p, repetition_penalty, presence_penalty, frequency_penalty, logit_bias, seed, stop (a
string or a list), stream (with stream_options.include_usage), tools, logprobs (chat: true, with
top_logprobs 0..20; completions: 0..5), response_format (text, json_object, or json_schema with
its schema) and grammar (GBNF, llama.cpp's field). Refused: n > 1. A sampling field a request leaves
out takes the server's default (--temperature, --top-p, --top-k, --min-p, --repetition-penalty,
--presence-penalty, --frequency-penalty), and without one is off: greedy, no penalties. A message's
role is system, developer (OpenAI's newer name for system, taken as one), user, assistant or tool.

Structured output: the reply is constrained to the grammar token by token, so it is always a
match (unless max_tokens cuts it short: finish_reason "length"). With thinking on, the grammar
applies after the thinking block. Logprobs are the model's own (before temperature, penalties,
bias and grammar); a request that asks for them is decoded one token a step.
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
from . import json_grammar, json_object_grammar, load

MODEL = None
BATCHER = None  # --sequences > 1: the requests generate together
NAME = ""
API_KEY: Optional[str] = None
LOCK = threading.Lock()
# The server's sampling defaults (--temperature and the like), for the fields a request leaves out.
DEFAULTS: dict = {}
_KNOBS = (("temperature", float), ("top_p", float), ("top_k", int), ("min_p", float), ("repetition_penalty", float),
          ("presence_penalty", float), ("frequency_penalty", float))


def _logprobs(body: dict, chat: bool) -> int:
    """-1: none; N >= 0: each token's logprob and N alternatives. Chat: logprobs true with
    top_logprobs 0..20; completions: logprobs 0..5."""
    want, top = body.get("logprobs"), body.get("top_logprobs")
    if chat:
        if top is not None and not want:
            raise ValueError("top_logprobs needs logprobs: true")
        if not want:
            return -1
        if top is None:
            return 0
        if not isinstance(top, int) or isinstance(top, bool) or not 0 <= top <= 20:
            raise ValueError("top_logprobs: an integer from 0 to 20")
        return top
    if want is None or want is False:
        return -1
    if not isinstance(want, int) or isinstance(want, bool) or not 0 <= want <= 5:
        raise ValueError("logprobs: an integer from 0 to 5")
    return want


def _grammar(body: dict) -> str:
    """The GBNF a request asks for (response_format, or llama.cpp's grammar field), or ""."""
    fmt, raw = body.get("response_format"), body.get("grammar")
    if fmt is not None and raw:
        raise ValueError("response_format and grammar: one or the other")
    if raw:
        if not isinstance(raw, str):
            raise ValueError("grammar: a GBNF string")
        return raw
    if fmt is None:
        return ""
    if not isinstance(fmt, dict):
        raise ValueError("response_format: an object")
    kind = fmt.get("type", "text")
    if kind == "text":
        return ""
    if kind == "json_object":
        return json_object_grammar()
    if kind == "json_schema":
        spec = fmt.get("json_schema")
        schema = spec.get("schema") if isinstance(spec, dict) else None
        if not isinstance(schema, dict):
            raise ValueError("response_format: json_schema.schema must be an object")
        try:
            return json_grammar(schema)
        except RecursionError:
            raise ValueError("json_schema: nested too deeply") from None
    raise ValueError(f"response_format: type {kind!r} is not text, json_object or json_schema")


def _sampling(body: dict, chat: bool = True) -> dict:
    if int(body.get("n") or 1) != 1:
        raise ValueError("n: one choice per request")
    out = {"max_new_tokens": int(body.get("max_completion_tokens") or body.get("max_tokens") or 512),
           "logprobs": _logprobs(body, chat)}
    gbnf = _grammar(body)
    if gbnf:
        MODEL.grammar(gbnf)  # (a grammar that does not parse is the request's error, before anything runs)
        out["grammar"] = gbnf
    for key, kind in _KNOBS + (("seed", int),):
        if body.get(key) is not None:
            try:
                out[key] = kind(body[key])
            except (TypeError, ValueError):
                raise ValueError(f"{key}: not a number") from None
        elif key in DEFAULTS:
            out[key] = DEFAULTS[key]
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


def _data_urls_only(messages) -> None:
    """The server takes an image as an image_url part with a data: URL, and only so: a path in an
    image part would have it read a file of the machine it runs on."""
    for m in messages if isinstance(messages, list) else ():
        content = m.get("content") if isinstance(m, dict) else None
        for p in content if isinstance(content, list) else ():
            if isinstance(p, dict) and p.get("type") in ("image", "image_url"):
                url = p.get("image_url")
                url = url.get("url") if isinstance(url, dict) else url
                if "image" in p or not (isinstance(url, str) and url.startswith("data:")):
                    raise ValueError("an image goes in an image_url part, as a data: URL")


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
            # One request at a time, from its messages (images included) to the end of its reply;
            # with a batcher, its thread runs the model and the requests only wait for their tokens.
            if self.path == "/v1/chat/completions":
                if BATCHER:
                    return self._chat(body)
                with LOCK:
                    return self._chat(body)
            if self.path == "/v1/completions":
                if BATCHER:
                    return self._completion(body)
                with LOCK:
                    return self._completion(body)
        except (chatfmt.ChatError, ValueError, RuntimeError) as e:
            # The request's error (400), or the engine's (500: a front board that went away says
            # so): one the client can read, in the stream when one has started.
            kind = "server_error" if isinstance(e, RuntimeError) else "invalid_request_error"
            if not self._sse_open:
                return self._error(500 if isinstance(e, RuntimeError) else 400, str(e), kind)
            self._sse({"error": {"message": str(e), "type": kind}})
            self._sse(b"[DONE]")
            return
        self._error(404, f"no route {self.path}")

    # ── shared ──────────────────────────────────────────────────────────────────────
    def _run(self, ids: list, sampling: dict, on_text, stops: list, save_at: int = 0, keep_at: int = 0) -> tuple:
        """Generates; on_text(piece, logprobs) for each piece of text, with the logprob entries of
        the tokens generated since the last piece (empty unless asked for). Returns
        (tokens, finish_reason, the logprob entries no piece took)."""
        st = _StopText(stops)
        n = [0]
        sent = [0]

        def counted(it):
            for t in it:
                n[0] += 1
                yield t

        if BATCHER:
            job = BATCHER.submit(ids, save_at=save_at, keep_at=keep_at, **sampling)
            tokens, lps = job.tokens(), job.logprobs
        else:
            job = None
            tokens, lps = MODEL.generate_ids(ids, save_at=save_at, keep_at=keep_at, **sampling), None

        def new_logprobs():
            src = lps if lps is not None else MODEL.last_logprobs
            lp = src[sent[0]:]
            sent[0] += len(lp)
            return lp

        finish = "stop"
        try:
            for piece in MODEL._text(counted(tokens)):
                out = st.feed(piece)
                if out:
                    on_text(out, new_logprobs())
                if st.done:
                    break
        finally:
            if job:
                job.close()  # (a stop string, or the client gone: the generation ends there)
            else:  # (ended here, while this request has the model: ending it can save the context)
                try:
                    tokens.close()
                except RuntimeError:  # (the reply is out; a context not saved only costs the next turn)
                    pass
        if not st.done:
            rest = st.flush()
            if rest:
                on_text(rest, new_logprobs())
            if n[0] >= sampling["max_new_tokens"]:
                finish = "length"
        return n[0], finish, new_logprobs()


    @staticmethod
    def _chat_logprobs(entries: list) -> list:
        """OpenAI's chat logprobs.content entries."""
        def tok(i):
            b = MODEL.token_bytes(i)
            return {"token": b.decode("utf-8", errors="replace"), "bytes": list(b)}

        return [dict(tok(i), logprob=lp, top_logprobs=[dict(tok(j), logprob=lq) for j, lq in top])
                for i, lp, top in entries]

    @staticmethod
    def _completion_logprobs(entries: list, offset: int) -> dict:
        """OpenAI's completions logprobs: tokens, token_logprobs, top_logprobs, text_offset."""
        out = {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}
        for i, lp, top in entries:
            text = MODEL.token_bytes(i).decode("utf-8", errors="replace")
            out["tokens"].append(text)
            out["token_logprobs"].append(lp)
            out["top_logprobs"].append({MODEL.token_bytes(j).decode("utf-8", errors="replace"): lq for j, lq in top})
            out["text_offset"].append(offset)
            offset += len(text)
        return out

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
        if not isinstance(messages, list) or not messages or not all(isinstance(m, dict) for m in messages):
            raise ValueError("messages: a non-empty array of message objects")
        tools = body.get("tools") or None
        kw = body.get("chat_template_kwargs") or {}
        thinking = bool(body.get("enable_thinking", kw.get("enable_thinking", False)))
        if sampling.get("grammar"):
            if tools:
                raise ValueError("tools and a response_format or grammar: one or the other")
            if thinking:  # (the reply's thinking block is free text: the grammar starts after it)
                end = MODEL.tokenizer.token_to_id("</think>")
                if end is None:
                    raise ValueError("this model has no </think> token: turn thinking off for a grammar")
                sampling["grammar_after"] = end
        want_lp = sampling["logprobs"] >= 0
        _data_urls_only(messages)
        ids = MODEL.chat_ids(messages, enable_thinking=thinking, tools=tools)
        _fit(sampling, body, len(ids))
        cid, created = "chatcmpl-" + uuid.uuid4().hex[:24], int(time.time())
        rs = MODEL.chat_format.reply_stream(enable_thinking=thinking, tools=tools)
        save_at = MODEL.system_length(messages, ids, tools=tools)
        keep_at = MODEL.turn_length(messages, ids, enable_thinking=thinking, tools=tools)
        stream = bool(body.get("stream"))

        def chunk(delta: dict, finish=None, lps=None):
            choice = {"index": 0, "delta": delta, "finish_reason": finish}
            if want_lp:
                choice["logprobs"] = {"content": self._chat_logprobs(lps or [])}
            return {"id": cid, "object": "chat.completion.chunk", "created": created, "model": NAME,
                    "choices": [choice]}

        if stream:
            self._sse_start()
            self._sse(chunk({"role": "assistant", "content": ""}))
            held = []  # (the logprobs of tokens whose text has not gone out yet)

            def on_text(piece, lps):
                held.extend(lps)
                for kind, text in rs.feed(piece):
                    if text:
                        self._sse(chunk({"reasoning_content" if kind == "reasoning" else "content": text},
                                        lps=held[:]))
                        held.clear()

            n, finish, rest = self._run(ids, sampling, on_text, _stops(body), save_at, keep_at)
            held.extend(rest)
            for kind, text in rs.finish():
                if text:
                    self._sse(chunk({"reasoning_content" if kind == "reasoning" else "content": text}, lps=held[:]))
                    held.clear()
            if rs.tool_calls:
                self._sse(chunk({"tool_calls": [dict(c, index=i) for i, c in enumerate(rs.tool_calls)]}))
                finish = "tool_calls"
            self._sse(chunk({}, finish, lps=held))
            if _include_usage(body):
                self._sse({"id": cid, "object": "chat.completion.chunk", "created": created, "model": NAME,
                           "choices": [], "usage": _usage(len(ids), n)})
            self._sse(b"[DONE]")
            return
        parts, lp_all = [], []

        def keep(t, lps):
            parts.append(t)
            lp_all.extend(lps)

        n, finish, rest = self._run(ids, sampling, keep, _stops(body), save_at, keep_at)
        lp_all.extend(rest)
        msg = MODEL.chat_format.parse_reply("".join(parts), enable_thinking=thinking, tools=tools)
        if msg.get("tool_calls"):
            finish = "tool_calls"
        choice = {"index": 0, "message": msg, "finish_reason": finish}
        if want_lp:
            choice["logprobs"] = {"content": self._chat_logprobs(lp_all)}
        self._json(200, {"id": cid, "object": "chat.completion", "created": created, "model": NAME,
                         "choices": [choice], "usage": _usage(len(ids), n)})

    # ── /v1/completions ─────────────────────────────────────────────────────────────
    def _completion(self, body: dict):
        sampling = _sampling(body, chat=False)
        prompt = body.get("prompt")
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        ids = MODEL.encode(prompt)
        _fit(sampling, body, len(ids))
        cid, created = "cmpl-" + uuid.uuid4().hex[:24], int(time.time())
        want_lp = sampling["logprobs"] >= 0

        def choice(text, finish, lps, offset):
            c = {"index": 0, "text": text, "finish_reason": finish}
            if want_lp:
                c["logprobs"] = self._completion_logprobs(lps, offset)
            return c

        if body.get("stream"):
            self._sse_start()
            at = [0]

            def on_text(t, lps):
                self._sse({"id": cid, "object": "text_completion", "created": created, "model": NAME,
                           "choices": [choice(t, None, lps, at[0])]})
                at[0] += len(t)

            n, finish, rest = self._run(ids, sampling, on_text, _stops(body))
            self._sse({"id": cid, "object": "text_completion", "created": created, "model": NAME,
                       "choices": [choice("", finish, rest, at[0])]})
            if _include_usage(body):
                self._sse({"id": cid, "object": "text_completion", "created": created, "model": NAME,
                           "choices": [], "usage": _usage(len(ids), n)})
            self._sse(b"[DONE]")
            return
        parts, lp_all = [], []

        def keep(t, lps):
            parts.append(t)
            lp_all.extend(lps)

        n, finish, rest = self._run(ids, sampling, keep, _stops(body))
        lp_all.extend(rest)
        self._json(200, {"id": cid, "object": "text_completion", "created": created, "model": NAME,
                         "choices": [choice("".join(parts), finish, lp_all, 0)],
                         "usage": _usage(len(ids), n)})


def main(argv=None):
    global MODEL, NAME, API_KEY, BATCHER, DEFAULTS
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
    ap.add_argument("--sequences", type=int, default=1,
                    help="requests generating together, 1 to 4 (each more: a context's memory)")
    ap.add_argument("--space-split", type=int, default=0, metavar="L",
                    help="the layers from L on in a second NPU address space, for weights that do not fit one")
    g = ap.add_argument_group("sampling", "defaults for the requests that do not set these fields themselves "
                                          "(without them: greedy, no penalties)")
    for key, kind in _KNOBS:
        g.add_argument("--" + key.replace("_", "-"), type=kind, default=None, metavar="X")
    a = ap.parse_args(argv)
    DEFAULTS = {key: getattr(a, key) for key, _ in _KNOBS if getattr(a, key) is not None}
    MODEL = load(a.model_dir, max_context=a.max_context, prefix_cache=a.prefix_cache, front=a.front,
                 sequences=a.sequences, address_space_split=a.space_split)
    if a.sequences > 1:
        from .batch import Batcher
        BATCHER = Batcher(MODEL)
    NAME = a.name or os.path.basename(os.path.normpath(a.model_dir))
    API_KEY = a.api_key
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"serving {NAME} on http://{a.host}:{a.port}/v1"
          + (" (sampling by default: " + ", ".join(f"{k} {v}" for k, v in DEFAULTS.items()) + ")" if DEFAULTS else ""),
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
