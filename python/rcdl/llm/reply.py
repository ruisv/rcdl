# SPDX-License-Identifier: Apache-2.0
"""A reply while it is written: its text apart from its thinking, stop strings, and at the end the
whole message, why it ended and how many tokens it took.

    r = model.reply(messages, max_new_tokens=200, stop=["\\n\\n"], temperature=0.7)
    for kind, text in r:                     # "content" or "reasoning"
        print(text, end="", flush=True)
    messages.append(r.message)               # with its tool calls, if it asks for some
    print(r.finish_reason, r.prompt_tokens, r.new_tokens)

rcdl.llm.client.reply() gives the same from a server. Closing it (close(), or `with`) ends the
generation where it is.
"""
from __future__ import annotations

import socket
from typing import Iterator, Optional, Sequence

__all__ = ["Reply", "TooLong"]


class TooLong(ValueError):
    """The prompt, with the tokens asked for, does not fit the context."""


def fit(max_context: int, prompt_tokens: int, limit: int, asked: bool) -> int:
    """The reply's room in the context: `limit` tokens when they were asked for and fit, else an
    error; not asked for: up to `limit`, or what is left."""
    room = max_context - prompt_tokens
    if room < 1:
        raise TooLong(f"the prompt ({prompt_tokens} tokens) does not fit the context ({max_context})")
    if asked and limit > room:
        raise TooLong(f"the prompt ({prompt_tokens} tokens) and max_tokens ({limit}) exceed the context ({max_context})")
    return min(limit, room)


class StopText:
    """Holds back text that could be the start of a stop string; reports when one appears."""

    def __init__(self, stops: Sequence[str]):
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


class TextRun:
    """One generation as text, up to a stop string. Iterating gives (piece, logprobs): the entries of the
    tokens generated since the last piece (empty unless asked for). Then: `tokens`, how many were
    generated; `finish`, "stop" or "length"; `rest`, the entries no piece took."""

    def __init__(self, model, ids, sampling: dict, stops: Sequence[str] = (), save_at: int = 0, keep_at: int = 0,
                 batcher=None, mark: Optional[int] = None):
        self._args = (model, ids, sampling, stops, save_at, keep_at, batcher)
        self._mark = mark      # a token whose place in the reply is wanted (a thinking block's end)
        self.marked_at = 0     # ... the tokens up to it, it included; 0: it has not come
        self.tokens = 0
        self.finish = "stop"
        self.rest: list = []
        self.cancelled = False  # set by any thread
        self._check = sampling.get("cancelled")

    def _stopped(self):
        if not self.cancelled and self._check is not None and self._check():
            self.cancelled = True
        return self.cancelled

    def _counted(self, it):
        for t in it:
            # The caller can cancel while the model is still reading the prompt.
            if self.cancelled:
                return
            self.tokens += 1
            if t == self._mark and not self.marked_at:
                self.marked_at = self.tokens
            yield t
            if self.cancelled:
                return

    def __iter__(self) -> Iterator[tuple]:
        model, ids, sampling, stops, save_at, keep_at, batcher = self._args
        st = StopText(stops)
        sampling = dict(sampling, cancelled=self._stopped)
        if batcher:
            job = batcher.submit(ids, save_at=save_at, keep_at=keep_at, **sampling)
            tokens, entries = job.tokens(), job.logprobs
        else:
            job = None
            tokens, entries = model.generate_ids(ids, save_at=save_at, keep_at=keep_at, **sampling), None
        sent = 0

        def new_entries():  # (of the tokens read so far: a batcher's are ahead of them, and may run past a stop string)
            nonlocal sent
            out = (entries if entries is not None else model.last_logprobs)[sent:self.tokens]
            sent += len(out)
            return out

        try:
            for piece in model._text(self._counted(tokens)):
                out = st.feed(piece)
                if out:
                    yield out, new_entries()
                if st.done:
                    break
        finally:
            if job:
                job.close()  # (a stop string, or nobody wants the rest: the generation ends there)
            else:
                try:
                    tokens.close()  # (the same, before the next request gets the model: ending it can save the context)
                except RuntimeError:  # (the reply is out; a context not saved only costs the next turn)
                    pass
        if not st.done:
            rest = st.flush()
            if rest:
                yield rest, new_entries()
            if self.tokens >= sampling["max_new_tokens"]:
                self.finish = "length"
        self.rest = new_entries()


def after_thinking(model) -> int:
    """The token that ends a thinking block: a grammar starts after it (generate_ids' grammar_after)."""
    end = model.tokenizer.token_to_id("</think>")
    if end is None:
        raise ValueError("this model has no </think> token: turn thinking off for a grammar")
    return end


class Reply:
    """A chat reply (Model.reply, client.reply): iterate for ("reasoning" | "content", text). What is
    known afterwards, or so far when it was closed before its end:

    message            the assistant's message: role, content, reasoning_content, tool_calls. The
                       pieces of a kind put together are its text
    finish_reason      "stop", "length", "tool_calls"; "" while it is not done
    prompt_tokens, cached_tokens (of these, read from a saved context), new_tokens, thinking_tokens
                       (of these); -1: not known
    """

    def __init__(self):
        self.finish_reason = ""
        self.prompt_tokens = self.cached_tokens = self.new_tokens = self.thinking_tokens = -1
        self.model = ""
        self._parts = {"reasoning": [], "content": []}
        self._tool_calls: list = []
        self._it: Optional[Iterator[tuple]] = None
        self._cancelled = False

    def cancel(self) -> None:
        """Ends it from any thread. A local model stops at the next prompt block (one board)
        or generated token. The iteration ends with what there is by then (finish_reason stays empty)."""
        self._cancelled = True

    def _pieces(self) -> Iterator[tuple]:
        raise NotImplementedError

    def __iter__(self):
        return self

    def __next__(self) -> tuple:
        if self._it is None:
            self._it = self._pieces()
        kind, text = next(self._it)
        self._parts[kind].append(text)
        return kind, text

    @property
    def message(self) -> dict:
        m = {"role": "assistant", "content": "".join(self._parts["content"])}
        if self._parts["reasoning"]:
            m["reasoning_content"] = "".join(self._parts["reasoning"])
        if self._tool_calls:
            m["tool_calls"] = self._tool_calls
        return m

    def close(self) -> None:
        if self._it is None:
            self._it = iter(())  # (it never starts)
        elif hasattr(self._it, "close"):
            self._it.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class ModelReply(Reply):
    """Model.reply(): a reply of a model in this process. The prompt is made and checked here, before anything
    is generated."""

    def __init__(self, model, messages: list, *, enable_thinking: bool = False, tools: Optional[list] = None,
                 stop: Sequence[str] = (), max_new_tokens: Optional[int] = None, up_to: int = 512, **sampling):
        super().__init__()
        if sampling.get("grammar"):
            if tools:
                raise ValueError("tools and a grammar: one or the other")
            model.grammar(sampling["grammar"])  # (one that does not parse fails here)
            if enable_thinking:
                sampling["grammar_after"] = after_thinking(model)
        ids = model.chat_ids(messages, enable_thinking=enable_thinking, tools=tools)
        sampling["max_new_tokens"] = fit(model.native.max_context, len(ids), max_new_tokens or up_to, bool(max_new_tokens))
        self._split = model.chat_format.reply_stream(enable_thinking=enable_thinking, tools=tools)
        self._mark = model.tokenizer.token_to_id("</think>") if model.chat_format.thinks else None
        self._run = TextRun(model, ids, sampling, [stop] if isinstance(stop, str) else [s for s in stop if s],
                            model.system_length(messages, ids, tools=tools),
                            model.turn_length(messages, ids, enable_thinking=enable_thinking, tools=tools),
                            mark=self._mark)
        self._llm = model
        self.prompt_tokens = len(ids)
        self.new_tokens = 0

    def cancel(self) -> None:
        super().cancel()
        self._run.cancelled = True

    def _count(self):
        run, split = self._run, self._split
        self.new_tokens = run.tokens
        if run.tokens:
            self.cached_tokens = self._llm.last_cached
        if not split.saw_reasoning:
            self.thinking_tokens = 0
        elif self._mark is not None:  # (no end of it: cut off, all of it was thinking)
            self.thinking_tokens = run.marked_at or run.tokens

    def _pieces(self):
        if self._cancelled:
            return
        pieces = iter(self._run)
        try:
            for piece, _ in pieces:
                for kind, text in self._split.feed(piece):
                    if text:
                        yield kind, text
            for kind, text in self._split.finish():
                if text:
                    yield kind, text
            if self._cancelled or self._run.cancelled:
                return
            self._tool_calls = self._split.tool_calls
            self.finish_reason = "tool_calls" if self._tool_calls else self._run.finish
        finally:
            pieces.close()
            self._count()


class ServerReply(Reply):
    """client.reply(): a reply of a model behind a server."""

    def __init__(self, *request):
        super().__init__()
        self._request = request
        self._sock: Optional[socket.socket] = None

    def cancel(self) -> None:
        """Ends it from any thread, at once, also while the server has not begun to answer. (While the
        connection is being made, as soon as it stands or has failed.)"""
        super().cancel()
        if self._sock is not None:
            try:  # (wakes the thread that waits for the answer; the server sees it gone. Not an SSLSocket's
                #   own shutdown: that one takes the TLS state away from under the thread)
                socket.socket.shutdown(self._sock, socket.SHUT_RDWR)
            except OSError:  # (over already)
                pass

    def _connected(self, sock) -> None:
        self._sock = sock
        if self._cancelled:  # (while it was connecting)
            self.cancel()

    def _pieces(self):
        from .client import ServerError
        try:
            yield from self._read()
        except ServerError:
            if not self._cancelled:
                raise

    def _read(self):
        from . import client
        if self._cancelled:
            return
        ended = False
        chunks = client._chunks(*self._request, self._connected)
        try:
            for obj in chunks:
                if self._cancelled:
                    return
                self.model = obj.get("model") or self.model
                usage = obj.get("usage")
                if isinstance(usage, dict):
                    self.prompt_tokens = usage.get("prompt_tokens", -1)
                    self.new_tokens = usage.get("completion_tokens", -1)
                    self.cached_tokens = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", -1)
                    self.thinking_tokens = (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", -1)
                for choice in obj.get("choices") or []:
                    delta = choice.get("delta") or {}
                    self._add_calls(delta.get("tool_calls") or [])
                    ended = ended or bool(choice.get("finish_reason"))
                    self.finish_reason = choice.get("finish_reason") or self.finish_reason
                    if delta.get("reasoning_content"):
                        yield "reasoning", delta["reasoning_content"]
                    if delta.get("content"):
                        yield "content", delta["content"]
        finally:
            chunks.close()
        if not ended:
            raise client.ServerError(f"{client._endpoint(self._request[0])}: the reply broke off")

    def _add_calls(self, deltas: list) -> None:
        """A tool call comes whole, or its arguments in pieces under the same index."""
        for d in deltas:
            k = d.get("index", len(self._tool_calls))
            while len(self._tool_calls) <= k:
                self._tool_calls.append({"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
            call, fn = self._tool_calls[k], d.get("function") or {}
            call["id"] = d.get("id") or call["id"]
            call["function"]["name"] += fn.get("name") or ""
            call["function"]["arguments"] += fn.get("arguments") or ""
