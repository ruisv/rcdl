# SPDX-License-Identifier: Apache-2.0
"""A small client for an OpenAI-compatible chat server (Python standard library only).

For a model that runs elsewhere: rcdl.llm.serve on another board, or rcdl.llm.router in front
of several.

    from rcdl.llm import client
    for piece in client.stream_chat("http://board-a:8000/v1", [{"role": "user", "content": "Hello!"}]):
        print(piece, end="", flush=True)
    text = client.chat("http://board-a:8000/v1", messages, max_tokens=80)

    r = client.reply("http://board-a:8000/v1", messages, enable_thinking=True, tools=tools)
    for kind, text in r:            # "reasoning" or "content"
        ...
    r.message, r.finish_reason, r.prompt_tokens, r.new_tokens      # (rcdl.llm.reply.Reply)

Keywords besides those named go into the request as they are (max_tokens, temperature, top_p,
stop, enable_thinking, ...).
"""
from __future__ import annotations

import http.client
import json
import urllib.error
import urllib.request
from typing import Iterator, Optional

__all__ = ["stream_chat", "chat", "reply", "ServerError"]


class ServerError(RuntimeError):
    """The server refused the request, or could not be reached. status: its HTTP status, 0 without one."""

    status = 0


def _endpoint(url: str) -> str:
    url = url.rstrip("/")
    if url.endswith("/chat/completions"):
        return url
    if not url.endswith("/v1"):
        url += "/v1"
    return url + "/chat/completions"


def _telling(connected):
    """urllib's opener; connected(socket) is called with each connection made, before anything is sent."""
    def telling(base):
        class Connection(base):
            def connect(self):
                super().connect()
                connected(self.sock)
        return Connection

    class Http(urllib.request.HTTPHandler):
        def http_open(self, req):
            return self.do_open(telling(http.client.HTTPConnection), req)

    class Https(urllib.request.HTTPSHandler):
        def https_open(self, req):
            return self.do_open(telling(http.client.HTTPSConnection), req, context=self._context)
    return urllib.request.build_opener(Http, Https).open


def _open(url: str, body: dict, api_key: Optional[str], timeout: float, connected=None):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(_endpoint(url), data=json.dumps(body).encode(), headers=headers)
    try:
        return (_telling(connected) if connected else urllib.request.urlopen)(req, timeout=timeout)
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read().decode())["error"]["message"]
        except Exception:  # noqa: BLE001 (not the server's own error body)
            msg = e.reason
        err = ServerError(f"{_endpoint(url)}: {e.code} {msg}")
        err.status = e.code
        raise err from None
    except (urllib.error.URLError, OSError, http.client.HTTPException) as e:
        raise ServerError(f"{_endpoint(url)}: {getattr(e, 'reason', e)}") from None


def stream_chat(url: str, messages: list, *, model: str = "", api_key: Optional[str] = None,
                timeout: float = 600.0, reasoning: bool = False, **fields) -> Iterator[str]:
    """The reply's text, piece by piece as the server generates it. reasoning: the thinking text
    too (a server with thinking on sends it apart from the content)."""
    for obj in _chunks(url, messages, model, api_key, timeout, fields):
        for choice in obj.get("choices") or []:
            delta = choice.get("delta") or {}
            if reasoning and delta.get("reasoning_content"):
                yield delta["reasoning_content"]
            if delta.get("content"):
                yield delta["content"]


def reply(url: str, messages: list, *, model: str = "", api_key: Optional[str] = None, timeout: float = 600.0,
          **fields):
    """The reply as the server generates it, its thinking apart from its text, with its tool calls, why
    it ended and its token counts (rcdl.llm.reply.Reply; Model.reply gives the same in process)."""
    from .reply import ServerReply  # (here: the rest of this file works without the package)
    return ServerReply(url, messages, model, api_key, timeout, dict(fields, stream_options={"include_usage": True}))


def _chunks(url: str, messages: list, model: str, api_key: Optional[str], timeout: float, fields: dict,
            connected=None) -> Iterator[dict]:
    """The objects of a streamed reply; an error among them is raised. connected: _telling's."""
    body = dict(fields, messages=messages, stream=True)
    if model:
        body["model"] = model
    with _open(url, body, api_key, timeout, connected) as r:
        lines = iter(r)
        while True:
            try:
                raw = next(lines, None)
            except (OSError, http.client.HTTPException) as e:  # the reply broke off, or stalled
                raise ServerError(f"{_endpoint(url)}: the reply broke off: {e}") from None
            if raw is None:
                break
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            if "error" in obj:
                err = obj["error"]
                raise ServerError(str(err.get("message", err) if isinstance(err, dict) else err))
            yield obj


def chat(url: str, messages: list, **kw) -> str:
    """The whole reply."""
    return "".join(stream_chat(url, messages, **kw))
