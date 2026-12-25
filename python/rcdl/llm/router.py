# SPDX-License-Identifier: Apache-2.0
"""One address in front of several boards that each serve the same model (standard library only).

    python -m rcdl.llm.router --backend http://board-a:8000 --backend http://board-b:8000
                              [--host 0.0.0.0] [--port 8080] [--retry-after 10]

Every board runs `python -m rcdl.llm.serve MODEL_DIR --host 0.0.0.0`; clients talk to the router
as they would to one of them (the same OpenAI-compatible endpoints, the same Authorization
header, which the router passes on).

Where a request goes:
- a conversation's next turn goes to the board that answered its last one, which still holds its
  context and does not read it again;
- anything else goes to the board with the fewest requests in flight (a board answers one request
  at a time), so two boards answer two people at once;
- a board that cannot be reached is left out for --retry-after seconds, and its request is sent
  to another one. A reply that already started is not restarted.

GET /health reports every board.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import http.client
import json
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional

CONNECT_TIMEOUT = 3.0
READ_TIMEOUT = 3600.0  # a request waits its turn on the board, then generates
AFFINITY_SIZE = 4096


class Backend:
    def __init__(self, url: str):
        u = urllib.parse.urlsplit(url if "://" in url else "http://" + url)
        if u.scheme != "http" or not u.hostname:
            raise ValueError(f"backend {url!r}: an http://host:port address")
        self.url = f"http://{u.hostname}:{u.port or 80}"
        self.host, self.port = u.hostname, u.port or 80
        self.inflight = 0
        self.down_until = 0.0

    def connect(self) -> http.client.HTTPConnection:
        conn = http.client.HTTPConnection(self.host, self.port, timeout=CONNECT_TIMEOUT)
        conn.connect()
        conn.sock.settimeout(READ_TIMEOUT)
        return conn


def _key(messages: list) -> str:
    # (surrogatepass: JSON may carry a lone surrogate, which plain UTF-8 refuses)
    text = json.dumps(messages, sort_keys=True, ensure_ascii=False)
    return hashlib.sha1(text.encode("utf-8", "surrogatepass")).hexdigest()


class Router:
    def __init__(self, backends: list, retry_after: float = 10.0):
        if not backends:
            raise ValueError("no backends")
        self.backends = [Backend(b) for b in backends]
        self.retry_after = retry_after
        self.lock = threading.Lock()
        self.affinity: "collections.OrderedDict[str, Backend]" = collections.OrderedDict()
        self.turn = 0

    # A conversation is known by the messages of its last request: the next turn's messages
    # start with them (then the reply, then the new question).
    def _sticky(self, messages) -> Optional[Backend]:
        if not isinstance(messages, list):
            return None
        for n in range(len(messages) - 1, 0, -1):
            if isinstance(messages[n - 1], dict) and messages[n - 1].get("role") in ("user", "tool"):
                b = self.affinity.get(_key(messages[:n]))
                if b is not None:
                    return b
        return None

    def pick(self, messages, tried: set) -> Optional[Backend]:
        """The backend for a request (its in-flight count is raised), or None when none is left."""
        now = time.monotonic()
        with self.lock:
            up = [b for b in self.backends if b not in tried and b.down_until <= now]
            if not up:  # all marked down: try them anyway rather than refuse
                up = [b for b in self.backends if b not in tried]
            if not up:
                return None
            b = self._sticky(messages)
            if b not in up:
                self.turn += 1
                n = len(self.backends)
                b = min(up, key=lambda x: (x.inflight, (self.backends.index(x) - self.turn) % n))
            b.inflight += 1
            return b

    def done(self, b: Backend, failed: bool = False) -> None:
        with self.lock:
            b.inflight -= 1
            if failed:
                b.down_until = time.monotonic() + self.retry_after

    def answers(self, b: Backend, messages) -> None:
        """`b` has this conversation. Noted before the reply goes out: the next turn can come the moment it is read."""
        if not isinstance(messages, list) or not messages:
            return
        with self.lock:
            k = _key(messages)
            self.affinity[k] = b
            self.affinity.move_to_end(k)
            while len(self.affinity) > AFFINITY_SIZE:
                self.affinity.popitem(last=False)

    def health(self) -> dict:
        out = []
        for b in self.backends:
            ok = False
            conn = http.client.HTTPConnection(b.host, b.port, timeout=CONNECT_TIMEOUT)
            try:
                conn.request("GET", "/health")
                ok = conn.getresponse().status == 200
            except (OSError, http.client.HTTPException):
                pass
            finally:
                conn.close()
            out.append({"url": b.url, "ok": ok, "in_flight": b.inflight})
        return {"status": "ok" if any(x["ok"] for x in out) else "unavailable", "backends": out}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    router: Router = None  # set by serve()

    def log_message(self, fmt, *args):  # quiet
        pass

    def _json(self, code: int, obj: dict):
        data = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _forward(self, method: str, body: bytes, messages):
        headers = {k: v for k, v in self.headers.items() if k.lower() in ("authorization", "content-type", "accept")}
        if body:
            headers["Content-Length"] = str(len(body))
        tried: set = set()
        while True:
            b = self.router.pick(messages, tried)
            if b is None:
                return self._json(503, {"error": {"message": "no board answers", "type": "server_error"}})
            tried.add(b)
            conn = None
            try:
                conn = b.connect()
                conn.request(method, self.path, body=body or None, headers=headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException):
                if conn is not None:
                    conn.close()
                self.router.done(b, failed=True)
                continue
            if resp.status == 200:
                self.router.answers(b, messages)
            try:
                self._relay(resp)
            finally:
                conn.close()
                self.router.done(b)
            return

    def _relay(self, resp) -> bool:
        """The backend's reply to the client, as it arrives. False when either side broke off."""
        ctype = resp.getheader("Content-Type", "application/json")
        try:
            if ctype.startswith("text/event-stream"):
                self.send_response(resp.status)
                self.send_header("Content-Type", ctype)
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                while True:
                    chunk = resp.read1(65536)
                    if not chunk:
                        return True
                    self.wfile.write(chunk)
                    self.wfile.flush()
            data = resp.read()
            self.send_response(resp.status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return True
        except (OSError, http.client.HTTPException):
            self.close_connection = True
            return False

    def do_GET(self):
        if self.path == "/health":
            h = self.router.health()
            return self._json(200 if h["status"] == "ok" else 503, h)
        self._forward("GET", b"", None)

    def do_POST(self):
        try:
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
        except ValueError:
            return self._json(400, {"error": {"message": "bad Content-Length", "type": "invalid_request_error"}})
        messages = None
        if self.path == "/v1/chat/completions":
            try:
                messages = json.loads(body or b"{}").get("messages")
            except (ValueError, AttributeError):
                pass  # the board answers with the error
        self._forward("POST", body, messages)


def serve(backends: list, host: str = "127.0.0.1", port: int = 8080, retry_after: float = 10.0) -> ThreadingHTTPServer:
    """The router's HTTP server, not started: call serve_forever() on it."""
    handler = type("Handler", (Handler,), {"router": Router(backends, retry_after)})
    return ThreadingHTTPServer((host, port), handler)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backend", action="append", required=True, metavar="URL",
                    help="a board's rcdl.llm.serve address (http://host:port); give one per board")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--retry-after", type=float, default=10.0,
                    help="seconds a board that could not be reached is left out")
    a = ap.parse_args(argv)
    srv = serve(a.backend, a.host, a.port, a.retry_after)
    print(f"routing http://{a.host}:{a.port}/v1 to {', '.join(b.url for b in srv.RequestHandlerClass.router.backends)}",
          flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
