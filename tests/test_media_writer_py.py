"""MediaWriter, as far as it needs no VPU. Needs the module and FFmpeg's libraries.

    PYTHONPATH=build:python pytest tests/test_media_writer_py.py
"""

import subprocess
import sys

import pytest

rcdl = pytest.importorskip("rcdl", reason="rcdl module not importable (build it first)")

needs_ffmpeg = pytest.mark.skipif(not rcdl.media_io_available(), reason="a build without FFmpeg")

# A peer that takes the connection and then reads nothing. One thread is stuck in write(), so the end of
# the stream has to wait too; this thread must go on all the same.
_STUCK = """
import socket, sys, threading, time
import rcdl

how = sys.argv[1]
server = socket.socket()
server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
server.bind(("127.0.0.1", 0))
server.listen(1)
w = rcdl.MediaWriter("tcp://127.0.0.1:%d" % server.getsockname()[1], "h264", 64, 64, 30.0)
unit = bytes([0, 0, 0, 1, 0x65]) + bytes(range(1, 256)) * 256
sent = []

def write(w):
    try:
        for i in range(2000):
            w.write(unit, i * 33333, True)
            sent.append(i)
    except RuntimeError as e:
        assert "after close" in str(e) or how == "with", e

t = threading.Thread(target=write, args=(w,), daemon=True)
t.start()
peer, _ = server.accept()
n = -1
while n != len(sent) or not sent:  # until it is stuck
    n = len(sent)
    time.sleep(0.3)

def end():
    if how == "close": w.close()
    else: w.__exit__(None, None, None)

c = threading.Thread(target=end, daemon=True)
c.start()
t0, turns = time.monotonic(), 0
while time.monotonic() - t0 < 0.5:
    time.sleep(0.01)
    turns += 1
assert turns > 20 and c.is_alive(), (turns, c.is_alive())
print("RIGHT", flush=True)
import os; os._exit(0)  # (two threads are still stuck)
"""


@needs_ffmpeg
@pytest.mark.parametrize("how", ["close", "with"])
def test_other_threads_go_on_while_a_stream_ends(how):
    r = subprocess.run([sys.executable, "-c", _STUCK, how], capture_output=True, text=True, timeout=30)
    assert "RIGHT" in r.stdout, r.stdout[-500:] + r.stderr[-1500:]
