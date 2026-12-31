"""MediaWriter, as far as it needs no VPU. Needs the module and FFmpeg's libraries.

    PYTHONPATH=build:python pytest tests/test_media_writer_py.py
"""

import os
import socket
import subprocess
import sys
import threading
import time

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


UNIT = bytes([0, 0, 0, 1, 0x65]) + bytes(range(1, 256)) * 256


@needs_ffmpeg
def test_a_peer_that_does_not_read_is_given_up_after_the_timeout():
    with socket.socket() as server:
        server.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        w = rcdl.MediaWriter(f"tcp://127.0.0.1:{server.getsockname()[1]}", "h264", 64, 64, 30.0, timeout_ms=400)
        with pytest.raises(RuntimeError, match="no progress for 400 ms"):
            for i in range(2000):
                t0 = time.monotonic()
                w.write(UNIT, i * 33333, True)
        assert 0.35 < time.monotonic() - t0 < 5
        t0 = time.monotonic()
        with pytest.raises(RuntimeError, match="no progress"):
            w.close()
        assert time.monotonic() - t0 < 0.3  # (not once more)
        w.close()


@needs_ffmpeg
def test_the_timeout_is_not_for_files(tmp_path):
    """A slow disk is waited for. Here it is a pipe that nobody reads for a while."""
    pipe, got = tmp_path / "v.ts", []
    os.mkfifo(pipe)

    def read():
        with open(pipe, "rb") as f:
            while True:
                time.sleep(0.3 if len(got) < 3 else 0)
                part = f.read(1 << 16)
                if not part:
                    return
                got.append(len(part))

    t = threading.Thread(target=read)
    t.start()
    with rcdl.MediaWriter(str(pipe), "h264", 64, 64, 30.0, timeout_ms=100) as w:
        for i in range(8):
            w.write(UNIT * 4, i * 33333, True)
    t.join(10)
    assert sum(got) > 8 * 4 * len(UNIT)


@needs_ffmpeg
@pytest.mark.parametrize("prefix", ["", "file:", "file://"])
def test_the_file_is_not_touched_before_the_first_key_frame(tmp_path, prefix):
    old, new = tmp_path / "old.ts", tmp_path / "new.ts"
    old.write_bytes(b"what was there")
    for path in (old, new):
        w = rcdl.MediaWriter(prefix + str(path), "h264", 64, 64, 30.0)
        w.write(UNIT, 0, False)  # (no key frame: dropped)
        assert old.read_bytes() == b"what was there" and not new.exists()
        w.close()
    assert old.read_bytes() == b"what was there" and not new.exists()
    with rcdl.MediaWriter(prefix + str(old), "h264", 64, 64, 30.0) as w:
        w.write(UNIT, 0, True)
    assert old.stat().st_size > len(UNIT)


@needs_ffmpeg
def test_a_bare_file_name(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with rcdl.MediaWriter("v.ts", "h264", 64, 64, 30.0) as w:
        w.write(UNIT, 0, True)
    assert (tmp_path / "v.ts").exists()
