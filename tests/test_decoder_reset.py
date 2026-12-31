"""VideoDecoder.reset() while another thread is in feed(), without a VPU: a library in front of MPP stands in for
the decoder (native/stream_decoder_stand_in.c). The same with real pictures is in test_video_order.py.

    PYTHONPATH=build:python pytest tests/test_decoder_reset.py
"""

import os
import platform
import shutil
import subprocess
import sys

import pytest

rcdl = pytest.importorskip("rcdl", reason="rcdl module not importable (build it first)")
if not getattr(rcdl, "mpp_available", lambda: False)():
    pytest.skip("built without MPP", allow_module_level=True)

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.fixture(scope="module")
def decoder(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc")
    inc = [p for p in (os.path.join(sys.prefix, "include"), "/usr/include") if os.path.exists(p + "/rockchip/rk_mpi.h")]
    if cc is None or not inc or platform.machine() != "aarch64" or not sys.platform.startswith("linux"):
        pytest.skip("needs aarch64 Linux, a C compiler and MPP's headers")
    so = tmp_path_factory.mktemp("stream") / "decoder.so"
    subprocess.run([cc, "-O1", "-w", "-shared", "-fPIC", "-I", inc[0], "-o", so, os.path.join(HERE, "native", "stream_decoder_stand_in.c"),
                    "-ldl"], check=True)

    def run(code, *args, how=""):
        r = subprocess.run([sys.executable, "-c", code, *args], capture_output=True, text=True, timeout=60,
                           env=dict(os.environ, LD_PRELOAD=f"{so} {os.environ.get('LD_PRELOAD', '')}", STAND_IN=how))
        assert r.returncode == 0, r.stdout[-500:] + r.stderr[-2000:]
        return r.stdout.split(), [line for line in r.stderr.splitlines() if line.startswith(("put", "reset"))]
    return run


@pytest.mark.parametrize("how", ["", "nok", "lands"])
@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_what_feed_holds_when_reset_begins_is_not_decoded(decoder, codec, how):
    said, seen = decoder("""
import ctypes, sys, threading, time, rcdl
unit = b"\\0\\0\\0\\1" + {"h264": b"\\x65", "h265": b"\\x26\\x01"}[sys.argv[1]] + bytes(range(1, 60))
d, took, waiting = rcdl.VideoDecoder(sys.argv[1]), [], ctypes.c_int.in_dll(ctypes.CDLL(None), "stand_in_waiting")
def feed():
    try: took.append(d.feed(unit + b"\\x07", timeout_ms=5000))
    except RuntimeError as e: took.append(str(e).replace(" ", "_"))
t = threading.Thread(target=feed); t.start()
while not waiting.value: time.sleep(0.001)
d.reset()
t.join(10)
print(took[0], d.feed(unit + b"\\x09", timeout_ms=1000))
""", codec, how=how)
    assert said == [str(how == "lands"), "True"], (said, seen)
    # What went in during the reset is thrown away by another one.
    want = ["reset", "put 7", "reset", "put 9"] if how == "lands" else ["reset", "put 9"]
    assert seen[:len(want)] == want, seen


@pytest.mark.parametrize("codec", ["h264", "h265"])
def test_reset_does_not_wait_for_a_thread_that_feeds(decoder, codec):
    said, _ = decoder("""
import sys, threading, time, rcdl
unit = b"\\0\\0\\0\\1" + {"h264": b"\\x65", "h265": b"\\x26\\x01"}[sys.argv[1]] + bytes(range(1, 60))
d, stop = rcdl.VideoDecoder(sys.argv[1]), threading.Event()
def feed():
    while not stop.is_set(): d.feed(unit, timeout_ms=5000)
t = threading.Thread(target=feed); t.start()
longest = 0
for i in range(4):
    time.sleep(0.1)
    t0 = time.monotonic(); d.reset(); longest = max(longest, time.monotonic() - t0)
stop.set(); t.join(10)
print(longest)
""", codec, how="always")
    assert float(said[0]) < 2, said  # (0.1 s; the 5 s of a feed() when it has to wait for one)


def test_other_python_threads_go_on_during_a_reset(decoder):
    _, seen = decoder("""
import ctypes, threading, time, rcdl
resetting, go = (ctypes.c_int.in_dll(ctypes.CDLL(None), "stand_in_" + n) for n in ("resetting", "go"))
def other():
    while not resetting.value: time.sleep(0.001)
    go.value = 1
threading.Thread(target=other, daemon=True).start()
rcdl.VideoDecoder("h264").reset()
""", how="beside")
    assert seen and "reset alone" not in seen, seen
