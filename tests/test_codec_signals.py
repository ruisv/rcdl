"""Signals to the threads of the codec library, and the picture after one that failed.

A program that gets signals (a profiler, a timer, a child that ends) must get the same pictures as one
that gets none: the vendor's driver ends a wait for the hardware at a signal and reports success.

    PYTHONPATH=build:python pytest tests/test_codec_signals.py          # RCDL_STREAMS: folder with h264_1080p.h264

What needs the VPU is left out on a machine that has none; the rest puts a library in front of MPP.
"""

import ctypes
import hashlib
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl", reason="rcdl module not importable (build it first)")

from test_jpeg_formats import no_vpu_here, stand_in  # noqa: E402, F401

if not getattr(rcdl, "mpp_available", lambda: False)():
    pytest.skip("built without MPP", allow_module_level=True)

needs_vpu = pytest.mark.skipif(no_vpu_here(), reason="no VPU here")

W, H, N = 640, 480, 60
STREAM = os.path.join(os.environ.get("RCDL_STREAMS", ""), "h264_1080p.h264")
needs_stream = pytest.mark.skipif(not os.path.isfile(STREAM), reason="set RCDL_STREAMS")
CODECS = ["h264", "h265"]


def threads():
    return {int(t) for t in os.listdir("/proc/self/task")}


def blocked(tid):
    with open(f"/proc/self/task/{tid}/status") as f:
        mask = next(int(line.split()[1], 16) for line in f if line.startswith("SigBlk"))
    return {n for n in range(1, 65) if mask >> (n - 1) & 1}


def picture(i):
    y = (np.add.outer(np.arange(H) * 2, np.arange(W)) + i * 5).astype(np.uint8)
    return np.concatenate([y, np.full((H // 2, W), 100 + i, np.uint8)])


class Signals:
    """SIGUSR1 to every one of `tids`, about 1000 times a second."""

    def __init__(self, tids, on):
        self.tids, self.on, self.sent, self.stop = tids, on, 0, False

    def __enter__(self):
        self.old = signal.signal(signal.SIGUSR1, lambda *a: None)
        self.thread = threading.Thread(target=self.fire, daemon=True)
        if self.on:
            self.thread.start()
        return self

    def fire(self):
        tgkill = {"aarch64": 131, "x86_64": 234}[platform.machine()]
        libc = ctypes.CDLL(None)
        while not self.stop:
            for t in self.tids:
                self.sent += libc.syscall(tgkill, os.getpid(), t, int(signal.SIGUSR1)) == 0
            time.sleep(0.001)

    def __exit__(self, *exc):
        self.stop = True
        if self.on:
            self.thread.join()
        signal.signal(signal.SIGUSR1, self.old)


def encode(codec, signals):
    before = threads()
    enc = rcdl.VideoEncoder(W, H, codec=codec)
    out = []
    with Signals(threads() - before, signals) as s:
        for i in range(N):
            assert enc.feed(picture(i), W, H, "nv12", i * 1000)
            out.append(hashlib.md5(enc.receive(2000) or b"").hexdigest())
    return out, s.sent


def decode(signals):
    before = threads()
    dec = rcdl.VideoDecoder("h264", split_parse=True)
    out = []

    def take(ms):
        n = 0
        while (f := dec.receive(ms)) is not None:
            out.append(hashlib.md5(f.to_numpy().tobytes()).hexdigest())
            f.release()
            n += 1
        return n

    with open(STREAM, "rb") as f:
        data = f.read(1500000)
    with Signals(threads() - before, signals) as s:
        for at in range(0, len(data), 65536):
            while not dec.feed(data[at : at + 65536]):
                take(10)
            take(0)
        dec.feed_end_of_stream()
        while take(1000):
            pass
    return out, s.sent


@needs_vpu
@pytest.mark.parametrize("make", [lambda: rcdl.VideoEncoder(W, H, codec="h264"), lambda: rcdl.VideoDecoder("h264"),
                                  lambda: rcdl.JpegDecoder()], ids=["encoder", "decoder", "jpeg"])
def test_the_codecs_threads_take_no_signals(make):
    me, mine, before = threading.get_native_id(), blocked(threading.get_native_id()), threads()
    codec = make()
    new = threads() - before
    assert new, "the codec library started no thread: this test proves nothing"
    assert blocked(me) == mine, "the caller's own mask was changed"
    want = {signal.SIGINT, signal.SIGTERM, signal.SIGALRM, signal.SIGCHLD, signal.SIGPROF, signal.SIGUSR1, signal.SIGUSR2}
    # a crash has to reach the handler of the thread where it happens
    crash = {signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGABRT}
    for t in new:
        # (the C library starts a thread with everything blocked, and sets its mask a moment later)
        end = time.monotonic() + 2
        while blocked(t) & crash and time.monotonic() < end:
            time.sleep(0.001)
        assert want <= blocked(t)
        assert not blocked(t) & crash
    del codec


# In front of the codec library: says which signals are blocked where it would start its threads.
MASK = r"""
#include <pthread.h>
#include <signal.h>
#include <stdio.h>
typedef struct { unsigned size, version; int (*f[64])(); } Api;   /* MppApi */
static int ok() { return 0; }
static void say(const char *who) {
    sigset_t s; pthread_sigmask(SIG_BLOCK, 0, &s);
    printf("%s", who); for (int n = 1; n < 32; n++) if (sigismember(&s, n)) printf(" %d", n);
    puts(""); fflush(stdout);
}
int mpp_check_support_format() { return 0; }
int mpp_create(void **ctx, Api **api) {
    static Api a; for (int i = 0; i < 64; i++) a.f[i] = ok;
    say("create"); *ctx = &a; *api = &a; return 0;
}
int mpp_init() { say("init"); return -1; }
int mpp_destroy() { return 0; }
"""

MAKE = """
import signal, sys, rcdl
signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGUSR2})
try: {"encoder": lambda: rcdl.VideoEncoder(640, 480), "decoder": lambda: rcdl.VideoDecoder("h264"),
      "jpeg": lambda: rcdl.JpegDecoder()}[sys.argv[1]]()
except RuntimeError as e: assert "mpp_init" in str(e), e
print("after", *sorted(int(s) for s in signal.pthread_sigmask(signal.SIG_BLOCK, ())))
"""


@pytest.mark.parametrize("make", ["encoder", "decoder", "jpeg"])
def test_the_codecs_threads_are_started_with_signals_blocked(make, tmp_path):
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("needs a C compiler")
    src, so = tmp_path / "mask.c", tmp_path / "mask.so"
    src.write_text(MASK)
    subprocess.run([cc, "-shared", "-fPIC", "-w", "-o", str(so), str(src)], check=True)
    env = dict(os.environ, LD_PRELOAD=" ".join(filter(None, [str(so), os.environ.get("LD_PRELOAD", "").replace(":", " ")])))
    p = subprocess.run([sys.executable, "-c", MAKE, make], capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    said = {words[0]: {int(w) for w in words[1:]} for words in (line.split() for line in p.stdout.splitlines()) if words}
    for call in ("create", "init"):
        assert {signal.SIGINT, signal.SIGTERM, signal.SIGALRM, signal.SIGCHLD, signal.SIGPROF, signal.SIGUSR1} <= said[call]
        # a crash has to reach the handler of the thread where it happens
        assert not said[call] & {signal.SIGSEGV, signal.SIGBUS, signal.SIGFPE, signal.SIGILL, signal.SIGABRT}
    assert said["after"] == {signal.SIGUSR2}, "the caller's own mask was changed"


def test_a_codec_that_cannot_be_made_leaves_the_mask_alone():
    me = threading.get_native_id()
    mine = blocked(me)
    with pytest.raises(Exception):
        rcdl.VideoEncoder(1, 1, codec="h264")
    assert blocked(me) == mine


@needs_vpu
@pytest.mark.parametrize("codec", CODECS)
def test_encoding_under_signals_gives_the_same_bits(codec):
    quiet, _ = encode(codec, False)
    assert hashlib.md5(b"").hexdigest() not in quiet
    loud, sent = encode(codec, True)
    assert sent > 20
    assert loud == quiet


@needs_vpu
@needs_stream
def test_decoding_under_signals_gives_the_same_pictures():
    quiet, _ = decode(False)
    assert len(quiet) > 20
    loud, sent = decode(True)
    assert sent > 20
    assert loud == quiet


# In front of the codec library: the packet of picture AT comes back empty, as it does when the driver lost
# the job. The library does not know of it, so a key picture after it can only be rcdl's request.
SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <string.h>
typedef struct { unsigned size, version; void *f[64]; } Api;   /* MppApi: decode x3, encode, encode_put_frame, encode_get_packet */
static int (*get)(void *, void **); static int count;
/* Python loads its modules with RTLD_LOCAL: the library is not in the global scope, only its handle finds it. */
static void *real(const char *name) {
    static void *lib; if (!lib) lib = dlopen("librockchip_mpp.so.1", RTLD_LAZY | RTLD_NOLOAD);
    return lib ? dlsym(lib, name) : 0;
}
static int lossy(void *ctx, void **pkt) {
    int r = get(ctx, pkt);
    if (!r && *pkt && ((unsigned long (*)(void *))real("mpp_packet_get_length"))(*pkt) && count++ == AT)
        ((void (*)(void *, unsigned long))real("mpp_packet_set_length"))(*pkt, 0);
    return r;
}
int mpp_create(void **ctx, Api **api) {
    static Api mine; int r = ((int (*)(void **, Api **))real("mpp_create"))(ctx, api);
    if (r) return r;
    memcpy(&mine, *api, (*api)->size < sizeof mine ? (*api)->size : sizeof mine); get = mine.f[GET]; mine.f[GET] = lossy; *api = &mine; return 0;
}
"""

LOSE = """
import sys, numpy as np, rcdl
e = rcdl.VideoEncoder(640, 480, codec=sys.argv[1]); out = ""
for i in range(14):
    assert e.feed(np.full((720, 640), 16 + i, np.uint8), 640, 480, "nv12", i * 1000)
    out += "-" if not e.receive(2000) else "K" if e.last_packet_was_keyframe else "p"
print(out)
"""


@pytest.mark.parametrize("codec", CODECS)
def test_the_frame_after_a_lost_picture_asks_for_a_key_picture(codec, stand_in):  # noqa: F811
    """With a stand-in for MPP, which makes no key picture by itself after the first."""
    p = stand_in(LOSE, codec, STAND_IN_LOSE="5")
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.split()[-1] == "Kpppp-Kppppppp"


@needs_vpu
@pytest.mark.parametrize("codec", CODECS)
def test_after_a_lost_picture_comes_a_key_picture(codec, tmp_path):
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("needs a C compiler")
    src, so = tmp_path / "lossy.c", tmp_path / "lossy.so"
    src.write_text(SHIM)
    subprocess.run([cc, "-shared", "-fPIC", "-w", "-DAT=5", "-DGET=5", "-o", str(so), str(src), "-ldl"], check=True)
    env = dict(os.environ, LD_PRELOAD=" ".join(filter(None, [str(so), os.environ.get("LD_PRELOAD", "").replace(":", " ")])))
    p = subprocess.run([sys.executable, "-c", LOSE, codec], capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    # (the refresh that is due anyway comes much later: a second K is the answer to the loss)
    assert p.stdout.split()[-1] == "Kpppp-Kppppppp"


FLUSH = """
import sys, numpy as np, rcdl
e = rcdl.VideoEncoder(640, 480, codec=sys.argv[1])
for i in range(7):
    assert e.feed(np.full((720, 640), 16 + i, np.uint8), 640, 480, "nv12", i * 1000)
n = 0
while e.flush():
    n += 1
print(n)
"""


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("lost", [0, 3, 6])
def test_flush_goes_on_behind_a_picture_without_data(codec, lost, stand_in):  # noqa: F811
    p = stand_in(FLUSH, codec, STAND_IN_LOSE=str(lost))
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.split()[-1] == "6"


@needs_vpu
@pytest.mark.parametrize("codec", CODECS)
def test_flush_goes_on_behind_a_lost_picture(codec, tmp_path):
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("needs a C compiler")
    src, so = tmp_path / "lossy.c", tmp_path / "lossy.so"
    src.write_text(SHIM)
    subprocess.run([cc, "-shared", "-fPIC", "-w", "-DAT=3", "-DGET=5", "-o", str(so), str(src), "-ldl"], check=True)
    env = dict(os.environ, LD_PRELOAD=" ".join(filter(None, [str(so), os.environ.get("LD_PRELOAD", "").replace(":", " ")])))
    p = subprocess.run([sys.executable, "-c", FLUSH, codec], capture_output=True, text=True, env=env, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    assert p.stdout.split()[-1] == "6"
