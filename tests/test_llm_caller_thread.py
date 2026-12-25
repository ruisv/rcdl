"""An LLM call that fails leaves the calling thread as it was: on the CPUs it had.

feed(), decode_batch(), token_logits(), spec_step() and serve_front() do their share of the CPU work on one big
core. The errors come from a small library loaded in front: the NPU driver refuses a job (nothing reaches the NPU),
one allocation fails, or no connection can be accepted. Needs a C compiler and the model of test_llm_board_py.py; skips without them.
"""
import os
import shutil
import subprocess
import sys

import pytest

MODEL = os.environ.get("RCDL_LLM_MODEL") or os.path.join(
    os.environ.get("RCDL_MODELS", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")),
    "qwen3.5-0.8b-w8")

SHIM = r"""
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stddef.h>
static volatile int jobs;
static volatile size_t bytes;
static volatile int refused;
void fail_jobs(int on) { jobs = on; }
void fail_bytes(size_t n) { bytes = n; }
int failures(void) { return refused; }
int ioctl(int fd, unsigned long req, ...) {
  static int (*real)(int, unsigned long, void*);
  va_list a; va_start(a, req); void* arg = va_arg(a, void*); va_end(a);
  if (jobs && ((req >> 8) & 0xff) == 'd' && (req & 0xff) == 0x41) { __sync_fetch_and_add(&refused, 1); errno = EIO; return -1; }
  if (!real) real = (int (*)(int, unsigned long, void*))dlsym(RTLD_NEXT, "ioctl");
  return real(fd, req, arg);
}
static volatile int no_accept;
void fail_accept(int on) { no_accept = on; }
int accept4(int fd, void* addr, void* len, int flags) {
  static int (*real)(int, void*, void*, int);
  if (no_accept) { __sync_fetch_and_add(&refused, 1); errno = ENFILE; return -1; }
  if (!real) real = (int (*)(int, void*, void*, int))dlsym(RTLD_NEXT, "accept4");
  return real(fd, addr, len, flags);
}
extern void* __libc_malloc(size_t);
void* malloc(size_t n) {
  if (bytes && n == bytes) { bytes = 0; __sync_fetch_and_add(&refused, 1); errno = ENOMEM; return 0; }
  return __libc_malloc(n);
}
"""

CHILD = r"""
import ctypes, os, socket, sys
import numpy as np
import rcdl.llm
native = rcdl.llm._native()
shim = ctypes.CDLL(None)
shim.fail_bytes.argtypes = [ctypes.c_size_t]
cpus = lambda t=0: sorted(os.sched_getaffinity(t))
threads = lambda: {int(t): cpus(int(t)) for t in os.listdir("/proc/self/task")}
first = cpus()
assert len(first) == os.cpu_count(), first
load = lambda **k: native.LlmModel.load(sys.argv[1], max_context=1024, **k)
bad = []
with socket.socket() as s:
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]

def fails(name, call, arm, disarm):
    call()  # works, and has started what it starts
    if cpus() != first: bad.append((name, "after success", cpus()))
    n = shim.failures()
    arm()
    try:
        call()
        raise SystemExit(f"{name}: no error")
    except (RuntimeError, MemoryError) as e:
        print(name, type(e).__name__, str(e)[:90])
    finally:
        disarm()
    assert shim.failures() > n, name
    if cpus() != first: bad.append((name, "after the error", cpus()))
    os.sched_setaffinity(0, first)

jobs = (lambda: shim.fail_jobs(1), lambda: shim.fail_jobs(0))
ids = list(range(100, 130))
params = native.LlmSamplingParams()
params.temperature = 0.0
greedy = native.LlmSampler(params)
m = load(sequences=4)
fails("feed, one token", lambda: (m.reset(), m.feed([11])), *jobs)
fails("feed, several blocks", lambda: (m.reset(), m.feed(ids * 10)), *jobs)
def batch():
    for i in range(4):
        m.use(i); m.reset()
    m.decode_batch([11, 12, 13, 14], [0, 1, 2, 3])
fails("decode_batch", batch, *jobs)
hidden, tokens = np.ones((32, m.hidden), np.float32), np.arange(1000, 1256, dtype=np.int32)
threads_used = 4
size = threads_used * m.hidden * 4
fails("token_logits", lambda: m.token_logits(hidden, tokens), lambda: shim.fail_bytes(size), lambda: shim.fail_bytes(0))
del m
m = load()
if m.speculative:
    def spec():
        m.reset(); m.feed(ids)
        return m.spec_step(11, greedy)
    def armed():
        m.reset(); m.feed(ids)
        shim.fail_jobs(1)
        return m.spec_step(11, greedy)
    spec()
    if cpus() != first: bad.append(("spec_step", "after success", cpus()))
    try:
        armed()
        raise SystemExit("spec_step: no error")
    except RuntimeError as e:
        print("spec_step", str(e)[:90])
    finally:
        shim.fail_jobs(0)
    if cpus() != first: bad.append(("spec_step", "after the error", cpus()))
    os.sched_setaffinity(0, first)
    assert len(spec()) in (1, 2)  # and the model still works
del m
m = load(front_layers=2)
shim.fail_accept(1)
for turn in ("", ", again on the same port"):  # (serve_front() returns by an error only)
    n = shim.failures()
    try:
        m.serve_front("127.0.0.1", port)
        raise SystemExit("serve_front: no error")
    except RuntimeError as e:
        print("serve_front" + turn, str(e)[:90])
        if shim.failures() == n: bad.append(("serve_front" + turn, "another error", str(e)))
    if cpus() != first: bad.append(("serve_front" + turn, "after the error", cpus()))
    os.sched_setaffinity(0, first)
shim.fail_accept(0)
# A thread started inside such a call inherits its one CPU: none may stay behind with it. (The workers sit on the
# CPUs next to it, by their own choice.)
caller = max(first) - 3
print("threads", sorted(threads().values()))
bad += [("a thread left behind", t, c) for t, c in threads().items() if c == [caller]]
print("BAD", bad)
"""


def test_an_error_leaves_the_calling_thread_its_cpus(tmp_path):
    if not os.path.isfile(os.path.join(MODEL, "model.json")):
        pytest.skip("no converted language model: set RCDL_LLM_MODEL to its directory")
    if (os.cpu_count() or 1) < 8:
        pytest.skip("the engine does not pin threads on this chip")
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None:
        pytest.skip("no C compiler")
    c, so = tmp_path / "shim.c", tmp_path / "shim.so"
    c.write_text(SHIM)
    subprocess.run([cc, "-shared", "-fPIC", "-O1", "-o", str(so), str(c), "-ldl"], check=True)
    r = subprocess.run([sys.executable, "-c", CHILD, MODEL], capture_output=True, text=True, timeout=300,
                       env=dict(os.environ, LD_PRELOAD=str(so)))
    print(r.stdout)
    assert r.returncode == 0, r.stdout[-1500:] + r.stderr[-2000:]
    assert "BAD []" in r.stdout, r.stdout[-1500:]
