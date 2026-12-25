"""What Engine.dup() asks of librknnrt: in which order contexts go, and that no context is copied while it runs.

    PYTHONPATH=build:python pytest -s tests/test_engine_dup_contexts.py --model models/resnet18_rk3588.rknn

Two of the tests put a small library between RCDL and librknnrt that writes down the calls.
"""

import os
import shutil
import subprocess
import sys
import threading
import time

import numpy as np
import pytest

_BETWEEN = r"""
#include <dlfcn.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>
typedef uint64_t ctx_t;
static void* real(const char* name) { return dlsym(dlopen(REAL, RTLD_NOW), name); }
#define SAY(...) (printf(__VA_ARGS__), fflush(stdout))

static pthread_mutex_t m = PTHREAD_MUTEX_INITIALIZER;
static struct { ctx_t ctx; const char* what; } busy[64];
static int runs, copies;

static int enter(ctx_t c, const char* what) {
  int at = -1;
  pthread_mutex_lock(&m);
  for (int i = 0; i < 64; ++i) {
    if (busy[i].what && busy[i].ctx == c) SAY("OVERLAP %s %s\n", busy[i].what, what);
    if (!busy[i].what && at < 0) at = i;
  }
  busy[at].ctx = c;
  busy[at].what = what;
  pthread_mutex_unlock(&m);
  return at;
}
static void leave(int at) {
  pthread_mutex_lock(&m);
  busy[at].what = 0;
  pthread_mutex_unlock(&m);
}
static int play(void) { return getenv("RCDL_TEST_NO_RUN") != 0; }

/* With RCDL_TEST_NO_RUN nothing reaches the NPU: a run only takes time. Every 7th run and every 5th copy fail. */
int rknn_run(ctx_t c, void* extend) {
  if (!play()) return ((int (*)(ctx_t, void*))real("rknn_run"))(c, extend);
  int at = enter(c, "run");
  usleep(3000);
  leave(at);
  return __sync_add_and_fetch(&runs, 1) % 7 == 0 ? -1 : 0;
}
int rknn_dup_context(ctx_t* in, ctx_t* out) {
  int at = enter(*in, "copy");
  if (play()) usleep(3000);
  int r = play() && __sync_add_and_fetch(&copies, 1) % 5 == 0
              ? -1 : ((int (*)(ctx_t*, ctx_t*))real("rknn_dup_context"))(in, out);
  leave(at);
  if (r == 0) SAY("COPY %llx %llx\n", (unsigned long long)*in, (unsigned long long)*out);
  return r;
}
/* `extend` begins with the context whose weights are shared (the RK3576's way to copy). */
int rknn_init(ctx_t* out, void* model, uint32_t size, uint32_t flag, ctx_t* extend) {
  int (*f)(ctx_t*, void*, uint32_t, uint32_t, ctx_t*) =
      (int (*)(ctx_t*, void*, uint32_t, uint32_t, ctx_t*))real("rknn_init");
  if (!extend) return f(out, model, size, flag, extend);
  int at = enter(*extend, "copy");
  if (play()) usleep(3000);
  int r = play() && __sync_add_and_fetch(&copies, 1) % 5 == 0 ? -1 : f(out, model, size, flag, extend);
  leave(at);
  if (r == 0) SAY("COPY %llx %llx\n", (unsigned long long)*extend, (unsigned long long)*out);
  return r;
}
int rknn_destroy_mem(ctx_t c, void* mem) {
  int at = enter(c, "free");
  if (play()) usleep(1000);
  int r = ((int (*)(ctx_t, void*))real("rknn_destroy_mem"))(c, mem);
  leave(at);
  return r;
}
int rknn_set_io_mem(ctx_t c, void* mem, void* attr) {
  int at = enter(c, "bind");
  if (play()) usleep(1000);
  int r = ((int (*)(ctx_t, void*, void*))real("rknn_set_io_mem"))(c, mem, attr);
  leave(at);
  return r;
}
int rknn_destroy(ctx_t c) {
  SAY("DESTROY %llx\n", (unsigned long long)c);
  return ((int (*)(ctx_t))real("rknn_destroy"))(c);
}
"""


def _with_calls_written_down(rcdl, model_path, tmp_path, child, *args, **env):
    """Runs `child` with the library above in librknnrt's place; the lines it and the library wrote, as words."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if cc is None or rcdl.Engine(model_path).sdk_version() == "rcdl open npu":
        pytest.skip("needs a C compiler and an .rknn")
    lib = os.environ.get("RCDL_RKNNRT") or "librknnrt.so"
    c, so = tmp_path / "between.c", tmp_path / "between.so"
    c.write_text(_BETWEEN)
    subprocess.run([cc, "-shared", "-fPIC", f'-DREAL="{lib}"', "-o", str(so), str(c), "-Wl,--no-as-needed",
                    *([lib] if os.sep in lib else ["-lrknnrt"]), "-ldl", "-lpthread"], check=True)
    r = subprocess.run([sys.executable, "-c", child, model_path, *map(str, args)], capture_output=True, text=True,
                       timeout=300, env=dict(os.environ, RCDL_RKNNRT=str(so), **env))
    lines = [s.split() for s in r.stdout.splitlines() if s.strip()]
    done = [s for s in lines if s[0] == "DONE"]
    assert r.returncode == 0 and len(done) == 1, r.stdout[-800:] + r.stderr[-800:]
    print(*done[0])
    return lines


_CHAIN = """
import resource, sys, time
import numpy as np, rcdl
e = rcdl.Engine(sys.argv[1])
x = [np.full(e.input_shape(i), 7, dtype=e.input_dtype(i)) for i in range(e.num_inputs)]
want, t = e.infer(x), time.time()
for _ in range(int(sys.argv[2])):
    e = e.dup()  # (each copy from the copy before, which is let go)
assert all((a == b).all() for a, b in zip(e.infer(x), want))
made = time.time() - t
del e
print("DONE made in %.1f s, destroyed in %.1f s, at most %d MB" % (made, time.time() - t - made,
      resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024), flush=True)
"""


def test_a_copy_is_destroyed_before_what_it_was_copied_from(rcdl_mod, model_path, tmp_path):
    n = int(os.environ.get("RCDL_TEST_CHAIN", "6"))
    lines = _with_calls_written_down(rcdl_mod, model_path, tmp_path, _CHAIN, n)
    source, copies, gone = {}, 0, 0  # (the living copies: librknnrt may use a number again)
    for s in lines:
        if s[0] == "COPY":
            source[s[2]] = s[1]
            copies += 1
        elif s[0] == "DESTROY":
            assert s[1] not in source.values(), "a context goes while a copy of it lives"
            source.pop(s[1], None)
            gone += 1
    assert (copies, gone, source) == (n, n + 1, {})


_MEANWHILE = """
import sys, threading, time
import numpy as np, rcdl
e = rcdl.Engine(sys.argv[1])
x = [np.zeros(e.input_shape(i), dtype=e.input_dtype(i)) for i in range(e.num_inputs)]
d = e.dup()
stop, ran, failed = threading.Event(), [0, 0], [0, 0]
def loop(k, engine):
    while not stop.is_set():
        try:
            engine.infer(x)
            ran[k] += 1
        except Exception:
            failed[k] += 1
threads = [threading.Thread(target=loop, args=a) for a in ((0, e), (1, d))]
for t in threads: t.start()
kept, refused = [], 0
for k in range(24):
    try:
        kept.append((e, d)[k % 2].dup())
    except Exception:
        refused += 1
    time.sleep(0.002)
time.sleep(0.05)
stop.set()
for t in threads: t.join()

# An Engine goes, and another one changes its input buffer, while a copy is made.
def swap():
    while not stop.is_set(): e.swap_input(0)  # (the first of d, which is copied below)
stop.clear()
swapper = threading.Thread(target=swap)
swapper.start()
for k in range(6):
    first = rcdl.Engine(sys.argv[1])
    try:
        copy = first.dup()
    except Exception:
        continue
    def more():
        for of in (copy, d, copy, d):
            try: kept.append(of.dup())
            except Exception: pass
    t = threading.Thread(target=more)
    t.start()
    time.sleep(0.002 * k)
    del first
    t.join()
stop.set()
swapper.join()
assert min(ran) > 5 and sum(failed) > 0 and refused > 0 and len(kept) > 10, (ran, failed, refused, len(kept))
print("DONE", ran, "runs,", sum(failed), "failed;", len(kept), "copies,", refused, "failed", flush=True)
"""


def test_no_context_is_copied_while_it_runs(rcdl_mod, model_path, tmp_path):
    """Also after a run or a copy that failed. (Nothing is run on the NPU.)"""
    lines = _with_calls_written_down(rcdl_mod, model_path, tmp_path, _MEANWHILE, RCDL_TEST_NO_RUN="1")
    overlaps = [s for s in lines if s[0] == "OVERLAP"]
    assert not overlaps, f"{len(overlaps)} times, first {overlaps[0]}"


def test_copies_made_during_inference(rcdl_mod, model_path):
    """Two Engines run while copies are made of both; every output is right, of the copies too."""
    rcdl = rcdl_mod
    e = rcdl.Engine(model_path, rcdl.NpuCore.CORE_0)
    rng = np.random.default_rng(0)
    xs = [[rng.integers(0, 255, size=e.input_shape(i), dtype=np.uint8) if e.input_dtype(i) == np.uint8
           else rng.standard_normal(e.input_shape(i)).astype(e.input_dtype(i)) for i in range(e.num_inputs)]
          for _ in range(4)]
    want = [e.infer(x) for x in xs]
    d = e.dup(rcdl.NpuCore.CORE_1)
    stop, ran, wrong = threading.Event(), [0, 0], []

    def right(engine, n):
        return all(np.array_equal(u, v) for u, v in zip(want[n % 4], engine.infer(xs[n % 4])))

    def loop(k, engine):
        try:
            while not stop.is_set() and not wrong:
                if not right(engine, ran[k]):
                    wrong.append((k, ran[k]))
                ran[k] += 1
        except Exception as error:  # noqa: BLE001 (reported by the test)
            wrong.append((k, ran[k], repr(error)))

    threads = [threading.Thread(target=loop, args=a) for a in ((0, e), (1, d))]
    for t in threads:
        t.start()
    kept = []  # (destroyed when nothing runs any more)
    try:
        for k in range(int(os.environ.get("RCDL_TEST_COPIES", "20"))):
            if wrong:
                break
            kept.append((e, d)[k % 2].dup())
            if not right(kept[-1], k):
                wrong.append(("copy", k))
    finally:
        stop.set()
        for t in threads:
            t.join()
    print(f"\n{ran} runs, {len(kept)} copies")
    assert not wrong, wrong[:5]
    assert min(ran) > 0


def test_the_first_engine_goes_during_copies_and_inference(rcdl_mod, model_path):
    """The first Engine is destroyed while a copy of it is copied and another copy runs."""
    rcdl = rcdl_mod
    for k in range(int(os.environ.get("RCDL_TEST_COPIES", "20")) // 2):
        first = rcdl.Engine(model_path)
        x = [np.full(first.input_shape(i), 7, dtype=first.input_dtype(i)) for i in range(first.num_inputs)]
        want = first.infer(x)
        a, b, copies, errors = first.dup(), first.dup(), [], []

        def run(b=b, x=x, want=want, errors=errors):
            for _ in range(8):
                if not all(np.array_equal(u, v) for u, v in zip(want, b.infer(x))):
                    errors.append("a copy that ran meanwhile is wrong")

        def copy(a=a, copies=copies):
            for _ in range(3):
                copies.append(a.dup())

        def kept(f, errors=errors):
            try:
                f()
            except Exception as error:  # noqa: BLE001 (reported by the test)
                errors.append(repr(error))

        threads = [threading.Thread(target=kept, args=(f,)) for f in (run, copy)]
        for t in threads:
            t.start()
        time.sleep(0.002 * (k % 8))
        del first
        for t in threads:
            t.join()
        assert not errors and len(copies) == 3, (k, errors[:3])
        for engine in (a, b, *copies):
            assert all(np.array_equal(u, v) for u, v in zip(want, engine.infer(x))), k
