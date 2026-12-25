"""The CPU operators' thread pool: contexts that begin their first run at once.

``tests/native/npu_pool_test.cc`` tests the pool alone, on any Linux machine of the library's architecture; the
other test runs a real ``.rnpu`` model, on the board.
"""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import pytest

import board_models as bm

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not sys.platform.startswith("linux") or platform.machine() != "aarch64",
                    reason="the runtime builds on aarch64 Linux only")
def test_contexts_that_begin_together_start_the_pool_once(tmp_path):
    exe = tmp_path / "npu_pool_test"
    npu = ROOT / "src" / "npu"
    try:  # (no -march, as the library is built: RK3576's cores are ARMv8.0 and stop at newer instructions)
        subprocess.run(
            ["c++", "-std=gnu++17", "-O2", "-I", str(ROOT / "include"), "-I", str(npu),
             "-I", str(ROOT / "src"), str(ROOT / "tests" / "native" / "npu_pool_test.cc"), str(npu / "cpu_ops.cc"),
             str(npu / "cpu_check.cc"), str(npu / "cpu_index.cc"), "-lpthread", "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


_TOGETHER = """
import hashlib, os, signal, sys, threading
import numpy as np, rcdl  # (before the fork: every child is a process that has run nothing yet)
model, rounds = sys.argv[1], int(sys.argv[2])
cores = [rcdl.NpuCore.CORE_0, rcdl.NpuCore.CORE_1, rcdl.NpuCore.CORE_2][:rcdl.npu_core_count()]
def child(n, out):
    engines = [rcdl.Engine(model, core=cores[k % len(cores)]) for k in range(n)]
    x = np.random.default_rng(1).integers(0, 255, engines[0].input_shape(0)).astype(engines[0].input_dtype(0))
    for e in engines: e.set_input(0, x)
    line, bad = threading.Barrier(n), []
    def first(e):
        line.wait()
        try: e.run()
        except Exception as ex: bad.append(repr(ex))
    threads = [threading.Thread(target=first, args=(e,)) for e in engines]
    for t in threads: t.start()
    for t in threads: t.join()
    sums = {hashlib.md5(b"".join(e.output_raw(i) for i in range(e.num_outputs))).hexdigest() for e in engines}
    os.write(out, (" ".join(bad or sums)).encode())
seen, wrong = set(), []
for r in range(rounds):
    back, out = os.pipe()
    pid = os.fork()
    if pid == 0:
        signal.alarm(30)  # (a round that hangs counts as wrong)
        try: child(2 + r % 2, out)
        except BaseException as ex: os.write(out, repr(ex).encode()); os._exit(1)
        os._exit(0)
    os.close(out)
    said = b""
    while part := os.read(back, 4096): said += part
    os.close(back)
    status = os.waitpid(pid, 0)[1]
    if status: wrong.append((r, status, said[:200]))
    else: seen.add(said)
print(rounds, "processes,", len(wrong), "failed", wrong[:5], "results", seen)
sys.exit(bool(wrong) or len(seen) != 1 or b" " in min(seen))
"""


def test_contexts_of_a_model_make_their_first_runs_together():
    """100 new processes: two or three contexts of an .rnpu model with CPU operators, their first runs released
    at once. None crashes or hangs, and every result is the same. (Without the lock one process in 300
    crashed on an RK3588S, so a pass here says little about it: the test above is the sure one.)"""
    pytest.importorskip("rcdl")
    import rcdl
    model = bm.require_model(f"yolov8n_{'rk3576' if rcdl.npu_core_count() == 2 else 'rk3588'}.rnpu")
    p = subprocess.run([sys.executable, "-c", _TOGETHER, model, "100"], capture_output=True, text=True, timeout=600)
    print("\n" + p.stdout)
    assert p.returncode == 0, p.stdout + p.stderr
