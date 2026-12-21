"""Host- and board-runnable unit tests for src/npu/cpu_opt.h and src/npu/layout.h.

Compiles and runs ``tests/native/npu_cpu_opt_test.cc`` against the real C++ headers: the fused
RMSNorm / RmsScale / RmsNorm->NPU-fp16 kernels give the unfused steps' results bit for bit, and so
do the NEON binary vector ops, the tiled rowsHalfToFloat / rowsFloatToHalf and the tiled outer-axis
transpose. ``dyn_weights_test.cc`` does the same for src/npu/dyn_weights.h (run-time weights in
blocks) and ``npu_layout_test.cc`` for the conversions, the transpose and the matrix product. Built with the library's flags (-O3, GNU C++17). Runs anywhere with a C++17 compiler.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", ["npu_cpu_opt_test", "dyn_weights_test", "npu_layout_test"])
def test_native_npu_cpu_opt_unit(tmp_path, name):
    exe = tmp_path / name
    try:
        subprocess.run(
            ["c++", "-std=gnu++17", "-O3", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "npu"),
             str(ROOT / "tests" / "native" / f"{name}.cc"), "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
