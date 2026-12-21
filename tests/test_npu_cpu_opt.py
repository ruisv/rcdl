"""Host- and board-runnable unit tests for src/npu/cpu_opt.h and src/npu/layout.h.

Compiles and runs ``tests/native/npu_cpu_opt_test.cc`` against the real C++ headers: the fused
RMSNorm / RmsScale / RmsNorm->NPU-fp16 kernels give the unfused steps' results bit for bit, and so
do the NEON binary vector ops, the tiled rowsHalfToFloat / rowsFloatToHalf and the tiled outer-axis
transpose. Built with the library's flags (-O3, GNU C++17). Runs anywhere with a C++17 compiler.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_native_npu_cpu_opt_unit(tmp_path):
    exe = tmp_path / "npu_cpu_opt_test"
    try:
        subprocess.run(
            ["c++", "-std=gnu++17", "-O3", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "npu"),
             str(ROOT / "tests" / "native" / "npu_cpu_opt_test.cc"), "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
