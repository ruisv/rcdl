"""Host- and board-runnable unit tests for src/npu/cpu_opt.h and src/npu/layout.h.

Compiles and runs ``tests/native/npu_cpu_opt_test.cc`` against the real C++ headers
(verifying NEON fast paths vs scalar reference for fused RMSNorm / RmsScale /
RmsNorm->NPU-fp16, NEON binary vector ops, tiled rowsHalfToFloat/rowsFloatToHalf,
and tiled outer-axis transpose). Runs anywhere with a C++17 compiler.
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
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "npu"),
             str(ROOT / "tests" / "native" / "npu_cpu_opt_test.cc"), "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
