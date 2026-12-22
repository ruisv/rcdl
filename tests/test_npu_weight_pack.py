"""Host-runnable unit tests for parallel NEON weight packing (src/npu/weight_pack.h).

Compiles and runs ``tests/native/npu_weight_pack_test.cc`` against the real C++
header ``src/npu/weight_pack.h`` (verifying byte-for-byte parity with the scalar
reference across int8 unsigned/signed, fp16, odd/unaligned shapes, per-channel
zero points, K-split row strides, RK3576 regular-int8 layout, and multi-threading).
Runs anywhere with a C++17 compiler, board or host.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_native_weight_pack_unit(tmp_path):
    exe = tmp_path / "npu_weight_pack_test"
    try:
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pthread",
             "-I", str(ROOT / "src" / "npu"),
             str(ROOT / "tests" / "native" / "npu_weight_pack_test.cc"),
             "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
