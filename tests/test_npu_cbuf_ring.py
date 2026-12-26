"""The weights of a task in the NPU's convolution buffer (src/npu/cbuf_ring.h), RK3588 and RK3576.

Compiles and runs ``tests/native/npu_cbuf_ring_test.cc`` against the real header.
Runs anywhere with a C++17 compiler, board or host.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_no_task_overfills_the_convolution_buffer(tmp_path):
    exe = tmp_path / "npu_cbuf_ring_test"
    cmd = ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "npu"),
           str(ROOT / "tests" / "native" / "npu_cbuf_ring_test.cc"), "-o", str(exe)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
