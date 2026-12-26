"""Tensors that share an NPU buffer, and what is written past them (src/npu/shared_buffers.h).

Compiles and runs ``tests/native/npu_shared_buffers_test.cc`` against the real header.
Runs anywhere with a C++17 compiler, board or host.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_every_part_keeps_its_values(tmp_path):
    exe = tmp_path / "npu_shared_buffers_test"
    cmd = ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "npu"),
           str(ROOT / "tests" / "native" / "npu_shared_buffers_test.cc"), "-o", str(exe)]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
