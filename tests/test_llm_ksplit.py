"""Host-runnable unit tests for the mlp.down split along K (src/llm/ksplit.h).

Compiles and runs ``tests/native/ksplit_test.cc`` against the real C++ header
``src/llm/ksplit.h`` (verifying K-split slice planning edge cases and w8
NPU-layout partial-sum accumulation for M=1 and M=64). Runs anywhere with a
C++17 compiler, board or host.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_native_ksplit_unit(tmp_path):
    exe = tmp_path / "ksplit_test"
    try:
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "llm"),
             str(ROOT / "tests" / "native" / "ksplit_test.cc"), "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
