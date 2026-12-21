"""Host- and board-runnable unit tests for NEON/scalar CPU kernels (src/llm/cpu_kernels.h).

Compiles and runs ``tests/native/cpu_kernels_test.cc`` against ``src/llm/cpu_kernels.h``,
verifying bit-exact or <1e-5 parity between NEON fast paths (on aarch64) and portable
scalar reference implementations for fwht, rotate, rotateDown, rmsFactor/rmsnorm,
addNormed, and contiguous RoPE.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_native_cpu_kernels_unit(tmp_path):
    exe = tmp_path / "cpu_kernels_test"
    try:
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "llm"),
             str(ROOT / "tests" / "native" / "cpu_kernels_test.cc"), "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
