"""Host- and board-runnable unit tests for NEON/scalar CPU kernels (src/llm/cpu_kernels.h).

Compiles and runs ``tests/native/cpu_kernels_test.cc`` against ``src/llm/cpu_kernels.h``,
verifying that the NEON fast paths (on aarch64) give the portable scalar reference's results
bit for bit: fwht, rotate, rotateDown, rmsFactor / rmsnorm, addNormed and contiguous RoPE.
Built with the library's flags (-O3, GNU C++17), under which the engine's results were made.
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
            ["c++", "-std=gnu++17", "-O3", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "llm"),
             str(ROOT / "tests" / "native" / "cpu_kernels_test.cc"), "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
