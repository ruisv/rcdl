"""Host-runnable unit test of how a convolution's rows are cut into NPU tasks.

Compiles and runs ``tests/native/npu_tiling_test.cc`` against the real C++ header
``src/npu/tiling.h``. The convolutions themselves: ``test_rnpu_npu_nodes.py``, on the board."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_native_tiling_unit(tmp_path):
    exe = tmp_path / "npu_tiling_test"
    try:
        subprocess.run(
            ["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "npu"),
             str(ROOT / "tests" / "native" / "npu_tiling_test.cc"), "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout
