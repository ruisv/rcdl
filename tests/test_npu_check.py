"""Damaged model files: the checks of the CPU operators and of the file's tree (``tests/native/npu_check_test.cc``).

Runs on any Linux machine of the library's architecture; no NPU needed.
"""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not sys.platform.startswith("linux") or platform.machine() != "aarch64",
                    reason="the runtime builds on aarch64 Linux only")
def test_faulty_operators_are_refused_when_the_model_loads(tmp_path):
    exe = tmp_path / "npu_check_test"
    npu = ROOT / "src" / "npu"
    try:  # (no -march, as the library is built: RK3576's cores are ARMv8.0 and stop at newer instructions)
        subprocess.run(
            ["c++", "-std=gnu++17", "-O2", "-I", str(ROOT / "include"), "-I", str(npu),
             "-I", str(ROOT / "src"), str(ROOT / "tests" / "native" / "npu_check_test.cc"), str(npu / "cpu_ops.cc"),
             str(npu / "cpu_check.cc"), str(npu / "cpu_index.cc"), "-lpthread", "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
