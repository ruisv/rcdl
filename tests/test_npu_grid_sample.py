"""GridSample on the CPU (``src/npu/cpu_ops.cc``): its results against the reference formula, to
rounding (``tests/native/npu_grid_sample_test.cc``).

Runs on an aarch64 Linux machine (the CPU operators use the ARM ``__fp16`` type); no NPU needed.
"""
from __future__ import annotations

import platform
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not sys.platform.startswith("linux") or platform.machine() != "aarch64",
                    reason="the runtime's CPU operators build on aarch64 Linux only")
def test_grid_sample_matches_its_reference(tmp_path):
    exe = tmp_path / "npu_grid_sample_test"
    npu = ROOT / "src" / "npu"
    try:
        subprocess.run(
            ["c++", "-std=gnu++17", "-O2", "-I", str(ROOT / "include"), "-I", str(npu),
             "-I", str(ROOT / "src"), str(ROOT / "tests" / "native" / "npu_grid_sample_test.cc"),
             str(npu / "cpu_ops.cc"), str(npu / "cpu_check.cc"), str(npu / "cpu_index.cc"),
             "-lpthread", "-o", str(exe)],
            check=True, capture_output=True, text=True,
        )
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
