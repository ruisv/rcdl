# SPDX-License-Identifier: Apache-2.0
"""A convolution whose addend is bound to another buffer after its commands were made (src/npu/conv.cc). No NPU needed:
``tests/native/npu_addend_rebind_test.cc`` compares the commands before and after, for both chips."""
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_only_the_addends_address_moves(tmp_path):
    cxx = shutil.which("c++")
    if sys.platform != "linux" or not cxx:
        pytest.skip("requires Linux and a C++17 compiler")
    exe = tmp_path / "rebind"
    units = ["conv", "const_pool", "pool", "program", "eltwise"]
    p = subprocess.run([cxx, "-std=c++17", "-O1", "-pthread", "-Iinclude", "-Isrc/npu", "tests/native/npu_addend_rebind_test.cc",
                        *[f"src/npu/{u}.cc" for u in units], "-o", str(exe)], cwd=ROOT, capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout + p.stderr[-500:]
