"""What the first bytes of a stream say about who can decode it: the C++ unit test native/software_case_test.cc.

Runs anywhere with a C++17 compiler.
"""

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_native_software_case(tmp_path):
    exe = tmp_path / "software_case_test"
    try:
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-I", str(ROOT / "include"),
                        str(ROOT / "tests" / "native" / "software_case_test.cc"), "-o", str(exe)],
                       check=True, capture_output=True, text=True)
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe)], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr
