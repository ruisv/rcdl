"""Host-runnable unit tests of two small decisions, compiled from the real C++ headers:

* ``src/backend/least_loaded.h``: which context of a pool is taken next;
* ``src/preproc/heap_probe.h``: a dma-heap is measured once, not in front of every RGA job."""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name,include", [("least_loaded_test", "backend"), ("heap_probe_test", "preproc")])
def test_native_unit(tmp_path, name, include):
    exe = tmp_path / name
    try:
        subprocess.run(["c++", "-std=c++17", "-O2", "-Wall", "-Wextra", "-pthread", "-I", str(ROOT / "src" / include),
                        "-I", str(ROOT / "include"), str(ROOT / "tests" / "native" / f"{name}.cc"), "-o", str(exe)],
                       check=True, capture_output=True, text=True)
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    p = subprocess.run([str(exe)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stdout
