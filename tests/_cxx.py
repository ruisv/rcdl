"""Builds a C++ test driver. No compiler on the machine skips the test; code that does not
compile fails it."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def build(out: Path, sources, *flags) -> Path:
    """`sources` from the repository's root, `flags` after them (libraries, -D...)."""
    cxx = shutil.which("c++") or shutil.which("g++")
    if not cxx:
        pytest.skip("no C++ compiler")
    r = subprocess.run([cxx, "-std=c++17", "-O2", "-I", str(ROOT / "include"), "-I", str(ROOT / "src" / "llm"),
                        *(str(ROOT / s) for s in sources), *flags, "-o", str(out)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-4000:]
    return out
