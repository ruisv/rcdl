"""int4 convolutions (``Conv2dDesc::int4``, RK3588) against the exact integer sum: every
remainder of the output channels, below and past 32 input channels.

Needs a board: it runs ``build/npu_linear_probe``, which compares each output itself.
"""
from __future__ import annotations

import os
import platform
import re
import subprocess
from pathlib import Path

import pytest

PROBE = Path(os.environ.get("RCDL_NPU_LINEAR_PROBE", Path(__file__).resolve().parents[1] / "build" / "npu_linear_probe"))


def _rk3576() -> bool:
    try:
        return b"rk3576" in Path("/proc/device-tree/compatible").read_bytes()
    except OSError:
        return False


@pytest.mark.skipif(not (PROBE.exists() and platform.machine() == "aarch64"), reason="no build/npu_linear_probe on the board")
@pytest.mark.skipif(_rk3576(), reason="int4 convolutions are for the RK3588")
@pytest.mark.parametrize("core", [0, 3])
@pytest.mark.parametrize("in_c", [16, 32, 33, 48, 64, 100, 512])
def test_int4_sums_are_exact_for_every_number_of_outputs(in_c, core):
    """1 or 2 channels past a multiple of 4 gave wrong sums with more than 32 input channels."""
    outs = [*range(1, 19), 31, 32, 33, 34, 35, 62, 63, 64, 65, 66, 67, 68, 129, 130, 1026]
    cases = [f"q:{in_c}:{n}:{m}" for n in outs for m in (1, 5)]
    r = subprocess.run([str(PROBE), "--core", str(core), *cases], capture_output=True, text=True, timeout=300)
    failed = [line for line in r.stdout.splitlines() if "FAIL" in line or "ERROR" in line]
    assert not failed, "\n".join(failed)
    assert re.search(rf"\b{len(cases)}/{len(cases)} passed", r.stdout), r.stdout[-500:] + r.stderr[-500:]
