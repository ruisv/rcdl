"""Loading a model leaves the calling thread's nice value alone.

Rockchip's runtime raises the thread that loads or duplicates an .rknn to nice -19 and leaves it there, also when
the call fails; every thread and program started from it afterwards inherits that. Runs in a child process, so
that a failure does not change the test run itself.
"""

import json
import os
import subprocess
import sys

import pytest

_CHILD = r"""
import json, os, subprocess, sys
import rcdl
model, broken, start = sys.argv[1], sys.argv[2], int(sys.argv[3])
nice = lambda: os.getpriority(os.PRIO_PROCESS, 0)
os.setpriority(os.PRIO_PROCESS, 0, start)
seen = {}
e = rcdl.Engine(model); seen["load"] = nice()
# Each step is judged alone: go back to the start value first.
def again(): os.setpriority(os.PRIO_PROCESS, 0, start)
again(); d = e.dup(rcdl.NpuCore.CORE_1); seen["dup"] = nice()
again()
try:
    rcdl.Engine(broken); seen["broken file"] = "was loaded"
except Exception:
    seen["broken file"] = nice()
again(); del d, e; seen["close"] = nice()
again(); e = rcdl.Engine(model)
seen["child"] = int(subprocess.check_output([sys.executable, "-c", "import os; print(os.getpriority(os.PRIO_PROCESS, 0))"]))
print("SEEN " + json.dumps(seen))
"""


@pytest.mark.parametrize("above", [0, 5])
def test_loading_a_model_keeps_the_callers_nice_value(rcdl_mod, model_path, tmp_path, above):
    start = os.getpriority(os.PRIO_PROCESS, 0) + above  # (upwards only: that needs no privilege)
    broken = tmp_path / ("broken" + os.path.splitext(model_path)[1])
    broken.write_bytes(b"RKNN" + bytes(12))
    r = subprocess.run([sys.executable, "-c", _CHILD, model_path, str(broken), str(start)],
                       capture_output=True, text=True, timeout=120)
    lines = [x for x in r.stdout.splitlines() if x.startswith("SEEN ")]
    assert r.returncode == 0 and lines, r.stderr[-2000:]
    seen = json.loads(lines[0][5:])
    assert seen == dict.fromkeys(seen, start)
