# SPDX-License-Identifier: Apache-2.0
"""A model file that lists the chips it was compiled for ("chips", none so far) is refused on another."""
import os
import subprocess

import numpy as np
import pytest

from test_rnpu_broadcast import F, RUN, Net, compiler, onnx
from rnpu import mpack


@pytest.mark.parametrize("chips,loads", [(None, True), (["rk3588", "rk3576"], True), (["rk9999"], False)])
def test_the_list_of_chips(tmp_path, chips, loads):
    if not os.path.exists(RUN):
        pytest.skip("no build/npu_run")
    net = Net((1, 16, 8, 8), 1)
    net.out.append((net.add("Relu", ["x"]), None))
    net.what.append("")
    onnx.save(net.model(17), str(tmp_path / "m.onnx"))
    compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "cpu", "--plain-input", "--input-type", "f32"])
    m = mpack.loads((tmp_path / "m.rnpu").read_bytes())
    if chips:
        m["chips"] = chips
    (tmp_path / "m.rnpu").write_bytes(mpack.dumps(m))
    np.save(tmp_path / "x.npy", np.ones((1, 16, 8, 8), F))
    p = subprocess.run([RUN, str(tmp_path / "m.rnpu"), str(tmp_path / "x.npy")], capture_output=True, text=True, timeout=120)
    assert (p.returncode == 0) == loads, p.stderr
    assert loads or "compiled for rk9999, and this chip is an RK35" in p.stderr
