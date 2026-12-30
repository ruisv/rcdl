# SPDX-License-Identifier: Apache-2.0
"""The .rnpu file from one version of RCDL to the next: scripts/rnpu/mpack.py has the rule. No board needed but for the last."""
import glob
import os
import re
import struct
import subprocess
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))
from rnpu import mpack, version  # noqa: E402


def test_known_names_are_the_ones_the_runtime_reads():
    """One more in the runtime: decide whether files that carry it need format 5, then add it to KNOWN."""
    text = ""
    for f in glob.glob(os.path.join(REPO, "src", "npu", "*.cc")) + glob.glob(os.path.join(REPO, "src", "npu", "*.h")):
        with open(f, encoding="utf-8") as g:
            text += g.read()
    read = set(re.findall(r'(?:getInt|getFloat|getStr|has|num|list)\((?:[a-z]+, )?"([a-zA-Z_0-9]+)"', text))
    read |= set(re.findall(r'\["([a-zA-Z_0-9]+)"\]', text))
    assert len(read) > 100 and read == mpack.KNOWN


def test_a_name_without_a_rule_is_found():
    model = {"inputs": [], "outputs": [0], "tensors": [{"name": "x"}], "nodes": [{"op": "Relu", "in": [0]}], "compiler": "1"}
    assert mpack.unknown(model) == []
    model["nodes"][0]["brand_new"] = 1
    model["tensors"][0]["newer"] = 1
    model["newest"] = 1
    assert mpack.unknown(model) == ["brand_new", "newer", "newest"]


def _compile(tmp_path, name, **env):
    np, onnx = pytest.importorskip("numpy"), pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    h = onnx.helper
    w = onnx.numpy_helper.from_array(np.random.default_rng(0).normal(size=(8, 3, 3, 3)).astype(np.float32), "w")
    g = h.make_graph([h.make_node("Conv", ["x", "w"], ["c"], pads=[1, 1, 1, 1]), h.make_node("Relu", ["c"], ["y"])], "g",
                     [h.make_tensor_value_info("x", 1, [1, 3, 16, 16])], [h.make_tensor_value_info("y", 1, [1, 8, 16, 16])], [w])
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 17)], ir_version=9), str(tmp_path / "m.onnx"))
    out = tmp_path / name
    subprocess.run([sys.executable, "-m", "rnpu", str(tmp_path / "m.onnx"), str(out), "--precision", "fp16", "--plain-input",
                    "--input-type", "f32"], check=True, cwd=os.path.join(REPO, "scripts"), env={**os.environ, **env},
                   capture_output=True, timeout=300)
    return out.read_bytes()


def test_the_file_says_what_made_it(tmp_path):
    a, b = _compile(tmp_path, "a.rnpu"), _compile(tmp_path, "b.rnpu")
    m = mpack.loads(a)
    assert a == b and struct.unpack("<I", a[4:8])[0] == 3
    assert re.fullmatch(r"\d+\.\d+\.\d+", m["compiler"]) and m["compiler"] == version()


@pytest.mark.parametrize("number, says", [(99, "made by a newer compiler: update RCDL"), (2, "compile the model with scripts/rnpu")])
def test_a_file_of_another_format_is_refused_and_told_why(tmp_path, number, says):
    rcdl = pytest.importorskip("rcdl")
    path = tmp_path / "m.rnpu"
    path.write_bytes(b"RNPU" + struct.pack("<I", number) + mpack.dumps({})[8:])
    with pytest.raises(RuntimeError) as e:
        rcdl.Engine(str(path))
    if "format" not in str(e.value):
        pytest.skip("no NPU here: " + str(e.value)[:80])
    assert says in str(e.value)
