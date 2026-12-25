# SPDX-License-Identifier: Apache-2.0
"""The compiler's PSA rewrite (scripts/rnpu/ir.py psa_attention): the same
values as the model's own graph, and a form the planner matches."""
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from onnx import TensorProto, helper, numpy_helper, save  # noqa: E402
from rnpu import ir  # noqa: E402


def _psa(tmp_path, heads, d, dv, H, W, scale=True, pe=True, opset=13):
    """Conv (qkv) -> Reshape -> Split -> attention -> Reshape, with V's
    positional convolution, as YOLO11 exports it."""
    rng = np.random.default_rng(heads * 100 + H)
    C, N, step = 32, H * W, 2 * d + dv
    c = lambda nm, a: numpy_helper.from_array(np.asarray(a), nm)
    init = [c("w", rng.standard_normal((heads * step, C, 1, 1)).astype(np.float32) * 0.2),
            c("b", rng.standard_normal(heads * step).astype(np.float32)), c("scale", np.float32(d ** -0.5)),
            c("wp", rng.standard_normal((heads * dv, 1, 3, 3)).astype(np.float32) * 0.1),
            c("s1", np.array([1, heads, step, N], np.int64)), c("s2", np.array([1, heads * dv, H, W], np.int64)),
            c("sizes", np.array([d, d, dv], np.int64))]
    n = helper.make_node
    nodes = [n("Conv", ["x", "w", "b"], ["qkv"], kernel_shape=[1, 1]), n("Reshape", ["qkv", "s1"], ["r"])]
    nodes.append(n("Split", ["r", "sizes"], ["q", "k", "v"], axis=2) if opset >= 13 else
                 n("Split", ["r"], ["q", "k", "v"], axis=2, split=[d, d, dv]))
    if scale == "q":  # (on Q, before its Transpose: YOLO26's export)
        nodes.append(n("Mul", ["q", "scale"], ["qs"]))
    nodes += [n("Transpose", ["qs" if scale == "q" else "q"], ["qt"], perm=[0, 1, 3, 2]),
              n("MatMul", ["qt", "k"], ["s"])]
    if scale is True:
        nodes.append(n("Mul", ["s", "scale"], ["ss"]))
    nodes += [n("Softmax", ["ss" if scale is True else "s"], ["p"], axis=-1 if opset >= 13 else 3),
              n("Transpose", ["p"], ["pt"], perm=[0, 1, 3, 2]), n("MatMul", ["v", "pt"], ["m"]),
              n("Reshape", ["m", "s2"], ["a"])]
    if pe:
        nodes += [n("Reshape", ["v", "s2"], ["vm"]),
                  n("Conv", ["vm", "wp"], ["pe"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], group=heads * dv),
                  n("Add", ["a", "pe"], ["y"])]
    else:
        nodes.append(n("Identity", ["a"], ["y"]))
    gr = helper.make_graph(nodes, "psa", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, H, W])],
                           [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], init)
    m = helper.make_model(gr, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    f = os.path.join(tmp_path, "psa.onnx")
    save(m, f)
    return f, {"x": rng.standard_normal((1, C, H, W)).astype(np.float32)}


@pytest.mark.parametrize("heads,d,dv,H,W,scale,pe,opset", [
    (2, 32, 64, 20, 20, True, True, 13), (2, 32, 64, 20, 20, True, True, 12), (4, 16, 32, 8, 12, True, True, 17),
    (1, 32, 64, 10, 10, True, True, 13), (2, 32, 64, 20, 20, "q", True, 12),
    (4, 32, 64, 20, 20, "q", True, 13), (3, 16, 48, 7, 5, False, True, 13), (2, 32, 64, 20, 20, True, False, 13)])
def test_psa_rewrite_keeps_the_values(tmp_path, heads, d, dv, H, W, scale, pe, opset):
    f, feeds = _psa(tmp_path, heads, d, dv, H, W, scale, pe, opset)
    g = ir.load(f)
    ir.probe(g, feeds)
    ir.simplify(g)
    want = ir.run(g, feeds)["y"]
    assert ir.psa_attention(g) == 1
    vals = ir.run(g, feeds, all_outputs=True)
    assert np.abs(vals["y"] - want).max() <= 1e-4 * np.abs(want).max()
    for k, v in vals.items():  # the shapes the planner goes by
        assert list(np.shape(v)) == list(g.shape[k]), k


def test_psa_leaves_another_reader_alone(tmp_path):
    """A second reader of the qkv map sees its channels in their own order."""
    f, feeds = _psa(tmp_path, 2, 32, 64, 8, 8)
    g = ir.load(f)
    g.nodes.append(ir.Node("Neg", ["qkv"], ["z"], {}, "other"))
    g.outputs.append("z")
    ir.probe(g, feeds)
    assert ir.psa_attention(g) == 0


@pytest.mark.parametrize("scale,H,W", [(True, 20, 20), ("q", 20, 20), (True, 8, 12)])
def test_psa_tokens_are_the_map_in_place(tmp_path, scale, H, W):
    """--int8-linear: the attention is on the NPU, and the map's transpose and reshape to its tokens cost nothing:
    no tensor is held twice, in one layout and the other."""
    import rnpu.__main__ as compiler
    from rnpu import mpack
    f, feeds = _psa(tmp_path, 2, 32, 64, H, W, scale)
    np.save(tmp_path / "x.npy", feeds["x"])
    np.savez(tmp_path / "s.npz", in0=feeds["x"])
    (tmp_path / "list").write_text(str(tmp_path / "x.npy") + "\n")
    out = str(tmp_path / "psa.rnpu")
    compiler.main([f, out, "--precision", "int8", "--int8-linear", "--plain-input", "--input-type", "f32", "--sample",
                   str(tmp_path / "s.npz"), "--calib", str(tmp_path / "list")])
    names = [t["name"] for t in mpack.loads(pathlib.Path(out).read_bytes())["tensors"]]
    assert any(n.endswith(":s1@npu") for n in names)
    assert not [n for n in names if "::chw@" in n or "::rows@" in n]
    run = os.environ.get("RCDL_NPU_RUN", str(pathlib.Path(__file__).resolve().parents[1] / "build" / "npu_run"))
    if not os.path.exists(run):
        return
    # The heads' channels are in the order the rewrite put them in: the values say so, and others would not pass.
    p = subprocess.run([run, out, "--core", "0", "--out", str(tmp_path / "o"), str(tmp_path / "x.npy")], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-400:]
    want = ort.InferenceSession(f, providers=["CPUExecutionProvider"]).run(None, feeds)[0]
    got = np.load(tmp_path / "o0.npy").reshape(want.shape)
    rms = lambda a, b: float(np.sqrt(np.mean((a - b) ** 2))) / float(np.abs(b).max())  # noqa: E731
    assert rms(got, want) < 0.03
    half = want.shape[1] // 2
    assert rms(got, np.concatenate([want[:, half:], want[:, :half]], 1)) > 0.1
