# SPDX-License-Identifier: Apache-2.0
"""The compiler's Gemm-between-Reshapes rewrite (scripts/rnpu/ir.py
gemm_on_tokens): a linear layer on the tokens, the same numbers, only where it
is one."""
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from onnx import TensorProto, helper, numpy_helper, save  # noqa: E402
from rnpu import ir  # noqa: E402

M, K, N = 24, 32, 48


def _graph(tmp_path, trans_b=True, bias="vector", second_reader=False, act=False, out_is_gemm=False,
           flat_reader=False):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((N, K) if trans_b else (K, N)).astype(np.float32)
    init = [numpy_helper.from_array(w, "w"), numpy_helper.from_array(np.array([M, K], np.int64), "s1"),
            numpy_helper.from_array(np.array([1, M, N], np.int64), "s2")]
    ins = ["r", "w"]
    if bias:
        init.append(numpy_helper.from_array(rng.standard_normal(N if bias == "vector" else 1).astype(np.float32), "b"))
        ins.append("b")
    n = helper.make_node
    nodes = [n("Reshape", ["x", "s1"], ["r"]), n("Gemm", ins, ["g"], transB=int(trans_b)),
             n("Reshape", ["g", "s2"], ["y0"])]
    outs = ["y0"]
    if act:
        nodes.append(n("Relu", ["y0"], ["y"]))
        outs = ["y"]
    if second_reader:
        nodes.append(n("ReduceSum", ["g"], ["q"], keepdims=0))
        outs.append("q")
    if flat_reader:
        nodes.append(n("ReduceSum", ["r"], ["p"], keepdims=0))
        outs.append("p")
    if out_is_gemm:
        outs.append("g")
    m = helper.make_model(helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, M, K])],
        [helper.make_tensor_value_info(o, TensorProto.FLOAT, None) for o in outs], init),
        opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    f = tmp_path / "m.onnx"
    save(m, f)
    g = ir.load(str(f))
    x = rng.standard_normal((1, M, K)).astype(np.float32)
    ir.probe(g, {"x": x})
    return g, x


@pytest.mark.parametrize("trans_b", [True, False])
@pytest.mark.parametrize("bias", ["vector", "scalar", None])
@pytest.mark.parametrize("act", [False, True])
def test_the_linear_layer_computes_the_same(tmp_path, trans_b, bias, act):
    g, x = _graph(tmp_path, trans_b, bias, act=act)
    want = ir.run(g, {"x": x})
    assert ir.gemm_on_tokens(g) == 1
    ops = [n.op for n in g.nodes]
    assert "Gemm" not in ops and "Reshape" not in ops and ops.count("MatMul") == 1
    assert ops.count("Add") == (0 if bias is None else 1)
    got = ir.run(g, {"x": x})
    for k in want:
        assert got[k].shape == want[k].shape
        assert np.allclose(got[k], want[k], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("what", [dict(second_reader=True), dict(flat_reader=True), dict(out_is_gemm=True)])
def test_a_tensor_read_elsewhere_keeps_its_shape(tmp_path, what):
    """[M, N] itself is used (or is an output): nothing is rewritten."""
    g, x = _graph(tmp_path, **what)
    want = ir.run(g, {"x": x})
    assert ir.gemm_on_tokens(g) == 0
    got = ir.run(g, {"x": x})
    assert all(np.array_equal(got[k], want[k]) for k in want)
