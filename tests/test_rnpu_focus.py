# SPDX-License-Identifier: Apache-2.0
"""The compiler's Focus rewrite (scripts/rnpu/ir.py focus_conv): four Slices
by 2, a Concat and a convolution are one convolution of stride 2, the same
numbers; nothing else is taken for one."""
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from onnx import TensorProto, helper, numpy_helper, save  # noqa: E402
from rnpu import ir  # noqa: E402

BIG = 2 ** 62


def _graph(tmp_path, order=((0, 0), (1, 0), (0, 1), (1, 1)), k=3, pads=1, step=2, rows_first=True, bias=True):
    rng = np.random.default_rng(1)
    C, O, H, W = 3, 8, 18, 24
    init = [numpy_helper.from_array(np.asarray(v, np.int64), nm) for nm, v in
            (("z", [0]), ("o", [1]), ("e", [BIG]), ("a2", [2]), ("a3", [3]), ("s", [step]))]
    init.append(numpy_helper.from_array((rng.standard_normal((O, 4 * C, k, k)) * 0.2).astype(np.float32), "w"))
    if bias:
        init.append(numpy_helper.from_array(rng.standard_normal(O).astype(np.float32), "b"))
    n = helper.make_node
    nodes, cat = [], []
    for j, (a, b) in enumerate(order):
        first, second = (("a2", a), ("a3", b)) if rows_first else (("a3", b), ("a2", a))
        nodes.append(n("Slice", ["x", "z" if first[1] == 0 else "o", "e", first[0], "s"], [f"p{j}"]))
        nodes.append(n("Slice", [f"p{j}", "z" if second[1] == 0 else "o", "e", second[0], "s"], [f"q{j}"]))
        cat.append(f"q{j}")
    nodes.append(n("Concat", cat, ["c"], axis=1))
    nodes.append(n("Conv", ["c", "w"] + (["b"] if bias else []), ["y"], kernel_shape=[k, k], pads=[pads] * 4))
    m = helper.make_model(helper.make_graph(
        nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, H, W])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], init), opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    save(m, tmp_path / "m.onnx")
    g = ir.load(str(tmp_path / "m.onnx"))
    x = rng.standard_normal((1, C, H, W)).astype(np.float32)
    ir.probe(g, {"x": x})
    return g, x


@pytest.mark.parametrize("order", [((0, 0), (1, 0), (0, 1), (1, 1)), ((0, 0), (0, 1), (1, 0), (1, 1)),
                                   ((1, 1), (0, 0), (1, 0), (0, 1))])
@pytest.mark.parametrize("k,pads", [(3, 1), (1, 0), (3, 0)])
@pytest.mark.parametrize("rows_first", [True, False])
def test_one_convolution_computes_the_same(tmp_path, order, k, pads, rows_first):
    g, x = _graph(tmp_path, order, k, pads, rows_first=rows_first)
    want = ir.run(g, {"x": x})["y"]
    assert ir.focus_conv(g) == 1
    assert [n.op for n in g.nodes] == ["Conv"]
    c = g.nodes[0]
    assert c.attr("strides") == [2, 2] and c.attr("kernel_shape") == [2 * k, 2 * k] and c.attr("pads") == [2 * pads] * 4
    got = ir.run(g, {"x": x})["y"]
    assert got.shape == want.shape and np.allclose(got, want, rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("what", [dict(step=3), dict(order=((0, 0), (1, 0), (0, 1), (0, 1)))])
def test_other_slices_are_left_alone(tmp_path, what):
    g, x = _graph(tmp_path, **what)
    assert ir.focus_conv(g) == 0
