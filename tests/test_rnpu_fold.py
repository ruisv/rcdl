# SPDX-License-Identifier: Apache-2.0
"""rnpu's graph folds: a Pad by nothing goes away, with the same numbers. Runs on onnxruntime, not
the board."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto as T, helper as h, numpy_helper as nh  # noqa: E402

from rnpu import ir  # noqa: E402


def _save(path, nodes, init, shape, opset=13):
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, shape)],
                     [h.make_tensor_value_info("y", T.FLOAT, None)], init)
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", opset)]), path)
    return ir.load(path)


def _same(g, fold, x):
    ref = ir.run(g, {"x": x})["y"]
    ir.probe(g, {"x": x})  # (the compiler knows every shape before it folds)
    fold(g)
    g.prune()
    np.testing.assert_allclose(ir.run(g, {"x": x})["y"], ref, rtol=0, atol=2e-4 * np.abs(ref).max())


def _c(name, a):
    return nh.from_array(np.asarray(a), name)


@pytest.mark.parametrize("opset", [10, 13])
def test_a_pad_by_nothing_goes_away(tmp_path, opset):
    pad = h.make_node("Pad", ["x"], ["p"], pads=[0] * 8) if opset < 11 else h.make_node("Pad", ["x", "pads"], ["p"])
    init = [] if opset < 11 else [_c("pads", np.zeros(8, np.int64))]
    g = _save(str(tmp_path / "m.onnx"), [pad, h.make_node("Relu", ["p"], ["y"])], init, [1, 3, 4, 4], opset)
    x = np.random.default_rng(0).standard_normal((1, 3, 4, 4)).astype(np.float32)
    _same(g, ir.drop_noop_pads, x)
    assert not any(n.op == "Pad" for n in g.nodes)


def test_a_pad_that_pads_stays(tmp_path):
    g = _save(str(tmp_path / "m.onnx"), [h.make_node("Pad", ["x", "pads"], ["p"]), h.make_node("Relu", ["p"], ["y"])],
              [_c("pads", np.array([0, 0, 1, 0, 0, 0, 0, 0], np.int64))], [1, 3, 4, 4])
    ir.drop_noop_pads(g)
    assert any(n.op == "Pad" for n in g.nodes)


def test_a_pad_that_is_the_output_keeps_its_name(tmp_path):
    g = _save(str(tmp_path / "m.onnx"), [h.make_node("Relu", ["x"], ["r"]), h.make_node("Pad", ["r", "pads"], ["y"])],
              [_c("pads", np.zeros(8, np.int64))], [1, 3, 4, 4])
    ir.drop_noop_pads(g)
    assert "y" in g.outputs and any("y" in n.outputs for n in g.nodes)
