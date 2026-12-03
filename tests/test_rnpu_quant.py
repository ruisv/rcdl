"""The open NPU compiler's quantization helpers (scripts/rnpu/quant.py),
pinned with numpy: no NPU, no model. The fake-quantized simulation and the
bias correction need onnx and onnxruntime and skip without them."""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
quant = pytest.importorskip("rnpu.quant")


def _hist(x, bins=4096):
    lo, hi = float(x.min()), float(x.max())
    h, _ = np.histogram(x, bins=bins, range=(lo, hi))
    return h, lo, hi


def _mse(x, a, b):
    s = (b - a) / 255.0
    zp = np.clip(np.round(-a / s), 0, 255)
    q = np.clip(np.round(x / s) + zp, 0, 255)
    return float(np.mean(((q - zp) * s - x) ** 2))


def test_mse_range_is_the_least_error_range():
    """A Gaussian with a few outliers: the range found has no more error
    than min / max, and is within 5 % of the best range a direct search over
    the values finds (the histogram form is an approximation of it)."""
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.standard_normal(200_000), [12.0, -10.0, 15.0, 9.0]])
    a, b = quant.mse_range(*_hist(x))
    assert x.min() <= a < 0 < b <= x.max()
    assert b < 0.9 * x.max(), "the outliers should be clipped"
    best = min(_mse(x, x.min() * ta, x.max() * tb) for ta in np.linspace(0.05, 1, 40)
               for tb in np.linspace(0.05, 1, 40))
    assert _mse(x, a, b) <= _mse(x, float(x.min()), float(x.max()))
    assert _mse(x, a, b) <= 1.05 * best, (_mse(x, a, b), best)


def test_mse_range_keeps_a_tight_range():
    """Uniform values have no tail to clip: the range found is (nearly) the
    data's own."""
    x = np.random.default_rng(1).uniform(-3.0, 5.0, 100_000)
    a, b = quant.mse_range(*_hist(x))
    assert a <= -2.7 and b >= 4.5, (a, b)


def test_mse_range_one_sided():
    """After a ReLU nothing is negative: only the top is searched and 0 stays
    exactly representable."""
    rng = np.random.default_rng(2)
    x = np.maximum(rng.standard_normal(100_000) * 2.0, 0.0)
    x[:5] = 50.0
    a, b = quant.mse_range(*_hist(x))
    assert a == 0.0 and 0 < b < 50.0


def test_uint8_mse_matches_direct_quantization():
    """The histogram form of the error equals quantizing the values."""
    x = np.random.default_rng(3).standard_normal(4096).astype(np.float64)
    e = quant._uint8_mse(x, np.ones_like(x), np.array([-2.0]), np.array([3.0]))
    assert abs(float(e[0]) - _mse(x, -2.0, 3.0)) < 1e-12


def test_fake_quant_graph_quantizes_npu_tensors():
    """The simulation inserts Q/DQ on the tensors the plan holds in int8 and
    swaps in the int8 weights; convolutions in the skip set stay float."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    from rnpu import calib, ir, npu

    rng = np.random.default_rng(4)
    w1 = rng.standard_normal((16, 3, 3, 3)).astype(np.float32) * 0.3
    w2 = rng.standard_normal((16, 16, 3, 3)).astype(np.float32) * 0.1
    b2 = np.zeros(16, np.float32)
    nodes = [helper.make_node("Conv", ["x", "w1"], ["c1"], pads=[1, 1, 1, 1]),
             helper.make_node("Relu", ["c1"], ["r1"]),
             helper.make_node("Conv", ["r1", "w2", "b2"], ["y"], pads=[1, 1, 1, 1])]
    graph = helper.make_graph(nodes, "t", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
                              [numpy_helper.from_array(w1, "w1"), numpy_helper.from_array(w2, "w2"),
                               numpy_helper.from_array(b2, "b2")])
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "rnpu_quant_test.onnx")
    import onnx
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), path)

    g = ir.load(path)
    feeds = [{"x": rng.standard_normal((1, 3, 16, 16)).astype(np.float32)} for _ in range(4)]
    ir.probe(g, feeds[0])
    ir.simplify(g)
    ranges = calib.calibrate(g, feeds, "minmax")
    import copy
    g_ref = copy.deepcopy(g)
    ir.lower_forms(g)
    P = npu.plan(g, ranges, {}, {})
    convs = [op for op in P.ops if op.kind == "conv"]
    assert len(convs) == 2

    gs, sim = quant.fake_quant_graph(g_ref, P)
    assert sum(n.op == "QuantizeLinear" for n in gs.nodes) >= 2
    ref = ir.run(g_ref, feeds[0])["y"]
    got = ir.run(gs, feeds[0])["y"]
    c = float((ref * got).sum() / (np.linalg.norm(ref) * np.linalg.norm(got)))
    assert 0.99 < c < 1.0  # quantized: close to float, not equal

    gs_skip, sim_skip = quant.fake_quant_graph(g_ref, P, skip={id(op) for op in convs})
    assert len(sim_skip) == 0
    assert np.array_equal(gs_skip.consts["w2"], g_ref.consts["w2"])

    before = [np.asarray(op.b if op.b is not None else np.zeros(16)).copy() for op in convs]
    quant.bias_correct(g_ref, P, feeds)
    assert any(not np.allclose(op.b, b0) for op, b0 in zip(convs, before))


@pytest.mark.parametrize("method", ["minmax", "percentile", "mse"])
def test_calibration_over_finite_values(method):
    """A tensor that holds an inf by design (RT-DETR's masked anchors:
    Where(valid, anchors, inf)) is calibrated over its finite values, not
    to an infinite range, nor a histogram that cannot be made."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper

    from rnpu import calib, ir
    nodes = [helper.make_node("Greater", ["x", "zero"], ["valid"]),
             helper.make_node("Where", ["valid", "x", "inf"], ["masked"]),
             helper.make_node("Relu", ["x"], ["y"])]
    graph = helper.make_graph(
        nodes, "t", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4, 8, 8])],
        [helper.make_tensor_value_info("masked", TensorProto.FLOAT, None),
         helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.zeros(1, np.float32), "zero"),
         numpy_helper.from_array(np.full(1, np.inf, np.float32), "inf")])
    import onnx
    path = os.path.join(os.environ.get("TMPDIR", "/tmp"), "rnpu_calib_inf_test.onnx")
    onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)]), path)
    g = ir.load(path)
    rng = np.random.default_rng(3)
    feeds = [{"x": rng.standard_normal((1, 4, 8, 8)).astype(np.float32)} for _ in range(3)]
    ir.probe(g, feeds[0])
    r = calib.calibrate(g, feeds, method)
    lo, hi = r["masked"]
    assert np.isfinite(lo) and np.isfinite(hi) and 0 < hi <= max(float(f["x"].max()) for f in feeds)
