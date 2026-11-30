# SPDX-License-Identifier: Apache-2.0
"""The compiler's per-channel outputs (npu.plan(pc_outputs=True)): the integer
convolution it emits gives the float one's values within a step of each
channel's own quantization."""
import os
import pathlib
import sys

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
from onnx import TensorProto, helper, numpy_helper, save  # noqa: E402
from rnpu import calib, ir, npu  # noqa: E402


def _graph(tmp_path, ranges, kh=1, bias=True):
    """x -> Conv -> y, output channel c in about +-ranges[c] (uniform)."""
    rng = np.random.default_rng(len(ranges) + kh)
    C, OC = 8, len(ranges)
    w = rng.standard_normal((OC, C, kh, kh)).astype(np.float32)
    w *= np.asarray(ranges, np.float32).reshape(-1, 1, 1, 1) / np.abs(w).reshape(OC, -1).sum(1).reshape(-1, 1, 1, 1)
    init = [numpy_helper.from_array(w, "w")] + ([numpy_helper.from_array(
        (rng.standard_normal(OC) * np.asarray(ranges) * 0.3).astype(np.float32), "b")] if bias else [])
    nodes = [helper.make_node("Conv", ["x", "w"] + (["b"] if bias else []), ["y"], kernel_shape=[kh, kh],
                              pads=[kh // 2] * 4)]
    gr = helper.make_graph(nodes, "pc", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, C, 12, 12])],
                           [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)], init)
    m = helper.make_model(gr, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    f = os.path.join(tmp_path, "pc.onnx")
    save(m, f)
    return f, rng, C


def _emulate(a, xq, xzp):
    """The integer convolution of conv_attrs' attributes, in numpy: int32
    accumulators, per-channel multiplier M, one output zero point."""
    OC, C, kh, kw = a["out_c"], a["in_c"], a["kh"], a["kw"]
    wq = np.frombuffer(a["weights"], np.uint8).reshape(OC, kh, kw, C).astype(np.int64) - 128
    bias = np.frombuffer(a["bias"], "<i4").astype(np.int64)
    x = xq.astype(np.int64) - xzp
    pt, pb, pl, pr = a["pads"]
    x = np.pad(x, ((0, 0), (pt, pb), (pl, pr)))
    H, W = x.shape[1] - kh + 1, x.shape[2] - kw + 1
    acc = np.zeros((OC, H, W), np.int64)
    for i in range(kh):
        for j in range(kw):
            acc += np.einsum("oc,chw->ohw", wq[:, i, j], x[:, i:i + H, j:j + W])
    acc += bias.reshape(-1, 1, 1)
    S, zp = a["out_q"]
    M = np.asarray(a["w_scales"]) * a["in_q"][0] / S
    return np.clip(np.round(acc * M.reshape(-1, 1, 1)) + zp, 0, 255)


@pytest.mark.parametrize("ranges,kh,method,bias", [
    ([0.1, 1.0, 8.0, 100.0], 1, "minmax", True), ([1.0] * 16, 1, "minmax", True),
    ([0.02, 300.0, 4.0, 1.0, 2.0, 0.5, 50.0, 10.0], 3, "minmax", True),
    ([0.1, 1.0, 8.0, 100.0], 1, "percentile", True), ([0.1, 1.0, 8.0, 100.0], 3, "mse", False)])
def test_integer_convolution_matches_float_within_a_channel_step(tmp_path, ranges, kh, method, bias):
    f, rng, C = _graph(tmp_path, ranges, kh, bias)
    g = ir.load(f)
    feeds = [{"x": rng.uniform(-1, 1, (1, C, 12, 12)).astype(np.float32)} for _ in range(6)]
    ir.probe(g, feeds[0])
    ir.simplify(g)
    P = npu.plan(g, calib.calibrate(g, feeds, method), {}, {}, pc_outputs=True)
    op = next(o for o in P.ops if o.kind == "conv")
    assert getattr(op, "pc", False)
    lo, hi = calib.calibrate_channels(g, feeds, [op.out], method)[op.out]
    qp = [calib.qparams(a, b) for a, b in zip(lo, hi)]
    P.pc_out[op.out] = (np.array([q[0] for q in qp]), np.array([q[1] for q in qp]))
    in_q = P.q(op.ins[0])
    a = npu.conv_attrs(P, op, in_q)
    so, zo = P.pc_out[op.out]  # (as conv_attrs left them)
    x = feeds[0]["x"]
    xq = np.clip(np.round(x / in_q[0]) + in_q[1], 0, 255)[0]
    got = (_emulate(a, xq, in_q[1]) - np.asarray(zo).reshape(-1, 1, 1)) * np.asarray(so).reshape(-1, 1, 1)
    # The exact values of the same integer input, weights and bias (not the
    # float model's: an int8 weight's own rounding is not the point), from
    # the plan's quantization, not from the attributes under test.
    q, s_w, _ = npu._weights_q(P, op.wname, op.w, op.b, in_q[0])
    wr = (q.astype(np.float64).reshape(np.shape(op.w)) - 128) * np.asarray(s_w).reshape(-1, 1, 1, 1)
    br = np.zeros(len(so)) if op.b is None else \
        np.round(np.asarray(op.b, np.float64).reshape(-1) / (in_q[0] * s_w)) * in_q[0] * s_w
    xr, kh_, kw_ = (xq - in_q[1]) * in_q[0], op.kh, op.kw
    xr = np.pad(xr, ((0, 0), (op.pads[0], op.pads[2]), (op.pads[1], op.pads[3])))
    want = sum(np.einsum("oc,chw->ohw", wr[:, :, i, j], xr[:, i:i + xr.shape[1] - kh_ + 1, j:j + xr.shape[2] - kw_ + 1])
               for i in range(kh_) for j in range(kw_)) + br.reshape(-1, 1, 1)
    inside = (want >= lo.reshape(-1, 1, 1)) & (want <= hi.reshape(-1, 1, 1))
    err = np.abs(got - want) / np.asarray(so).reshape(-1, 1, 1)
    assert err[inside].max() <= 1.5, err[inside].max()  # half a step of rounding, plus the 16-bit-like bias rounding


def test_the_default_plan_has_no_per_channel_outputs(tmp_path):
    f, rng, C = _graph(tmp_path, [1.0, 2.0, 3.0, 4.0])
    g = ir.load(f)
    feeds = [{"x": rng.uniform(-1, 1, (1, C, 12, 12)).astype(np.float32)}]
    ir.probe(g, feeds[0])
    ir.simplify(g)
    P = npu.plan(g, calib.calibrate(g, feeds, "minmax"), {}, {})
    assert not any(getattr(o, "pc", False) for o in P.ops) and not P.pc_out
