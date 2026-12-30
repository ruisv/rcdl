# SPDX-License-Identifier: Apache-2.0
"""rnpu's split of a wide MatMul (ir.split_wide_linear): the rewritten graph computes the same
numbers, the bias goes into the last group, and what does not qualify stays as it is. Runs on
onnxruntime, so it needs onnx (the compile env), not the board."""
import contextlib
import io
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto as T, helper as h, numpy_helper as nh  # noqa: E402

from rnpu import ir  # noqa: E402
import rnpu.__main__ as compiler  # noqa: E402


def _model(path, K, D, M, bias=True, const_first=False, output_is_matmul=False, extra_reader=False):
    rng = np.random.default_rng(0)
    W = rng.standard_normal((K, D)).astype(np.float32) * 0.1
    b = rng.standard_normal(D).astype(np.float32)
    nodes = [h.make_node("MatMul", ["x", "W"], ["m"])]
    outs = ["m"]
    if bias:
        nodes.append(h.make_node("Add", ["b", "m"] if const_first else ["m", "b"], ["y"]))
        outs = ["y"] + (["m"] if output_is_matmul else [])
    if extra_reader:
        nodes.append(h.make_node("Relu", ["m"], ["z"]))
        outs.append("z")
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, M, K])],
                     [h.make_tensor_value_info(o, T.FLOAT, [1, M, D]) for o in outs],
                     [nh.from_array(W, "W"), nh.from_array(b, "b")])
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 13)]), path)


def _load(tmp_path, *a, **k):
    f = str(tmp_path / "m.onnx")
    _model(f, *a, **k)
    g = ir.load(f)
    x = np.random.default_rng(1).standard_normal(g.shape["x"] if "x" in g.shape else (1,)).astype(np.float32)
    return g, x


def _run(g, x):
    return ir.run(g, {"x": x})


@pytest.mark.parametrize("K,D,M,parts", [(2048, 512, 400, 4), (3072, 768, 196, 6), (1536, 384, 400, 2),
                                       (4304, 1152, 128, 8), (2816, 768, 128, 6)])
@pytest.mark.parametrize("bias", [True, False])
def test_same_numbers(tmp_path, K, D, M, parts, bias):
    g, x = _load(tmp_path, K, D, M, bias=bias)
    ref = _run(g, x)
    assert ir.split_wide_linear(g) == 1
    assert sum(n.op == "MatMul" for n in g.nodes) == parts
    assert sum(n.op == "Split" for n in g.nodes) == 1
    for k, v in _run(g, x).items():
        np.testing.assert_allclose(v, ref[k], rtol=0, atol=2e-4 * np.abs(ref[k]).max())


def test_the_bias_goes_into_one_group_only(tmp_path):
    g, x = _load(tmp_path, 2048, 512, 400)
    ir.split_wide_linear(g)
    # (three sums of groups and one addition of the constant)
    adds = [n for n in g.nodes if n.op == "Add"]
    assert len(adds) == 4
    assert sum(any(i in g.consts for i in n.inputs) for n in adds) == 1


@pytest.mark.parametrize("const_first", [True, False])
def test_the_bias_may_come_first(tmp_path, const_first):
    g, x = _load(tmp_path, 2048, 512, 400, const_first=const_first)
    ref = _run(g, x)
    assert ir.split_wide_linear(g) == 1
    np.testing.assert_allclose(list(_run(g, x).values())[0], list(ref.values())[0], rtol=0, atol=1e-3)


def test_a_matmul_the_graph_outputs_keeps_its_result(tmp_path):
    # The Add reads a tensor the graph also outputs: it is not folded in.
    g, x = _load(tmp_path, 2048, 512, 400, output_is_matmul=True)
    ref = _run(g, x)
    assert ir.split_wide_linear(g) == 1
    for k, v in _run(g, x).items():
        np.testing.assert_allclose(v, ref[k], rtol=0, atol=1e-3)


def test_another_reader_of_the_matmul(tmp_path):
    g, x = _load(tmp_path, 2048, 512, 400, extra_reader=True)
    ref = _run(g, x)
    assert ir.split_wide_linear(g) == 1
    for k, v in _run(g, x).items():
        np.testing.assert_allclose(v, ref[k], rtol=0, atol=1e-3)


@pytest.mark.parametrize("K,D,M", [(1024, 512, 400), (1536, 384, 32), (1540, 384, 400)])
def test_what_does_not_qualify_is_left(tmp_path, K, D, M):
    g, x = _load(tmp_path, K, D, M)
    assert ir.split_wide_linear(g) == 0
    assert sum(n.op == "MatMul" for n in g.nodes) == 1


# ---------------------------------------------------------------- scores past fp16's comfortable range


def _scores(path, scale_after=True):
    nodes = [h.make_node("MatMul", ["q", "kt"], ["s"])]
    if scale_after:
        nodes.append(h.make_node("Mul", ["s", "c"], ["s2"]))
    nodes += [h.make_node("Add", ["s2" if scale_after else "s", "mask"], ["s3"]), h.make_node("Softmax", ["s3"], ["p"], axis=-1)]
    g = h.make_graph(nodes, "g", [h.make_tensor_value_info("q", T.FLOAT, [1, 2, 4, 8]),
                                  h.make_tensor_value_info("kt", T.FLOAT, [1, 2, 8, 4])],
                     [h.make_tensor_value_info("p", T.FLOAT, [1, 2, 4, 4])],
                     [nh.from_array(np.float32(0.5), "c"), nh.from_array(np.zeros((1, 1, 1, 4), np.float32), "mask")])
    onnx.save(h.make_model(g, opset_imports=[h.make_opsetid("", 13)]), path)


@pytest.mark.parametrize("lo,hi,safe", [(-59546.0, 9034.0, True), (-35051.0, 999.0, True), (-200.0, 40000.0, False),
                                        (-70000.0, 10.0, False)])
def test_scores_large_only_below_zero(tmp_path, lo, hi, safe):
    f = str(tmp_path / "m.onnx")
    _scores(f)
    g = ir.load(f)
    vals = {t: ir.Stat.of(np.array([lo, hi], np.float32)) for t in ("s", "s2", "s3")}
    big = {t for t, v in vals.items() if v.amax > 32768.0}
    assert (ir.large_negative_scores(g, vals, big) == big) is safe


def test_a_large_tensor_that_feeds_no_softmax_stays_big(tmp_path):
    f = str(tmp_path / "m.onnx")
    _scores(f)
    g = ir.load(f)
    g.nodes = [n for n in g.nodes if n.op != "Softmax"]
    vals = {"s": ir.Stat.of(np.array([-50000.0, 1.0], np.float32))}
    assert ir.large_negative_scores(g, vals, {"s"}) == set()

@pytest.mark.parametrize("B", [1, 2, 3, 4])
def test_each_unrolled_element_inherits_the_tensors_range(tmp_path, B):
    """A batch of 2 through a vision transformer fused its first attention
    layer (scores up to 65000) into the NPU, and cosine fell to 0.32: the
    tensors unrolled per element ("s#b0:0") did not inherit s's amax and
    big entry, so the ranges past 32768 were not kept off the planner. With
    the range propagated each element's scores stay on the CPU."""
    rng = np.random.default_rng(0)
    nodes = [h.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
             h.make_node("MatMul", ["q", "kt"], ["s"]),
             h.make_node("Softmax", ["s"], ["p"], axis=-1),
             h.make_node("MatMul", ["p", "v"], ["y"])]
    shapes = [[B, 2, 4, 8]] * 3
    m = h.make_model(h.make_graph(nodes, "g",
                                  [h.make_tensor_value_info(n, T.FLOAT, sh) for n, sh in zip(("q", "k", "v"), shapes)],
                                  [h.make_tensor_value_info("y", T.FLOAT, shapes[0])]),
                     opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    f, r, s = tmp_path / "m.onnx", tmp_path / "m.rnpu", tmp_path / "s.npz"
    onnx.save(m, str(f))
    np.savez(s, **{f"in{k}": (rng.standard_normal(sh) * (500.0 if k < 2 else 1.0)).astype(np.float32)
                   for k, sh in enumerate(shapes)})
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        compiler.main([str(f), str(r), "--precision", "fp16", "--plain-inputs", "--input-type", "f32",
                       "--sample", str(s)])
    summary = out.getvalue().strip().splitlines()[-1]
    assert f"Softmax:{B}" in summary and f"MatMul:{B}" in summary, summary
