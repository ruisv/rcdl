# SPDX-License-Identifier: Apache-2.0
"""The ranges of the sample run reach every tensor the fp16 planner sees, also those the compiler's
rewrites make (a batch's elements, a patch embedding's steps, a pool in two, channels moved last),
and a batch taken apart computes what it did in one. Needs onnx and onnxruntime, not the board."""
import contextlib
import io
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "scripts"))
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto as T, helper as h, numpy_helper as nh, save  # noqa: E402

import rnpu.__main__ as compiler  # noqa: E402
from rnpu import ir, npu  # noqa: E402


def _model(nodes, inputs, outputs, consts=()):
    vi = [[h.make_tensor_value_info(n, T.FLOAT, s) for n, s in io_] for io_ in (inputs, outputs)]
    m = h.make_model(h.make_graph(nodes, "g", *vi, [nh.from_array(v, k) for k, v in consts]),
                     opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    return m


def _plans(monkeypatch, tmp_path, m, feeds):
    """Compiles m in fp16; [(graph, amax, big)] of every plan the compiler made."""
    seen, plan = [], npu.plan

    def spy(g, *a, **k):
        seen.append((g, dict(k["amax"]), set(k["big"])))
        return plan(g, *a, **k)

    monkeypatch.setattr(npu, "plan", spy)
    save(m, str(tmp_path / "m.onnx"))
    np.savez(tmp_path / "s.npz", **{f"in{k}": f for k, f in enumerate(feeds)})
    with contextlib.redirect_stdout(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "fp16", "--plain-inputs",
                       "--input-type", "f32", "--sample", str(tmp_path / "s.npz")])
    return seen


def _channel_norm(x, y):  # (a LayerNorm over axis 1, spelled out)
    return [h.make_node("ReduceMean", [x], [y + "m"], axes=[1], keepdims=1), h.make_node("Sub", [x, y + "m"], [y + "d"]),
            h.make_node("Pow", [y + "d", "two"], [y + "q"]),
            h.make_node("ReduceMean", [y + "q"], [y + "v"], axes=[1], keepdims=1),
            h.make_node("Add", [y + "v", "eps"], [y + "e"]), h.make_node("Sqrt", [y + "e"], [y + "s"]),
            h.make_node("Div", [y + "d", y + "s"], [y])]


@pytest.mark.parametrize("B", [1, 3])
def test_every_tensor_the_planner_sees_has_its_range(monkeypatch, tmp_path, B):
    """One graph with every rewrite between the sample run and the planner."""
    rng = np.random.default_rng(0)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32) * 0.1  # noqa: E731
    nodes = [h.make_node("Neg", ["x"], ["x_"]),
             h.make_node("Conv", ["x_", "w16"], ["p"], kernel_shape=[16, 16], strides=[16, 16])]  # patches, with a crop
    nodes += _channel_norm("p", "c")
    nodes += [h.make_node("Reshape", ["c", "tok"], ["t"]), h.make_node("Transpose", ["t"], ["tt"], perm=[0, 2, 1]),
              h.make_node("LayerNormalization", ["tt", "g", "b"], ["l"], axis=-1),
              h.make_node("MatMul", ["l", "k"], ["a"]), h.make_node("Relu", ["a"], ["r"]),
              h.make_node("Neg", ["z"], ["z_"]),
              h.make_node("AveragePool", ["z_"], ["o2"], kernel_shape=[8, 8], strides=[8, 8]),
              h.make_node("Neg", ["d"], ["d_"]), h.make_node("DepthToSpace", ["d_"], ["o3"], blocksize=2)]
    m = _model(nodes, [("x", [B, 3, 67, 64]), ("z", [1, 4, 16, 16]), ("d", [1, 16, 8, 8])],
               [("r", [B, 16, 32]), ("o2", [1, 4, 2, 2]), ("o3", [1, 4, 16, 16])],
               [("w16", f32(32, 3, 16, 16)), ("two", np.float32(2)), ("eps", np.float32(1e-6)),
                ("tok", np.array([B, 32, 16], np.int64)), ("g", np.ones(32, np.float32)),
                ("b", np.zeros(32, np.float32)), ("k", f32(32, 32))])
    seen = _plans(monkeypatch, tmp_path, m, [f32(B, 3, 67, 64), f32(1, 4, 16, 16), f32(1, 16, 8, 8)])
    made = {o for n in seen[-1][0].nodes for o in n.outputs}
    # (a norm over the channels is recognised in a batch of 1 only)
    kinds = ["::patch_crop", "::patch_x2", "::pool", "::rows", ":chlast" if B == 1 else "#b"]
    for kind in kinds:
        assert any(kind in t for t in made), f"the graph no longer has a {kind} tensor: {sorted(made)}"
    for g, amax, _ in seen:
        lost = [o for n in g.nodes for o in n.outputs if o and o not in amax]
        assert not lost, lost
        norms = [n.inputs[0] for n in g.nodes if n.op == "LayerNormalization"]
        assert len(norms) == (2 if B == 1 else B)
        assert not [x for x in norms if x + "#varmin" not in amax]


def test_a_large_tensor_stays_large_under_its_new_names(monkeypatch, tmp_path):
    """Past 32768: the elements of a batch and a patch embedding's steps, and an input itself. A tensor
    of the model whose own name looks like an element's ("big#b0:0") keeps its own range."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2, 3, 32, 32)).astype(np.float32)
    x *= 60000.0 / np.abs(x).max()
    nodes = [h.make_node("Neg", ["x"], ["big"]),
             h.make_node("Conv", ["big", "w"], ["y"], kernel_shape=[16, 16], strides=[16, 16]),
             h.make_node("Mul", ["big", "small"], ["big#b0:0"]), h.make_node("Relu", ["big#b0:0"], ["z"])]
    m = _model(nodes, [("x", list(x.shape))], [("y", [2, 8, 2, 2]), ("z", list(x.shape))],
               [("w", np.full((8, 3, 16, 16), 1e-6, np.float32)), ("small", np.float32(1e-4))])
    for g, amax, big in _plans(monkeypatch, tmp_path, m, [x]):
        steps = [t for t in g.origin if "big" in g.origins(t)]
        assert len([t for t in steps if "::patch_x2" in t]) == 2
        assert set(steps) <= big and {"x", "big"} <= big
        assert "big#b0:0" not in big and amax["big#b0:0"] < 10.0
        assert not [t for t in g.origin if "big#b0:0" in g.origins(t) and t in big]


def _same_unrolled(tmp_path, nodes, inputs, out, consts=()):
    m = _model(nodes, inputs, [("y", out)], consts)
    save(m, str(tmp_path / "m.onnx"))
    rng = np.random.default_rng(0)
    feeds = {n: rng.standard_normal(s).astype(np.float32) for n, s in inputs}
    g = ir.load(str(tmp_path / "m.onnx"))
    ir.probe(g, feeds)
    before = ir.run(g, feeds)["y"]
    ir.unroll_batch(g)
    np.testing.assert_array_equal(ir.run(g, feeds)["y"], before)
    return g


@pytest.mark.parametrize("first", [False, True])
def test_a_constant_in_a_concat_is_taken_apart_with_the_batch(tmp_path, first):
    """Every element got the whole constant, of which the runtime read the first element's part."""
    k = np.arange(24, dtype=np.float32).reshape(3, 1, 8)
    g = _same_unrolled(tmp_path, [h.make_node("Neg", ["x"], ["n"]),
                                  h.make_node("Concat", ["k", "n"] if first else ["n", "k"], ["y"], axis=1)],
                       [("x", [3, 4, 8])], [3, 5, 8], [("k", k)])
    assert sum(n.op == "Concat" for n in g.nodes) == 4  # (three elements and the batch)


def test_an_operand_of_fewer_axes_is_not_the_batch(tmp_path):
    """x [3, 2, 3, 8] * z [3, 8]: z's first axis is x's third, not the batch."""
    _same_unrolled(tmp_path, [h.make_node("Neg", ["x"], ["n"]), h.make_node("Mul", ["n", "z"], ["y"])],
                   [("x", [3, 2, 3, 8]), ("z", [3, 8])], [3, 2, 3, 8])
