# SPDX-License-Identifier: Apache-2.0
"""Concats whose parts share one NPU buffer. The NPU writes a tensor in whole
groups of channels, so an operator can write into the part behind its own: of
any two that write into one buffer, the later has to own all it writes.

Random graphs of every kind of part. The compiler's plans run anywhere with the
compile env (onnx, onnxruntime); the values need build/npu_run and the NPU: of
files the compiler makes now, and of files as it made them up to 0.13.0, which
the runtime has to make right."""
import contextlib
import io
import os
import subprocess
import sys

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto as T, helper as h, numpy_helper as nh, save  # noqa: E402

import test_rnpu_graph_forms as forms  # noqa: E402
from rnpu import __main__ as compiler, mpack, npu  # noqa: E402

CHANNELS = [8, 16, 16, 24, 32, 40, 48, 56, 72, 9, 19, 33]
# What can lie in a buffer with others, or join them.
KINDS = ["conv", "table", "depthwise", "deconv", "conv, pool", "max pool", "mean pool", "add", "mul", "pair", "silu", "gate", "activation", "cpu",
         "split", "slice", "resize", "reshape", "transpose", "layer norm", "constant", "input", "concat"]


def _graph(seed):
    """Random maps made from each other in every way of KINDS, and Concats of them, one in another too. A tensor can
    be in several Concats, be read by the CPU and be an output of the model as well. Also returns the kinds of the
    parts of each Concat, in order."""
    r = np.random.default_rng(seed)
    nodes, inits, joins = [], [], []

    def const(a):
        inits.append(nh.from_array(np.asarray(a), f"w{len(inits)}"))
        return inits[-1].name

    def op(kind, *ins, **attrs):
        nodes.append(h.make_node(kind, list(ins), [f"t{len(nodes)}"], **attrs))
        return nodes[-1].output[0]

    def conv(x, ci, co, k, depthwise=False):
        w = r.standard_normal((co, 1 if depthwise else ci, k, k)) / np.sqrt((1 if depthwise else ci) * k * k)
        return op("Conv", x, const(w.astype(np.float32)), pads=[k // 2] * 4, group=ci if depthwise else 1)

    def activation(x):
        return op(str(r.choice(["Relu", "Sigmoid", "HardSwish", "Tanh", "LeakyRelu"])), x)

    def join(parts):
        joins.append([k for _, _, k in parts])
        return op("Concat", *[t for t, _, _ in parts], axis=1), sum(n for _, n, _ in parts), "concat"

    c, H, W = int(r.choice(CHANNELS)), 2 * int(r.integers(1, 11)), 2 * int(r.integers(1, 11))
    if r.random() < 0.3:
        H += 1
    first = conv("x", c, c, 3)
    made = [("x", c, "input"), (activation(first), c, "table") if r.random() < 0.6 else (first, c, "conv")]
    for _ in range(int(r.integers(3, 12))):
        x, cx, _k = made[int(r.integers(max(0, len(made) - 5), len(made)))]
        co, kind = int(r.choice(CHANNELS)), str(r.choice(KINDS + ["concat", "concat", "split", "slice"]))
        if kind == "conv":
            y = conv(x, cx, co, int(r.choice([1, 3]))), co
        elif kind == "table":
            y = activation(conv(x, cx, co, int(r.choice([1, 3])))), co
        elif kind == "depthwise":
            y = conv(x, cx, cx, 3, True), cx
        elif kind == "deconv":
            w = (r.standard_normal((cx, co, 3, 3)) / np.sqrt(9 * cx)).astype(np.float32)
            y = op("ConvTranspose", x, const(w), pads=[1] * 4), co
        elif kind == "conv, pool":
            y = op("MaxPool", conv(x, cx, co, 3), kernel_shape=[3, 3], pads=[1] * 4), co
        elif kind in ("max pool", "mean pool"):
            y = op("MaxPool" if kind == "max pool" else "AveragePool", x, kernel_shape=[3, 3], pads=[1] * 4), cx
        elif kind in ("add", "mul", "pair"):
            others = [t for t, n, _ in made if n == cx and t != x]
            z = others[int(r.integers(len(others)))] if others and r.random() < 0.6 else conv(x, cx, cx, 1)
            y = op({"add": "Add", "mul": "Mul"}.get(kind) or str(r.choice(["Sub", "Max", "Min"])), x, z), cx
        elif kind == "silu":
            y = op("Mul", x, op("Sigmoid", x)), cx
        elif kind == "gate":
            y = op("Mul", x, op("Sigmoid", conv(op("GlobalAveragePool", x), cx, cx, 1))), cx
        elif kind == "activation":
            y = activation(x), cx
        elif kind == "cpu":
            y = op("Softplus", x), cx
        elif kind == "split" and cx > 8:
            at = sorted({8 * int(v) for v in r.integers(1, (cx + 7) // 8, int(r.integers(1, 3)))})
            sizes = [int(v) for v in np.diff([0] + at + [cx])]
            name = f"t{len(nodes)}"
            nodes.append(h.make_node("Split", [x, const(np.array(sizes, np.int64))], [f"{name}_{k}" for k in range(len(sizes))],
                                     axis=1))
            made += [(f"{name}_{k}", n, "split") for k, n in enumerate(sizes)]
            continue
        elif kind == "slice" and cx > 8:
            a = 8 * int(r.integers(0, (cx + 7) // 8))
            e = min(cx, a + 8 * int(r.integers(1, 6)))
            y = op("Slice", x, *[const(np.array([v], np.int64)) for v in (a, e, 1)]), e - a
        elif kind == "resize":
            up = op("Resize", x, "", const(np.array([1, 1, 2, 2], np.float32)), mode="nearest", nearest_mode="floor",
                    coordinate_transformation_mode="asymmetric")
            y = op("MaxPool", up, kernel_shape=[2, 2], strides=[2, 2]), cx
        elif kind == "reshape":
            flat = op("Reshape", x, const(np.array([1, cx, H * W, 1], np.int64)))
            y = op("Reshape", flat, const(np.array([1, cx, H, W], np.int64))), cx
        elif kind in ("transpose", "layer norm"):
            y = op("Transpose", x, perm=[0, 2, 3, 1])
            if kind == "layer norm":
                y = op("LayerNormalization", y, const(np.ones(cx, np.float32)), const(np.zeros(cx, np.float32)), axis=-1)
            y = op("Transpose", y, perm=[0, 3, 1, 2]), cx
        elif kind == "constant":
            y = const(r.uniform(-1, 1, (1, 8, H, W)).astype(np.float32)), 8
        elif kind == "concat":
            some = [made[int(k)] for k in r.permutation(len(made))[: int(r.integers(2, 5))]]
            if len(some) < 2 or sum(n for _, n, _ in some) > 320:
                continue
            made.append(join(some))
            continue
        else:
            continue
        made.append((*y, kind))
    if not joins or r.random() < 0.5:
        some = [made[int(k)] for k in r.permutation(len(made))[: int(r.integers(2, 5))]]
        made.append(join(some))
        if r.random() < 0.5:
            made.append((conv(made[-1][0], made[-1][1], 16, 1), 16, "conv"))
    # Outputs: what nothing reads, and now and then a tensor that something reads.
    read = {i for n in nodes for i in n.input}
    outs = [o for n in nodes for o in n.output if o not in read or r.random() < 0.08]
    m = forms._model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, c, H, W])],
                     [h.make_tensor_value_info(o, T.FLOAT, [1, None, None, None]) for o in outs], inits, opset=17)
    return m, (np.round(r.uniform(-1, 1, (1, c, H, W)) * 128) / 128).astype(np.float32), joins


def _args(x, tmp_path, precision):
    args = ["--precision", precision, "--plain-inputs", "--input-type", "f32"]
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(f"{tmp_path}/cal.npy\n")
        args += ["--calib", str(tmp_path / "cal.txt")]
    return args


def _as_before(monkeypatch):
    """The compiler up to 0.13.0 did not see what a copy or a depthwise convolution writes past its tensor."""
    monkeypatch.setattr(npu, "_written_over", lambda *a: None)
    monkeypatch.setattr(npu, "clashes", lambda m: [])
    monkeypatch.setattr(compiler.verify, "verify", lambda m: None)  # (it would refuse the file)


@pytest.mark.parametrize("precision", ["int8", "fp16"])
def test_no_operator_writes_over_another_part(tmp_path, monkeypatch, precision):
    before, seen = 0, set()
    for seed in range(60):
        m, x, joins = _graph(seed)
        seen.update(k for parts in joins for k in parts)
        save(m, str(tmp_path / "m.onnx"))
        np.savez(tmp_path / "s.npz", in0=x)
        for old in (False, True):
            with monkeypatch.context() as p, contextlib.redirect_stdout(io.StringIO()):
                check = npu.clashes
                if old:
                    _as_before(p)
                compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args(x, tmp_path, precision))
            found = check(mpack.loads((tmp_path / "m.rnpu").read_bytes()))
            before += old and bool(found)
            assert old or not found, (seed, found)
    assert before > 0 and seen == set(KINDS)  # (the graphs do contain the fault, and every kind)


@pytest.mark.parametrize("precision", ["int8", "fp16"])
def test_what_the_plan_misses_is_planned_again(tmp_path, monkeypatch, precision):
    """The finished file is checked too: a model is compiled another way, never refused."""
    monkeypatch.setattr(npu, "_written_over", lambda *a: None)
    again = []
    plan = npu.plan
    monkeypatch.setattr(npu, "plan", lambda *a, **k: again.append(len(k["apart"])) or plan(*a, **k))
    for seed in range(60):
        m, x, _ = _graph(seed)
        save(m, str(tmp_path / "m.onnx"))
        np.savez(tmp_path / "s.npz", in0=x)
        with contextlib.redirect_stdout(io.StringIO()):
            compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args(x, tmp_path, precision))
        assert not npu.clashes(mpack.loads((tmp_path / "m.rnpu").read_bytes())), seed
    assert max(again) > 0


def _products():
    """SiLU, a part of it, SiLU: each value is an integer times a table's step, their product times both steps."""
    r = np.random.default_rng(3)
    w = nh.from_array((r.standard_normal((32, 8, 3, 3)) / np.sqrt(72)).astype(np.float32), "w")
    ints = [nh.from_array(np.array([v], np.int64), k) for k, v in (("a", 0), ("e", 16), ("c", 1))]
    ints.append(nh.from_array((r.standard_normal((32, 32, 1, 1)) / np.sqrt(32)).astype(np.float32), "w2"))
    n = [h.make_node("Conv", ["x", "w"], ["y0"], pads=[1] * 4), h.make_node("Conv", ["y0", "w2"], ["y1"]),
         h.make_node("Add", ["y0", "y1"], ["y"]), h.make_node("Sigmoid", ["y"], ["s"]),
         h.make_node("Mul", ["y", "s"], ["t"]), h.make_node("Slice", ["t", "a", "e", "c"], ["p"]),
         h.make_node("Sigmoid", ["p"], ["q"]), h.make_node("Mul", ["p", "q"], ["z"])]
    m = forms._model(n, [h.make_tensor_value_info("x", T.FLOAT, [1, 8, 12, 14])], [h.make_tensor_value_info("z", T.FLOAT, [1, 16, 12, 14])],
                     [w] + ints, opset=17)
    return m, r.standard_normal((1, 8, 12, 14)).astype(np.float32)


def _behind_transposes(op):
    """A MaxPool or Resize behind a pair of Transposes that cancel out, into a Concat with a part of ten times its range."""
    r = np.random.default_rng(4)
    w = [nh.from_array((r.standard_normal((32, 32, 1, 1)) / np.sqrt(32) * s).astype(np.float32), k) for k, s in (("w", 1), ("w2", 10))]
    n = [h.make_node("Conv", ["x", "w"], ["a"]), h.make_node("Transpose", ["a"], ["b"], perm=[0, 2, 3, 1]),
         h.make_node("Transpose", ["b"], ["c"], perm=[0, 3, 1, 2])]
    size, part = 16, "x"
    if op == "MaxPool":
        n.append(h.make_node("MaxPool", ["c"], ["p"], kernel_shape=[3, 3], pads=[1] * 4))
    else:
        w.append(nh.from_array(np.array([1, 1, 2, 2], np.float32), "sc"))
        up = dict(mode="nearest", nearest_mode="floor", coordinate_transformation_mode="asymmetric")
        n += [h.make_node("Resize", ["c", "", "sc"], ["p"], **up), h.make_node("Resize", ["x", "", "sc"], ["x2"], **up)]
        size, part = 32, "x2"
    n += [h.make_node("Conv", [part, "w2"], ["d"]), h.make_node("Relu", ["p"], ["z"]), h.make_node("Concat", ["p", "d"], ["y"], axis=1)]
    m = forms._model(n, [h.make_tensor_value_info("x", T.FLOAT, [1, 32, 16, 16])],
                     [h.make_tensor_value_info("z", T.FLOAT, [1, 32, size, size]), h.make_tensor_value_info("y", T.FLOAT, [1, 64, size, size])], w)
    return m, r.uniform(-1, 1, (1, 32, 16, 16)).astype(np.float32)


@pytest.mark.parametrize("op", ["MaxPool", "Resize"])
def test_a_pool_behind_a_cancelled_transpose_keeps_its_scale(tmp_path, op):
    m, x = _behind_transposes(op)
    save(m, str(tmp_path / "m.onnx"))
    np.savez(tmp_path / "s.npz", in0=x)
    with contextlib.redirect_stdout(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args(x, tmp_path, "int8"))
    model = mpack.loads((tmp_path / "m.rnpu").read_bytes())
    ends = [(model["tensors"][n["in"][0]]["q"], model["tensors"][n["out"][0]]["q"]) for n in model["nodes"] if n["op"] in ("NpuPool", "NpuUpsample")]
    assert ends and all(a == b for a, b in ends)


@forms.board
@pytest.mark.parametrize("op", ["MaxPool", "Resize"])
def test_a_pool_behind_a_cancelled_transpose(tmp_path, op):
    m, x = _behind_transposes(op)
    got, _ = forms._compile_run(m, tmp_path, [x], _args(x, tmp_path, "int8"))
    for g, want in zip(got, forms._ort(m, [x])):  # (8 bits for ten times the range: a step is 0.03 of the smaller part's largest value)
        assert np.abs(g.reshape(want.shape) - want).max() < 0.15 * np.abs(want).max()


@pytest.mark.parametrize("seed", [5660, 5721])
def test_two_concats_have_a_slot_in_common(tmp_path, seed):
    """[a, b] lies inside [c, d, a, b]: the copy of a is made once."""
    m, x, _ = _graph(seed)
    save(m, str(tmp_path / "m.onnx"))
    np.savez(tmp_path / "s.npz", in0=x)
    with contextlib.redirect_stdout(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args(x, tmp_path, "fp16"))
    model = mpack.loads((tmp_path / "m.rnpu").read_bytes())
    made = [model["tensors"][t]["name"] for n in model["nodes"] if n["op"] == "NpuConv" for t in n["out"]]
    assert any(":slot" in t for t in made) and len(set(made)) == len(made)


def _plus_constant(how):
    """An activation's output behind a residual sum, cut or pooled, plus a constant map."""
    r = np.random.default_rng(3)
    w = [nh.from_array((r.standard_normal((o, i, 1, 1)) / np.sqrt(i)).astype(np.float32), k)
         for k, o, i in (("k0", 64, 32), ("k1", 64, 64), ("k2", 16, 32 if how == "Split" else 64))]
    w.append(nh.from_array(r.standard_normal((1, 1, 16, 16)).astype(np.float32), "m"))
    n = [h.make_node("Conv", ["x", "k0"], ["a"]), h.make_node("Conv", ["a", "k1"], ["b"]), h.make_node("Add", ["a", "b"], ["c"]),
         h.make_node("Sigmoid", ["c"], ["d"]),
         h.make_node("Split", ["d"], ["e", "f"], axis=1) if how == "Split" else h.make_node("MaxPool", ["d"], ["e"], kernel_shape=[3, 3], pads=[1] * 4),
         h.make_node("Add", ["e", "m"], ["g"]), h.make_node("Conv", ["g", "k2"], ["y"])]
    m = forms._model(n, [h.make_tensor_value_info("x", T.FLOAT, [1, 32, 16, 16])], [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 16, 16])], w)
    return m, r.uniform(-1, 1, (1, 32, 16, 16)).astype(np.float32)


@pytest.mark.parametrize("how", ["Split", "MaxPool"])
def test_a_constant_is_added_to_values(tmp_path, how):
    """The sum on the NPU was planned while the activation's output still had real values: it is the CPU's, not refused."""
    m, x = _plus_constant(how)
    save(m, str(tmp_path / "m.onnx"))
    np.savez(tmp_path / "s.npz", in0=x)
    with contextlib.redirect_stdout(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args(x, tmp_path, "fp16"))


@forms.board
@pytest.mark.parametrize("how", ["Split", "MaxPool"])
def test_a_constant_added_to_an_activation(tmp_path, how):
    m, x = _plus_constant(how)
    got, _ = forms._compile_run(m, tmp_path, [x], _args(x, tmp_path, "fp16"))
    want = forms._ort(m, [x])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < 0.01 * np.abs(want).max()


def test_a_difference_is_taken_in_one_unit(tmp_path):
    """A Split's part of a table's output minus a convolution of it: integers of the table's step, and real values."""
    m, x, _ = _graph(1622)
    save(m, str(tmp_path / "m.onnx"))
    np.savez(tmp_path / "s.npz", in0=x)
    with contextlib.redirect_stdout(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args(x, tmp_path, "fp16"))
    model = mpack.loads((tmp_path / "m.rnpu").read_bytes())
    for n in model["nodes"]:
        if n["op"] == "NpuDpu" and n["ew_cfg"] & ~0xF0000 == 0x108002C0 and len(n["in"]) == 2:
            assert len({model["tensors"][t]["q"][0] for t in n["in"] + n["out"]}) == 1


def _taken_back():
    """Abs on the NPU gives one input of the Max a table's step: the Max, written for the NPU a round before, is the CPU's again."""
    r = np.random.default_rng(2)
    sizes = {"k0": (8, 8, 1, 1), "k1": (8, 8, 1, 1), "k2": (8, 8, 3, 3), "k3": (16, 8, 1, 1), "k4": (16, 8, 1, 1), "k5": (16, 16, 1, 1),
             "m": (1, 1, 6, 18)}
    w = [nh.from_array((r.standard_normal(s) * (0.5 if k == "m" else 1 / np.sqrt(np.prod(s[1:])))).astype(np.float32), k) for k, s in sizes.items()]
    w.append(nh.from_array(np.array([1, 1, 2, 2], np.float32), "sc"))
    half = dict(kernel_shape=[2, 2], strides=[2, 2])
    up = dict(mode="nearest", nearest_mode="floor", coordinate_transformation_mode="asymmetric")
    n = [h.make_node("Conv", ["x", "k0"], ["t0"]), h.make_node("Conv", ["t0", "k1"], ["t1"]), h.make_node("Add", ["t0", "t1"], ["t2"]),
         h.make_node("Relu", ["t2"], ["t3"]), h.make_node("MaxPool", ["t3"], ["t4"], **half), h.make_node("Resize", ["t4", "", "sc"], ["t5"], **up),
         h.make_node("Conv", ["t5", "k2"], ["t6"], pads=[1] * 4), h.make_node("Sub", ["t6", "t5"], ["t7"]),
         h.make_node("MaxPool", ["t7"], ["t8"], **half), h.make_node("Resize", ["t8", "", "sc"], ["t9"], **up), h.make_node("Add", ["t9", "m"], ["t10"]),
         h.make_node("Abs", ["t7"], ["t11"]), h.make_node("MaxPool", ["t11"], ["t12"], **half), h.make_node("Resize", ["t12", "", "sc"], ["t13"], **up),
         h.make_node("Max", ["t10", "t13"], ["t14"]), h.make_node("Conv", ["t14", "k3"], ["t15"]), h.make_node("Conv", ["t11", "k4"], ["t16"]),
         h.make_node("Add", ["t15", "t16"], ["t17"]), h.make_node("Conv", ["t17", "k5"], ["y"])]
    m = forms._model(n, [h.make_tensor_value_info("x", T.FLOAT, [1, 8, 6, 18])], [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 6, 18])], w)
    return m, r.uniform(-1, 1, (1, 8, 6, 18)).astype(np.float32)


def test_an_operator_taken_back_does_not_stall_the_compiler(tmp_path):
    m, x = _taken_back()
    save(m, str(tmp_path / "m.onnx"))
    np.savez(tmp_path / "s.npz", in0=x)
    code = "import sys; from rnpu import __main__ as c; c.main(sys.argv[1:])"
    scripts = os.path.dirname(os.path.dirname(os.path.abspath(compiler.__file__)))
    path = os.pathsep.join(p for p in (scripts, os.environ.get("PYTHONPATH")) if p)
    subprocess.run([sys.executable, "-c", code, str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] +
                   _args(x, tmp_path, "fp16"), check=True, timeout=120, env=dict(os.environ, PYTHONPATH=path))


@forms.board
def test_an_operator_taken_back(tmp_path):
    m, x = _taken_back()
    got, _ = forms._compile_run(m, tmp_path, [x], _args(x, tmp_path, "fp16"))
    want = forms._ort(m, [x])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < 0.01 * np.abs(want).max()


@forms.board
def test_a_difference_of_two_units(tmp_path):
    m, x, _ = _graph(1622)
    got, _ = forms._compile_run(m, tmp_path, [x], _args(x, tmp_path, "fp16"))
    for g, want in zip(got, forms._ort(m, [x])):
        assert np.abs(g.reshape(want.shape) - want).max() < 0.01 * np.abs(want).max()


def test_a_product_of_two_tables_stays_in_range(tmp_path):
    m, x = _products()
    save(m, str(tmp_path / "m.onnx"))
    np.savez(tmp_path / "s.npz", in0=x)
    with contextlib.redirect_stdout(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args(x, tmp_path, "fp16"))
    model = mpack.loads((tmp_path / "m.rnpu").read_bytes())
    steps = [n["out_q"][0] for n in model["nodes"] if n["op"] == "NpuAdd" and n.get("mul")]
    largest = max(np.abs(v).max() for v in forms._ort(m, [x]))
    assert all(largest / s < 65504 for s in steps)


@forms.board
def test_a_product_of_two_tables(tmp_path):
    m, x = _products()
    got, _ = forms._compile_run(m, tmp_path, [x], _args(x, tmp_path, "fp16"))
    want = forms._ort(m, [x])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < 0.01 * np.abs(want).max()


@forms.board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("seeds", [range(k, k + 10) for k in range(0, 60, 10)], ids=lambda r: str(r.start))
def test_the_parts_have_their_own_values(tmp_path, monkeypatch, seeds, old, precision, core):
    clashes, refused = npu.clashes, 0
    if old:
        _as_before(monkeypatch)
    for seed in seeds:
        m, x, _ = _graph(seed)
        try:
            got, _ = forms._compile_run(m, tmp_path, [x], _args(x, tmp_path, precision), core=core)
        except AssertionError as e:  # (values an old file has lost: only where two tensors lie in one place)
            found = [k for k, *_ in clashes(mpack.loads((tmp_path / "m.rnpu").read_bytes()))]
            if not old or "compile this model again" not in str(e) or "two tensors in one place" not in found:
                raise
            refused += 1
            continue
        for g, want in zip(got, forms._ort(m, [x])):
            off = np.abs(g.reshape(want.shape) - want).max() / max(np.abs(want).max(), 1e-6)
            # (seed 26: a LayerNormalization over 8 channels magnifies the rounding to 8 bits where they are nearly equal;
            # 0.221 is what integer arithmetic gives, 0.008 without the rounding)
            assert off < ({26: 0.23}.get(seed, 0.15) if precision == "int8" else 0.01), (seed, off)
    assert refused <= 1  # (seed 21 in fp16: wrong with 0.13.0 too)
