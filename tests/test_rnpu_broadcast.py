"""Operators with constants of every shape that broadcasts, on tensors of 1 to 5 axes whose sizes are
all EQUAL on purpose: there a constant taken for the wrong axis has the right number of values and
nothing but the result shows it. Right means onnxruntime's result; an int8 or fp16 model is allowed
its rounding, which is far below what a misplaced constant changes.

Needs onnx and onnxruntime (the compile env). The models run with build/npu_run on the board, or with
the program RCDL_NPU_RUN names; the first test needs neither."""
import contextlib
import io
import itertools
import os
import pathlib
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
from onnx import TensorProto as T, helper as h, numpy_helper as nh  # noqa: E402

import rnpu.__main__ as compiler  # noqa: E402
from rnpu import ir  # noqa: E402

RUN = os.environ.get("RCDL_NPU_RUN", str(ROOT / "build" / "npu_run"))
runs = pytest.mark.skipif(not os.path.exists(RUN), reason="no build/npu_run")
F = np.float32


def shapes(s, leading=False):
    """Every shape that broadcasts over `s`: each axis whole or 1, the first ones left out or not."""
    out = [tuple(d if k else 1 for d, k in zip(s[a:], keep))
           for a in range(len(s) + 1) for keep in itertools.product((0, 1), repeat=len(s) - a)]
    if leading:  # (more axes than the tensor: the result has them too)
        out.append((1,) + tuple(s))
    return sorted(set(out), key=lambda c: (len(c), c))


@pytest.mark.parametrize("rank", [2, 3, 4, 5])
def test_the_constants_taken_as_one_value_per_channel(rank):
    """Exactly those that broadcast so: numpy decides."""
    n = 4
    for s in ([1] + [n] * (rank - 1), [1, n] + [n + 1] * (rank - 2), [1, n] + [1] * (rank - 2)):
        g = ir.Graph.__new__(ir.Graph)
        g.shape = {"x": list(s)}
        for c in shapes(s) + [(1,) * (rank + 1), (n,) + (1,) * rank]:
            v = np.arange(1, 1 + int(np.prod(c)), dtype=F).reshape(c)
            g.consts = {"c": v}
            got = ir._per_channel(g, "c", "x")
            if v.size == 1:
                assert np.array_equal(got, [1.0] * n), (s, c)
            elif got is not None:
                assert np.array_equal(np.broadcast_to(v, s), np.broadcast_to(got.reshape([1, n] + [1] * (rank - 2)), s)), (s, c)
            elif len(c) <= rank:
                b = np.broadcast_to(v, s)
                assert any(np.ptp(b[0, k]) for k in range(n)), f"{c} on {s} is one value per channel, and was not taken"


class Net:
    """One input, one branch a constant's shape: a convolution (or a linear layer) of its own, the operator, for some
    an activation, for some another convolution."""

    def __init__(self, shape, seed):
        self.shape, self.rng = list(shape), np.random.default_rng(seed)
        self.nodes, self.init, self.out, self.what = [], [], [], []

    def k(self, a):
        self.init.append(nh.from_array(np.asarray(a), f"c{len(self.init)}"))
        return self.init[-1].name

    def add(self, op, ins, **a):
        self.nodes.append(h.make_node(op, ins, [f"t{len(self.nodes)}"], **a))
        return self.nodes[-1].output[0]

    def layer(self, x):
        s, r = self.shape, self.rng
        if len(s) in (3, 4):
            c, k = s[1], len(s) - 2
            w = (r.standard_normal((c, c) + (3,) * k) / np.sqrt(c * 3 ** k)).astype(F)
            return self.add("Conv", [x, self.k(w), self.k((r.standard_normal(c) * .1).astype(F))], kernel_shape=[3] * k, pads=[1] * 2 * k)
        w = (r.standard_normal((s[-1], s[-1])) / np.sqrt(s[-1])).astype(F)
        return self.add("MatMul", [x, self.k(w)])

    def end(self, y, what, shape=None):
        """The branch's tail, by chance: as it is, an activation, another layer."""
        t = int(self.rng.integers(3)) if shape is None else 0
        if t:
            y = self.add("Relu", [y]) if t == 1 else self.layer(y)
        self.out.append((y, shape or self.shape))
        self.what.append(what)

    def model(self, opset=17):
        g = h.make_graph(self.nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, self.shape)],
                         [h.make_tensor_value_info(o, T.FLOAT, s) for o, s in self.out], self.init)
        m = h.make_model(g, opset_imports=[h.make_opsetid("", opset)])
        m.ir_version = 8
        return m


def judge(net, precision, d, opset=17, extra=()):
    m = net.model(opset)
    x = net.rng.uniform(-1, 1, net.shape).astype(F)
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})
    f, r = str(d / "m.onnx"), str(d / "m.rnpu")
    onnx.save(m, f)
    np.save(d / "x.npy", x)
    np.savez(d / "s.npz", in0=x)
    (d / "list").write_text(str(d / "x.npy") + "\n")
    text = io.StringIO()
    with contextlib.redirect_stdout(text), contextlib.redirect_stderr(text):
        compiler.main([f, r, "--precision", precision, "--plain-input", "--input-type", "f32", "--sample", str(d / "s.npz")] +
                      (["--calib", str(d / "list")] if precision == "int8" else []) + list(extra))
    if not os.path.exists(RUN):
        return
    p = subprocess.run([RUN, r, "--core", "0", "--out", str(d / "o"), str(d / "x.npy")], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-400:]
    bad = []
    for k, (w, what) in enumerate(zip(want, net.what)):
        g = np.load(d / f"o{k}.npy").reshape(w.shape).astype(np.float64)
        amp = max(float(np.abs(w).max()), 1e-6)
        err = float(np.sqrt(np.mean((g - w) ** 2))) / amp  # (a misplaced constant: 0.1 and more)
        limit = {"cpu": 1e-5, "fp16": 5e-3, "int8": 3e-2}[precision]
        if not err <= (max(limit, 3e-2) if what.startswith("Quant") else limit):  # (a value on the edge of a step)
            bad.append(f"{what}: {err:.4f}")
    assert not bad, f"{len(bad)} of {len(want)} wrong: {bad[:12]}\n{text.getvalue()[-300:]}"


TENSORS = [(8,), (1, 8), (8, 8), (1, 8, 8), (8, 8, 8), (1, 8, 8, 8), (1, 16, 16, 16), (2, 2, 2, 2), (4, 4, 4, 4), (1, 4, 4, 4, 4)]
PRECISIONS = ["cpu", "fp16", "int8"]
name = lambda s: "x".join(map(str, s)) if isinstance(s, tuple) else None  # noqa: E731


@runs
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", TENSORS, ids=name)
@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "PRelu", "Less", "Where", "Mul Add", "Add Mul", "Div Sub", "Max Min"])
def test_two_operands(op, shape, precision, tmp_path):
    if op == "Less" and precision != "cpu":
        pytest.skip("rounding decides a comparison")
    net = Net(shape, sum(map(ord, op)) * 31 + sum(shape) + len(shape))
    for c in shapes(shape):
        for left in ((False,) if op == "PRelu" else (False, True)):
            y, what = net.layer("x") if len(shape) > 1 else "x", []
            for o in op.split():
                s = c if not what else shapes(shape)[net.rng.integers(len(shapes(shape)))]
                lo, hi = {"PRelu": (.05, .9), "Pow": (1, 3), "Max": (-.5, .5), "Min": (-.5, .5), "Less": (-.5, .5)}.get(o, (.5, 3))
                v = net.k(net.rng.uniform(lo, hi, s).astype(F))
                if o == "Pow" or (o == "Div" and left):  # (a base or divisor away from 0)
                    y = net.add("Add", [net.add("Abs", [y]), net.k(np.array(.5, F))])
                if o == "Less":
                    y = net.add("Cast", [net.add("Less", [v, y] if left else [y, v])], to=T.FLOAT)
                elif o == "Where":
                    q = net.k(net.rng.integers(0, 2, shapes(shape)[net.rng.integers(len(shapes(shape)))]).astype(bool))
                    y = net.add("Where", [q, v, y] if left else [q, y, v])
                else:
                    y = net.add(o, [v, y] if left else [y, v])
                what.append(f"{o} {list(s)}")
            net.end(y, ("constant first " if left else "") + ", ".join(what))
    judge(net, precision, tmp_path)


@runs
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("shape", [s for s in TENSORS if len(s) >= 2], ids=name)
def test_operators_with_parameters(shape, precision, tmp_path):
    """Normalisations, bounds, products and quantisers: their scales, biases and steps along each axis they may lie."""
    net, n, r = Net(shape, 5 + sum(shape)), shape[-1], len(shape)

    def u(s, a=.5, b=2):
        return net.k(net.rng.uniform(a, b, s).astype(F))
    for ax in range(1, r):  # (the scale and the bias may be any shape that broadcasts)
        for c in shapes(shape):
            net.end(net.add("LayerNormalization", [net.layer("x"), u(c), u(c)], axis=ax - r), f"LayerNormalization axis {ax - r} {list(c)}")
    if r >= 3:
        c = shape[1]
        net.end(net.add("BatchNormalization", [net.layer("x"), u(c), u(c), u(c), u(c)]), "BatchNormalization")
        net.end(net.add("InstanceNormalization", [net.layer("x"), u(c), u(c)]), "InstanceNormalization")
    for lo, hi in ((-.2, .3), (-.2, None), (None, .3)):
        net.end(net.add("Clip", [net.layer("x"), "" if lo is None else net.k(np.array(lo, F)), "" if hi is None else net.k(np.array(hi, F))]), f"Clip {lo} {hi}")
    if r == 2:
        for c in shapes(shape):
            for tb in (0, 1):
                net.end(net.add("Gemm", [net.layer("x"), u((n, n)), u(c)], transB=tb), f"Gemm transB {tb} C {list(c)}")
    for c in ((n, n), (n,)) + ((shape[:-1] + (n,),) if r > 2 else ()):
        net.end(net.add("MatMul", [net.layer("x"), u(c, -1, 1)]), f"MatMul {list(c)}", list(shape[:-1]) if c == (n,) else None)
    for ax in [None] + list(range(r)) if precision != "int8" else []:  # (a DequantizeLinear makes it a model quantised before)
        c = () if ax is None else (shape[ax],)
        a = {} if ax is None else {"axis": ax}
        s, z = u(c, .01, .03), net.k(net.rng.integers(100, 156, c).astype(np.uint8))
        q = net.add("QuantizeLinear", [net.layer("x"), s, z], **a)
        net.end(net.add("DequantizeLinear", [q, s, z], **a), f"QuantizeLinear axis {ax}")
    judge(net, precision, tmp_path)


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("after", ["BatchNormalization", "Mul"])
def test_a_convolution_without_kernel_shape(after, precision, tmp_path):
    """The attribute is optional, the weights have the sizes; also where what follows went into them."""
    net = Net((1, 8, 8, 8), 29)
    v = lambda *s: net.k(net.rng.uniform(.5, 2, s).astype(F))  # noqa: E731
    y = net.add("Conv", ["x", net.k((net.rng.standard_normal((8, 8, 3, 3)) / 9).astype(F))], pads=[1] * 4)
    y = net.add(after, [y] + ([v(8) for _ in range(4)] if after == "BatchNormalization" else [v(8, 1, 1)]))
    net.out.append((y, None))
    net.what.append(f"Conv, {after}")
    judge(net, precision, tmp_path)


@runs
@pytest.mark.parametrize("extra", [(), ("--legal", "all")], ids=["", "legal all"])
@pytest.mark.parametrize("precision", ["fp16", "int8"])
@pytest.mark.parametrize("op", ["Max", "Min"])
def test_a_bound_for_each_element(op, precision, extra, tmp_path):
    """legal.py's form of it (x + relu(c - x)) takes one value per channel."""
    for i, shape in enumerate([(1, 16, 16, 16), (1, 8, 8, 8)]):
        net = Net(shape, 41 + i)
        for c in shapes(shape):
            net.out.append((net.add(op, [net.layer("x"), net.k(net.rng.uniform(-.5, .5, c).astype(F))]), None))
            net.what.append(f"{op} {list(c)}")
        (tmp_path / str(i)).mkdir()
        judge(net, precision, tmp_path / str(i), extra=extra)


@runs
@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("two", [False, True], ids=["one scale", "two scales"])
@pytest.mark.parametrize("shape,axis", [((1, 8, 8), -1), ((1, 16, 16), -1), ((1, 8, 8, 8), -1), ((1, 8, 8), 1), ((1, 16, 16, 16), 1)], ids=str)
def test_a_layer_norm_written_out(shape, axis, two, precision, tmp_path):
    """Its scale and bias after it; with two scales one normalisation feeds two products, as in an adaptive one."""
    for tokens in ((False, True) if axis == -1 else (False,)):
        for i, c in enumerate(shapes(shape)):
            net = Net(shape, 23 + i)
            a, u = net.add, lambda: net.k(net.rng.uniform(.5, 2, c).astype(F))  # noqa: E731
            K = shape[-1]
            x = a("MatMul", ["x", net.k((net.rng.standard_normal((K, K)) / np.sqrt(K)).astype(F))]) if tokens else net.layer("x")
            d = a("Sub", [x, a("ReduceMean", [x], axes=[axis], keepdims=1)])
            v = a("ReduceMean", [a("Pow", [d, net.k(F(2))])], axes=[axis], keepdims=1)
            y = a("Div", [d, a("Sqrt", [a("Add", [v, net.k(F(1e-5))])])])
            y, z = a("Add", [a("Mul", [y, u()]), u()]), a("Mul", [y, u()]) if two else None
            net.out.append((a("Add", [y, z]) if two else y, None))
            net.what.append(f"{'tokens' if tokens else 'map'}, constants {list(c)}")
            e = tmp_path / f"{i}{tokens}"
            e.mkdir()
            judge(net, precision, e)


@pytest.mark.parametrize("groups", [1, 4])
@pytest.mark.parametrize("shape", [(1, 16, 16, 16), (1, 16, 16)], ids=name)
def test_a_group_norm_written_out(shape, groups, tmp_path):
    """Its scale and bias, where fp16 takes the whole of it as one operator (npu._groupnorm)."""
    n, k = shape[1], len(shape) - 2
    for i, c in enumerate(shapes(shape)):
        net = Net(shape, 11 + i)
        u, a, ax = lambda: net.k(net.rng.uniform(.5, 2, c).astype(F)), net.add, list(range(2, 3 + k))  # noqa: E731
        r = a("Reshape", [net.layer("x"), net.k(np.array([1, groups, n // groups] + list(shape[2:]), np.int64))])
        d = a("Sub", [r, a("ReduceMean", [r], axes=ax, keepdims=1)])
        v = a("ReduceMean", [a("Pow", [d, net.k(F(2))])], axes=ax, keepdims=1)
        q = a("Div", [d, a("Sqrt", [a("Add", [v, net.k(F(1e-5))])])])
        y = a("Add", [a("Mul", [a("Reshape", [q, net.k(np.array(shape, np.int64))]), u()]), u()])
        net.out.append((net.layer(y), None))
        net.what.append(f"group norm, scale and bias {list(c)}")
        (tmp_path / str(i)).mkdir()
        judge(net, "fp16", tmp_path / str(i))


@pytest.mark.parametrize("shape", [(1, 16, 16), (1, 32, 16)], ids=name)
def test_a_layer_scale_into_a_residual_sum(shape, tmp_path):
    """--int8-linear: x + scale * f(x) between LayerNorms, the sum kept in fp16 (npu's stream_add)."""
    K = shape[-1]
    for i, c in enumerate(shapes(shape)):
        for left in (False, True):
            net = Net(shape, 17 + i)
            a, g = net.add, net.k(net.rng.uniform(.2, 2, c).astype(F))
            norm = lambda t: a("LayerNormalization", [t, net.k(np.ones(K, F)), net.k(np.zeros(K, F))], axis=-1)  # noqa: E731
            lin = lambda t, m, n: a("MatMul", [t, net.k((net.rng.standard_normal((m, n)) / np.sqrt(m)).astype(F))])  # noqa: E731
            f = lin(a("Relu", [lin(norm("x"), K, 2 * K)]), 2 * K, K)
            s = a("Add", ["x", a("Mul", [g, f] if left else [f, g])])
            s = a("Add", [s, a("Mul", [lin(norm(s), K, K), g])])
            net.out.append((lin(norm(s), K, K), None))
            net.what.append(f"layer scale {list(c)}")
            (tmp_path / f"{i}{left}").mkdir()
            judge(net, "int8", tmp_path / f"{i}{left}", extra=["--int8-linear"])


@pytest.mark.parametrize("precision", PRECISIONS)
def test_a_gemm_over_token_rows(precision, tmp_path):
    """Reshape to [M, K], Gemm, back: one linear layer over the tokens (ir.gemm_on_tokens), if its bias is one a column."""
    shape = (1, 16, 16)
    for i, c in enumerate(shapes(shape[1:])):
        net = Net(shape, 23 + i)
        w = net.k((net.rng.standard_normal((16, 16)) / 4).astype(F))
        t = net.add("Reshape", [net.add("MatMul", ["x", w]), net.k(np.array([-1, 16], np.int64))])
        y = net.add("Gemm", [t, w, net.k(net.rng.uniform(.5, 2, c).astype(F))])
        net.out.append((net.add("Relu", [net.add("Reshape", [y, net.k(np.array(shape, np.int64))])]), None))
        net.what.append(f"Gemm over tokens, bias {list(c)}")
        (tmp_path / str(i)).mkdir()
        judge(net, precision, tmp_path / str(i))


BATCH_OPS = {
    "Conv": lambda n, x, s: n.layer(x),
    "Conv 1x1": lambda n, x, s: n.add("Conv", [x, n.k(n.rng.uniform(-1, 1, (8, s[1], 1, 1)).astype(F))], kernel_shape=[1, 1]),
    "Conv depthwise": lambda n, x, s: n.add("Conv", [x, n.k(n.rng.uniform(-1, 1, (s[1], 1, 3, 3)).astype(F))], kernel_shape=[3, 3], pads=[1] * 4, group=s[1]),
    "ConvTranspose k2 s2": lambda n, x, s: n.add("ConvTranspose", [x, n.k(n.rng.uniform(-1, 1, (s[1], 8, 2, 2)).astype(F))], kernel_shape=[2, 2], strides=[2, 2]),
    "ConvTranspose k4 s2": lambda n, x, s: n.add("ConvTranspose", [x, n.k(n.rng.uniform(-1, 1, (s[1], 8, 4, 4)).astype(F))], kernel_shape=[4, 4], strides=[2, 2], pads=[1] * 4),
    "MaxPool": lambda n, x, s: n.add("MaxPool", [x], kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4),
    "AveragePool": lambda n, x, s: n.add("AveragePool", [x], kernel_shape=[2, 2], strides=[2, 2]),
    "AveragePool padded": lambda n, x, s: n.add("AveragePool", [x], kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4),
    "GlobalAveragePool": lambda n, x, s: n.add("GlobalAveragePool", [x]),
    "ReduceMean": lambda n, x, s: n.add("ReduceMean", [x], axes=[2, 3], keepdims=1),
    "Resize": lambda n, x, s: n.add("Resize", [x, "", n.k(np.array([1, 1, 2, 2], F))], mode="nearest", coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
    "Resize linear": lambda n, x, s: n.add("Resize", [x, "", n.k(np.array([1, 1, 2, 2], F))], mode="linear"),
    "BatchNormalization": lambda n, x, s: n.add("BatchNormalization", [x] + [n.k(n.rng.uniform(.5, 2, s[1]).astype(F)) for _ in range(4)]),
    "PRelu": lambda n, x, s: n.add("PRelu", [x, n.k(n.rng.uniform(.1, .9, (s[1], 1, 1)).astype(F))]),
    "Sigmoid": lambda n, x, s: n.add("Sigmoid", [x]),
    "HardSwish": lambda n, x, s: n.add("HardSwish", [x]),
    "Add": lambda n, x, s: n.add("Add", [x, n.layer(x)]),
    "Concat": lambda n, x, s: n.add("Concat", [x, n.layer(x)], axis=1),
    "Softmax": lambda n, x, s: n.add("Softmax", [x], axis=1),
    "DepthToSpace": lambda n, x, s: n.add("DepthToSpace", [x], blocksize=2),
    "Transpose": lambda n, x, s: n.add("Transpose", [x], perm=[0, 2, 3, 1]),
}


@pytest.mark.parametrize("precision", PRECISIONS)
@pytest.mark.parametrize("batch", [2, 3, 4, 8, 9])
@pytest.mark.parametrize("op", BATCH_OPS)
def test_a_batch(op, batch, precision, tmp_path):
    """Each operator the NPU has a form for, over a batch: on the input, after a layer and before one. It compiles, and
    is right where the models can run."""
    s = (batch, 4, 8, 8)
    net = Net(s, 13 + batch)
    for x in ("x", net.layer("x")):
        y = BATCH_OPS[op](net, x, s)
        net.out.append((y, None))
        net.what.append(op)
        net.out.append((net.add("Relu", [y]), None))
        net.what.append(op + ", Relu")
    judge(net, precision, tmp_path)


@runs
@pytest.mark.parametrize("op", ["Sub", "Div"])
@pytest.mark.parametrize("c", [(16,), (1, 16), (16, 1), (16, 1, 1)], ids=name)
def test_the_runtimes_int8_table(op, c, tmp_path, monkeypatch):
    """c - x and c / x between two int8 convolutions, one table a channel in the runtime: only for a value per channel.
    The file as the compilers up to 0.13.0 wrote it, a [16] along the width as it is."""
    monkeypatch.setattr(ir, "last_axis_constants", lambda g: None)
    net = Net((1, 16, 16, 16), 7)
    y = net.layer("x")
    if op == "Div":
        y = net.add("Add", [net.add("Relu", [y]), net.k(np.array(1, F))])
    y = net.add(op, [net.k(net.rng.uniform(.5, 3, c).astype(F)), y])
    y = net.layer(y)
    net.end(y, f"{op} {list(c)}", net.shape)
    judge(net, "int8", tmp_path)


@pytest.mark.parametrize("left", [False, True], ids=["last", "first"])
@pytest.mark.parametrize("op", ["Add", "Sub", "Mul", "Div"])
def test_older_runtimes_read_an_int8_models_constants_right(op, left, tmp_path):
    """Up to 0.13.0 the runtime's int8 table takes a [C] beside a [1, C, H, C] map for a value per channel, so the
    compiler writes no such constant: a [1, C] says the same, and is read right."""
    from rnpu import mpack
    net = Net((1, 16, 16, 16), 11)
    y = net.add("MaxPool", [net.layer("x")], kernel_shape=[3, 3], pads=[1] * 4)  # (nothing before it to fold into)
    if op == "Div":
        y = net.add("Sigmoid", [y])
    c = net.k(net.rng.uniform(.5, 3, 16).astype(F))
    net.end(net.layer(net.add(op, [c, y] if left else [y, c])), op, net.shape)
    onnx.save(net.model(), str(tmp_path / "m.onnx"))
    np.save(tmp_path / "x.npy", net.rng.uniform(-1, 1, net.shape).astype(F))
    (tmp_path / "list").write_text(str(tmp_path / "x.npy") + "\n")
    with contextlib.redirect_stdout(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "int8", "--plain-input", "--input-type", "f32",
                       "--calib", str(tmp_path / "list")])
    m = mpack.loads((tmp_path / "m.rnpu").read_bytes())
    seen = [list(m["tensors"][i]["shape"]) for n in m["nodes"] if n["op"] == op for i in n["in"] if i >= 0 and "data" in m["tensors"][i]]
    assert seen == [[1, 16]], seen
