"""A linear layer keeps its tensor on the NPU with the last axis as channels, a convolution the second one.
Each operator next to a linear layer, before and after it, and random chains of both: a tensor read the other
way round than it was made in gives other numbers. Mostly shapes with all sizes EQUAL: there the file loads
and only the values show it.

Needs onnx and onnxruntime. The values need build/npu_run on the board, or the program RCDL_NPU_RUN names;
without it the models are compiled, and the compiler's own check has to hold."""
import numpy as np
import pytest

from test_rnpu_broadcast import F, Net, h, judge, nh, ort, ROOT  # noqa: F401
import rnpu.__main__ as compiler
from rnpu import npu

BUILDS = {"cpu": ("cpu", ()), "fp16": ("fp16", ()), "int8 linear": ("int8", ("--int8-linear",))}
SHAPES = [(1, 8, 8, 8), (1, 4, 8, 8), (1, 16, 16, 16), (1, 8, 16, 32), (1, 8, 8), (1, 16, 16), (1, 16, 8), (1, 32, 32)]
ints = lambda *a: np.array(a, np.int64)  # noqa: E731


def operators(net, s):
    """{name: tensor -> tensor}: whatever the NPU has a form for, over each axis it can be over."""
    c, W, d = s[1], s[-1], len(s) - 2
    u = lambda *sh: net.k(net.rng.uniform(.5, 2, sh).astype(F))  # noqa: E731
    a = net.add
    ops = {
        "Conv": lambda x: conv(net, x, c),
        "Conv stride 2": lambda x: conv(net, x, c, strides=[2] * d),
        "Conv depthwise": lambda x: conv(net, x, c, group=c),
        "MaxPool": lambda x: a("MaxPool", [x], kernel_shape=[2] * d, strides=[2] * d),
        "AveragePool": lambda x: a("AveragePool", [x], kernel_shape=[2] * d, strides=[2] * d),
        "GlobalAveragePool": lambda x: a("GlobalAveragePool", [x]),
        "BatchNormalization": lambda x: a("BatchNormalization", [x, u(c), u(c), u(c), u(c)]),
        "InstanceNormalization": lambda x: a("InstanceNormalization", [x, u(c), u(c)]),
        "LayerNormalization": lambda x: a("LayerNormalization", [x, u(W), u(W)], axis=-1),
        "PRelu": lambda x: a("PRelu", [x, u(c, *[1] * d)]),
        "Relu": lambda x: a("Relu", [x]),
        "Sigmoid": lambda x: a("Sigmoid", [x]),
        "Mul [C,1..]": lambda x: a("Mul", [x, u(c, *[1] * d)]),
        "Add [C,1..]": lambda x: a("Add", [x, u(c, *[1] * d)]),
        "Mul [W]": lambda x: a("Mul", [x, u(W)]),
        "Add [H,1]": lambda x: a("Add", [x, u(s[-2], 1)]),
        "Mul map": lambda x: a("Mul", [x, u(1, 1, *s[2:])]),
        "Mul full": lambda x: a("Mul", [x, u(*s[1:])]),
        "Transpose last two": lambda x: a("Transpose", [x], perm=list(range(d)) + [d + 1, d]),
        "Slice": lambda x: a("Slice", [x, net.k(ints(1)), net.k(ints(3)), net.k(ints(2))]),
        "Pad": lambda x: a("Pad", [x, net.k(ints(*[0, 0] + [1] * d + [0, 0] + [1] * d))]),
        "Reshape": lambda x: a("Reshape", [x, net.k(ints(1, -1, W))]),
        "Concat 1": lambda x: a("Concat", [x, a("Relu", [x])], axis=1),
        "Concat -1": lambda x: a("Concat", [x, a("Relu", [x])], axis=-1),
        "Split 1": lambda x: a("Slice", [x, net.k(ints(0)), net.k(ints(c // 2)), net.k(ints(1))]),
    }
    for ax in range(1, d + 2):
        ops[f"Softmax {ax}"] = lambda x, ax=ax: a("Softmax", [x], axis=ax)
        ops[f"ReduceMean {ax}"] = lambda x, ax=ax: a("ReduceMean", [x], axes=[ax], keepdims=1)
        ops[f"ReduceSum {ax}"] = lambda x, ax=ax: a("ReduceSum", [x, net.k(ints(ax))], keepdims=1)
    if d == 2:
        ops["ReduceMean 2 3"] = lambda x: a("ReduceMean", [x], axes=[2, 3], keepdims=1)
        ops["Resize"] = lambda x: a("Resize", [x, "", net.k(np.array([1, 1, 2, 2], F))], mode="nearest",
                                    coordinate_transformation_mode="asymmetric", nearest_mode="floor")
        ops["DepthToSpace"] = lambda x: a("DepthToSpace", [x], blocksize=2)
        ops["ConvTranspose"] = lambda x: a("ConvTranspose", [x, net.k((net.rng.standard_normal((c, c, 2, 2)) / np.sqrt(c)).astype(F))],
                                           kernel_shape=[2, 2], strides=[2, 2])
        for p in ([0, 2, 3, 1], [0, 3, 1, 2], [0, 2, 1, 3]):
            ops[f"Transpose {p}"] = lambda x, p=p: a("Transpose", [x], perm=p)
    return ops


def conv(net, x, c, group=1, **kw):
    d = len(net.shape) - 2
    w = (net.rng.standard_normal((c, c // group) + (3,) * d) / np.sqrt(c // group * 3 ** d)).astype(F)
    return net.add("Conv", [x, net.k(w)], kernel_shape=[3] * d, pads=[1] * 2 * d, group=group, **kw)


def linear(net, x, W, N=None):
    return net.add("MatMul", [x, net.k((net.rng.standard_normal((W, N or W)) / np.sqrt(W)).astype(F))])


NAMES = list(operators(Net((1, 8, 8, 8), 0), (1, 8, 8, 8)))


def width(net, t):
    """The shape of tensor t."""
    g = h.make_graph(net.nodes, "g", [h.make_tensor_value_info("x", 1, net.shape)], [h.make_tensor_value_info(t, 1, None)], net.init)
    m = h.make_model(g, opset_imports=[h.make_opsetid("", 17)])
    m.ir_version = 8
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": np.zeros(net.shape, F)})[0].shape


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("op", NAMES)
def test_an_operator_next_to_a_linear_layer(op, build, tmp_path):
    precision, extra = BUILDS[build]
    for k, s in enumerate(SHAPES):
        for order in ("linear first", "linear, Relu first", "operator first", "between two"):
            net = Net(s, 7 * k + len(op))
            f = operators(net, s).get(op)
            if f is None:
                continue
            y = "x" if order == "operator first" else linear(net, "x", s[-1])
            if order == "operator first":
                y = conv(net, y, s[1])
            elif "Relu" in order:
                y = net.add("Relu", [y])
            y = f(y)
            if order in ("operator first", "between two"):
                t = width(net, y)
                if t[-1] < 2:
                    continue
                y = linear(net, y, t[-1])
            net.out.append((y, None))
            net.what.append(f"{list(s)} {op}, {order}")
            d = tmp_path / f"{k}{order[:9]}{order[-5:]}".replace(" ", "_").replace(",", "")
            d.mkdir()
            judge(net, precision, d, extra=extra)


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("seed", range(40))
def test_chains(seed, build, tmp_path):
    """Twelve operators by chance, half of them linear layers and convolutions, some a sum with an earlier tensor: a
    tensor then has readers of both kinds."""
    precision, extra = BUILDS[build]
    s = [(1, 8, 8, 8), (1, 16, 16, 16), (1, 8, 8), (1, 16, 16)][seed % 4]
    net = Net(s, 1000 + seed)
    ops = operators(net, s)
    same = [n for n in ops if n.split()[0] in ("Relu", "Sigmoid", "PRelu", "Mul", "Add", "Transpose", "BatchNormalization",
                                               "LayerNormalization", "Softmax")]
    seen, what = ["x"], []
    for _ in range(12):
        t = seen[-1] if net.rng.random() < .7 else seen[int(net.rng.integers(len(seen)))]
        kind = net.rng.random()
        if kind < .3:
            y, n = linear(net, t, s[-1]), "MatMul"
        elif kind < .55:
            y, n = conv(net, t, s[1]), "Conv"
        elif kind < .75 and len(seen) > 2:
            y, n = net.add("Add", [t, seen[int(net.rng.integers(1, len(seen)))]]), "Add"
        else:
            n = same[int(net.rng.integers(len(same)))]
            y = ops[n](t)
        seen.append(y)
        what.append(n)
    net.out.append((seen[-1], None))
    net.what.append(", ".join(what))
    judge(net, precision, tmp_path, extra=extra)


def test_the_check_refuses_two_layouts(tmp_path, monkeypatch):
    """What the plan's end must find, were an operator's layout taken wrongly: here the settling is left out."""
    net = Net((1, 8, 8, 8), 3)
    net.out.append((conv(net, linear(net, "x", 8), 8), None))
    net.what.append("MatMul, Conv")
    monkeypatch.setattr(npu, "settle_layouts", lambda P: None)
    with pytest.raises(SystemExit) as e:
        judge(net, "fp16", tmp_path)
    assert "channels first" in str(e.value)
