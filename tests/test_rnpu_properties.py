"""What an operator takes for granted of its input besides the shape. A tensor on the NPU may hold multiples of a
lookup table's step (fp16), be a slice of another's memory, a view of it in the other layout, or fp16 in an int8
model. Every operator here reads each of those: a wrong assumption gives other numbers from a file that loads.

Needs onnx and onnxruntime. The values need build/npu_run on the board, or the program RCDL_NPU_RUN names;
without it the models are compiled, and the compiler's own checks have to hold."""
import numpy as np
import pytest

from test_rnpu_broadcast import F, Net, compiler, h, judge, onnx
from test_rnpu_layout import ints, linear, width
from rnpu import mpack, npu, verify

BUILDS = {"fp16": ("fp16", ()), "fp16 legal": ("fp16", ("--legal", "all")), "int8": ("int8", ()),
          "int8 linear": ("int8", ("--int8-linear",))}
C = 16
ACTS = {"real": None, "Sigmoid": "Sigmoid", "Tanh": "Tanh", "HardSwish": "HardSwish"}


def conv(net, x, c, n=None, k=3, group=1):
    n = n or c
    d = len(width(net, x)) - 2 if x != "x" else 2
    w = (net.rng.standard_normal((n, c // group) + (k,) * d) / np.sqrt(c // group * k ** d)).astype(F)
    return net.add("Conv", [x, net.k(w)], kernel_shape=[k] * d, pads=[k // 2] * 2 * d, group=group)


def views(net):
    """{name: tensor -> tensor}: the ways to hand a map on that move or compute nothing much."""
    a, K = net.add, lambda *v: net.k(ints(*v))

    def cut(x, part, sizes, axis):
        out = [f"t{len(net.nodes)}_{k}" for k in range(len(sizes))]
        net.nodes.append(h.make_node("Split", [x, K(*sizes)], out, axis=axis))
        return out[part]
    return {
        "itself": lambda x: x,
        "transposed": lambda x: a("Transpose", [x], perm=[0, 2, 3, 1]),
        "tokens": lambda x: a("Reshape", [a("Transpose", [x], perm=[0, 2, 3, 1]), K(1, -1, C)]),
        "second half": lambda x: cut(x, 1, (8, 8), 1),
        "first half": lambda x: cut(x, 0, (8, 8), 1),
        "uneven part": lambda x: cut(x, 1, (5, 11), 1),
        "sliced": lambda x: a("Slice", [x, K(8), K(16), K(1)]),
        "joined": lambda x: a("Concat", [conv(net, "x", C), x], axis=1),
        "joined with 8": lambda x: a("Concat", [conv(net, x, C, n=8), x], axis=1),
        "pooled": lambda x: a("MaxPool", [x], kernel_shape=[2, 2], strides=[2, 2]),
        "doubled": lambda x: a("Resize", [x, "", net.k(np.array([1, 1, 2, 2], F))], mode="nearest",
                               coordinate_transformation_mode="asymmetric", nearest_mode="floor"),
        "token half": lambda x: cut(a("Transpose", [x], perm=[0, 2, 3, 1]), 1, (8, 8), 3),
    }


def readers(net, x, s):
    """{name: () -> tensor}: each operator over x of shape s."""
    a, r, K = net.add, net.rng, lambda *v: net.k(ints(*v))
    c, W, n = s[1], s[-1], len(s) - 2
    u = lambda *sh: net.k(r.uniform(.5, 2, sh).astype(F))  # noqa: E731
    pos = lambda: a("Add", [a("Abs", [x]), net.k(np.array(.25, F))])  # noqa: E731
    other = lambda: a("Tanh", [a("Mul", [x, u(1)])])  # noqa: E731
    ops = {
        "Conv": lambda: conv(net, x, c),
        "Conv depthwise": lambda: conv(net, x, c, group=c),
        "linear": lambda: linear(net, x, W),
        "linear, GELU": lambda: a("HardSwish", [linear(net, x, W)]),
        "Relu": lambda: a("Relu", [x]),
        "Tanh": lambda: a("Tanh", [x]),
        "LeakyRelu": lambda: a("LeakyRelu", [x], alpha=.2),
        "PRelu": lambda: a("PRelu", [x, u(c, *[1] * n)]),
        "Mul constant": lambda: a("Mul", [x, u(c, *[1] * n)]),
        "Add constant": lambda: a("Add", [x, u(c, *[1] * n)]),
        "Add number": lambda: a("Add", [x, u(1)]),
        "Mul map": lambda: a("Mul", [x, u(1, 1, *s[2:])]),
        "Add map": lambda: a("Add", [x, u(1, 1, *s[2:])]),
        "Mul itself": lambda: a("Mul", [x, x]),
        "Mul Relu": lambda: a("Mul", [x, a("Relu", [x])]),
        "Add Relu": lambda: a("Add", [x, a("Relu", [x])]),
        "Add other": lambda: a("Add", [x, other()]),
        "Mul other": lambda: a("Mul", [x, other()]),
        "Sub other": lambda: a("Sub", [x, other()]),
        "Max other": lambda: a("Max", [x, other()]),
        "Min Relu": lambda: a("Min", [x, a("Relu", [x])]),
        "Abs": lambda: a("Abs", [x]),
        "Floor": lambda: a("Add", [a("Mul", [a("Floor", [x]), net.k(np.array(.01, F))]), net.k(np.array(1, F))]),
        "Sqrt": lambda: a("Sqrt", [pos()]),
        "Reciprocal": lambda: a("Reciprocal", [pos()]),
        "Sqrt of it": lambda: a("Sqrt", [a("Relu", [x])]),
        "Softmax": lambda: a("Softmax", [x], axis=1),
        "Softmax last": lambda: a("Softmax", [x], axis=-1),
        "LayerNormalization": lambda: a("LayerNormalization", [x, u(W), u(W)], axis=-1),
        "InstanceNormalization": lambda: a("InstanceNormalization", [x, u(c), u(c)]),
        "GroupNorm": lambda: a("Reshape", [a("InstanceNormalization", [a("Reshape", [x, K(1, 4, -1)]), net.k(np.ones(4, F)),
                                                                       net.k(np.zeros(4, F))]), K(*s)]),
        "BatchNormalization": lambda: a("BatchNormalization", [x, u(c), u(c), u(c), u(c)]),
        "ReduceSum": lambda: a("ReduceSum", [x, K(1)], keepdims=1),
        "ReduceMean last": lambda: a("ReduceMean", [x], axes=[-1], keepdims=1),
        "Concat": lambda: a("Concat", [x, conv(net, x, c)], axis=1),
        "Concat of two": lambda: a("Concat", [a("Sigmoid", [x]), x], axis=1),
        "residual": lambda: a("LayerNormalization", [a("Add", [x, linear(net, x, W)]), u(W), u(W)], axis=-1),
        "attention": lambda: attention(net, x, s),
        "attention, table Q": lambda: attention(net, x, s, "Tanh"),
        "attention of it": lambda: attention(net, x, s, whole=True),
    }
    if n == 2:
        ops.update({
            "gated": lambda: a("Mul", [x, a("Sigmoid", [conv(net, a("GlobalAveragePool", [x]), c, k=1)])]),
            "as a gate": lambda: a("Mul", [conv(net, x, c), a("GlobalAveragePool", [x])]),
            "GlobalAveragePool": lambda: a("GlobalAveragePool", [x]),
            "AveragePool": lambda: a("AveragePool", [x], kernel_shape=[2, 2], strides=[2, 2]),
            "MaxPool": lambda: a("MaxPool", [x], kernel_shape=[2, 2], strides=[2, 2]),
            "ConvTranspose": lambda: a("ConvTranspose", [x, net.k((r.standard_normal((c, c, 2, 2)) / 4).astype(F))],
                                       kernel_shape=[2, 2], strides=[2, 2]),
            "DepthToSpace": lambda: a("DepthToSpace", [x], blocksize=2) if c % 4 == 0 else x,
        })
    return ops


def attention(net, x, s, act=None, whole=False):
    """Two heads over the last axis; act: an activation on the queries; whole: x is Q, K and V."""
    a, K, W, M = net.add, lambda *v: net.k(ints(*v)), s[-1], int(np.prod(s[1:-1]))
    if W % 16:
        return x
    D = W // 2 if W % 32 == 0 else 16
    heads = lambda t, p: a("Transpose", [a("Reshape", [t, K(1, M, 2, D)]), ], perm=p)  # noqa: E731
    p = [t if whole and W == 2 * D else linear(net, t, W, 2 * D) for t in [a("Reshape", [x, K(1, M, W)])] * 3]
    q = a(act, [p[0]]) if act else p[0]
    y = a("MatMul", [heads(q, [0, 2, 1, 3]), heads(p[1], [0, 2, 3, 1])])
    y = a("Softmax", [a("Mul", [y, net.k(np.array(D ** -.5, F))])], axis=-1)
    y = a("MatMul", [y, heads(p[2], [0, 2, 1, 3])])
    return a("Reshape", [a("Transpose", [y], perm=[0, 2, 1, 3]), K(1, M, 2 * D)])


_N = Net((1, C, 8, 16), 0)
VIEWS, READERS = list(views(_N)), list(readers(_N, "x", (1, C, 8, 16)))


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("view", VIEWS)
@pytest.mark.parametrize("reader", READERS)
def test_reader(reader, view, build, tmp_path):
    """Convolution, activation, view, the operator, and the last tensor read by a linear layer."""
    precision, extra = BUILDS[build]
    for act in ACTS:
        net = Net((1, C, 8, 16), len(reader) * 31 + len(view))
        t = conv(net, "x", C)
        t = views(net)[view](t if act == "real" else net.add(act, [t]))
        s = width(net, t)
        f = readers(net, t, s).get(reader)
        if f is None:
            continue
        y = f()
        W = width(net, y)[-1]
        net.out += [(linear(net, y, W) if W > 1 else y, None)]
        net.what += [f"{act}, {view} {list(s)}, {reader}"]
        d = tmp_path / act
        d.mkdir()
        judge(net, precision, d, extra=extra)


@pytest.mark.parametrize("build", ["fp16", "int8 linear"])
@pytest.mark.parametrize("op", ["Mul", "Add", "itself", "Mul [K]", "MatMul", "residual"])
@pytest.mark.parametrize("act", ["Sigmoid", "Tanh", "HardSwish", "Relu"])
def test_a_table_through_a_transpose(act, op, build, tmp_path):
    """The transposed output of an activation still holds multiples of the table's step."""
    precision, extra = BUILDS[build]
    for j, s in enumerate([(1, 8, 16), (1, 16, 8), (1, 16, 16), (1, 8, 16, 24), (1, 16, 8, 8), (1, 8, 8, 8)]):
        for perm in ([[0, 2, 1]] if len(s) == 3 else [[0, 2, 3, 1], [0, 1, 3, 2]]):
            for first in ("Conv", "MatMul"):
                net = Net(s, j)
                layer = lambda: net.add("Conv", [  # noqa: E731
                    "x", net.k((net.rng.standard_normal((s[1], s[1]) + (1,) * (len(s) - 2)) / np.sqrt(s[1])).astype(F))]) \
                    if first == "Conv" else linear(net, "x", s[-1])
                turn = lambda t: net.add("Transpose", [t], perm=perm)  # noqa: E731
                u, K = turn(net.add(act, [layer()])), s[perm[-1]]
                y = {"Mul": lambda: net.add("Mul", [u, turn(layer())]), "Add": lambda: net.add("Add", [u, turn(layer())]),
                     "itself": lambda: net.add("Mul", [u, u]),
                     "Mul [K]": lambda: net.add("Mul", [u, net.k(net.rng.uniform(.5, 1.5, K).astype(F))]),
                     "MatMul": lambda: u, "residual": lambda: net.add("Add", [u, linear(net, u, K)])}[op]()
                net.out.append((linear(net, y, K), None))
                net.what.append(f"{list(s)} {perm} {first}")
                d = tmp_path / f"{j}{first}{perm[-1]}"
                d.mkdir()
                judge(net, precision, d, extra=extra)


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("axis", [1, 2, 3, -1, None])
def test_softmax_below_opset_13(axis, build, tmp_path):
    """There it runs over every axis from its own on."""
    precision, extra = BUILDS[build]
    for k, s in enumerate([(1, C, 8, 16), (1, C, 1, 1), (1, C, 1, 16)]):
        net = Net(s, 5)
        y = net.add("Softmax", [conv(net, "x", C, k=1)], **({} if axis is None else {"axis": axis}))
        net.out.append((net.add("Mul", [y, net.k(np.array(8, F))]), None))
        net.what.append(f"{list(s)}")
        d = tmp_path / str(k)
        d.mkdir()
        judge(net, precision, d, opset=11, extra=extra)


@pytest.mark.parametrize("build", BUILDS)
def test_a_product_of_integers(build, tmp_path):
    """fp16 holds integers to 2048 only."""
    precision, extra = BUILDS[build]
    net = Net((1, 8, 16), 5)
    x = net.add("Cast", [net.add("Mul", ["x", net.k(np.array(9000, F))])], to=6)
    y = net.add("MatMul", [x, net.k(net.rng.integers(-3, 4, (16, 16)).astype(np.int32))])
    net.out.append((net.add("Cast", [y], to=1), None))
    net.what.append("MatMul int32")
    judge(net, precision, tmp_path, extra=extra)


@pytest.mark.parametrize("build", BUILDS)
@pytest.mark.parametrize("last", [False, True])
def test_a_merged_tensor_read_elsewhere(last, build, tmp_path):
    """Each tensor of a chain the compiler makes one operator of, read a second time or an output itself."""
    precision, extra = BUILDS[build]
    chains = {"map": ["Mul", "Add", "Relu"], "map, table": ["Sigmoid"], "tokens": ["Add", "Mul", "Tanh"], "SiLU": []}
    for name, ops in chains.items():
        for tap in range(len(ops) + 1):
            tokens = name == "tokens"
            net = Net((1, 8, 16) if tokens else (1, C, 8, 16), tap)
            t = [linear(net, "x", 16) if tokens else conv(net, "x", C)]
            for o in ops:
                c = [net.k(net.rng.uniform(.5, 2, (16,) if tokens else (C, 1, 1)).astype(F))] if o in ("Mul", "Add") else []
                t.append(net.add(o, [t[-1]] + c))
            y = t[-1]
            if name == "SiLU":
                y = net.add("Mul", [y, net.add("Sigmoid", [y])])
            net.out.append((y, None))
            if t[tap] != y:
                net.out.append((net.add("Neg", [t[tap]]) if last else t[tap], None))
            net.what += [f"{name} {tap}"] * len(net.out)
            d = tmp_path / f"{name}{tap}".replace(" ", "").replace(",", "")
            d.mkdir()
            judge(net, precision, d, extra=extra)


def _table_and_softmax(tmp_path):
    net = Net((1, C, 8, 16), 1)
    t = net.add("Sigmoid", [conv(net, "x", C)])
    net.out.append((conv(net, net.add("Softmax", [net.add("Add", [t, conv(net, "x", C)])], axis=1), C), None))
    net.what.append("")
    judge(net, "fp16", tmp_path)


def test_the_check_refuses_another_unit(tmp_path, monkeypatch):
    """Were an operator planned over real values and its input then given a unit."""
    real = npu.settle_layouts

    def later(P):
        real(P)
        P.f16s[next(op for op in P.ops if op.kind == "softmax").ins[0]] = 2.0 ** -12
    monkeypatch.setattr(npu, "settle_layouts", later)
    with pytest.raises(SystemExit) as e:
        _table_and_softmax(tmp_path)
    assert "multiples of" in str(e.value) or "in multiples" in str(e.value)


def _file(**kw):
    """Two convolutions' outputs in one buffer, then an addition of both slices."""
    t = lambda name, c, root=-1, off=0, fmt="f16", q=1.0: dict(  # noqa: E731
        name=name, shape=[1, c, 4, 4], where="npu", c=c, h=4, w=4, root=root, off=off, fmt=fmt, q=[q, 0])
    T = [dict(name="in", shape=[1, 16, 4, 4], where="cpu"), t("x", 16), t("both", 32), t("a", 16, 2, 0), t("b", 16, 2, 16),
         t("y", 16)]
    con = lambda o: {"op": "NpuConv", "in": [1], "out": [o], "fp16": 1, "in_c": 16, "in_h": 4, "in_w": 4,  # noqa: E731
                     "out_c": 16, "add": 0, "out_q": [1.0, 0], "weights": b""}
    N = [{"op": "CpuToNpu", "in": [0], "out": [1]}, con(3), con(4), {"op": "NpuAdd", "in": [3, 4], "out": [5]}]
    for k, v in kw.items():
        T[int(k[1])].update(v) if k[0] == "t" else N[int(k[1])].update(v)
    return {"inputs": [{"tensor": 0}], "tensors": T, "nodes": N}


@pytest.mark.parametrize("change,says", [
    ({}, None), (dict(n2={"out": [3]}), "already is"), (dict(n1={"in": [5]}), "before it is written"),
    (dict(t4={"off": 24}), "not a slice"), (dict(t4={"off": 12}), "inside a group"), (dict(t4={"q": [0.5, 0]}), "another unit"),
    (dict(t5={"q": [0.5, 0]}), "another unit"), (dict(t5={"fmt": "i8"}), "f16, the output i8"),
    (dict(n1={"fp16": 0}), "the convolution i8"), (dict(n1={"in_w": 8}), "another shape"), (dict(t3={"c": 8}), "other channels"),
    (dict(n1={"weights": np.array([np.inf], "<f2").tobytes()}), "past fp16"),
    (dict(n1={"act": npu.ACT_GELU}), "has no step"), (dict(t2={"root": 1}), "a slice"),
    (dict(t3={"off": 16, "c": 8}, t4={"off": 24, "c": 8}, n1={"out": [4], "out_c": 8}, n2={"out": [3], "out_c": 8}), "runs over"),
    (dict(n1={"out": [4]}, n2={"out": [3]}), None), (dict(n1={"out": [4]}, n2={"out": [3], "depthwise": 1}), "runs over"),
    (dict(n2={"depthwise": 1}), None)])
def test_the_finished_files_check(change, says):
    if says is None:
        return verify.verify(_file(**change))
    with pytest.raises(SystemExit) as e:
        verify.verify(_file(**change))
    assert says in str(e.value)


def test_a_table_needs_a_measured_range(tmp_path, monkeypatch):
    """An activation the sample never showed is given no table: its unit would be a guess."""
    real = npu.plan
    kinds = []

    def blind(g, *a, **k):
        am = k.get("amax")
        if am:
            k["amax"] = {t: v for t, v in am.items() if t != "t1"}
        P = real(g, *a, **k)
        kinds.append((P.f16s.get("t1"), [n.op for n in g.nodes]))
        return P
    monkeypatch.setattr(npu, "plan", blind)
    net = Net((1, C, 8, 16), 1)
    net.out.append((conv(net, net.add("Sigmoid", [conv(net, "x", C)]), C), None))
    net.what.append("")
    judge(net, "fp16", tmp_path)
    assert kinds and kinds[-1][0] is None


@pytest.mark.parametrize("build", ["fp16", "int8 linear"])
@pytest.mark.parametrize("size", [3e-4, 1e-2, 3e-2, 1.0, 50.0])
def test_a_layer_norm_of_any_size(size, build, tmp_path):
    """The mean of the squares is scaled into fp16's range: of small values by more than fp16 weights hold."""
    precision, extra = BUILDS[build]
    for k in (8, 32, 128):
        net = Net((1, 32, k), 3)
        x = net.add("Mul", [linear(net, "x", k), net.k(np.array(size, F))])
        net.out.append((net.add("LayerNormalization", [x, net.k(net.rng.uniform(.5, 2, k).astype(F)), net.k(net.rng.uniform(-1, 1, k).astype(F))],
                                axis=-1, epsilon=1e-12), None))
        net.what.append(f"{k}")
        d = tmp_path / str(k)
        d.mkdir()
        judge(net, precision, d, extra=extra)


def test_the_note_on_a_sample_that_is_small(tmp_path, capsys):
    """An activation's table ends at a few times what the sample showed: said, where it is near."""
    said = []
    for size in (1.0, 16.0, 20.0, 25.0, 30.0):  # (a step is a power of two: the room lies between 4.4 and 8.7 times)
        net = Net((1, C, 8, 16), 1)
        net.out.append((conv(net, net.add("HardSwish", [conv(net, net.add("Mul", ["x", net.k(np.array(size, F))]), C)]), C), None))
        net.what.append("")
        m = net.model(17)
        x = net.rng.uniform(-1, 1, net.shape).astype(F)
        onnx.save(m, str(tmp_path / "m.onnx"))
        np.savez(tmp_path / "s.npz", in0=x)
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "fp16", "--plain-input", "--input-type", "f32",
                       "--sample", str(tmp_path / "s.npz")])
        said.append("an input that goes further gives NaN" in capsys.readouterr().out)
    assert not said[0] and any(said) and not all(said[1:])


@pytest.mark.parametrize("change,says", [
    ({}, None), (dict(kh=17, kw=17), "a kernel of 17 x 17"), (dict(sh=8), "strides of 8"), (dict(dil=[32, 1]), "dilations of 32"),
    (dict(in_w=4096, in_h=64, in_c=512, kh=15, kw=15), "do not fit the convolution buffer")])
def test_what_the_runtime_would_refuse(change, says):
    m = _file()
    m["nodes"][1].update(dict(kh=1, kw=1, sh=1, sw=1, depthwise=0), **change)
    m["nodes"] = m["nodes"][:2]
    got = verify.limits(m)
    assert not got if says is None else (len(got) == 1 and says in got[0])


@pytest.mark.parametrize("behind", ["branch", "end"])
@pytest.mark.parametrize("factor", [False, True], ids=["", "factor"])
@pytest.mark.parametrize("act", ["", "Relu", "HardSwish", "Tanh"])
def test_a_layer_split_over_its_inputs(act, factor, behind, tmp_path):
    """--ksplit-linear: the slices' sum goes to the activation under a name of its own. (Fewer than 64 tokens stay whole.)"""
    net = Net((1, 72, 128), 5)
    y = net.add("Add", [linear(net, "x", 128, 48), net.k(net.rng.uniform(-1, 1, 48).astype(F))])
    if factor:
        y = net.add("Mul", [y, net.k(net.rng.uniform(.5, 2, 48).astype(F))])
    if act:
        y = net.add(act, [y])
    net.out.append((y, None))
    net.what.append("the layer")
    if behind == "branch":
        net.out += [(net.add("Add", [linear(net, y, 48), y]), None), (net.add("Transpose", [y], perm=[0, 2, 1]), None)]
        net.what += ["a layer and a sum", "a transpose"]
    judge(net, "fp16", tmp_path, 17, ("--ksplit-linear", "64"))
    ops = [n for n in mpack.loads((tmp_path / "m.rnpu").read_bytes())["nodes"] if n["op"] == "NpuConv" and n["in_c"] <= 32]
    assert len(ops) >= 4, "not split"


@pytest.mark.parametrize("shape", [(1, C, 8, 16), (1, C, 32)], ids=["2-D", "1-D"])
def test_equalize(shape, tmp_path):
    """--equalize: channels of very different size, balanced between two convolutions."""
    net = Net(shape, 3)
    n = len(shape) - 2
    uneven = np.logspace(-2, 0, C).reshape((-1,) + (1,) * (n + 1))
    k = lambda w: net.k(w.astype(F))  # noqa: E731
    w1, w2, w3 = (net.rng.standard_normal((C, c) + (1,) * n) / 4 for c in (C, 1, C))
    y = net.add("Relu", [net.add("Conv", ["x", k(w1 * uneven)])])
    y = net.add("Relu", [net.add("Conv", [y, k(w2)], group=C)])
    net.out.append((net.add("Conv", [y, k(w3 / uneven.swapaxes(0, 1))]), None))
    net.what.append("the last convolution")
    judge(net, "int8", tmp_path, 17, ("--equalize",))
