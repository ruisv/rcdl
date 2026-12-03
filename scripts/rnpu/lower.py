# SPDX-License-Identifier: Apache-2.0
"""From the compiler's graph to the runtime's: tensors with static shapes,
and nodes whose attributes say everything the kernel needs, so the runtime
does no shape inference. CPU nodes keep their ONNX names (the kernels are
src/npu/cpu_ops.cc); NPU nodes are lowered in npu.py.

Every CPU tensor is float32 at run time, whatever its ONNX type: integers
(indices, masks) are exact in it far past any shape this backend sees.
"""
import numpy as np

from .ir import die

UNARY = {"Relu", "Sigmoid", "Tanh", "Exp", "Log", "Sqrt", "Abs", "Neg", "Erf", "Sin", "Cos", "Floor", "Ceil",
         "Round", "Reciprocal", "Softplus", "Softsign", "Not", "HardSwish", "Sign", "IsNaN", "IsInf", "Tan",
         "Atan", "Asin", "Acos", "Sinh", "Cosh", "Mish", "Acosh", "Asinh", "Atanh"}
BINARY = {"Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Equal", "Greater", "Less", "GreaterOrEqual",
          "LessOrEqual", "And", "Or", "Xor", "Mod", "PRelu", "Sum", "Mean", "BitwiseAnd", "BitwiseOr", "BitwiseXor"}
REDUCE = {"ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceL2", "ReduceL1",
          "ReduceSumSquare", "ReduceLogSumExp"}
COPY = {"Reshape", "Flatten", "Squeeze", "Unsqueeze", "Identity"}

INT_TYPES = (np.int8, np.int16, np.int32, np.int64, np.uint8, np.uint16, np.uint32, np.uint64)


class Emitter:
    """Collects the runtime graph: tensors by name, nodes in order."""

    def __init__(self, g):
        self.g = g
        self.ids = {}
        self.tensors = []
        self.nodes = []

    def tensor(self, name, **extra):
        if name in self.ids:
            t = self.tensors[self.ids[name]]
            t.update(extra)
            return self.ids[name]
        g = self.g
        shape = [int(d) for d in g.shape.get(name, np.shape(g.consts[name]) if name in g.consts else [])]
        t = {"name": name, "shape": shape, "where": "cpu"}
        if name in g.consts:
            t["data"] = np.asarray(g.consts[name]).astype(np.float32).reshape(-1)
        t.update(extra)
        self.ids[name] = len(self.tensors)
        self.tensors.append(t)
        return self.ids[name]

    def node(self, op, inputs, outputs, **attrs):
        # An output the model leaves out has no tensor: none at the end, and no
        # kernel is given one it would write past (an LSTM whose Y nobody asked
        # for got one float, and wrote the sequence there).
        outputs = list(outputs)
        while outputs and not outputs[-1]:
            outputs.pop()
        if not all(outputs):
            die(f"{op}: an output left out before another")
        self.nodes.append({"op": op, "in": [self.tensor(i) if i else -1 for i in inputs],
                           "out": [self.tensor(o) for o in outputs], **attrs})


def _ints(g, name, what):
    if name not in g.consts:
        die(f"{what} must be a constant")
    return [int(v) for v in np.asarray(g.consts[name]).reshape(-1)]


def _floats(g, name):
    return [float(v) for v in np.asarray(g.consts[name]).reshape(-1)]


def _axis(a, rank):
    return a + rank if a < 0 else a


def _spatial2d(n, g, x, kname="kernel_shape"):
    """Kernel, strides, pads (t, l, b, r), dilations of a 1-D or 2-D window
    op, as 2-D (a 1-D one is 1 x k)."""
    rank = len(g.shape[x]) - 2
    if rank not in (1, 2):
        die(f"{n.name}: {n.op} over {rank} spatial dimensions is not supported")
    k = list(n.attr(kname) or g.shape[n.inputs[1]][2:] if len(n.inputs) > 1 else n.attr(kname))
    s = list(n.attr("strides", [1] * rank))
    d = list(n.attr("dilations", [1] * rank))
    p = list(n.attr("pads", [0] * (2 * rank)))
    ap = n.attr("auto_pad", "NOTSET")
    if ap in ("SAME_UPPER", "SAME_LOWER"):
        p = []
        for i in range(rank):
            inp, out = g.shape[x][2 + i], -(-g.shape[x][2 + i] // s[i])
            tot = max(0, (out - 1) * s[i] + (k[i] - 1) * d[i] + 1 - inp)
            lo = tot // 2 if ap == "SAME_UPPER" else tot - tot // 2
            p.append((lo, tot - lo))
        p = [a for a, _ in p] + [b for _, b in p]
    elif ap == "VALID":
        p = [0] * (2 * rank)
    if rank == 1:
        return [1, k[0]], [1, s[0]], [0, p[0], 0, p[1]], [1, d[0]]
    return k, s, [p[0], p[1], p[2], p[3]], d


def cpu_node(em, n):
    """Emits ONNX node `n` as a CPU node."""
    g = em.g
    op, ins, outs = n.op, n.inputs, n.outputs
    x = ins[0] if ins else None
    rank = len(g.shape.get(x, [])) if x else 0

    if op == "IsInf":
        return em.node(op, ins[:1], outs, positive=int(n.attr("detect_positive", 1)),
                       negative=int(n.attr("detect_negative", 1)))
    if op in UNARY:
        return em.node(op, ins[:1], outs[:1])
    if op in ("LeakyRelu", "Elu", "Celu", "ThresholdedRelu"):
        return em.node(op, ins[:1], outs, alpha=float(n.attr("alpha", 0.01 if op == "LeakyRelu" else 1.0)))
    if op == "Selu":
        return em.node(op, ins[:1], outs, alpha=float(n.attr("alpha", 1.67326319217681884765625)),
                       gamma=float(n.attr("gamma", 1.05070102214813232421875)))
    if op == "HardSigmoid":
        return em.node(op, ins[:1], outs, alpha=float(n.attr("alpha", 0.2)), beta=float(n.attr("beta", 0.5)))
    if op == "Gelu":
        return em.node(op, ins[:1], outs, tanh=int(n.attr("approximate", "none") == "tanh"))
    if op == "Clip":
        lo, hi = n.attr("min", -np.inf), n.attr("max", np.inf)
        if len(ins) > 1 and ins[1]:
            lo = _floats(g, ins[1])[0]
        if len(ins) > 2 and ins[2]:
            hi = _floats(g, ins[2])[0]
        return em.node(op, ins[:1], outs, min=float(lo), max=float(hi))
    if op == "Cast":
        to = np.dtype(__import__("onnx").helper.tensor_dtype_to_np_dtype(n.attr("to")))
        kind = "bool" if to == np.bool_ else "int" if to.type in INT_TYPES else "float"
        return em.node(op, ins, outs, to=kind)
    if op in ("BitwiseAnd", "BitwiseOr", "BitwiseXor", "BitwiseNot", "BitShift") and \
            np.dtype(g.dtype[x]).itemsize > 2:
        # (the CPU's tensors are float32: exact to 24 bits)
        die(f"{n.name}: {op} of {np.dtype(g.dtype[x])}")
    if op in BINARY:
        if op in ("Sum", "Mean", "Max", "Min") and len(ins) != 2:
            if len(ins) == 1:
                return em.node("Identity", ins, outs)
            # (two at a time; a mean is the sum over their number)
            acc = ins[0]
            two = "Add" if op in ("Sum", "Mean") else op
            for j, t in enumerate(ins[1:]):
                last = j == len(ins) - 2
                o = outs[0] if last and op != "Mean" else f"{outs[0]}::v{j}"
                if o not in g.shape:
                    g.shape[o] = list(np.broadcast_shapes(tuple(g.shape[acc]), tuple(g.shape[t])))
                    g.dtype[o] = g.dtype.get(outs[0], np.dtype(np.float32))
                em.node(two, [acc, t], [o])
                acc = o
            if op != "Mean":
                return None
            c = f"{outs[0]}::n"
            g.consts[c] = np.array(len(ins), np.float32)
            g.shape[c], g.dtype[c] = [], np.dtype(np.float32)
            return em.node("Div", [acc, c], outs)
        extra = {"fmod": int(n.attr("fmod", 0))} if op == "Mod" else {}
        if op == "Div" and np.issubdtype(np.dtype(g.dtype.get(outs[0], np.float32)), np.integer):
            extra["integer"] = 1
        return em.node(op, ins, outs, **extra)
    if op == "Where":
        return em.node(op, ins, outs)
    if op in REDUCE:
        if len(ins) > 1 and ins[1]:
            axes = _ints(g, ins[1], f"{n.name}: the axes")
        else:
            axes = n.attr("axes")
        if not axes:
            axes = [] if n.attr("noop_with_empty_axes", 0) else list(range(rank))
        return em.node(op, ins[:1], outs, axes=sorted(_axis(a, rank) for a in axes))
    if op in ("ArgMax", "ArgMin"):
        return em.node(op, ins, outs, axis=_axis(n.attr("axis", 0), rank),
                       last=int(n.attr("select_last_index", 0)))
    if op in ("Softmax", "LogSoftmax", "Hardmax"):
        legacy = g.opset < 13
        axis = _axis(n.attr("axis", 1 if legacy else -1), rank)
        return em.node(op, ins, outs, axis=axis, flatten=int(legacy))
    if op == "LayerNormalization":
        return em.node(op, ins, outs[:1], axis=_axis(n.attr("axis", -1), rank),
                       epsilon=float(n.attr("epsilon", 1e-5)))
    if op == "InstanceNormalization":
        return em.node(op, ins, outs, epsilon=float(n.attr("epsilon", 1e-5)))
    if op == "BatchNormalization":
        return em.node(op, ins[:5], outs[:1], epsilon=float(n.attr("epsilon", 1e-5)))
    if op == "LpNormalization":
        return em.node(op, ins, outs, axis=_axis(n.attr("axis", -1), rank), p=int(n.attr("p", 2)))
    if op == "MatMul":
        w16 = {"w16": 1} if n.attr("rnpu_w16", 0) else {}  # (constant [K, N] weights against a few rows: read in fp16)
        return em.node(op, ins, outs, **w16)
    if op == "Gemm":
        w16 = {"w16": 1} if n.attr("rnpu_w16", 0) else {}  # (its constant weights read in fp16: an fp16 build's)
        return em.node(op, ins, outs, alpha=float(n.attr("alpha", 1.0)), beta=float(n.attr("beta", 1.0)),
                       transA=int(n.attr("transA", 0)), transB=int(n.attr("transB", 0)), **w16)
    if op in ("Conv", "ConvTranspose"):
        k, s, p, d = _spatial2d(n, g, x)
        extra = {}
        if op == "ConvTranspose":
            extra["output_padding"] = list(n.attr("output_padding", [0, 0]))
            if n.attr("output_shape") is not None or n.attr("auto_pad", "NOTSET") != "NOTSET":
                # (as ir.canonical_deconv, which leaves none of them in a
                # graph it has seen) Output shape is known: the begin pads.
                rk = len(g.shape[x]) - 2
                out = g.shape[outs[0]][2:]
                inn = g.shape[x][2:]
                kk = k[-rk:]
                ss = s[-rk:]
                dd = d[-rk:]
                tot = [ss[i] * (inn[i] - 1) + (kk[i] - 1) * dd[i] + 1 - out[i] for i in range(rk)]
                pb = [t // 2 for t in tot]
                pe = [t - b for t, b in zip(tot, pb)]
                p = [0, pb[0], 0, pe[0]] if rk == 1 else [pb[0], pb[1], pe[0], pe[1]]
        return em.node(op, ins, outs, kernel=k, strides=s, pads=p, dilations=d, group=int(n.attr("group", 1)),
                       **extra)
    if op in ("BitwiseNot", "BitShift"):
        t = np.iinfo(np.dtype(g.dtype[x]))
        return em.node(op, ins, outs, lo=float(t.min), hi=float(t.max), bits=int(t.bits),
                       left=int(n.attr("direction", "") == "LEFT"))
    if op in ("ScatterElements", "Scatter", "ScatterND"):
        return em.node("ScatterND" if op == "ScatterND" else "ScatterElements", ins, outs,
                       axis=_axis(n.attr("axis", 0), rank), reduction=n.attr("reduction", "none"))
    if op == "GatherND":
        return em.node(op, ins, outs, batch=int(n.attr("batch_dims", 0)))
    if op == "TopK":
        return em.node(op, ins[:1], outs, axis=_axis(n.attr("axis", -1), rank), largest=int(n.attr("largest", 1)))
    if op == "OneHot":
        off, on = _floats(g, ins[2])
        return em.node(op, ins[:1], outs, axis=_axis(n.attr("axis", -1), rank + 1), off=off, on=on,
                       depth=int(np.asarray(g.consts[ins[1]]).reshape(-1)[0]))
    if op == "CumProd":
        return em.node(op, ins[:1], outs, axis=_axis(_ints(g, ins[1], f"{n.name}: axis")[0], rank),
                       exclusive=int(n.attr("exclusive", 0)), reverse=int(n.attr("reverse", 0)))
    if op == "LRN":
        return em.node(op, ins, outs, size=int(n.attr("size")), alpha=float(n.attr("alpha", 1e-4)),
                       beta=float(n.attr("beta", 0.75)), bias=float(n.attr("bias", 1.0)))
    if op == "ReverseSequence":
        return em.node(op, ins, outs, batch_axis=int(n.attr("batch_axis", 1)), time_axis=int(n.attr("time_axis", 0)))
    if op == "MaxUnpool" and len(ins) > 2 and ins[2]:
        die(f"{n.name}: MaxUnpool with an output shape (its indices are of another)")
    if op in ("Det", "MaxUnpool"):
        return em.node(op, ins[:2] if op == "MaxUnpool" else ins, outs)
    if op in ("MaxPool", "AveragePool", "LpPool") and rank > 4:
        if len(outs) > 1 and outs[1]:
            die(f"{n.name}: MaxPool indices are not supported")
        r = rank - 2
        k, s = list(n.attr("kernel_shape")), list(n.attr("strides", [1] * r))
        d, p = list(n.attr("dilations", [1] * r)), list(n.attr("pads", [0] * (2 * r)))
        if n.attr("auto_pad", "NOTSET") in ("SAME_UPPER", "SAME_LOWER"):
            lo, hi = [], []
            for i in range(r):
                o = g.shape[outs[0]][2 + i]
                tot = max(0, (o - 1) * s[i] + (k[i] - 1) * d[i] + 1 - g.shape[x][2 + i])
                a = tot // 2 if n.attr("auto_pad") == "SAME_UPPER" else tot - tot // 2
                lo, hi = lo + [a], hi + [tot - a]
            p = lo + hi
        return em.node("PoolNd", ins[:1], outs[:1], kind=op, kernel=k, strides=s, pads=p, dilations=d,
                       count_include_pad=int(n.attr("count_include_pad", 0)), p=int(n.attr("p", 2)))
    if op in ("MaxPool", "AveragePool", "LpPool"):
        if len(outs) > 1 and outs[1]:
            die(f"{n.name}: MaxPool indices are not supported")
        k, s, p, d = _spatial2d(n, g, x)
        return em.node(op, ins[:1], outs[:1], kernel=k, strides=s, pads=p, dilations=d,
                       count_include_pad=int(n.attr("count_include_pad", 0)), p=int(n.attr("p", 2)))
    if op in ("GlobalAveragePool", "GlobalMaxPool"):
        return em.node(op, ins, outs)
    if op == "Concat":
        return em.node(op, ins, outs, axis=_axis(n.attr("axis"), rank))
    if op == "Split":
        return em.node(op, ins[:1], outs, axis=_axis(n.attr("axis", 0), rank))
    if op == "Slice":
        shape = g.shape[x]
        if g.opset < 10:
            starts, ends, axes = n.attr("starts"), n.attr("ends"), n.attr("axes")
            steps = None
        else:
            starts = _ints(g, ins[1], f"{n.name}: starts")
            ends = _ints(g, ins[2], f"{n.name}: ends")
            axes = _ints(g, ins[3], f"{n.name}: axes") if len(ins) > 3 and ins[3] else None
            steps = _ints(g, ins[4], f"{n.name}: steps") if len(ins) > 4 and ins[4] else None
        axes = axes or list(range(len(starts)))
        steps = steps or [1] * len(starts)
        st, sp = [0] * rank, [1] * rank
        for a, b, e, c in zip(axes, starts, ends, steps):
            a = _axis(a, rank)
            dim = shape[a]
            if b < 0:
                b += dim
            b = max(0, min(dim, b)) if c > 0 else max(-1, min(dim - 1, b))
            st[a], sp[a] = b, c
        return em.node("Slice", ins[:1], outs, starts=st, steps=sp)
    if op == "Gather":
        return em.node(op, ins, outs, axis=_axis(n.attr("axis", 0), rank))
    if op == "GatherElements":
        return em.node(op, ins, outs, axis=_axis(n.attr("axis", 0), rank))
    if op in COPY:
        return em.node("Reshape", ins[:1], outs)
    if op == "Transpose":
        perm = n.attr("perm") or list(range(rank))[::-1]
        return em.node(op, ins, outs, perm=list(perm))
    if op in ("Expand", "Tile"):
        return em.node("Expand" if op == "Expand" else "Tile", ins[:1], outs)
    if op == "Pad":
        if g.opset < 11:
            pads, val = n.attr("pads"), n.attr("value", 0.0)
        else:
            pads = _ints(g, ins[1], f"{n.name}: pads")
            val = _floats(g, ins[2])[0] if len(ins) > 2 and ins[2] else 0.0
            if len(ins) > 3 and ins[3]:
                axes = [_axis(a, rank) for a in _ints(g, ins[3], f"{n.name}: axes")]
                full = [0] * (2 * rank)
                for j, a in enumerate(axes):
                    full[a], full[rank + a] = pads[j], pads[len(axes) + j]
                pads = full
        return em.node(op, ins[:1], outs, pads=list(pads), mode=n.attr("mode", "constant"), value=float(val))
    if op in ("Resize", "Upsample"):
        shape, out = g.shape[x], g.shape[outs[0]]
        scales = None
        if op == "Upsample":
            scales = _floats(g, ins[1]) if len(ins) > 1 else n.attr("scales")
        elif len(ins) > 2 and ins[2] and np.size(g.consts.get(ins[2], [])) > 0:
            scales = _floats(g, ins[2])
        if scales is None or len(scales) != rank:
            scales = [o / i for o, i in zip(out, shape)]
        mode = n.attr("mode", "nearest")
        ctm = n.attr("coordinate_transformation_mode", "half_pixel" if op == "Resize" else "asymmetric")
        if op == "Upsample":
            ctm = "asymmetric"
        if ctm == "tf_crop_and_resize":
            die(f"{n.name}: Resize with tf_crop_and_resize")
        return em.node("Resize", ins[:1], outs, scales=[float(v) for v in scales], mode=mode,
                       ctm=ctm, nearest="floor" if op == "Upsample" else n.attr("nearest_mode", "round_prefer_floor"),
                       cubic_a=float(n.attr("cubic_coeff_a", -0.75)), exclude_outside=int(n.attr("exclude_outside", 0)))
    if op in ("DepthToSpace", "SpaceToDepth"):
        return em.node(op, ins, outs, blocksize=int(n.attr("blocksize")), mode=n.attr("mode", "DCR"))
    if op == "CumSum":
        return em.node(op, ins[:1], outs, axis=_axis(_ints(g, ins[1], f"{n.name}: axis")[0], rank),
                       exclusive=int(n.attr("exclusive", 0)), reverse=int(n.attr("reverse", 0)))
    if op == "Trilu":
        k = _ints(g, ins[1], f"{n.name}: k")[0] if len(ins) > 1 and ins[1] else 0
        return em.node(op, ins[:1], outs, upper=int(n.attr("upper", 1)), k=k)
    if op in ("GridSample", "cstGridSample"):
        return em.node("GridSample", ins, outs, mode=n.attr("mode", "bilinear"),
                       padding=n.attr("padding_mode", "zeros"), align_corners=int(n.attr("align_corners", 0)))
    if op in ("QuantizeLinear", "DequantizeLinear"):
        q = op == "QuantizeLinear"
        t = np.dtype(g.dtype[outs[0] if q else x])
        if t.kind not in "iu":
            die(f"{n.name}: {op} to or from {t}")
        lo, hi = np.iinfo(t).min, np.iinfo(t).max
        return em.node(op, ins[:3], outs, axis=_axis(n.attr("axis", 1), rank) if rank else 0,
                       block=int(n.attr("block_size", 0)), lo=float(lo), hi=float(hi))
    if op in ("LSTM", "GRU", "RNN"):
        acts = n.attr("activations")
        if len(ins) > 4 and ins[4]:
            T_ = int(g.shape[x][0])
            if ins[4] not in g.consts or any(int(v) != T_ for v in np.asarray(g.consts[ins[4]]).reshape(-1)):
                die(f"{n.name}: sequences of different lengths")
        D_ = 2 if n.attr("direction", "forward") == "bidirectional" else 1
        T_, B_, H_ = int(g.shape[x][0]), int(g.shape[x][1]), int(n.attr("hidden_size"))
        outs = list(outs)
        for j, sh in enumerate(([T_, D_, B_, H_], [D_, B_, H_], [D_, B_, H_])):
            if j < len(outs) and not outs[j]:  # (left out: the kernel still writes it)
                outs[j] = f"{n.name or op}:{next(o for o in outs if o)}:out{j}"
                g.shape[outs[j]], g.dtype[outs[j]] = sh, np.dtype(np.float32)
        return em.node(op, ins, outs, hidden=int(n.attr("hidden_size")), direction=n.attr("direction", "forward"),
                       linear_before_reset=int(n.attr("linear_before_reset", 0)),
                       layout=int(n.attr("layout", 0)), activations=list(acts) if acts else [])
    if op == "Einsum":
        return em.node(op, ins, outs, equation=n.attr("equation").replace(" ", ""))
    die(f"{n.name}: {op} is not supported on the CPU")
