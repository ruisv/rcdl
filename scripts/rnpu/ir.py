# SPDX-License-Identifier: Apache-2.0
"""The compiler's graph: ONNX nodes over named tensors, constants as numpy
arrays, every tensor's shape and type measured by running the model once.

load() reads an ONNX file with its inputs fixed to static shapes, probe()
runs it in onnxruntime (every intermediate exposed) to learn each tensor's
shape, simplify() folds what the static shapes make constant (Shape and all
that hangs off it, Constant, Identity, Dropout, BatchNormalization into the
convolution before it) and drops what nothing reads.
"""
import collections
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


def die(msg):
    sys.exit("rnpu: " + msg)


class Node:
    __slots__ = ("op", "inputs", "outputs", "attrs", "name", "domain")

    def __init__(self, op, inputs, outputs, attrs=None, name="", domain=""):
        self.op, self.inputs, self.outputs = op, list(inputs), list(outputs)
        self.attrs, self.name, self.domain = dict(attrs or {}), name, domain

    def attr(self, k, default=None):
        return self.attrs.get(k, default)

    def __repr__(self):
        return f"{self.op}({', '.join(self.inputs)}) -> {', '.join(self.outputs)} [{self.name}]"


def _attr_value(a):
    v = helper.get_attribute_value(a)
    if isinstance(v, bytes):
        return v.decode()
    if isinstance(v, list) and v and isinstance(v[0], bytes):
        return [x.decode() for x in v]
    if isinstance(v, onnx.TensorProto):
        return numpy_helper.to_array(v)
    if isinstance(v, onnx.GraphProto):
        die(f"attribute {a.name}: control flow (subgraphs) is not supported")
    return v


class Graph:
    def __init__(self):
        self.nodes = []
        self.consts = {}
        self.shape = {}
        self.dtype = {}
        self.inputs = []
        self.outputs = []
        self.opset = 17
        self.psa = set()  # psa_attention's views of one map
        # {tensor a rewrite made: the tensor whose values it holds (all, a part
        # or means of them)}: its range on the sample is at most that one's.
        # The sample runs on the graph before those rewrites (lower_forms), so
        # their tensors have no statistics of their own.
        self.origin = {}
        self.ir_version = 8

    def softmax_axis(self, n):
        """The one axis a Softmax or LogSoftmax runs over, None where it has
        several or its input's shape is not known: below opset 13 it takes
        every axis from `axis` (1 where it is not said) on as one."""
        s = self.shape.get(n.inputs[0])
        if not s:
            return None
        if self.opset >= 13:
            return int(n.attr("axis", -1)) % len(s)
        ax = [a for a in range(int(n.attr("axis", 1)) % len(s), len(s)) if s[a] != 1] or [len(s) - 1]
        return ax[0] if len(ax) == 1 else None

    # -- structure ---------------------------------------------------------
    def producers(self):
        return {o: n for n in self.nodes for o in n.outputs if o}

    def consumers(self):
        c = collections.defaultdict(list)
        for n in self.nodes:
            for i in n.inputs:
                if i:
                    c[i].append(n)
        return c

    def is_const(self, name):
        return name in self.consts

    def rename(self, old, new):
        """Every reader of `old` reads `new` instead."""
        for n in self.nodes:
            n.inputs = [new if i == old else i for i in n.inputs]
        self.outputs = [new if o == old else o for o in self.outputs]

    def origins(self, t):
        """t, the tensor it was made from, that one's origin, ..."""
        out = [t]
        while (t := self.origin.get(t)) is not None and t not in out:
            out.append(t)
        return out

    def fresh(self, base):
        k = 0
        while True:
            name = f"{base}:{k}"
            if name not in self.shape and name not in self.consts:
                return name
            k += 1

    def toposort(self):
        prod = self.producers()
        done, order, seen = set(self.inputs) | set(self.consts), [], set()

        def visit(n):
            if id(n) in seen:
                return
            seen.add(id(n))
            for i in n.inputs:
                if i and i not in done and i in prod:
                    visit(prod[i])
            order.append(n)
            done.update(n.outputs)

        sys.setrecursionlimit(max(10000, 4 * len(self.nodes)))
        for n in self.nodes:
            visit(n)
        self.nodes = order

    def prune(self):
        """Drop nodes nothing reads, and constants nothing uses."""
        live = set(self.outputs)
        keep = []
        for n in reversed(self.nodes):
            if any(o in live for o in n.outputs):
                keep.append(n)
                live.update(i for i in n.inputs if i)
        self.nodes = keep[::-1]
        self.consts = {k: v for k, v in self.consts.items() if k in live}

    # -- onnx round trip ---------------------------------------------------
    def to_onnx(self, all_outputs=False):
        inits = [numpy_helper.from_array(np.asarray(v), k) for k, v in self.consts.items()]
        # (onnxruntime refuses two nodes of one name, which the passes give the parts of nodes that have none)
        used, names = set(), []
        for i, n in enumerate(self.nodes):
            names.append(f"{n.name}#{i}" if n.name in used else n.name)
            used.update(names[-1:] if n.name else ())
        nodes = [helper.make_node(n.op, n.inputs, n.outputs, name=name, domain=n.domain or None,
                                  **_onnx_attrs(n.attrs)) for n, name in zip(self.nodes, names)]
        ins = [helper.make_tensor_value_info(i, helper.np_dtype_to_tensor_dtype(np.dtype(self.dtype[i])),
                                             self.shape[i]) for i in self.inputs]
        outs = [onnx.ValueInfoProto(name=o) for o in self.outputs]
        if all_outputs:
            have = set(self.outputs)
            outs += [onnx.ValueInfoProto(name=o) for n in self.nodes for o in n.outputs if o and o not in have]
        g = helper.make_graph(nodes, "rnpu", ins, outs, inits)
        opsets = [helper.make_opsetid("", self.opset)]
        if any(n.domain for n in self.nodes):
            opsets += [helper.make_opsetid(d, 1) for d in sorted({n.domain for n in self.nodes if n.domain})]
        m = helper.make_model(g, opset_imports=opsets)
        m.ir_version = self.ir_version
        return m


def _onnx_attrs(attrs):
    return {k: numpy_helper.from_array(v) if isinstance(v, np.ndarray) else v for k, v in attrs.items()
            if not k.startswith("rnpu_")}


# ONNX operators that are functions of others and that neither the planner nor
# the CPU kernels know by name: the standard's own definition replaces them.
_FUNCTIONS = ("AffineGrid", "Attention", "BlackmanWindow", "CastLike", "CausalConvWithState", "CenterCropPad",
              "DynamicQuantizeLinear", "GroupNormalization", "HammingWindow", "HannWindow", "LinearAttention",
              "MeanVarianceNormalization", "NegativeLogLikelihoodLoss", "Range", "RMSNormalization", "ReduceLogSum",
              "ReduceLogSumExp", "RotaryEmbedding", "Shrink", "SoftmaxCrossEntropyLoss", "SwiGLU", "Swish")


def expand_functions(m, keep=()):
    """`m` with the operators of _FUNCTIONS (and a LayerNormalization of more
    than one output) as the operators the standard defines them by. One whose
    definition would bring control flow stays as it is."""
    import onnx.inliner
    import onnx.shape_inference

    def todo(m):
        names = {n.op_type for n in m.graph.node if n.domain in ("", "ai.onnx")} & (set(_FUNCTIONS) - set(keep))
        if any(n.op_type == "LayerNormalization" and len([o for o in n.output if o]) > 1 for n in m.graph.node):
            names.add("LayerNormalization")
        return names

    for _ in range(8):  # (a definition may use another function)
        names = todo(m)
        if not names:
            break
        # A definition can depend on its operands' types: all of them known,
        # the initializers' too.
        t = onnx.ModelProto()
        t.CopyFrom(m)
        have = {v.name for v in list(t.graph.input) + list(t.graph.value_info)}
        for c in t.graph.initializer:
            if c.name not in have:
                t.graph.value_info.append(helper.make_tensor_value_info(c.name, c.data_type, list(c.dims)))
        try:
            t = onnx.shape_inference.infer_shapes(t, data_prop=True)
        except Exception:
            pass
        done = False
        # (the definitions read attributes the node leaves at their defaults)
        for n in t.graph.node:
            if n.op_type in names and n.domain in ("", "ai.onnx"):
                have = {a.name for a in n.attribute}
                try:
                    sch = onnx.defs.get_schema(n.op_type, next(o.version for o in t.opset_import
                                                                if o.domain in ("", "ai.onnx")), "")
                except Exception:
                    continue
                n.attribute.extend(a.default_value for nm_, a in sch.attributes.items()
                                   if nm_ not in have and a.default_value.type)
        for nm in sorted(names):
            try:
                u = onnx.inliner.inline_selected_functions(t, [("", nm)], inline_schema_functions=True)
            except Exception:
                continue
            if any(n.op_type in ("If", "Loop", "Scan") for n in u.graph.node):
                continue
            t, done = u, True
        if not done:
            break
        m = t
    return m


def expand_integer(m):
    """ConvInteger, MatMulInteger, QLinearConv and QLinearMatMul as the float
    operators between dequantizations they stand for (exact: their sums stay
    within float32's integers for the sizes models have)."""
    nodes, k = [], 0

    def const(a):
        nonlocal k
        k += 1
        m.graph.initializer.append(numpy_helper.from_array(np.asarray(a), f"rnpu_int{k}"))
        return f"rnpu_int{k}"

    def new(op, ins, **a):
        nonlocal k
        k += 1
        nodes.append(helper.make_node(op, ins, [f"rnpu_int{k}"], **a))
        return f"rnpu_int{k}"

    F = onnx.TensorProto.FLOAT
    for n in m.graph.node:
        i = list(n.input) + [""] * 9
        attrs = {a.name: helper.get_attribute_value(a) for a in n.attribute}

        def real(x, scale, zp, ch=False):
            """(x - zp) [* scale]; a zero point or scale per output channel of weights as [O, 1, ...]."""
            x = new("Cast", [x], to=F)
            for t, op in ((zp, "Sub"), (scale, "Mul")):
                if t:
                    t = new("Cast", [t], to=F)
                    if ch:
                        c = next((v for v in m.graph.initializer if v.name in (zp, scale) and
                                  int(np.prod(v.dims or [1])) > 1), None)
                        if c is not None and len(attrs.get("kernel_shape", [0, 0])):
                            t = new("Reshape", [t, const(np.array([-1] + [1] * (ch - 1), np.int64))])
                    x = new(op, [x, t])
            return x

        wrank = next((len(v.dims) for v in m.graph.initializer if v.name in (i[1], i[3]) and len(v.dims) > 2), 4)
        if n.op_type == "MatMulInteger":
            y = new("MatMul", [real(i[0], "", i[2]), real(i[1], "", i[3])])
            nodes.append(helper.make_node("Cast", [y], list(n.output), to=onnx.TensorProto.INT32))
        elif n.op_type == "ConvInteger":
            y = new("Conv", [real(i[0], "", i[2]), real(i[1], "", i[3], wrank)], **attrs)
            nodes.append(helper.make_node("Cast", [y], list(n.output), to=onnx.TensorProto.INT32))
        elif n.op_type == "QLinearMatMul":
            y = new("MatMul", [real(i[0], i[1], i[2]), real(i[3], i[4], i[5])])
            nodes.append(helper.make_node("QuantizeLinear", [y, i[6], i[7]], list(n.output)))
        elif n.op_type == "QLinearConv":
            ins = [real(i[0], i[1], i[2]), real(i[3], i[4], i[5], wrank)]
            if i[8]:
                s = new("Mul", [i[1], i[4]])
                ins.append(new("Mul", [new("Cast", [i[8]], to=F), s]))
            y = new("Conv", ins, **attrs)
            nodes.append(helper.make_node("QuantizeLinear", [y, i[6], i[7]], list(n.output)))
        else:
            nodes.append(n)
    if k:
        keep = [onnx.NodeProto.FromString(x.SerializeToString()) for x in nodes]
        del m.graph.node[:]
        m.graph.node.extend(keep)
    return m


def load(path, input_shapes=None):
    m = expand_integer(expand_functions(onnx.load(path)))
    g = Graph()
    g.opset = max([o.version for o in m.opset_import if o.domain in ("", "ai.onnx")] or [17])
    g.ir_version = m.ir_version
    for t in m.graph.initializer:
        g.consts[t.name] = numpy_helper.to_array(t)
    init = set(g.consts)
    for k, i in enumerate(x for x in m.graph.input if x.name not in init):
        tt = i.type.tensor_type
        dims = [d.dim_value if d.dim_value > 0 else 1 for d in tt.shape.dim]
        if isinstance(input_shapes, dict) and i.name in input_shapes:
            dims = list(input_shapes[i.name])
        elif isinstance(input_shapes, list) and k < len(input_shapes):
            dims = list(input_shapes[k])
        g.inputs.append(i.name)
        g.shape[i.name] = dims
        g.dtype[i.name] = helper.tensor_dtype_to_np_dtype(tt.elem_type)
    g.outputs = [o.name for o in m.graph.output]
    for n in m.graph.node:
        attrs = {a.name: _attr_value(a) for a in n.attribute}
        if n.op_type == "Constant":
            if "value" in attrs:
                v = attrs["value"]
            elif "value_float" in attrs:
                v = np.array(attrs["value_float"], np.float32)
            elif "value_floats" in attrs:
                v = np.array(attrs["value_floats"], np.float32)
            elif "value_int" in attrs:
                v = np.array(attrs["value_int"], np.int64)
            elif "value_ints" in attrs:
                v = np.array(attrs["value_ints"], np.int64)
            else:
                die(f"{n.name}: unsupported Constant")
            g.consts[n.output[0]] = np.asarray(v)
            continue
        g.nodes.append(Node(n.op_type, n.input, n.output, attrs, n.name, n.domain))
    return g


def cut(g, inputs=None, outputs=None, shapes=None):
    """The part of the graph between `inputs` and `outputs` (tensor names,
    in order; either may be None to keep the model's): a named tensor the
    model computes becomes an input of shape shapes[k] (float32 unless it
    already was an input), its producers dropped when nothing else needs them."""
    if outputs:
        g.outputs = list(outputs)
    if inputs:
        old = set(g.inputs)
        for k, t in enumerate(inputs):
            if shapes and k < len(shapes):
                g.shape[t] = list(shapes[k])
            elif t not in g.shape:
                die(f"--inputs {t}: give its shape with --shape")
            if t not in old:
                g.dtype[t] = np.dtype(np.float32)
        g.inputs = list(inputs)
        cut_at = set(inputs)
        for n in g.nodes:  # (a cut tensor is no longer computed)
            n.outputs = ["" if o in cut_at else o for o in n.outputs]
    g.prune()
    for t in inputs or []:  # (the model's own inputs may go unread when the outputs are cut early)
        if not any(t in n.inputs for n in g.nodes) and t not in g.outputs:
            die(f"--inputs {t}: nothing reads it")


def run(g, feeds, all_outputs=False):
    """The model in onnxruntime (CPU): {name: array} of its outputs, or with
    all_outputs of every tensor."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    m = g.to_onnx(all_outputs)
    try:
        s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
        names = [o.name for o in s.get_outputs()]
        return dict(zip(names, s.run(None, feeds)))
    except Exception as e:
        # (an operator onnxruntime has no kernel for, at this opset or type:
        # the standard's reference, slow but whole)
        if "NOT_IMPLEMENTED" not in str(e) and "not implemented" not in str(e).lower():
            raise
        from onnx.reference import ReferenceEvaluator
        names = [o.name for o in m.graph.output]
        return dict(zip(names, ReferenceEvaluator(m).run(None, feeds)))


class Stat:
    """What the planner keeps of a tensor's value on the sample."""
    __slots__ = ("shape", "dtype", "size", "amax", "lo", "hi", "varmin")

    def __init__(self, shape, dtype, amax=0.0, lo=0.0, hi=0.0, varmin=None):
        self.shape, self.dtype = [int(x) for x in shape], np.dtype(dtype)
        self.size = int(np.prod(self.shape)) if self.shape else 1
        self.amax, self.lo, self.hi, self.varmin = float(amax), float(lo), float(hi), varmin or {}

    @classmethod
    def of(cls, v, axes=()):
        v = np.asarray(v)
        num = v.size and v.dtype.kind in "fiub"
        return cls(v.shape, v.dtype, np.abs(v).max() if num else 0.0, v.min() if num else 0.0, v.max() if num else 0.0,
                   {ax: float(np.asarray(v, np.float64).var(axis=ax).min()) for ax in axes if num and v.ndim >= 2})


def stats(g, feeds, var_axes=None):
    """{tensor: Stat} of every tensor made on one run of the sample (with
    var_axes {tensor: axes}, also its least variance over each). The graph
    computes the reductions itself (Shape, ReduceMax of Abs, ReduceMin,
    ReduceMax, added as its outputs) and only those leave onnxruntime, with
    the tensors var_axes names: one run in the memory of the model's own
    (Kokoro's generator: thousands of 61441 x 128 maps, past any board's
    memory all at once)."""
    import onnxruntime as ort
    var_axes = var_axes or {}
    m = g.to_onnx(False)
    types = {}
    try:
        import onnx.shape_inference
        inf = onnx.shape_inference.infer_shapes(m)
        for vi in list(inf.graph.value_info) + list(inf.graph.output) + list(inf.graph.input):
            tt = vi.type.tensor_type
            if tt.elem_type and not any(d.HasField("dim_value") and d.dim_value == 0 for d in tt.shape.dim):
                types[vi.name] = tt.elem_type  # (an empty one has no maximum: fetched whole)
    except Exception:
        pass
    floats = {onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16, onnx.TensorProto.DOUBLE}
    names = list(dict.fromkeys([o for n in g.nodes for o in n.outputs if o] + list(g.outputs)))
    extra, outs, plan, after = [], [], {}, {}
    for k, t in enumerate(names):
        extra = after.setdefault(t, [])
        if t in var_axes or t not in types:
            outs.append(t)  # (the whole tensor: its variance, or a type shape inference does not know)
            plan[t] = ("whole", t)
            continue
        ks = [f"rnpu_stat{k}_{w}" for w in ("shape", "abs", "amax", "lo", "hi")]
        extra.append(helper.make_node("Shape", [t], [ks[0]]))
        if types[t] in floats:
            extra += [helper.make_node("Abs", [t], [ks[1]]), helper.make_node("ReduceMax", [ks[1]], [ks[2]], keepdims=0),
                      helper.make_node("ReduceMin", [t], [ks[3]], keepdims=0),
                      helper.make_node("ReduceMax", [t], [ks[4]], keepdims=0)]
            outs += [ks[0], ks[2], ks[3], ks[4]]
            plan[t] = ("float", ks)
        else:
            outs.append(ks[0])
            plan[t] = ("shape", ks)
    # each tensor's reductions right after the node that makes it, so that it
    # is freed as early as without them (onnxruntime runs them in this order)
    nodes = list(m.graph.node)
    del m.graph.node[:]
    seen = set()
    for n in nodes:
        m.graph.node.append(n)
        for o in n.output:
            if o in after and o not in seen:
                seen.add(o)
                m.graph.node.extend(after[o])
    for t, ns in after.items():
        if t not in seen:
            m.graph.node.extend(ns)
    del m.graph.output[:]
    m.graph.output.extend([onnx.ValueInfoProto(name=o) for o in outs])
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    if hasattr(ort, "ExecutionOrder"):  # (the default order, from the outputs, keeps every tensor to the end)
        so.execution_order = ort.ExecutionOrder.PRIORITY_BASED
    try:
        s = ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])
        got = dict(zip(outs, s.run(outs, feeds)))
    except Exception as e:
        if "NOT_IMPLEMENTED" not in str(e) and "not implemented" not in str(e).lower():
            raise
        return {k: Stat.of(v, var_axes.get(k, ())) for k, v in run(g, feeds, all_outputs=True).items()}
    res = {}
    for t, (kind, ks) in plan.items():
        if kind == "whole":
            res[t] = Stat.of(got[ks], var_axes.get(t, ()))
            continue
        shape = [int(x) for x in np.asarray(got[ks[0]]).reshape(-1)]
        dt = helper.tensor_dtype_to_np_dtype(types[t])
        if kind == "float" and int(np.prod(shape) if shape else 1):
            res[t] = Stat(shape, dt, got[ks[2]], got[ks[3]], got[ks[4]])
        else:
            res[t] = Stat(shape, dt)
    return res


def probe(g, feeds):
    """Shapes and types of every tensor, from one run: {tensor: Stat}."""
    st = stats(g, feeds)
    for k, v in st.items():
        g.shape[k] = list(v.shape)
        g.dtype[k] = v.dtype
    for k, v in g.consts.items():
        g.shape[k] = list(np.shape(v))
        g.dtype[k] = np.asarray(v).dtype
    return st


def _eval_node(g, n):
    from onnx.reference import ReferenceEvaluator
    ins = [helper.make_tensor_value_info(f"i{k}", helper.np_dtype_to_tensor_dtype(np.asarray(g.consts[i]).dtype),
                                         list(np.shape(g.consts[i])))
           for k, i in enumerate(n.inputs) if i]
    names, k = [], 0
    for i in n.inputs:
        if i:
            names.append(f"i{k}")
            k += 1
        else:
            names.append("")
    node = helper.make_node(n.op, names, [f"o{j}" for j in range(len(n.outputs))], domain=n.domain or None,
                            **_onnx_attrs(n.attrs))
    graph = helper.make_graph([node], "f", ins, [onnx.ValueInfoProto(name=f"o{j}") for j in range(len(n.outputs))])
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid("", g.opset)])
    m.ir_version = g.ir_version
    feeds = {f"i{k}": np.asarray(g.consts[i]) for k, i in enumerate(x for x in n.inputs if x)}
    return ReferenceEvaluator(m).run(None, feeds)


NO_FOLD = {"RandomNormal", "RandomUniform", "RandomNormalLike", "RandomUniformLike", "Multinomial",
           "QuantizeLinear", "DequantizeLinear"}


def fold(g):
    """Constant-fold to a fixed point; Shape / Size of a known shape too."""
    changed = True
    while changed:
        changed = False
        keep = []
        gathered = {o: True for m in g.nodes if m.op == "Gather" for o in m.outputs}
        for n in g.nodes:
            if n.op in ("Shape", "Size") and n.inputs[0] in g.shape:
                shp = np.array(g.shape[n.inputs[0]], np.int64)
                if n.op == "Size":
                    g.consts[n.outputs[0]] = np.array(np.prod(shp), np.int64)
                else:
                    start, end = n.attr("start", 0), n.attr("end", None)
                    g.consts[n.outputs[0]] = shp[start:end]
                changed = True
                continue
            if n.op in ("Identity", "Dropout") and n.outputs[0] not in g.outputs:
                g.rename(n.outputs[0], n.inputs[0])
                changed = True
                continue
            # a Cast to the type x already has, after a Gather (LVFace's float
            # of float after each of Q, K and V: it hid the fused projection's
            # Gather from the attention planner). Not elsewhere: such a cast
            # inside MMS-TTS's spelled-out LayerNorm kept it on the CPU in
            # float32, and on the NPU its duration output moved 4 times as far.
            if n.op == "Cast" and n.outputs[0] not in g.outputs and n.inputs[0] not in g.consts and \
                    gathered.get(n.inputs[0]) and \
                    g.dtype.get(n.inputs[0]) is not None and n.attr("to") is not None and \
                    np.dtype(g.dtype[n.inputs[0]]) == np.dtype(helper.tensor_dtype_to_np_dtype(int(n.attr("to")))):
                g.rename(n.outputs[0], n.inputs[0])
                changed = True
                continue
            # x * 1, x / 1, x + 0, x - 0 by a constant that broadcasts to
            # nothing larger than x: x (a fixed-length export's all-ones
            # masks, Paraformer's: 100 of them).
            if n.op in ("Mul", "Div", "Add", "Sub") and len(n.inputs) == 2 and n.outputs[0] not in g.outputs:
                unit = 1.0 if n.op in ("Mul", "Div") else 0.0
                same = None
                for x, c in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
                    if n.op in ("Div", "Sub") and x != n.inputs[0]:
                        continue
                    if c in g.consts and x not in g.consts and x in g.shape and n.outputs[0] in g.shape and \
                            list(g.shape[x]) == list(g.shape[n.outputs[0]]) and np.all(np.asarray(g.consts[c]) == unit):
                        same = x
                        break
                if same is not None:
                    g.rename(n.outputs[0], same)
                    changed = True
                    continue
            if n.op not in NO_FOLD and all((not i) or g.is_const(i) for i in n.inputs) and n.inputs:
                try:
                    outs = _eval_node(g, n)
                except Exception as e:  # leave it to the runtime
                    print(f"rnpu: note: cannot fold {n.op} {n.name}: {e}", file=sys.stderr)
                    keep.append(n)
                    continue
                for o, v in zip(n.outputs, outs):
                    if o:
                        g.consts[o] = np.asarray(v)
                        g.shape[o] = list(np.shape(v))
                        g.dtype[o] = np.asarray(v).dtype
                changed = True
                continue
            keep.append(n)
        g.nodes = keep
    # A graph output that became a constant stays an output: emit it as such.


def fold_batchnorm(g):
    """Conv -> BatchNormalization (the Conv read by nothing else) becomes
    one Conv with the normalisation in its weights and bias."""
    prod, cons = g.producers(), g.consumers()
    keep = []
    for n in g.nodes:
        if n.op == "BatchNormalization" and not any(n.outputs[1:]):
            c = prod.get(n.inputs[0])
            if c is not None and c.op in ("Conv", "ConvTranspose") and len(cons[c.outputs[0]]) == 1 and \
                    c.outputs[0] not in g.outputs and all(g.is_const(i) for i in n.inputs[1:]) and \
                    g.is_const(c.inputs[1]) and (len(c.inputs) < 3 or not c.inputs[2] or g.is_const(c.inputs[2])):
                sc, b, mu, var = (np.asarray(g.consts[i], np.float64) for i in n.inputs[1:5])
                eps = n.attr("epsilon", 1e-5)
                k = sc / np.sqrt(var + eps)
                w = np.asarray(g.consts[c.inputs[1]], np.float64)
                if c.op == "Conv":
                    w2 = w * k.reshape(-1, *([1] * (w.ndim - 1)))
                else:  # ConvTranspose weights are [in, out/group, ...]
                    grp = c.attr("group", 1)
                    wi = w.reshape(grp, w.shape[0] // grp, w.shape[1], *w.shape[2:])
                    wi = wi * k.reshape(grp, 1, w.shape[1], *([1] * (w.ndim - 2)))
                    w2 = wi.reshape(w.shape)
                bias = np.asarray(g.consts[c.inputs[2]], np.float64) if len(c.inputs) > 2 and c.inputs[2] else 0.0
                b2 = (bias - mu) * k + b
                wn, bn = g.fresh(c.inputs[1] + ":bn"), g.fresh(n.outputs[0] + ":bias")
                g.consts[wn] = w2.astype(np.float32)
                g.consts[bn] = b2.astype(np.float32)
                c.inputs = [c.inputs[0], wn, bn]
                c.outputs = [n.outputs[0]]
                continue
        keep.append(n)
    g.nodes = keep


def along(g, name, x, axis):
    """A constant that broadcasts over tensor x and differs along `axis`
    alone: its value for each index there, or None. Broadcasting aligns the
    last axes: on [1, C, H, W] a [C] lies along the width and a [C, 1] along
    the height, also where these are as long as there are channels, so the
    number of its values says nothing."""
    if name not in g.consts or len(g.shape.get(x) or []) < 2:
        return None
    v, xs = np.asarray(g.consts[name], np.float64), g.shape[x]
    axis %= len(xs)
    if v.size == 1:
        return np.full(xs[axis], float(v.reshape(-1)[0]))
    if v.ndim <= len(xs) and [1] * (len(xs) - v.ndim) + list(v.shape) == [d if k == axis else 1 for k, d in enumerate(xs)]:
        return v.reshape(-1)
    return None


def _per_channel(g, name, x):
    """The constant's value for each channel of x = [1, C, ...], or None."""
    return along(g, name, x, 1)


def last_axis_constants(g):
    """int8: a [C] added to (multiplied by, ...) a [1, C, H, W] with W = C is
    written as [1, C]. The same values, along the width; the runtimes up to
    0.13.0 took a [C] for a value per channel in their int8 tables."""
    for n in g.nodes:
        s = g.shape.get(n.outputs[0]) if n.op in ("Add", "Sub", "Mul", "Div") else None
        for k, t in enumerate(n.inputs if s and len(s) == 4 and s[1] > 1 else []):
            if t in g.consts and list(np.shape(g.consts[t])) == [s[1]]:
                n.inputs[k] = _const(g, g.fresh(t + ":last"), np.asarray(g.consts[t]).reshape(1, -1))


def layernorm_constants(g):
    """A LayerNormalization's scale and bias broadcast over its input as a
    Mul's and an Add's constants do; the runtime and the NPU's form take one
    value per normalised element. Those that vary in no other axis are
    spread, the others multiplied and added after it."""
    nodes = []
    for n in g.nodes:
        nodes.append(n)
        if n.op != "LayerNormalization" or any(o for o in n.outputs[1:]):
            continue
        xs, y, ins = list(g.shape[n.inputs[0]]), n.outputs[0], list(n.inputs) + [""] * (3 - len(n.inputs))
        inner = xs[int(n.attr("axis", -1)) % len(xs):]

        def spread(t):
            """t's values over `inner`, None where it is no such constant (one that fits as it is: itself)."""
            if not t or list(g.shape[t]) == inner:
                return t
            v = np.asarray(g.consts[t]) if t in g.consts else None
            if v is None or v.ndim > len(xs) or np.prod(v.shape[:max(0, v.ndim - len(inner))]) != 1:
                return None
            c = g.fresh(t + ":ln")
            _const(g, c, np.broadcast_to(v.reshape(v.shape[max(0, v.ndim - len(inner)):]), inner).copy())
            return c

        sc, bi = spread(ins[1]), spread(ins[2])
        if None not in (sc, bi):
            n.inputs = [ins[0], sc] + ([bi] if bi else [])
            continue
        one, t, k = g.fresh(y + ":one"), g.fresh(y + ":norm"), g.fresh(y + ":scaled")
        _const(g, one, np.ones(inner, np.float32))
        n.inputs, n.outputs = [ins[0], one], [t]
        g.shape[t], g.dtype[t] = xs, g.dtype[y]
        if ins[2]:
            g.shape[k], g.dtype[k] = xs, g.dtype[y]
        nodes.append(Node("Mul", [t, ins[1]], [k if ins[2] else y], {}, n.name))
        if ins[2]:
            nodes.append(Node("Add", [k, ins[2]], [y], {}, n.name))
    g.nodes = nodes


def fold_affine(g):
    """Conv -> Mul(constant per channel) and Conv -> Add / Sub(constant per
    channel), the Conv read by nothing else: into its weights and bias."""
    changed = True
    while changed:
        changed = False
        prod, cons = g.producers(), g.consumers()
        for n in list(g.nodes):
            if n.op not in ("Mul", "Add", "Sub", "Div") or len(n.inputs) != 2:
                continue
            for xi, ci in ((0, 1), (1, 0)):
                x, c = n.inputs[xi], n.inputs[ci]
                p = prod.get(x)
                if p is None or p.op != "Conv" or len(cons.get(x, [])) != 1 or x in g.outputs or \
                        not g.is_const(p.inputs[1]) or (len(p.inputs) > 2 and p.inputs[2] and not g.is_const(p.inputs[2])):
                    continue
                if (n.op in ("Sub", "Div")) and xi != 0:
                    continue
                w = np.asarray(g.consts[p.inputs[1]], np.float64)
                O = w.shape[0]
                if len(g.shape.get(x, [])) not in (3, 4) or g.shape[x][1] != O or g.shape[n.outputs[0]] != g.shape[x]:
                    continue
                v = _per_channel(g, c, x)
                if v is None:
                    continue
                b = np.asarray(g.consts[p.inputs[2]], np.float64).reshape(-1) if len(p.inputs) > 2 and p.inputs[2] \
                    else np.zeros(O)
                if n.op == "Mul":
                    w = w * v.reshape(-1, *([1] * (w.ndim - 1)))
                    b = b * v
                elif n.op == "Div":
                    if np.any(v == 0):
                        continue
                    w = w / v.reshape(-1, *([1] * (w.ndim - 1)))
                    b = b / v
                elif n.op == "Add":
                    b = b + v
                else:
                    b = b - v
                wn, bn = g.fresh(p.inputs[1] + ":aff"), g.fresh(p.outputs[0] + ":bias")
                g.consts[wn] = w.astype(np.float32)
                g.consts[bn] = b.astype(np.float32)
                p.inputs = [p.inputs[0], wn, bn]
                p.outputs = [n.outputs[0]]
                g.nodes.remove(n)
                changed = True
                break
            if changed:
                break


def same_size_resizes(g):
    """A Resize to its input's size (PP-LiteSeg's first fusion block): its
    readers take the input."""
    for n in list(g.nodes):
        if n.op == "Resize" and g.shape.get(n.inputs[0]) and g.shape.get(n.inputs[0]) == g.shape.get(n.outputs[0]) \
                and n.outputs[0] not in g.outputs and n.attr("mode", "nearest") in ("nearest", "linear"):
            y, x = n.outputs[0], n.inputs[0]
            for c in g.nodes:
                c.inputs = [x if t == y else t for t in c.inputs]
            g.nodes.remove(n)


def _const(g, name, v):
    g.consts[name] = np.asarray(v, np.float32)
    g.shape[name], g.dtype[name] = list(g.consts[name].shape), np.dtype(np.float32)
    return name


def _channel_axes(g, n):
    ax = n.attr("axes", None)
    if ax is None and len(n.inputs) > 1 and n.inputs[1] in g.consts:
        ax = np.asarray(g.consts[n.inputs[1]]).reshape(-1).tolist()
    s = g.shape.get(n.inputs[0])
    return s is not None and len(s) == 4 and s[0] == 1 and ax is not None and [int(a) % 4 for a in ax] == [1] and \
        n.attr("keepdims", 1) == 1


def fusion_blocks(g):
    """int8: PP-LiteSeg's fusion blocks as NPU operators, all ONNX as it is
    (the CPU runs it the same): a channel mean as a 1 x 1 convolution of
    1 / C; a channel maximum as Max over 16-channel slices down to 16, then
    four rounds of Max with a copy of itself whose channels a 1 x 1
    convolution of 0 / 1 permutes (channel c takes c ^ s, s = 8, 4, 2, 1:
    channel 0 ends with the maximum); a convolution over a concatenation of
    one-channel maps as one convolution per map, summed; and a one-channel
    sigmoid gate that multiplies a C-channel map (and 1 - it another) as a
    convolution of C outputs, its weights repeated (and for 1 - s, negated:
    sigmoid(-z) = 1 - sigmoid(z)). The nodes it adds share the
    quantization of the tensor named in their rnpu_q."""
    dt = np.dtype(np.float32)

    def shape_like(t, c, like):
        s = list(g.shape[like])
        g.shape[t], g.dtype[t] = [s[0], c] + s[2:], dt
        return t

    # channel means and maxima
    for n in list(g.nodes):
        if n.op not in ("ReduceMean", "ReduceMax") or not _channel_axes(g, n):
            continue
        x, y = n.inputs[0], n.outputs[0]
        C = int(g.shape[x][1])
        if n.op == "ReduceMean":
            if C < 2:
                continue
            w = _const(g, y + "::w", np.full((1, C, 1, 1), 1.0 / C))
            g.nodes[g.nodes.index(n)] = Node("Conv", [x, w], [y], dict(kernel_shape=[1, 1]), n.name + "/conv")
            continue
        if C < 16 or C % 16 or (C // 16) & (C // 16 - 1):
            continue
        nodes, cur, c, k = [], x, C, 0

        def slc(t, a, e, out):
            st, en, ax = (_const(g, f"{out}::{nm}", v) for nm, v in (("s", [a]), ("e", [e]), ("a", [1])))
            for q in (st, en, ax):
                g.consts[q] = g.consts[q].astype(np.int64)
                g.dtype[q] = np.dtype(np.int64)
            nodes.append(Node("Slice", [t, st, en, ax], [out], {}, out))
            return shape_like(out, e - a, t)

        while c > 16:  # (halves: C is 16 times a power of 2)
            k += 1
            h = c // 2
            lo, hi = slc(cur, 0, h, f"{y}::lo{k}"), slc(cur, h, c, f"{y}::hi{k}")
            m = shape_like(f"{y}::max{k}", h, cur)
            nodes.append(Node("Max", [lo, hi], [m], dict(rnpu_q=x), f"{y}::max{k}"))
            cur, c = m, h
        for s in (8, 4, 2, 1):
            P = np.zeros((16, 16, 1, 1), np.float32)
            for o in range(16):
                P[o, o ^ s, 0, 0] = 1.0
            w = _const(g, f"{y}::perm{s}", P)
            p = shape_like(f"{y}::p{s}", 16, cur)
            nodes.append(Node("Conv", [cur, w], [p], dict(kernel_shape=[1, 1], rnpu_copy=1), p))
            m = shape_like(f"{y}::m{s}", 16, cur)
            nodes.append(Node("Max", [cur, p], [m], dict(rnpu_q=x), m))
            cur = m
        slc(cur, 0, 1, y)
        g.shape[y] = [1, 1] + list(g.shape[x][2:])
        i = g.nodes.index(n)
        g.nodes[i:i + 1] = nodes
    # a convolution over one-channel maps concatenated
    prod, cons = g.producers(), g.consumers()
    for n in list(g.nodes):
        if n.op != "Conv" or n.attr("group", 1) != 1 or n.inputs[1] not in g.consts:
            continue
        cat = prod.get(n.inputs[0])
        if cat is None or cat.op != "Concat" or int(cat.attr("axis", 0)) % 4 != 1 or len(cons.get(cat.outputs[0], [])) != 1:
            continue
        chans = [int(g.shape[t][1]) for t in cat.inputs]
        # (one-channel maps only: each part's sum is requantized to 8 bits,
        # which a wide concatenation would pay for: YOLOP 0.9971 -> 0.9925)
        if any(c != 1 for c in chans) or any(t in g.consts for t in cat.inputs):
            continue
        W = np.asarray(g.consts[n.inputs[1]], np.float32)
        b = np.asarray(g.consts[n.inputs[2]], np.float32) if len(n.inputs) > 2 and n.inputs[2] else None
        y = n.outputs[0]
        nodes, off, acc = [], 0, None
        attrs = {k: v for k, v in n.attrs.items()}
        for j, (t, c) in enumerate(zip(cat.inputs, chans)):
            w = _const(g, f"{y}::w{j}", W[:, off:off + c])
            off += c
            ins = [t, w] + ([_const(g, f"{y}::b", b)] if j == 0 and b is not None else [])
            part = y if (j == len(chans) - 1 and acc is None) else f"{y}::part{j}"
            shape_like(part, W.shape[0], y)
            nodes.append(Node("Conv", ins, [part], dict(attrs, rnpu_q=y), f"{y}::conv{j}"))
            if acc is not None:
                s_ = y if j == len(chans) - 1 else f"{y}::sum{j}"
                shape_like(s_, W.shape[0], y)
                nodes.append(Node("Add", [part, acc], [s_], dict(rnpu_q=y), f"{y}::add{j}"))
                acc = s_
            else:
                acc = part
        i = g.nodes.index(n)
        g.nodes[i:i + 1] = nodes
        g.nodes.remove(cat)
        prod, cons = g.producers(), g.consumers()
    # a one-channel sigmoid gate times C-channel maps
    prod, cons = g.producers(), g.consumers()
    for sg in list(g.nodes):
        if sg.op != "Sigmoid" or sg not in g.nodes:
            continue
        z = prod.get(sg.inputs[0])
        s = sg.outputs[0]
        if z is None or z.op != "Conv" or z.inputs[1] not in g.consts or g.shape.get(s, [0, 0])[1] != 1 or \
                len(cons.get(z.outputs[0], [])) != 1 or s in g.outputs:
            continue
        W = np.asarray(g.consts[z.inputs[1]], np.float32)
        b = np.asarray(g.consts[z.inputs[2]], np.float32).reshape(-1) if len(z.inputs) > 2 and z.inputs[2] else \
            np.zeros(1, np.float32)
        uses = []  # (Mul node, the C-channel input, negated)
        ok = True
        for r in cons.get(s, []):
            if r.op == "Mul" and len(r.inputs) == 2:
                o = r.inputs[0] if r.inputs[1] == s else r.inputs[1]
                uses.append((r, o, False))
            elif r.op == "Sub" and r.inputs[1] == s and r.inputs[0] in g.consts and \
                    float(np.asarray(g.consts[r.inputs[0]]).reshape(-1)[0]) == 1.0 and np.size(g.consts[r.inputs[0]]) == 1:
                for r2 in cons.get(r.outputs[0], []):
                    if r2.op == "Mul" and len(r2.inputs) == 2:
                        o = r2.inputs[0] if r2.inputs[1] == r.outputs[0] else r2.inputs[1]
                        uses.append((r2, o, True))
                    else:
                        ok = False
                if r.outputs[0] in g.outputs:
                    ok = False
            else:
                ok = False
        if not ok or not uses or any(len(g.shape.get(o, [])) != 4 or g.shape[o][2:] != g.shape[s][2:] for _, o, _ in uses):
            continue
        for k, (mul, o, neg) in enumerate(uses):
            C = int(g.shape[o][1])
            sgn = -1.0 if neg else 1.0
            wn = _const(g, f"{s}::w{k}", np.repeat(W * sgn, C, axis=0))
            bn = _const(g, f"{s}::b{k}", np.repeat(b * sgn, C))
            zc = shape_like(f"{s}::z{k}", C, o)
            ac = shape_like(f"{s}::g{k}", C, o)
            i = g.nodes.index(mul)
            g.nodes[i:i] = [Node("Conv", [z.inputs[0], wn, bn], [zc], dict(z.attrs), f"{s}::conv{k}"),
                            Node("Sigmoid", [zc], [ac], {}, f"{s}::sig{k}")]
            mul.inputs = [o, ac]
        for r in list(cons.get(s, [])):
            if r.op == "Sub" and r in g.nodes:
                g.nodes.remove(r)
        for t in (sg, z):
            if t in g.nodes:
                g.nodes.remove(t)
        prod, cons = g.producers(), g.consumers()


def bilinear_convs(g):
    """int8: a linear Resize, half-pixel, by a whole factor s per axis, even
    (PP-LiteSeg's 2, 4 and 8), as a nearest one, then down the columns a
    depthwise (s + 1) x 1 convolution of [1/2, 1, ..., 1, 1/2] / s and a Mul
    by a factor per row, then the same along the rows (1 x (s + 1)) and a
    factor per column. With zero padding, the first and last s / 2 rows read
    the edge row's value and padding only: their factor (1 over the weight
    their taps keep) gives the edge row's value, as the clamped bilinear
    does. An axis of size 1 is constant (the nearest alone). The planner
    fuses each Mul into its convolution (Conv2dDesc::row_scale / col_scale);
    the rewritten graph is ONNX as it is (the CPU runs it the same)."""
    for n in list(g.nodes):
        if n.op != "Resize" or n.attr("mode", "nearest") != "linear" or \
                n.attr("coordinate_transformation_mode", "half_pixel") not in ("half_pixel", "pytorch_half_pixel"):
            continue
        x, y = n.inputs[0], n.outputs[0]
        si, so = g.shape.get(x), g.shape.get(y)
        # (not a model output: its float result costs the CPU more as int8
        # converted than as its own resize, PP-LiteSeg's x8 to 512 x 512)
        if not si or not so or len(si) != 4 or si[0] != 1 or list(si[:2]) != list(so[:2]) or y in g.outputs:
            continue
        (H, W), (OH, OW) = si[2:], so[2:]
        if OH % H or OW % W or OH == 1 or OW == 1:
            continue
        sh, sw = OH // H, OW // W
        axes = []  # (axis, s) that need the convolution
        ok = True
        for ax, s, n_in in ((2, sh, H), (3, sw, W)):
            if s == 1 or n_in == 1:
                continue
            if s % 2 or s > 14:
                ok = False
            axes.append((ax, s))
        if not ok:
            continue
        C = si[1]
        nodes, cur = [], x
        if (sh, sw) != (1, 1):
            u = y + "::near" if axes else y
            sz = y + "::sizes"
            g.consts[sz] = np.array([1, C, OH, OW], np.int64)
            g.shape[sz], g.dtype[sz] = [4], np.dtype(np.int64)
            # (roi and scales as empty constants: an omitted input is not
            # valid at every opset)
            none = y + "::none"
            g.consts[none] = np.zeros(0, np.float32)
            g.shape[none], g.dtype[none] = [0], np.dtype(np.float32)
            nodes.append(Node("Resize", [x, none, none, sz], [u], dict(mode="nearest", nearest_mode="floor",
                                                                     coordinate_transformation_mode="asymmetric",
                                                                     rnpu_copy=1), n.name + "/nearest"))
            g.shape[u], g.dtype[u] = [1, C, OH, OW], g.dtype.get(x, np.dtype(np.float32))
            cur = u
        for k, (ax, s) in enumerate(axes):
            taps = np.ones(s + 1) / s
            taps[0] = taps[-1] = 0.5 / s
            L = OH if ax == 2 else OW
            keep = np.array([sum(taps[j] for j in range(s + 1) if 0 <= i - s // 2 + j < L) for i in range(L)])
            last = k == len(axes) - 1
            c_out, m_out = y + f"::blur{ax}", (y if last else y + f"::scaled{ax}")
            wn, fn = y + f"::w{ax}", y + f"::f{ax}"
            kshape = [s + 1, 1] if ax == 2 else [1, s + 1]
            g.consts[wn] = np.broadcast_to(taps.reshape([1, 1] + kshape), [C, 1] + kshape).astype(np.float32).copy()
            g.consts[fn] = (1.0 / keep).astype(np.float32).reshape([1, 1, L, 1] if ax == 2 else [1, 1, 1, L])
            for t in (wn, fn):
                g.shape[t], g.dtype[t] = list(g.consts[t].shape), np.dtype(np.float32)
            pads = [s // 2, 0, s // 2, 0] if ax == 2 else [0, s // 2, 0, s // 2]
            nodes.append(Node("Conv", [cur, wn], [c_out], dict(kernel_shape=kshape, pads=pads, group=C, rnpu_copy=1),
                              n.name + f"/blur{ax}"))
            nodes.append(Node("Mul", [c_out, fn], [m_out], {}, n.name + f"/edge{ax}"))
            for t in (c_out, m_out):
                g.shape[t], g.dtype[t] = [1, C, OH, OW], g.dtype.get(x, np.dtype(np.float32))
            cur = m_out
        i = g.nodes.index(n)
        if not nodes:  # the same size: its readers take the input
            if y in g.outputs:
                continue
            for c in g.nodes:
                c.inputs = [x if t == y else t for t in c.inputs]
        g.nodes[i:i + 1] = nodes


def split_pools(g):
    """An AveragePool whose windows tile the map (kernel == stride, no
    padding) past the NPU's stride of 7 (PP-LiteSeg's 8 x 8 over 16 x 16):
    two of them, kernel and stride a and s / a (the mean of equal blocks'
    means is the mean)."""
    for n in list(g.nodes):
        if n.op != "AveragePool":
            continue
        k, st = list(n.attr("kernel_shape", [])), list(n.attr("strides", [1, 1]))
        x, y = n.inputs[0], n.outputs[0]
        s = g.shape.get(x)
        if not s or len(s) != 4 or len(k) != 2 or k != st or max(k) <= 7 or any(n.attr("pads", [0, 0, 0, 0])) or \
                n.attr("auto_pad", "NOTSET") not in ("NOTSET", "VALID") or n.attr("ceil_mode", 0) or \
                s[2] % k[0] or s[3] % k[1]:
            continue
        a = [next((f for f in (4, 2, 3, 5, 6, 7) if v % f == 0 and v // f <= 7 and f <= 7), 0) for v in k]
        if not all(a):
            continue
        mid = y + "::pool"
        g.shape[mid] = [s[0], s[1], s[2] // a[0], s[3] // a[1]]
        g.dtype[mid] = g.dtype.get(x, np.dtype(np.float32))
        g.origin[mid] = x
        b = [v // f for v, f in zip(k, a)]
        i = g.nodes.index(n)
        g.nodes[i:i + 1] = [Node("AveragePool", [x], [mid], dict(kernel_shape=a, strides=a), n.name + "/a"),
                            Node("AveragePool", [mid], [y], dict(kernel_shape=b, strides=b), n.name + "/b")]


def pixel_shuffle(g):
    """DepthToSpace (4-D, block b 2, 4 or 8) as two transposed convolutions of
    one axis each, kernel == stride == b, weights 0 / 1: along the row (C to
    C / b channels, W b times), then down the columns (to C / b^2, H b
    times). The NPU's DECONV mode costs as a convolution over its output:
    one 2-D b x b kernel takes b^2 taps of all C channels per output pixel,
    the two b of C, then b of C / b (Real-ESRGAN's x4 tail, 48 -> 3 over
    128 x 128: 9 ms as one). Both nodes are marked copies (rnpu_copy): the
    values pass unchanged, so one quantization holds for all three."""
    for n in list(g.nodes):
        if n.op != "DepthToSpace":
            continue
        x, y = n.inputs[0], n.outputs[0]
        s = g.shape.get(x)
        b, mode = int(n.attr("blocksize", 0)), n.attr("mode", "DCR")
        if not s or len(s) != 4 or s[0] != 1 or b not in (2, 4, 8) or s[1] % (b * b) or mode not in ("CRD", "DCR"):
            continue
        C, H, W = s[1:]
        O = C // (b * b)
        w1 = np.zeros((C, O * b, 1, b), np.float32)  # [in, out, kh, kw]
        w2 = np.zeros((O * b, O, b, 1), np.float32)
        for c in range(O):
            for i in range(b):
                w2[c * b + i, c, i, 0] = 1.0
                for j in range(b):
                    w1[c * b * b + i * b + j if mode == "CRD" else (i * b + j) * O + c, c * b + i, 0, j] = 1.0
        mid, wr, wc = y + "::rows", y + "::w_rows", y + "::w_cols"
        g.consts[wr], g.consts[wc] = w1, w2
        g.shape[wr], g.shape[wc] = list(w1.shape), list(w2.shape)
        g.dtype[wr] = g.dtype[wc] = np.dtype(np.float32)
        g.shape[mid] = [1, O * b, H, W * b]
        g.dtype[mid] = g.dtype.get(x, np.dtype(np.float32))
        g.origin[mid] = x
        k = g.nodes.index(n)
        g.nodes[k:k + 1] = [
            Node("ConvTranspose", [x, wr], [mid], dict(kernel_shape=[1, b], strides=[1, b], rnpu_copy=1),
                 n.name + "/rows"),
            Node("ConvTranspose", [mid, wc], [y], dict(kernel_shape=[b, 1], strides=[b, 1], rnpu_copy=1),
                 n.name + "/cols")]


def patch_convs(g):
    """fp16: a ViT's patch embedding, kernel == stride P past the NPU's 7
    (RF-DETR's DINOv2: 16): the image cut into its patches on the CPU (a
    Reshape and a Transpose, one copy), then a 1 x 1 convolution over C P^2
    channels the NPU runs. RF-DETR's 16 x 16 one took 8 to 22 ms on the CPU."""
    for n in list(g.nodes):
        if n.op != "Conv" or len(n.inputs) < 2 or n.inputs[1] not in g.consts:
            continue
        x, y = n.inputs[0], n.outputs[0]
        s, w = g.shape.get(x), np.asarray(g.consts[n.inputs[1]])
        if not s or len(s) != 4 or s[0] != 1 or w.ndim != 4 or int(n.attr("group", 1)) != 1 or \
                list(n.attr("dilations", [1, 1])) != [1, 1] or any(n.attr("pads", [0, 0, 0, 0])) or \
                n.attr("auto_pad", "NOTSET") not in ("NOTSET", "VALID"):
            continue
        k, st = list(n.attr("kernel_shape", list(w.shape[2:]))), list(n.attr("strides", [1, 1]))
        P = int(k[0])
        if not (k[0] == k[1] == st[0] == st[1] == w.shape[2] == w.shape[3] and P > 7) or s[2] < P or s[3] < P:
            continue
        C, Ho, Wo, O = int(s[1]), int(s[2]) // P, int(s[3]) // P, int(w.shape[0])
        dt = g.dtype.get(x, np.dtype(np.float32))
        pre = []
        if Ho * P != s[2] or Wo * P != s[3]:
            # rows and columns past the last whole patch, which the convolution
            # never reads (LVFace's 9 x 9 over 112: 4 of each), cut off first
            xc, c0, c1, ca = (g.fresh(f"{y}::patch_{t}") for t in ("crop", "c0", "c1", "ca"))
            g.consts[c0], g.consts[c1] = np.array([0, 0], np.int64), np.array([Ho * P, Wo * P], np.int64)
            g.consts[ca] = np.array([2, 3], np.int64)
            for c in (c0, c1, ca):
                g.shape[c], g.dtype[c] = [2], np.dtype(np.int64)
            g.shape[xc], g.dtype[xc] = [1, C, Ho * P, Wo * P], dt
            g.origin[xc] = x
            pre = [Node("Slice", [x, c0, c1, ca], [xc], {}, (n.name or y) + "/patch_crop")]
            x = xc
        x6, t6, x2 = (g.fresh(f"{y}::patch_{t}") for t in ("x6", "t6", "x2"))
        c6, c2, w2 = (g.fresh(f"{y}::patch_{t}") for t in ("shape6", "shape2", "w"))
        g.consts[c6] = np.array([1, C, Ho, P, Wo, P], np.int64)
        g.consts[c2] = np.array([1, C * P * P, Ho, Wo], np.int64)
        g.consts[w2] = w.reshape(O, C * P * P, 1, 1)  # (input channels in the order c, ky, kx)
        for c in (c6, c2, w2):
            g.shape[c], g.dtype[c] = list(np.shape(g.consts[c])), np.asarray(g.consts[c]).dtype
        g.shape[x6], g.shape[t6], g.shape[x2] = [1, C, Ho, P, Wo, P], [1, C, P, P, Ho, Wo], [1, C * P * P, Ho, Wo]
        g.dtype[x6] = g.dtype[t6] = g.dtype[x2] = dt
        g.origin[x6] = g.origin[t6] = g.origin[x2] = x
        at = g.nodes.index(n)
        name = n.name or y
        g.nodes[at:at + 1] = pre + [
            Node("Reshape", [x, c6], [x6], {}, name + "/patch_rows"),
            Node("Transpose", [x6], [t6], {"perm": [0, 1, 3, 5, 2, 4]}, name + "/patch_cut"),
            Node("Reshape", [t6, c2], [x2], {}, name + "/patch_cols"),
            Node("Conv", [x2, w2] + list(n.inputs[2:]), [y], {"kernel_shape": [1, 1], "strides": [1, 1]}, name)]


def psa_attention(g):
    """YOLO11 / YOLO26's attention over a map's pixels (PSA) as attention over
    tokens, the form the planner takes to the NPU. There, one 1x1 convolution
    makes Q, K and V of every head, the heads one after the other ([q k v] of
    head 0, then of head 1); its output channels are reordered (its weights'
    and bias' rows) to all heads' Q, all K, all V, so each is one run of
    channels. Nothing else reads that output, and no activation follows, so
    the values are the same. Runs before the calibration (the rewritten graph
    is ONNX as it is). Returns how many it rewrote."""
    done = 0
    for sm in list(g.nodes):
        if sm.op != "Softmax":
            continue
        prod = {o: n for n in g.nodes for o in n.outputs}
        cons = {}
        for n in g.nodes:
            for i in n.inputs:
                cons.setdefault(i, []).append(n)

        def one(t, op):
            c = cons.get(t, [])
            return c[0] if len(c) == 1 and c[0].op == op and t not in g.outputs else None

        def made(t, op):
            n = prod.get(t)
            return n if n is not None and n.op == op and len(cons.get(t, [])) == 1 and t not in g.outputs else None

        s = g.shape.get(sm.inputs[0])
        if not s or len(s) != 4 or s[0] != 1 or s[2] != s[3] or g.softmax_axis(sm) != 3:
            continue
        def scaled(t):
            """t = x * scalar or x / scalar: (x, [node], (op, constant))."""
            n = made(t, "Mul") or made(t, "Div")
            if n is None:
                return t, [], None
            k = next((i for i in n.inputs if i in g.consts and np.size(g.consts[i]) == 1), None)
            u = next((i for i in n.inputs if i != k), None)
            if k is None or u is None or (n.op == "Div" and n.inputs[1] != k):
                return t, [], None
            return u, [n], (n.op, k)

        # (the scale on the scores, or on Q: YOLO11's and YOLO26's exports)
        N = int(s[2])
        t, sc, s1 = scaled(sm.inputs[0])
        mm1 = made(t, "MatMul")
        qt = made(mm1.inputs[0], "Transpose") if mm1 is not None else None
        if qt is None or list(qt.attr("perm", [])) != [0, 1, 3, 2]:
            continue
        qs, sc2, s2 = scaled(qt.inputs[0])
        scales = [i for i in (s2, s1) if i is not None]
        sp = prod.get(qs)
        pt = one(sm.outputs[0], "Transpose")
        if sp is None or sp.op != "Split" or len(sp.outputs) != 3 or pt is None or \
                list(pt.attr("perm", [])) != [0, 1, 3, 2]:
            continue
        mm2 = one(pt.outputs[0], "MatMul")
        q, k, v = sp.outputs
        if mm2 is None or mm2.inputs[0] != v or mm2.inputs[1] != pt.outputs[0] or qs != q or \
                mm1.inputs[1] != k or any(len(cons.get(i, [])) != 1 for i in (q, k)) or \
                any(i in g.outputs for i in (q, k, v)):
            continue
        rs, out = made(sp.inputs[0], "Reshape"), one(mm2.outputs[0], "Reshape")
        conv = made(rs.inputs[0], "Conv") if rs is not None else None
        if conv is None or out is None or int(sp.attr("axis", 0)) % 4 != 2:
            continue
        x, (H_, dq, dk, dv) = conv.outputs[0], (int(g.shape[q][1]),) + tuple(int(g.shape[i][2]) for i in (q, k, v))
        xs, step = g.shape[x], dq + dk + dv
        if len(xs) != 4 or xs[0] != 1 or list(g.shape[rs.outputs[0]]) != [1, H_, step, N] or \
                xs[1] != H_ * step or xs[2] * xs[3] != N or dq != dk or int(conv.attr("group", 1)) != 1 or \
                conv.inputs[1] not in g.consts or any(i and i not in g.consts for i in conv.inputs[2:]) or \
                list(g.shape[out.outputs[0]]) != [1, H_ * dv, xs[2], xs[3]]:
            continue
        # V's other readers (the positional convolution's Reshape to a map)
        pe = [n for n in cons[v] if n is not mm2]
        if any(n.op != "Reshape" or list(g.shape[n.outputs[0]]) != list(g.shape[out.outputs[0]]) or
               n.inputs[0] != v for n in pe):
            continue
        C, H, W = (int(i) for i in xs[1:])
        order = np.array([h * step + a + j for a, d in ((0, dq), (dq, dk), (dq + dk, dv)) for h in range(H_)
                          for j in range(d)])
        base, nodes = x + "::psa", []

        def const(tag, val):
            nm = f"{base}/{tag}"
            g.consts[nm] = np.asarray(val)
            g.shape[nm], g.dtype[nm] = list(np.shape(val)), np.asarray(val).dtype
            return nm

        def node(op, ins, tag, shape, **attrs):
            nm = f"{base}/{tag}"
            nodes.append(Node(op, ins, [nm], attrs, f"{sm.name}/{tag}"))
            g.shape[nm], g.dtype[nm] = list(shape), g.dtype[x]
            return nm

        def split(t, axis, sizes, tags, shapes):
            outs = [f"{base}/{i}" for i in tags]
            ins, attrs = [t], dict(axis=axis)
            if g.opset >= 13:
                ins.append(const(f"{tags[0]}_sizes", np.array(sizes, np.int64)))
            else:
                attrs["split"] = list(sizes)
            nodes.append(Node("Split", ins, outs, attrs, f"{sm.name}/{tags[0]}_split"))
            for o, sh in zip(outs, shapes):
                g.shape[o], g.dtype[o] = list(sh), g.dtype[x]
            return outs

        # the convolution, its output channels in the new order
        conv.inputs[1] = const("w", np.asarray(g.consts[conv.inputs[1]])[order])
        if len(conv.inputs) > 2 and conv.inputs[2]:
            conv.inputs[2] = const("b", np.asarray(g.consts[conv.inputs[2]])[order])
        conv.outputs[0] = xn = base + "/qkv"
        g.shape[xn], g.dtype[xn] = list(xs), g.dtype[x]
        a, b = H_ * (dq + dk), H_ * dv
        if pe:
            vmap = split(xn, 1, [a, b], ["qk_map", "v_map"], [[1, a, H, W], [1, b, H, W]])[1]
        tok = node("Transpose", [xn], "hwc", [1, H, W, C], perm=[0, 2, 3, 1])
        tok = node("Reshape", [tok, const("s_tok", np.array([1, N, C], np.int64))], "tokens", [1, N, C])
        parts = split(tok, 2, [H_ * dq, H_ * dk, H_ * dv], ["tq", "tk", "tv"],
                      [[1, N, H_ * d] for d in (dq, dk, dv)])
        hd = []
        for tag, t_, d, perm in (("q", parts[0], dq, [0, 2, 1, 3]), ("k", parts[1], dk, [0, 2, 3, 1]),
                                 ("v", parts[2], dv, [0, 2, 1, 3])):
            r = node("Reshape", [t_, const(f"s_{tag}", np.array([1, N, H_, d], np.int64))], f"r{tag}", [1, N, H_, d])
            full = [1, N, H_, d]
            hd.append(node("Transpose", [r], f"h{tag}", [full[i] for i in perm], perm=perm))
        score = node("MatMul", hd[:2], "scores", [1, H_, N, N])
        for j, (sop, sk) in enumerate(scales):
            score = node(sop, [score, sk], f"scaled{j}", [1, H_, N, N])
        p = node("Softmax", [score], "p", [1, H_, N, N], axis=-1 if g.opset >= 13 else 3)
        y = node("MatMul", [p, hd[2]], "y", [1, H_, N, dv])
        y = node("Transpose", [y], "yt", [1, N, H_, dv], perm=[0, 2, 1, 3])
        y = node("Reshape", [y, const("s_y", np.array([1, N, b], np.int64))], "merged", [1, N, b])
        y = node("Reshape", [y, const("s_yh", np.array([1, H, W, b], np.int64))], "yhwc", [1, H, W, b])
        o = out.outputs[0]
        # (the same pixels as a map and as a row of tokens: one NPU tensor,
        # which the planner takes from here)
        g.psa |= {f"{base}/hwc", tok, y}
        drop = [sm, mm1, qt, sp, pt, mm2, rs, out] + sc + sc2 + pe
        nodes.append(Node("Transpose", [y], [o], dict(perm=[0, 3, 1, 2]), f"{sm.name}/chw"))
        g.nodes = [n for n in g.nodes if not any(n is d for d in drop)] + nodes
        for n in pe:  # (the positional convolution reads V's channels of the map)
            for m in g.nodes:
                m.inputs = [vmap if i == n.outputs[0] else i for i in m.inputs]
        done += 1
    if done:
        g.toposort()  # (prune takes the nodes in order)
        g.prune()
    return done


def _relu_twice(g):
    """Relu(Relu(x)) -> Relu(x) (Depth-Anything's last: the head's own and
    the model's)."""
    prod = g.producers()
    for n in list(g.nodes):
        if n.op == "Relu" and (p := prod.get(n.inputs[0])) is not None and p.op == "Relu" and \
                n.outputs[0] not in g.outputs:
            y, x = n.outputs[0], n.inputs[0]
            for c in g.nodes:
                c.inputs = [x if t == y else t for t in c.inputs]
            g.nodes.remove(n)


def canonical(g):
    """Rewrites the spelled-out forms of common activations as one node:
    HardSwish from x * HardSigmoid(x) or x * Clip(x + 3, 0, 6) / 6 (and
    / 6 then * x), GELU from 0.5 * x * (1 + Erf(x / sqrt 2)), Mish from
    x * Tanh(Softplus(x)); HardSigmoid from Clip(x + 3, 0, 6) / 6."""
    from .ir import Node as _N  # noqa: F401  (same module; kept for clarity)

    def cval(name):
        if name in g.consts and np.size(g.consts[name]) == 1:
            return float(np.asarray(g.consts[name]).reshape(-1)[0])
        return None

    changed = True
    while changed:
        changed = False
        prod, cons = g.producers(), g.consumers()

        def only(t):
            c = cons.get(t, [])
            return len(c) == 1 and t not in g.outputs

        def other(n, t):
            return n.inputs[1] if n.inputs[0] == t else n.inputs[0]

        for n in list(g.nodes):
            # Clip(x + 3, 0, 6) [/ 6 | * 1/6]  ->  HardSigmoid(x) * (6 if no division)
            if n.op == "Clip" and len(n.inputs) >= 3 and cval(n.inputs[1]) == 0.0 and cval(n.inputs[2]) == 6.0:
                a = prod.get(n.inputs[0])
                if a is not None and a.op == "Add" and only(n.inputs[0]):
                    k = next((i for i in a.inputs if cval(i) == 3.0), None)
                    if k is not None:
                        x = other(a, k)
                        d = cons.get(n.outputs[0], [])
                        # x * Clip(x + 3, 0, 6) / 6 (the division last: YOLOv5 / YOLOP's
                        # Hardswish)  ->  HardSwish(x)
                        if len(d) == 1 and d[0].op == "Mul" and n.outputs[0] not in g.outputs and \
                                other(d[0], n.outputs[0]) == x and d[0].outputs[0] not in g.outputs:
                            e = cons.get(d[0].outputs[0], [])
                            if len(e) == 1 and ((e[0].op == "Div" and e[0].inputs[0] == d[0].outputs[0] and
                                                 cval(e[0].inputs[1]) == 6.0) or
                                                (e[0].op == "Mul" and
                                                 abs((cval(other(e[0], d[0].outputs[0])) or 0) - 1 / 6) < 1e-6)):
                                g.nodes[g.nodes.index(e[0])] = Node("HardSwish", [x], e[0].outputs, {}, e[0].name)
                                for m in (d[0], n, a):
                                    g.nodes.remove(m)
                                changed = True
                                break
                        if len(d) == 1 and n.outputs[0] not in g.outputs and \
                                ((d[0].op == "Div" and d[0].inputs[0] == n.outputs[0] and cval(d[0].inputs[1]) == 6.0) or
                                 (d[0].op == "Mul" and abs((cval(other(d[0], n.outputs[0])) or 0) - 1 / 6) < 1e-6)):
                            hs = d[0]
                            g.nodes[g.nodes.index(hs)] = Node("HardSigmoid", [x], hs.outputs, {"alpha": 1 / 6, "beta": 0.5},
                                                             hs.name)
                            g.nodes.remove(n)
                            g.nodes.remove(a)
                            changed = True
                            break
            # x * HardSigmoid(x; 1/6, 0.5)  ->  HardSwish(x)
            if n.op == "Mul" and len(n.inputs) == 2:
                for t in n.inputs:
                    h = prod.get(t)
                    x = other(n, t)
                    if h is not None and h.op == "HardSigmoid" and h.inputs[0] == x and only(t) and \
                            abs(h.attr("alpha", 0.2) - 1 / 6) < 1e-6 and abs(h.attr("beta", 0.5) - 0.5) < 1e-6:
                        g.nodes[g.nodes.index(n)] = Node("HardSwish", [x], n.outputs, {}, n.name)
                        g.nodes.remove(h)
                        changed = True
                        break
                if changed:
                    break
            # GELU: Erf(x / sqrt2 | x * 1/sqrt2) -> + 1 -> * x -> * 0.5 (any order of the two Muls)
            if n.op == "Erf":
                dv = prod.get(n.inputs[0])
                if dv is None or not only(n.inputs[0]):
                    continue
                if dv.op == "Div" and abs((cval(dv.inputs[1]) or 0) - 1.4142135) < 1e-4:
                    x = dv.inputs[0]
                elif dv.op == "Mul" and abs((cval(other(dv, dv.inputs[0] if cval(dv.inputs[1]) else dv.inputs[1])) or 0)
                                            - 0.70710678) < 1e-4:
                    x = dv.inputs[0] if cval(dv.inputs[1]) else dv.inputs[1]
                else:
                    continue
                ad = cons.get(n.outputs[0], [])
                if len(ad) != 1 or ad[0].op != "Add" or cval(other(ad[0], n.outputs[0])) != 1.0:
                    continue
                m1 = cons.get(ad[0].outputs[0], [])
                if len(m1) != 1 or m1[0].op != "Mul":
                    continue
                o1 = other(m1[0], ad[0].outputs[0])
                chain = [dv, n, ad[0], m1[0]]
                if o1 == x:  # (1 + erf) * x, then * 0.5
                    m2 = cons.get(m1[0].outputs[0], [])
                    if len(m2) != 1 or m2[0].op != "Mul" or cval(other(m2[0], m1[0].outputs[0])) != 0.5:
                        continue
                    chain.append(m2[0])
                elif cval(o1) == 0.5 or (prod.get(o1) is not None and prod[o1].op == "Mul" and x in prod[o1].inputs
                                         and any(cval(i) == 0.5 for i in prod[o1].inputs) and only(o1)):
                    if cval(o1) == 0.5:  # (1 + erf) * 0.5, then * x
                        m2 = cons.get(m1[0].outputs[0], [])
                        if len(m2) != 1 or m2[0].op != "Mul" or other(m2[0], m1[0].outputs[0]) != x:
                            continue
                        chain.append(m2[0])
                    else:  # (x * 0.5) * (1 + erf)
                        chain.insert(0, prod[o1])
                else:
                    continue
                last = chain[-1]
                g.nodes[g.nodes.index(last)] = Node("Gelu", [x], last.outputs, {}, last.name)
                for c in chain[:-1]:
                    if c in g.nodes:
                        g.nodes.remove(c)
                changed = True
                break
            # GELU, tanh form (HF's gelu_pytorch_tanh):
            # 0.5 * x * (1 + Tanh(sqrt(2/pi) * (x + 0.044715 * x^3))), x^3 as
            # x * (x * x) or Pow(x, 3), the products in any order.
            if n.op == "Tanh":
                ms = prod.get(n.inputs[0])
                if ms is None or ms.op != "Mul" or not only(n.inputs[0]):
                    continue
                ks = [cval(i) for i in ms.inputs]
                if not any(k is not None and abs(k - 0.7978845608) < 1e-5 for k in ks):
                    continue
                a0 = prod.get(ms.inputs[1] if ks[0] is not None else ms.inputs[0])
                if a0 is None or a0.op != "Add" or not only(a0.outputs[0]):
                    continue
                chain, x = None, None
                for xi in a0.inputs:
                    m2 = prod.get(other(a0, xi))
                    if m2 is None or m2.op != "Mul" or not only(m2.outputs[0]):
                        continue
                    kc = [cval(i) for i in m2.inputs]
                    if not any(k is not None and abs(k - 0.044715) < 1e-6 for k in kc):
                        continue
                    m1 = prod.get(m2.inputs[1] if kc[0] is not None else m2.inputs[0])
                    if m1 is None or not only(m1.outputs[0]):
                        continue
                    if m1.op == "Pow" and m1.inputs[0] == xi and cval(m1.inputs[1]) == 3.0:
                        chain, x = [m1, m2, a0, ms, n], xi
                    elif m1.op == "Mul" and xi in m1.inputs:
                        m0 = prod.get(other(m1, xi))
                        if m0 is not None and m0.op == "Mul" and m0.inputs == [xi, xi] and only(m0.outputs[0]):
                            chain, x = [m0, m1, m2, a0, ms, n], xi
                    if chain:
                        break
                if not chain:
                    continue
                ad = cons.get(n.outputs[0], [])
                if len(ad) != 1 or ad[0].op != "Add" or cval(other(ad[0], n.outputs[0])) != 1.0:
                    continue
                m4 = cons.get(ad[0].outputs[0], [])
                if len(m4) != 1 or m4[0].op != "Mul" or not only(ad[0].outputs[0]):
                    continue
                chain.append(ad[0])
                o1 = other(m4[0], ad[0].outputs[0])
                chain.append(m4[0])
                if o1 == x:  # x * (1 + tanh), then * 0.5
                    m5 = cons.get(m4[0].outputs[0], [])
                    if len(m5) != 1 or m5[0].op != "Mul" or cval(other(m5[0], m4[0].outputs[0])) != 0.5 or \
                            not only(m4[0].outputs[0]):
                        continue
                    chain.append(m5[0])
                elif prod.get(o1) is not None and prod[o1].op == "Mul" and x in prod[o1].inputs and \
                        any(cval(i) == 0.5 for i in prod[o1].inputs) and only(o1):  # (0.5 * x) * (1 + tanh)
                    chain.insert(0, prod[o1])
                else:
                    continue
                last = chain[-1]
                g.nodes[g.nodes.index(last)] = Node("Gelu", [x], last.outputs, {"approximate": "tanh"}, last.name)
                for c in chain[:-1]:
                    if c in g.nodes:
                        g.nodes.remove(c)
                changed = True
                break
            # LayerNorm as exported below opset 17, over the last axis:
            # (x - mean) / Sqrt(mean((x - mean)^2) + eps) [* gamma] [+ beta].
            if n.op in ("Div", "Mul") and (ln := _layernorm_chain(g, n, prod, cons, cval, only)) is not None:
                chain, x, eps, gamma, beta, axis = ln
                r = len(g.shape[x])
                K = g.shape[x][axis]
                # One normalisation, several affines (Depth-Anything's taps:
                # a block's norm1 and the shared final norm on the same x):
                # a LayerNorm for each reader, its own gamma and beta.
                yd = chain[-1].outputs[0]
                rd = cons.get(yd, [])
                if gamma is None and beta is None and axis == r - 1 and len(rd) >= 2 and yd not in g.outputs and \
                        all(c.op == "Mul" and (gn := next((t for t in c.inputs if t != yd), None)) in g.consts and
                            np.size(g.consts[gn]) == K and along(g, gn, yd, -1) is not None for c in rd):
                    lns, gone = [], []
                    for c in rd:
                        gn = next(t for t in c.inputs if t != yd)
                        yy, bn = c.outputs[0], None
                        gone.append(c)
                        c2 = cons.get(yy, [])
                        if len(c2) == 1 and yy not in g.outputs and c2[0].op == "Add" and \
                                (b2 := next((t for t in c2[0].inputs if t != yy), None)) in g.consts and \
                                np.size(g.consts[b2]) == K and along(g, b2, yy, -1) is not None:
                            bn, yy = b2, c2[0].outputs[0]
                            gone.append(c2[0])
                        gk = f"{yy}:ln_gamma"
                        g.consts[gk] = np.asarray(g.consts[gn], np.float32).reshape(-1)
                        bk = f"{yy}:ln_beta"
                        g.consts[bk] = np.asarray(g.consts[bn], np.float32).reshape(-1) if bn is not None else \
                            np.zeros(K, np.float32)
                        lns.append(Node("LayerNormalization", [x, gk, bk], [yy], {"axis": -1, "epsilon": eps},
                                        c.name + "/ln"))
                    at = g.nodes.index(chain[-1])
                    g.nodes[at:at + 1] = lns
                    for c in chain[:-1] + gone:
                        if c in g.nodes:
                            g.nodes.remove(c)
                    changed = True
                    break
                ins = [x]
                for nm, v, dflt in (("gamma", gamma, 1.0), ("beta", beta, 0.0)):
                    if v is None:
                        v = f"{x}:ln_{nm}"
                        g.consts[v] = np.full(K, dflt, np.float32)
                    ins.append(v)
                last = chain[-1]
                at = g.nodes.index(last)
                if axis == r - 1:
                    g.nodes[at] = Node("LayerNormalization", ins, last.outputs, {"axis": -1, "epsilon": eps}, last.name)
                else:  # over the channels of [1, C, L] / [1, C, H, W]: channels last, normalised, back (free on the NPU)
                    perm = [0, 2, 1] if r == 3 else [0, 2, 3, 1]
                    inv = [0, 2, 1] if r == 3 else [0, 3, 1, 2]
                    t1, t2 = f"{x}:chlast", f"{last.outputs[0]}:chlast"
                    g.shape[t1] = g.shape[t2] = [g.shape[x][p] for p in perm]
                    g.origin[t1], g.origin[t2] = x, last.outputs[0]
                    ins[0] = t1
                    g.nodes[at:at + 1] = [Node("Transpose", [x], [t1], {"perm": perm}, last.name + "/to_last"),
                                          Node("LayerNormalization", ins, [t2], {"axis": -1, "epsilon": eps},
                                               last.name),
                                          Node("Transpose", [t2], last.outputs, {"perm": inv}, last.name + "/back")]
                for c in chain[:-1]:
                    if c in g.nodes:
                        g.nodes.remove(c)
                changed = True
                break
            # Mish: x * Tanh(Softplus(x))
            if n.op == "Mul" and len(n.inputs) == 2:
                for t in n.inputs:
                    th = prod.get(t)
                    x = other(n, t)
                    if th is not None and th.op == "Tanh" and only(t):
                        sp = prod.get(th.inputs[0])
                        if sp is not None and sp.op == "Softplus" and sp.inputs[0] == x and only(th.inputs[0]):
                            g.nodes[g.nodes.index(n)] = Node("Mish", [x], n.outputs, {}, n.name)
                            g.nodes.remove(th)
                            g.nodes.remove(sp)
                            changed = True
                            break
                if changed:
                    break


def large_negative_scores(g, vals, big):  # (vals: {tensor: Stat})
    """The tensors of `big` (past fp16's comfortable range) that are attention
    scores (a product of two activations, or that plus or times a constant, on
    the way to a Softmax over its last axis) and large only below zero: the
    Softmax gives their key probability zero, whatever the value, and fp16
    cannot overflow upwards. (Paraformer's encoder: scores down to -59546, up
    to 9034, in four of its layers.) Returns those."""
    prod = {o: n for n in g.nodes for o in n.outputs}
    safe = set()
    for sm in g.nodes:
        if sm.op != "Softmax":
            continue
        chain, t = [], sm.inputs[0]
        while t is not None:
            chain.append(t)
            n = prod.get(t)
            if n is None:
                break
            if n.op == "MatMul":
                if not any(i in g.consts for i in n.inputs):
                    lo = min(vals[c].lo if c in vals else 0.0 for c in chain)
                    hi = max(vals[c].hi if c in vals else 0.0 for c in chain)
                    if hi <= 32768.0 and lo >= -65504.0:
                        safe.update(c for c in chain if c in big)
                break
            k = [i for i in n.inputs if i in g.consts]
            if n.op not in ("Add", "Mul", "Div") or len(n.inputs) != 2 or len(k) != 1 or (n.op == "Div" and n.inputs[1] != k[0]):
                break
            t = next(i for i in n.inputs if i not in k)
    return safe


def focus_conv(g):
    """YOLOv5's Focus: the four pixels of every 2 x 2 block as channels (Slices
    by 2 along both axes, a Concat), then a convolution of stride 1: one
    convolution of the input itself, kernel 2k, stride 2, padding 2p, its
    weights the same numbers in other places. In int8 the NPU then reads the
    image's pixels itself (its 2 x 2 space-to-depth copy is the Focus). Not in
    fp16, whose image is converted on the CPU first: there it measured slower
    (YOLOP 113.5 to 117.3 ms). Returns how many."""
    def axis_slice(n):
        """(source, axis 2 or 3, start) of a Slice by 2 of one spatial axis."""
        if n.op != "Slice" or len(n.inputs) < 5 or not all(i in g.consts for i in n.inputs[1:5]):
            return None
        st, en, ax, sp = (np.asarray(g.consts[i]).reshape(-1) for i in n.inputs[1:5])
        if st.size != 1 or int(sp[0]) != 2 or int(st[0]) not in (0, 1) or int(en[0]) < 2 ** 30:
            return None
        return n.inputs[0], int(ax[0]) % 4, int(st[0])

    done = 0
    prod, cons = g.producers(), g.consumers()
    for cat in list(g.nodes):
        if cat.op != "Concat" or cat.attr("axis") not in (1, -3) or len(cat.inputs) != 4:
            continue
        offs, src = [], None
        for t in cat.inputs:
            b = prod.get(t)
            s2 = axis_slice(b) if b is not None else None
            a = prod.get(s2[0]) if s2 is not None else None
            s1 = axis_slice(a) if a is not None else None
            if s2 is None or s1 is None or {s1[1], s2[1]} != {2, 3}:
                break
            o = {s1[1]: s1[2], s2[1]: s2[2]}
            offs.append((o[2], o[3]))
            if src not in (None, s1[0]):
                break
            src = s1[0]
        else:
            if sorted(offs) != [(0, 0), (0, 1), (1, 0), (1, 1)] or not g.shape.get(src) or len(g.shape[src]) != 4:
                continue
            cs = cons.get(cat.outputs[0], [])
            if len(cs) != 1 or cs[0].op != "Conv" or cat.outputs[0] in g.outputs or cs[0].inputs[1] not in g.consts:
                continue
            cv = cs[0]
            N, C, H, W = g.shape[src]
            w = np.asarray(g.consts[cv.inputs[1]], np.float32)
            O, I, kh, kw = w.shape
            if H % 2 or W % 2 or I != 4 * C or cv.attr("group", 1) != 1 or list(cv.attr("strides", [1, 1])) != [1, 1] or \
                    list(cv.attr("dilations", [1, 1])) != [1, 1] or cv.attr("auto_pad", "NOTSET") not in ("NOTSET", "VALID"):
                continue
            pads = list(cv.attr("pads", [0, 0, 0, 0]))
            w2 = np.zeros((O, C, 2 * kh, 2 * kw), np.float32)
            for k, (a, b) in enumerate(offs):
                w2[:, :, a::2, b::2] = w[:, k * C:(k + 1) * C]
            wn = g.fresh(cv.inputs[1] + ":focus")
            g.consts[wn], g.shape[wn], g.dtype[wn] = w2, list(w2.shape), np.dtype(np.float32)
            cv.inputs = [src, wn] + list(cv.inputs[2:])
            cv.attrs = dict(cv.attrs, kernel_shape=[2 * kh, 2 * kw], strides=[2, 2], pads=[2 * p for p in pads])
            done += 1
            prod, cons = g.producers(), g.consumers()
    if done:
        g.prune()
        g.toposort()
    return done


def gemm_on_tokens(g):
    """Reshape [1, M, K] to [M, K], Gemm by a constant, Reshape back to
    [1, M, N] (what onnxsim makes of a MatMul and an Add on tokens): the linear
    layer again, on the tokens themselves. Its activation then follows it, its
    weights can be split (split_wide_linear) and no Reshape sits between. The
    same numbers; returns how many it rewrote."""
    done = 0
    prod = g.producers()
    cons = g.consumers()
    for n in list(g.nodes):
        if n.op != "Gemm" or len(n.inputs) < 2 or n.attr("transA", 0) or n.attr("alpha", 1.0) != 1.0 or \
                n.attr("beta", 1.0) != 1.0 or n.inputs[1] not in g.consts or n.inputs[0] in g.consts or \
                (len(n.inputs) > 2 and n.inputs[2] and n.inputs[2] not in g.consts):
            continue
        pre, post = prod.get(n.inputs[0]), cons.get(n.outputs[0], [])
        if pre is None or pre.op != "Reshape" or len(cons.get(n.inputs[0], [])) != 1 or len(post) != 1 or \
                post[0].op != "Reshape" or n.inputs[0] in g.outputs or n.outputs[0] in g.outputs:
            continue
        x, y = pre.inputs[0], post[0].outputs[0]
        xs, ys = g.shape.get(x), g.shape.get(y)
        W = np.asarray(g.consts[n.inputs[1]])
        K, N = (W.shape[1], W.shape[0]) if n.attr("transB", 0) else W.shape
        if not xs or not ys or len(xs) != 3 or len(ys) != 3 or xs[0] != 1 or ys[0] != 1 or xs[1] != ys[1] or \
                xs[2] != K or ys[2] != N or g.shape[n.inputs[0]] != [xs[1], K] or g.shape[n.outputs[0]] != [xs[1], N]:
            continue
        b = np.asarray(g.consts[n.inputs[2]]) if len(n.inputs) > 2 and n.inputs[2] else None
        if b is not None and (b := along(g, n.inputs[2], n.outputs[0], -1)) is None:
            continue
        wn = y + "::linear_w"
        g.consts[wn] = np.ascontiguousarray(W.T if n.attr("transB", 0) else W)
        g.shape[wn], g.dtype[wn] = [K, N], W.dtype
        new = []
        if b is None:
            new.append(Node("MatMul", [x, wn], [y], {}, n.name + "/linear"))
        else:
            bn, t = y + "::linear_b", y + "::linear"
            g.consts[bn] = b.astype(W.dtype)
            g.shape[bn], g.dtype[bn] = [N], W.dtype
            g.shape[t], g.dtype[t] = list(ys), g.dtype.get(y, W.dtype)
            new += [Node("MatMul", [x, wn], [t], {}, n.name + "/linear"), Node("Add", [t, bn], [y], {}, n.name + "/bias")]
        i = g.nodes.index(n)
        drop = {id(pre), id(n), id(post[0])}
        g.nodes[i:i + 1] = new
        g.nodes = [m for m in g.nodes if id(m) not in drop]
        done += 1
        prod, cons = g.producers(), g.consumers()
    if done:
        g.toposort()
        g.prune()
    return done


def split_wide_linear(g, width=512, at_least=1536):
    """A MatMul by a constant of K >= at_least rows, on token sequences, as
    MatMuls of `width` columns of the input each, their results added (an Add
    of the bias after it goes into the last). The weights of a wide layer do
    not fit beside its input in the convolution buffer, so the NPU reads all
    of them again for every few tokens (K 2048 to 512 over 400 tokens: 13
    times 2 MB, 2.5 ms of which 0.8 are arithmetic); a group's weights stay
    for hundreds of tokens. The sum is the same number, its terms in another
    order. Only where K is a multiple of 16 * the groups (the channel block),
    and the MatMul's result goes only on as a tensor of its own. Returns how
    many it split."""
    done = 0
    for n in list(g.nodes):
        if n.op != "MatMul" or len(n.inputs) != 2 or n.inputs[1] not in g.consts or n.inputs[0] in g.consts:
            continue
        W = np.asarray(g.consts[n.inputs[1]])
        xs = g.shape.get(n.inputs[0])
        if W.ndim != 2 or not xs or len(xs) < 2 or int(xs[-1]) != W.shape[0] or W.shape[0] < at_least or \
                int(np.prod(xs[:-2] or [1])) != 1 or int(xs[-2]) < 64:
            continue
        K, D = W.shape
        parts = int(round(K / width)) if K >= 4 * width else 2  # (measured: 1536 is best in two)
        if K % (16 * parts):
            continue
        k, base, m = K // parts, n.outputs[0] + "::wide", n.outputs[0]
        readers = [c for c in g.nodes if m in c.inputs]
        bias = None
        if len(readers) == 1 and readers[0].op == "Add" and m not in g.outputs:
            o = [i for i in readers[0].inputs if i != m]
            if len(o) == 1 and g.is_const(o[0]) and np.size(g.consts[o[0]]) == D:
                bias = (readers[0], o[0])

        def tensor(nm, shape):
            g.shape[nm], g.dtype[nm] = list(shape), g.dtype[n.inputs[0]]
            return nm

        pre = list(xs[:-1])
        cols = [tensor(f"{base}/x{i}", pre + [k]) for i in range(parts)]
        if g.opset >= 13:  # (the sizes an input from opset 13, an attribute before)
            sizes = base + "/sizes"
            g.consts[sizes] = np.array([k] * parts, np.int64)
            g.shape[sizes], g.dtype[sizes] = [parts], np.dtype(np.int64)
            new = [Node("Split", [n.inputs[0], sizes], cols, dict(axis=len(xs) - 1), n.name + "/split")]
        else:
            new = [Node("Split", [n.inputs[0]], cols, dict(axis=len(xs) - 1, split=[k] * parts), n.name + "/split")]
        out = bias[0].outputs[0] if bias else m
        last = None
        for i in range(parts):
            w = f"{base}/w{i}"
            g.consts[w] = W[i * k:(i + 1) * k]
            g.shape[w], g.dtype[w] = [k, D], W.dtype
            t = tensor(f"{base}/m{i}", pre + [D])
            new.append(Node("MatMul", [cols[i], w], [t], {}, f"{n.name}/{i}"))
            if bias and i == parts - 1:
                u = tensor(f"{base}/b", pre + [D])
                new.append(Node("Add", [t, bias[1]], [u], {}, n.name + "/bias"))
                t = u
            if last is None:
                last = t
            else:
                o = out if i == parts - 1 else tensor(f"{base}/s{i}", pre + [D])
                new.append(Node("Add", [last, t], [o], {}, f"{n.name}/sum{i}"))
                last = o
        drop = [n] + ([bias[0]] if bias else [])
        k0 = g.nodes.index(n)
        g.nodes = [x for x in g.nodes if x not in drop]
        g.nodes[k0:k0] = new
        done += 1
    if done:
        g.toposort()
        g.prune()
    return done


# Attributes neither the NPU nor the CPU kernels implement: a model that sets
# one is refused, not run without it.
_REFUSE = {"BatchNormalization": {"training_mode": 0}, "Resize": {"antialias": 0},
           "LSTM": {"input_forget": 0, "clip": None, "activation_alpha": None, "activation_beta": None},
           "GRU": {"clip": None, "activation_alpha": None, "activation_beta": None},
           "RNN": {"clip": None, "activation_alpha": None, "activation_beta": None}}


def refuse(g):
    for n in g.nodes:
        for a, d in _REFUSE.get(n.op, {}).items():
            v = n.attr(a)
            if v is not None and v != d:
                die(f"{n.name or n.op}: {n.op} with {a}={v} is not supported")


def canonical_deconv(g):
    """A ConvTranspose given by its output's shape (or auto_pad) with explicit
    pads instead, as the standard derives them: what it would have to crop, or
    (less than nothing) rows and columns added at the end."""
    for n in g.nodes:
        if n.op != "ConvTranspose" or n.inputs[0] not in g.shape or n.outputs[0] not in g.shape or \
                n.inputs[1] not in g.shape:
            continue
        ap, want = n.attr("auto_pad", "NOTSET"), n.attr("output_shape")
        if want is None and ap in ("NOTSET", "VALID"):
            continue
        xs, ys, r = g.shape[n.inputs[0]][2:], g.shape[n.outputs[0]][2:], len(g.shape[n.inputs[0]]) - 2
        k = list(n.attr("kernel_shape") or g.shape[n.inputs[1]][2:])
        s, d = list(n.attr("strides", [1] * r)), list(n.attr("dilations", [1] * r))
        op = list(n.attr("output_padding", [0] * r))
        lo, hi = [], []
        for i in range(r):
            tot = s[i] * (xs[i] - 1) + op[i] + (k[i] - 1) * d[i] + 1 - ys[i]
            if tot < 0:
                op[i], tot = op[i] - tot, 0
            a, b = (tot // 2, tot - tot // 2) if ap == "SAME_UPPER" else (tot - tot // 2, tot // 2)
            lo.append(int(a))
            hi.append(int(b))
        for a in ("auto_pad", "output_shape"):
            n.attrs.pop(a, None)
        n.attrs.update(pads=lo + hi, output_padding=[int(v) for v in op])


def drop_noop_pads(g):
    """A Pad by nothing is its input (torch's AveragePool2d with
    count_include_pad exports one): it stays a copy on the CPU otherwise, and
    cuts the NPU's segment there."""
    for n in list(g.nodes):
        if n.op != "Pad":
            continue
        pads = n.attr("pads") if n.attr("pads") is not None else \
            (g.consts.get(n.inputs[1]) if len(n.inputs) > 1 else None)
        if pads is None or any(int(v) for v in np.asarray(pads).reshape(-1)) or n.outputs[0] in g.outputs or \
                (len(n.inputs) > 3 and n.inputs[3]):
            continue
        g.rename(n.outputs[0], n.inputs[0])
        g.nodes = [x for x in g.nodes if x is not n]


def simplify(g):
    refuse(g)
    canonical_deconv(g)
    fold(g)
    drop_noop_pads(g)
    fold_batchnorm(g)
    layernorm_constants(g)
    fold_affine(g)
    fold_pad_into_conv(g)
    cascade_maxpools(g)
    g.prune()
    g.toposort()


def fold_pad_into_conv(g):
    """A zero constant Pad of the spatial axes that alone feeds a Conv is
    the Conv's own padding (Paraformer's FSMN memory pads every block's
    sequence before a depthwise Conv1d)."""
    prod, cons = g.producers(), g.consumers()
    drop = set()
    for n in g.nodes:
        if n.op != "Conv" or n.attr("auto_pad", "NOTSET") not in ("NOTSET",):
            continue
        p = prod.get(n.inputs[0])
        if p is None or p.op != "Pad" or len(cons.get(p.outputs[0], [])) != 1 or p.outputs[0] in g.outputs:
            continue
        if p.attr("mode", "constant") != "constant":
            continue
        if len(p.inputs) > 1 and p.inputs[1]:
            if p.inputs[1] not in g.consts:
                continue
            pads = [int(v) for v in np.asarray(g.consts[p.inputs[1]]).reshape(-1)]
        else:
            pads = list(p.attr("pads", []))
        if len(p.inputs) > 2 and p.inputs[2]:
            if p.inputs[2] not in g.consts or np.any(np.asarray(g.consts[p.inputs[2]]) != 0):
                continue
        elif p.attr("value", 0.0) != 0.0:
            continue
        if len(p.inputs) > 3 and p.inputs[3]:
            continue  # axes: not written out
        r = len(pads) // 2
        if r < 3 or any(pads[i] or pads[r + i] for i in (0, 1)) or min(pads) < 0:
            continue
        sp = r - 2
        cp = list(n.attr("pads", [0] * (2 * sp)))
        n.attrs["pads"] = [cp[i] + pads[2 + i] for i in range(sp)] + [cp[sp + i] + pads[r + 2 + i] for i in range(sp)]
        n.inputs[0] = p.inputs[0]
        drop.add(id(p))
    if drop:
        g.nodes = [m for m in g.nodes if id(m) not in drop]


def _same_maxpool(n):
    """The kernel of a stride-1 square MaxPool padded to keep the size
    ((k - 1) / 2 on every side), else None."""
    if n.op != "MaxPool" or len(n.outputs) != 1 or n.attr("ceil_mode", 0) or \
            n.attr("auto_pad", "NOTSET") != "NOTSET" or list(n.attr("dilations", [1, 1])) != [1, 1]:
        return None
    k = list(n.attr("kernel_shape", []))
    if len(k) != 2 or k[0] != k[1] or k[0] % 2 == 0 or list(n.attr("strides", [1, 1])) != [1, 1]:
        return None
    if list(n.attr("pads", [0] * 4)) != [(k[0] - 1) // 2] * 4:
        return None
    return k[0]


def cascade_maxpools(g, kmax=5):
    """A stride-1 'same' MaxPool of kernel k > kmax becomes a chain of
    pools of kmax at most (max over a window of a max over windows: exact,
    padding being -inf at every step), from the output of a smaller one on
    the same input where there is one (YOLOv5 / YOLOP's SPP: 5, 9, 13 is
    SPPF's 5, 5, 5). The NPU's pooling hangs on 13 x 13."""
    prod = g.producers()
    by_input = collections.defaultdict(list)
    for n in g.nodes:
        k = _same_maxpool(n)
        if k is not None:
            by_input[n.inputs[0]].append((k, n))
    new_nodes = {}
    for x, pools in by_input.items():
        pools.sort(key=lambda kn: kn[0])
        done = []  # (kernel, output) computed so far on this input
        for k, n in pools:
            if k <= kmax:
                done.append((k, n.outputs[0]))
                continue
            base = max(((kd, o) for kd, o in done if kd <= k), default=(1, x))
            rest = k - base[0]  # the window still to grow, an even number
            src, chain = base[1], []
            while rest > 0:
                step = min(kmax - 1, rest)
                last = rest == step
                out = n.outputs[0] if last else g.fresh(n.outputs[0] + ":pool")
                if not last:
                    g.shape[out] = list(g.shape[x])
                    if x in g.dtype:
                        g.dtype[out] = g.dtype[x]
                chain.append(Node("MaxPool", [src], [out], {"kernel_shape": [step + 1] * 2, "strides": [1, 1],
                                                            "pads": [step // 2] * 4},
                                  name=f"{n.name or n.outputs[0]}:pool{len(chain)}"))
                src, rest = out, rest - step
            new_nodes[id(n)] = chain
            done.append((k, n.outputs[0]))
    if new_nodes:
        g.nodes = [m for n in g.nodes for m in new_nodes.get(id(n), [n])]


def equalize(g, iters=4):
    """Cross-layer equalization (Nagel et al., "Data-free quantization",
    2019) for int8: in Conv -> [ReLU | LeakyReLU] -> Conv, output channel c
    of the first scaled by 1/s_c and input channel c of the second by s_c,
    s_c = sqrt(r1_c / r2_c) from the two weight ranges. Exact in float (the
    activations are positively homogeneous); per-tensor int8 then no longer
    has to share one step between a channel of range 5 and one of 0.05 that
    the next layer multiplies by 60 (RetinaFace's depthwise convolutions
    after BatchNormalization folding)."""
    for _ in range(iters):
        prod, cons = g.producers(), g.consumers()
        for n2 in g.nodes:
            if n2.op != "Conv" or not g.is_const(n2.inputs[1]):
                continue
            x = n2.inputs[0]
            a = prod.get(x)
            act = None
            if a is not None and a.op in ("Relu", "LeakyRelu") and len(cons.get(x, [])) == 1 and x not in g.outputs:
                act, y = a, a.inputs[0]
            else:
                y = x
            n1 = prod.get(y)
            if n1 is None or n1.op != "Conv" or len(cons.get(y, [])) != 1 or y in g.outputs or \
                    not g.is_const(n1.inputs[1]) or (len(n1.inputs) > 2 and n1.inputs[2] and not g.is_const(n1.inputs[2])):
                continue
            if n1.attr("group", 1) not in (1, np.shape(g.consts[n1.inputs[1]])[0]):
                continue
            w1 = np.asarray(g.consts[n1.inputs[1]], np.float64)
            w2 = np.asarray(g.consts[n2.inputs[1]], np.float64)
            O = w1.shape[0]
            g2 = n2.attr("group", 1)
            if g2 == 1 and w2.shape[1] == O:
                r2 = np.abs(w2).swapaxes(0, 1).reshape(O, -1).max(1)
            elif g2 == O and w2.shape[0] == O and w2.shape[1] == 1:
                r2 = np.abs(w2).reshape(O, -1).max(1)
            else:
                continue
            r1 = np.abs(w1).reshape(O, -1).max(1)
            ok = (r1 > 0) & (r2 > 0)
            sc = np.ones(O)
            sc[ok] = np.sqrt(r1[ok] / r2[ok])
            sc = np.clip(sc, 1e-3, 1e3)
            b1 = np.asarray(g.consts[n1.inputs[2]], np.float64).reshape(-1) if len(n1.inputs) > 2 and n1.inputs[2] \
                else np.zeros(O)
            each = lambda w, ax: sc.reshape([-1 if k == ax else 1 for k in range(w.ndim)])  # (1-D convolutions too)
            w1n = w1 / each(w1, 0)
            b1n = b1 / sc
            if g2 == 1:
                w2n = w2 * each(w2, 1)
            else:
                w2n = w2 * each(w2, 0)
            k1, kb, k2 = g.fresh(n1.inputs[1] + ":cle"), g.fresh(y + ":cle_b"), g.fresh(n2.inputs[1] + ":cle")
            g.consts[k1], g.consts[kb], g.consts[k2] = w1n.astype(np.float32), b1n.astype(np.float32), w2n.astype(np.float32)
            n1.inputs = [n1.inputs[0], k1, kb]
            n2.inputs = [n2.inputs[0], k2] + n2.inputs[2:]


def _layernorm_chain(g, div, prod, cons, cval, only):
    """The nodes of a LayerNorm over the last axis that ends in `div` (or
    in the Mul / Add of gamma and beta after it): (chain, x, eps, gamma,
    beta), or None."""
    def red_axis(n, t):
        """The one axis ReduceMean n averages t over, keeping it: the last,
        or the channels of a 3-D / 4-D tensor; else None."""
        r = len(g.shape.get(t, []))
        ax = n.attr("axes", None)
        if ax is None and len(n.inputs) > 1 and n.inputs[1] in g.consts:
            ax = np.asarray(g.consts[n.inputs[1]]).reshape(-1).tolist()
        if r == 0 or ax is None or len(ax) != 1 or n.attr("keepdims", 1) != 1:
            return None
        a = int(ax[0]) % r
        return a if a == r - 1 or (a == 1 and r in (3, 4) and int(g.shape[t][0]) == 1) else None

    rcp = None
    if div.op == "Mul":  # d * (1 / Sqrt(...)), the rsqrt form (Matcha)
        for i, t in enumerate(div.inputs):
            r = prod.get(t)
            if r is not None and r.op == "Div" and cval(r.inputs[0]) == 1.0 and only(t):
                rcp, d, sq = r, div.inputs[1 - i], r.inputs[1]
                break
        if rcp is None:
            return None
    else:
        d, sq = div.inputs
    s = prod.get(sq)
    if s is None or s.op != "Sqrt" or not only(sq):
        return None
    a = prod.get(s.inputs[0])
    if a is None or a.op != "Add" or not only(s.inputs[0]):
        return None
    eps = cval(a.inputs[1]) if cval(a.inputs[1]) is not None else cval(a.inputs[0])
    v = prod.get(a.inputs[0] if cval(a.inputs[1]) is not None else a.inputs[1])
    if eps is None or v is None or v.op != "ReduceMean" or not only(v.outputs[0]) or red_axis(v, v.inputs[0]) is None:
        return None
    pw = prod.get(v.inputs[0])
    if pw is None or not only(v.inputs[0]) or not ((pw.op == "Pow" and pw.inputs[0] == d and cval(pw.inputs[1]) == 2.0)
                                                   or (pw.op == "Mul" and pw.inputs == [d, d])):
        return None
    sub = prod.get(d)
    if sub is None or sub.op != "Sub" or d in g.outputs or sorted(id(c) for c in cons.get(d, [])) != \
            sorted([id(pw), id(div)]):
        return None
    x, mt = sub.inputs
    mu = prod.get(mt)
    axis = red_axis(mu, x) if mu is not None and mu.op == "ReduceMean" else None
    if mu is None or mu.op != "ReduceMean" or mu.inputs[0] != x or not only(mt) or axis is None or \
            red_axis(v, v.inputs[0]) != axis:
        return None
    K = g.shape.get(x, [0])[axis]
    chain = [mu, sub, pw, v, a, s] + ([rcp] if rcp is not None else []) + [div]
    gamma = beta = None
    y = div.outputs[0]
    cs = cons.get(y, [])
    if only(y) and cs[0].op == "Mul" and (gn := next((t for t in cs[0].inputs if t != y), None)) in g.consts and \
            np.size(g.consts[gn]) == K and along(g, gn, y, axis) is not None:
        chain.append(cs[0])
        gamma, y = gn, cs[0].outputs[0]
        cs = cons.get(y, [])
    if only(y) and cs[0].op == "Add" and (bn := next((t for t in cs[0].inputs if t != y), None)) in g.consts and \
            np.size(g.consts[bn]) == K and along(g, bn, y, axis) is not None:
        chain.append(cs[0])
        beta = bn
    gamma, beta = (None if t is None else _const(g, g.fresh(t + ":ln"), along(g, t, x, axis)) for t in (gamma, beta))
    return chain, x, float(eps), gamma, beta, axis


_BATCH_FREE = {"Conv", "ConvTranspose", "Relu", "LeakyRelu", "PRelu", "Sigmoid", "Tanh", "HardSwish", "HardSigmoid",
               "Gelu", "Mish", "Clip", "Elu", "Softplus", "BatchNormalization", "MaxPool", "AveragePool",
               "GlobalAveragePool", "Add", "Sub", "Mul", "Div", "Concat", "Split", "Pad", "Exp", "Sqrt", "Neg", "Abs",
               "Resize", "Softmax", "LayerNormalization", "Transpose", "MatMul", "Reshape"}


_ELEMENTWISE = {"Add", "Sub", "Mul", "Div", "Pow", "Max", "Min", "Mod", "Where", "Equal", "Less", "LessOrEqual",
                "Greater", "GreaterOrEqual", "And", "Or", "Xor", "PRelu", "BitShift", "Sum", "Mean"}


def unroll_batch(g):
    """A batch of B > 1 (NeuFlow's two frames) through operators that treat
    each element on its own: each such operator becomes B of batch 1 (the
    planner takes those to the NPU), a Split on axis 0 where a batch enters
    them and a Concat where it leaves. 987 ms of NeuFlow's convolutions ran on
    the CPU for their batch of 2."""
    def batch_of(t):
        s = g.shape.get(t)
        return int(s[0]) if s and len(s) >= 1 else None

    def free(n):
        if n.op not in _BATCH_FREE or not n.outputs or any(not o for o in n.outputs):
            return 0
        bs = {batch_of(o) for o in n.outputs}
        if len(bs) != 1:
            return 0
        B = bs.pop()
        if B is None or B < 2 or B > 8:
            return 0
        for i in n.inputs:
            if i and i not in g.consts and batch_of(i) not in (B, 1):
                return 0
            # (an operand of fewer axes is broadcast: its first axis is not the batch, though it may be as long)
            if n.op in _ELEMENTWISE and i and i not in g.consts and batch_of(i) != 1 and \
                    len(g.shape[i]) != len(g.shape[n.outputs[0]]):
                return 0
        # the batch enters through the first input, or for an elementwise
        # operator through any (a Linear's bias first: Add(b, x W), RF-DETR)
        lead = [i for i in n.inputs if i and i not in g.consts] if n.op in _ELEMENTWISE else list(n.inputs[:1])
        if not any(batch_of(i) == B for i in lead):
            return 0
        r = len(g.shape[n.outputs[0]])
        if n.op in ("Concat", "Split", "Softmax", "LayerNormalization") and int(n.attr("axis", -1 if n.op != "Concat" else 0)) % r == 0:
            return 0
        if n.op == "Transpose" and list(n.attr("perm", [0]))[0] != 0:
            return 0
        if n.op == "Split" and len(n.inputs) > 1 and n.inputs[1] and n.inputs[1] not in g.consts:
            return 0
        if n.op == "Pad":
            pads = list(n.attr("pads", [])) if len(n.inputs) < 2 or not n.inputs[1] else \
                [int(v) for v in np.asarray(g.consts.get(n.inputs[1], [1])).reshape(-1)]
            if not pads or pads[0] or pads[len(pads) // 2]:
                return 0
        if n.op == "MatMul":
            # by constant weights (each element times the same matrix), or of
            # two tensors whose first axis is the batch in both (NeuFlow's
            # cross-attention of its two frames: each element times its own)
            ss = [g.shape.get(i) for i in n.inputs]
            const_w = len(n.inputs) == 2 and n.inputs[1] in g.consts and np.ndim(g.consts[n.inputs[1]]) == 2 and \
                len(ss[0] or []) >= 2  # (a vector's one axis is what the product sums over)
            both = len(n.inputs) == 2 and not any(i in g.consts for i in n.inputs) and all(ss) and \
                len(ss[0]) == len(ss[1]) == r and r >= 3 and batch_of(n.inputs[1]) == B
            if not (const_w or both):
                return 0
        if n.op == "Reshape":
            # (the batch kept as the first axis, the rest from a constant shape)
            if len(n.inputs) < 2 or n.inputs[1] not in g.consts or n.attr("allowzero", 0):
                return 0
            if list(g.shape[n.outputs[0]][:1]) != [B] or list(g.shape[n.inputs[0]][:1]) != [B]:
                return 0
        if n.op == "Resize":
            ins = list(n.inputs) + [""] * 4
            if (ins[2] and ins[2] not in g.consts) or (ins[3] and ins[3] not in g.consts):
                return 0
            if ins[2] and np.size(g.consts[ins[2]]) and float(np.asarray(g.consts[ins[2]]).reshape(-1)[0]) != 1.0:
                return 0
        return B

    per, out_unrolled, done_concat = {}, set(), set()
    nodes = []

    def parts(t, B):
        if not t or t in g.consts or batch_of(t) == 1:
            return [t] * B
        if t not in per:
            names = [g.fresh(f"{t}#b{b}") for b in range(B)]
            for nm in names:
                g.shape[nm] = [1] + list(g.shape[t][1:])
                g.origin[nm] = t
                if t in g.dtype:
                    g.dtype[nm] = g.dtype[t]
            nodes.append(Node("Split", [t], names, {"axis": 0}, f"{t}/unbatch"))
            per[t] = names
        return per[t]

    def joined(t):
        if t in out_unrolled and t not in done_concat:
            nodes.append(Node("Concat", list(per[t]), [t], {"axis": 0}, f"{t}/rebatch"))
            done_concat.add(t)

    changed = False
    for n in list(g.nodes):
        B = free(n)
        if not B:
            for i in n.inputs:
                joined(i)
            nodes.append(n)
            continue
        changed = True
        ins = [parts(i, B) for i in n.inputs]
        outs = []
        for o in n.outputs:
            names = [g.fresh(f"{o}#b{b}") for b in range(B)]
            for nm in names:
                g.shape[nm] = [1] + list(g.shape[o][1:])
                g.origin[nm] = o
                if o in g.dtype:
                    g.dtype[nm] = g.dtype[o]
            per[o] = names
            out_unrolled.add(o)
            outs.append(names)
        rank = len(g.shape[n.outputs[0]])
        for b in range(B):
            bins = [p[b] for p in ins]
            if n.op in _ELEMENTWISE or n.op == "Concat":
                # A constant operand along the batch axis itself (the frame
                # counter [1..6] of shape [6, 1] in Zipformer's running
                # averages; a class token per element before a Concat): its
                # element b, not the whole of it.
                for k, t in enumerate(bins):
                    if t and t in g.consts and np.ndim(g.consts[t]) == rank and np.shape(g.consts[t])[0] == B:
                        nm = g.fresh(f"{t}#b{b}")
                        g.consts[nm] = np.asarray(g.consts[t])[b:b + 1]
                        g.shape[nm], g.dtype[nm] = [1] + list(np.shape(g.consts[t])[1:]), np.asarray(g.consts[t]).dtype
                        bins[k] = nm
            if n.op == "Resize" and len(bins) > 3 and bins[3] and bins[3] in g.consts:  # sizes: batch 1
                sz = np.asarray(g.consts[bins[3]]).copy()
                sz[0] = 1
                nm = g.fresh(f"{bins[3]}#1")
                g.consts[nm] = sz
                bins[3] = nm
            if n.op == "Split" and len(bins) > 1 and bins[1] and bins[1] in g.consts:
                pass  # sizes along another axis: unchanged
            if n.op == "Reshape":  # the shape of one element
                nm = g.fresh(f"{bins[1]}#1")
                g.consts[nm] = np.asarray([1] + list(g.shape[n.outputs[0]][1:]), np.int64)
                g.shape[nm] = [len(g.shape[n.outputs[0]])]
                bins[1] = nm
            nodes.append(Node(n.op, bins, [o[b] for o in outs], dict(n.attrs), f"{n.name or n.outputs[0]}#b{b}",
                              n.domain))  # (unnamed nodes are legal: their output names the copies)
    if not changed:
        return
    for o in g.outputs:
        joined(o)
    g.nodes = nodes


def lower_einsum(g):
    """A two-operand Einsum that is a batched matrix product as Transpose and
    MatMul (SuperGlue's attention scores bdhn,bdhm->bhnm and its weighted
    sum bhnm,bdhm->bdhn). Indices in both operands and the output are
    batches, in the output and one operand the rows or columns, in both
    operands only the contraction. The CPU's MatMul kernel packs and tiles
    the product; the general Einsum kernel loops over every index with a
    division per axis and a vector allocation per product, so SuperGlue's
    72 Einsums took tens of minutes (a run that looked hung). Returns how
    many it rewrote."""
    done = 0
    for n in list(g.nodes):
        if n.op != "Einsum" or len(n.inputs) != 2:
            continue
        eq = n.attr("equation", "").replace(" ", "")
        if "..." in eq or "->" not in eq:
            continue
        lhs, right = eq.split("->", 1)
        if lhs.count(",") != 1:
            continue
        ta, tb = lhs.split(",")
        a, b = n.inputs
        y = n.outputs[0]
        sa, sb, sy = g.shape.get(a), g.shape.get(b), g.shape.get(y)
        if not sa or not sb or not sy or len(ta) != len(sa) or len(tb) != len(sb) or len(right) != len(sy) or \
                len(set(ta)) != len(ta) or len(set(tb)) != len(tb) or len(set(right)) != len(right) or \
                g.is_const(a) or g.is_const(b):
            continue
        dims, ok = {}, True
        for term, shp in ((ta, sa), (tb, sb)):
            for c, d in zip(term, shp):
                if c in dims and dims[c] != d:
                    ok = False
                dims[c] = d
        for c, d in zip(right, sy):
            if c not in dims or dims[c] != d:
                ok = False
        if not ok:
            continue
        aset, bset, oset = set(ta), set(tb), set(right)
        batch = [c for c in right if c in aset and c in bset]
        fa = [c for c in right if c in aset and c not in bset]
        fb = [c for c in right if c in bset and c not in aset]
        con = [c for c in ta if c in bset and c not in oset]
        if not con or set(ta) != set(batch) | set(fa) | set(con) or \
                set(tb) != set(batch) | set(fb) | set(con) or set(right) != set(batch) | set(fa) | set(fb):
            continue
        av, bv, cv = batch + fa + con, batch + con + fb, batch + fa + fb
        pa = [ta.index(c) for c in av]
        pb = [tb.index(c) for c in bv]
        pc = [cv.index(c) for c in right]
        dt = g.dtype.get(y, np.dtype(np.float32))
        base = n.name or y
        new, ta_, tb_ = [], a, b
        if pa != list(range(len(ta))):
            ta_ = g.fresh(y + "::ea")
            g.shape[ta_] = [sa[i] for i in pa]
            g.dtype[ta_] = g.dtype.get(a, dt)
            new.append(Node("Transpose", [a], [ta_], {"perm": pa}, base + "/einsum_a"))
        if pb != list(range(len(tb))):
            tb_ = g.fresh(y + "::eb")
            g.shape[tb_] = [sb[i] for i in pb]
            g.dtype[tb_] = g.dtype.get(b, dt)
            new.append(Node("Transpose", [b], [tb_], {"perm": pb}, base + "/einsum_b"))
        if pc == list(range(len(cv))):
            t = y
        else:
            t = g.fresh(y + "::em")
            g.shape[t] = [dims[c] for c in cv]
            g.dtype[t] = dt
        new.append(Node("MatMul", [ta_, tb_], [t], {}, base + "/einsum_mm"))
        if t != y:
            new.append(Node("Transpose", [t], [y], {"perm": pc}, base + "/einsum_o"))
        i = g.nodes.index(n)
        g.nodes[i:i + 1] = new
        done += 1
    return done


def lower_forms(g, unroll=False, bilinear=False, int8=False):
    """canonical(), for the compiler alone: the ops it writes (HardSwish,
    Gelu, Mish) may not exist at the model's opset, so onnxruntime runs
    (reference, calibration) happen before. With `unroll`, batches through
    per-element operators unrolled (unroll_batch: fp16, where no tensor
    needs a calibrated range)."""
    canonical(g)
    _relu_twice(g)
    pixel_shuffle(g)
    split_pools(g)
    same_size_resizes(g)
    if bilinear:
        bilinear_convs(g)
    if int8:
        fusion_blocks(g)
    if unroll:
        unroll_batch(g)
        patch_convs(g)  # (fp16 alone: int8 has no range for the patches)
    lower_einsum(g)
    g.prune()
    g.toposort()
