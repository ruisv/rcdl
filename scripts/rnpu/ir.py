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
        self.ir_version = 8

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
        nodes = [helper.make_node(n.op, n.inputs, n.outputs, name=n.name, domain=n.domain or None,
                                  **_onnx_attrs(n.attrs)) for n in self.nodes]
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
    return {k: numpy_helper.from_array(v) if isinstance(v, np.ndarray) else v for k, v in attrs.items()}


def load(path, input_shapes=None):
    m = onnx.load(path)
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


def run(g, feeds, all_outputs=False):
    """The model in onnxruntime (CPU): {name: array} of its outputs, or with
    all_outputs of every tensor."""
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    s = ort.InferenceSession(g.to_onnx(all_outputs).SerializeToString(), so, providers=["CPUExecutionProvider"])
    names = [o.name for o in s.get_outputs()]
    return dict(zip(names, s.run(None, feeds)))


def probe(g, feeds):
    """Shapes and types of every tensor, from one run."""
    vals = run(g, feeds, all_outputs=True)
    for k, v in vals.items():
        v = np.asarray(v)
        g.shape[k] = list(v.shape)
        g.dtype[k] = v.dtype
    for k, v in g.consts.items():
        g.shape[k] = list(np.shape(v))
        g.dtype[k] = np.asarray(v).dtype
    return vals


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


def _per_channel(g, name, C):
    """A constant broadcastable over channel axis 1 of [1, C, ...]: its C
    values, or None."""
    if name not in g.consts:
        return None
    v = np.asarray(g.consts[name], np.float64)
    if v.size == 1:
        return np.full(C, float(v.reshape(-1)[0]))
    shp = list(v.shape)
    while shp and shp[0] == 1 and len(shp) > 3:
        shp = shp[1:]
    if v.size == C and (shp in ([C], [C, 1, 1], [1, C, 1, 1], [C, 1], [1, C, 1])):
        return v.reshape(-1)
    return None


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
                v = _per_channel(g, c, O)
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


def simplify(g):
    fold(g)
    fold_batchnorm(g)
    fold_affine(g)
    g.prune()
    g.toposort()


def lower_forms(g):
    """canonical(), for the compiler alone: the ops it writes (HardSwish,
    Gelu, Mish) may not exist at the model's opset, so onnxruntime runs
    (reference, calibration) happen before."""
    canonical(g)
    g.prune()
    g.toposort()
