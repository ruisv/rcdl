# SPDX-License-Identifier: Apache-2.0
"""int8 quantization beyond min / max: MSE-optimal activation ranges and
empirical bias correction.

mse_range() picks, from a tensor's histogram, the clipping range whose
uint8 quantization has the least mean squared error (what a step that is
too coarse costs, against what clipping the tails costs), instead of the
min / max or a fixed percentile.

bias_correct() runs the planned network as the NPU will run it, in
onnxruntime with fake quantization: every tensor the NPU holds in int8 is
quantized with the scale and zero point the plan gives it, every NPU
convolution's weights are the per-channel int8 ones the runtime is given.
Each convolution's output then has a mean error per channel, the bias the
quantization adds (Nagel et al., "Data-Free Quantization Through Weight
Equalization and Bias Correction", 2019; the empirical form). Subtracting
it from the convolution's bias removes it; the corrections of one layer
change what the next sees, so it goes layer by layer.
"""
import copy

import numpy as np

# ir (and with it onnx / onnxruntime) is imported where the simulation needs
# it: the range search is numpy alone.


# -- MSE-optimal ranges -------------------------------------------------------
def _uint8_mse(centers, counts, a, b):
    """Mean squared error of quantizing values at `centers` (weights `counts`)
    to uint8 over [a, b] (a <= 0 <= b), for each pair of a / b arrays."""
    a = np.minimum(a, 0.0)[:, None]
    b = np.maximum(b, 0.0)[:, None]
    s = np.maximum((b - a) / 255.0, 1e-12)
    zp = np.clip(np.round(-a / s), 0, 255)
    q = np.clip(np.round(centers[None, :] / s) + zp, 0, 255)
    err = (q - zp) * s - centers[None, :]
    return (err * err * counts[None, :]).sum(axis=1) / max(counts.sum(), 1)


def mse_range(hist, lo, hi, steps=48):
    """The [a, b] within [lo, hi] (a histogram of len(hist) bins over it)
    with the least uint8 quantization error."""
    hist = np.asarray(hist, np.float64)
    edges = np.linspace(lo, hi, hist.size + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    nz = hist > 0
    centers, counts = centers[nz], hist[nz]
    t = np.linspace(0.05, 1.0, steps)
    if lo >= 0:  # one-sided: only the top is searched
        bs = hi * t
        e = _uint8_mse(centers, counts, np.full_like(bs, lo), bs)
        k = int(np.argmin(e))
        return float(lo), float(bs[k])
    if hi <= 0:
        as_ = lo * t
        e = _uint8_mse(centers, counts, as_, np.full_like(as_, hi))
        k = int(np.argmin(e))
        return float(as_[k]), float(hi)
    ta, tb = np.meshgrid(t, t, indexing="ij")
    as_, bs = (lo * ta).reshape(-1), (hi * tb).reshape(-1)
    e = _uint8_mse(centers, counts, as_, bs)
    k = int(np.argmin(e))
    return float(as_[k]), float(bs[k])


# -- fake-quantized simulation --------------------------------------------------
def npu_int8_tensors(P):
    """The tensors the plan keeps on the NPU in int8 (inputs and outputs of
    its operators)."""
    ts = set()
    for op in P.ops:
        for t in list(op.ins) + [op.out] + list(getattr(op, "outs", None) or []):
            if t and P.has_q(t):
                ts.add(t)
    return ts


def dequantized_weights(P, op):
    """An NPU convolution's weights as the runtime gets them, in float."""
    from .npu import _weights_q
    xs = P.q(op.ins[0])[0]
    q, s, zp = _weights_q(P, op.wname, op.w, op.b, xs)
    q = q.reshape(np.shape(op.w)).astype(np.float64)
    shp = (-1,) + (1,) * (q.ndim - 1)
    return ((q - zp.reshape(shp)) * s.reshape(shp)).astype(np.float32)


def owners(P):
    """{tensor: the NPU op that owns its quantization}: the op that writes
    it, else the first that reads it (a tensor the CPU converts for it)."""
    own = {}
    for op in P.ops:
        for t in [op.out] + list(getattr(op, "outs", None) or []):
            if t:
                own[t] = op
    for op in P.ops:
        for t in op.ins:
            if t and t not in own:
                own[t] = op
    return own


def _session(g, outputs):
    """An onnxruntime session for `g` that returns `outputs` (one session,
    many runs: building it is most of a small run's cost)."""
    import onnxruntime as ort
    keep = g.outputs
    g.outputs = list(outputs)
    try:
        m = g.to_onnx()
    finally:
        g.outputs = keep
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    so.log_severity_level = 3
    return ort.InferenceSession(m.SerializeToString(), so, providers=["CPUExecutionProvider"])


def fake_quant_graph(g_ref, P, biases=None, skip=(), bias_inputs=False):
    """A copy of the float graph `g_ref` that computes what the plan's NPU
    part computes: fake quantization on its int8 tensors, its convolutions'
    int8 weights. `biases` ({conv op id: float bias}) replaces biases; the
    ops in `skip` (ids) stay in float (their weights and the tensors they
    own), for sensitivity analysis. With `bias_inputs` every simulated
    convolution's bias is a graph input instead (gs.bias_in: {op id: name}),
    so one session serves every bias the correction tries."""
    from .ir import Node
    gs = copy.deepcopy(g_ref)
    prod = gs.producers()
    own = owners(P)
    convs = {}
    for op in P.ops:
        if op.kind != "conv" or getattr(op, "gap", False) or getattr(op, "ones", False) or not getattr(op, "wname", None):
            continue
        if id(op) in skip:
            continue
        n = op.members[0]
        if n.op != "Conv" or n.inputs[1] != op.wname or op.wname not in gs.consts:
            continue
        gs.consts[op.wname] = dequantized_weights(P, op).reshape(np.shape(gs.consts[op.wname]))  # Conv1d: 3-D
        if bias_inputs:
            gn = next(m for m in gs.nodes if m.outputs == n.outputs)
            name = n.outputs[0] + ":bias_in"
            gn.inputs = list(gn.inputs[:2]) + [name]
            gs.inputs.append(name)
            gs.shape[name] = [int(np.shape(op.w)[0])]
            gs.dtype[name] = np.dtype(np.float32)
            gs.bias_in = getattr(gs, "bias_in", {})
            gs.bias_in[id(op)] = name
        elif biases is not None and id(op) in biases:
            b = np.asarray(biases[id(op)], np.float32)
            if len(n.inputs) > 2 and n.inputs[2]:
                gs.consts[n.inputs[2]] = b
            else:
                name = gs.fresh(op.wname + ":bias")
                gs.consts[name] = b
                gn = next(m for m in gs.nodes if m.outputs == n.outputs)
                gn.inputs = list(gn.inputs[:2]) + [name]
        convs[id(op)] = (op, n.outputs[0])
    new_nodes = []
    fq = {}
    # Below opset 10 the standard QuantizeLinear does not exist: onnxruntime's
    # own (com.microsoft) is the same operator, and the rest of the graph
    # keeps the opset its operators were written for.
    dom = "com.microsoft" if gs.opset < 10 else ""
    for t in sorted(npu_int8_tensors(P)):
        if t not in prod and t not in gs.inputs:
            continue
        if t in own and id(own[t]) in skip:
            continue
        s, zp = P.q(t)
        sn, zn = gs.fresh(t + ":fq_s"), gs.fresh(t + ":fq_z")
        gs.consts[sn] = np.float32(s)
        gs.consts[zn] = np.uint8(zp)
        q, d = t + ":fq_q", t + ":fq"
        new_nodes.append((t, [Node("QuantizeLinear", [t, sn, zn], [q], name=q, domain=dom),
                              Node("DequantizeLinear", [q, sn, zn], [d], name=d, domain=dom)]))
        fq[t] = d
    for n in gs.nodes:
        n.inputs = [fq.get(i, i) if i else i for i in n.inputs]
    for t, nodes in new_nodes:
        gs.nodes.extend(nodes)
    gs.toposort()
    return gs, convs


def _conv_depths(g, conv_tensors):
    """For each convolution output tensor, 1 + the most convolutions on a
    path from the inputs to it: convolutions of one depth do not feed each
    other, so they can be corrected together."""
    prod = g.producers()
    memo = {}
    convs = set(conv_tensors)

    def depth(t):
        if t in memo:
            return memo[t]
        memo[t] = 0
        n = prod.get(t)
        d = 0
        if n is not None:
            d = max([depth(i) for i in n.inputs if i and i not in g.consts] or [0])
            if t in convs:
                d += 1
        memo[t] = d
        return d

    import sys
    sys.setrecursionlimit(max(10000, sys.getrecursionlimit()))
    return {t: depth(t) for t in conv_tensors}


def bias_correct(g_ref, P, feeds_list, log=None):
    """Subtracts each NPU convolution's mean output error per channel (the
    fake-quantized network against the float one, over `feeds_list`) from
    its bias, in the plan (op.b). Layer by layer, as the method needs: a
    layer's error is measured with every convolution before it already
    corrected (one pass per convolution depth; all at once corrects the
    upstream error twice and diverges). Returns {conv: mean |shift| in
    units of the output's spread}."""
    gs, convs = fake_quant_graph(g_ref, P, bias_inputs=True)
    bias_in = getattr(gs, "bias_in", {})
    conv_out = {k: v for k, v in convs.items() if k in bias_in}
    if not conv_out:
        return {}
    outs = [t for op, t in conv_out.values()]
    ref_s, sim_s = _session(g_ref, outs), _session(gs, outs)

    def ch_mean(a):
        a = np.asarray(a, np.float64)
        return a.mean(axis=tuple(i for i in range(a.ndim) if i != 1))

    ref_mean, ref_sd = {}, {}
    for feeds in feeds_list:
        for (k, (op, t)), a in zip(conv_out.items(), ref_s.run(outs, feeds)):
            ref_mean[k] = ref_mean.get(k, 0.0) + ch_mean(a)
            ref_sd[k] = ref_sd.get(k, 0.0) + float(np.asarray(a).std())
    n = len(feeds_list)
    biases = {k: (np.zeros(np.shape(op.w)[0]) if op.b is None else np.asarray(op.b, np.float64).reshape(-1).copy())
              for k, (op, t) in conv_out.items()}
    depth = _conv_depths(g_ref, outs)
    waves = sorted({depth[t] for op, t in conv_out.values()})
    report = {}
    for d in waves:
        wave = [k for k, (op, t) in conv_out.items() if depth[t] == d]
        names = [conv_out[k][1] for k in wave]
        sim = {}
        for feeds in feeds_list:
            f = dict(feeds)
            f.update({bias_in[k]: b.astype(np.float32) for k, b in biases.items()})
            for k, a in zip(wave, sim_s.run(names, f)):
                sim[k] = sim.get(k, 0.0) + ch_mean(a)
        for k in wave:
            shift = (sim[k] - ref_mean[k]) / n
            biases[k] = biases[k] - shift
            op, t = conv_out[k]
            report[op.members[0].name or t] = float(np.abs(shift).mean() / max(ref_sd[k] / n, 1e-6))
    if log:
        worst = sorted(report.items(), key=lambda kv: -kv[1])[:3]
        log(f"bias correction: {len(report)} convolutions in {len(waves)} passes, largest mean shift / spread: "
            + ", ".join(f"{k} {v:.3f}" for k, v in worst))
    for k, b in biases.items():
        conv_out[k][0].b = b.astype(np.float32)
    return report


def _cos(outs_a, outs_b):
    a = np.concatenate([np.asarray(x, np.float64).reshape(-1) for x in outs_a])
    b = np.concatenate([np.asarray(x, np.float64).reshape(-1) for x in outs_b])
    d = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / d) if d else 1.0


def sensitivity(g_ref, P, feeds_list, log=print, top=20):
    """Leave-one-out sensitivity of the int8 plan: for each NPU op, the
    cosine of all outputs (against the float model, over `feeds_list`) with
    every op quantized but that one, against all quantized. The ops whose
    float copy buys the most are where higher precision pays."""
    from . import ir
    refs = [ir.run(g_ref, f) for f in feeds_list]
    outs = list(g_ref.outputs)

    biases = {id(op): op.b for op in P.ops if op.kind == "conv" and getattr(op, "b", None) is not None}

    def score(skip):
        gs, _ = fake_quant_graph(g_ref, P, biases=biases, skip=skip)
        c = [_cos([r[o] for o in outs], [v[o] for o in outs]) for r, v in
             zip(refs, (ir.run(gs, f) for f in feeds_list))]
        return float(np.mean(c))

    base = score(set())
    rows = []
    for op in P.ops:
        if op.kind in ("concat", "split", "reshape"):
            continue
        c = score({id(op)})
        shape = P.g.shape.get(op.out) if op.out else None
        rows.append((c - base, op, shape))
    rows.sort(key=lambda r: -r[0])
    log(f"sensitivity: all int8 {base:.6f}; leave one op in float, the {min(top, len(rows))} that gain most:")
    for gain, op, shape in rows[:top]:
        log(f"  +{gain:.6f}  {op.kind:6s} {op.anchor.name or op.out}  -> {op.out} {shape}")
    return base, [(g, op) for g, op, _ in rows]
