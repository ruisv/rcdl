# SPDX-License-Identifier: Apache-2.0
"""Activation ranges for int8: from onnxruntime runs of the float model on
calibration inputs, or from the QDQ nodes of a model onnxruntime already
quantized.

calibrate() returns {tensor: (lo, hi)} in real values: the min / max seen
(method "minmax"), the 0.001 % and 99.999 % points of a histogram over
that range ("percentile", a second pass), which a few outliers then no
longer stretch, or the range of least uint8 quantization error on that
histogram ("mse", quant.mse_range). Over the finite values only: a tensor
can hold an inf by design (RT-DETR fills the anchors it masks out with one),
and its range is that of the values a quantized one could carry.
"""
import numpy as np

from . import ir


def _finite(v):
    v = np.asarray(v)
    return v if np.all(np.isfinite(v)) else v[np.isfinite(v)]


def calibrate(g, feeds_iter, method="minmax", bins=4096, pct=99.999):
    feeds_list = list(feeds_iter)
    lo, hi = {}, {}
    for feeds in feeds_list:
        for k, v in ir.run(g, feeds, all_outputs=True).items():
            v = np.asarray(v)
            if v.dtype.kind != "f" or v.size == 0:
                continue
            v = _finite(v)
            if v.size == 0:
                continue
            a, b = float(v.min()), float(v.max())
            lo[k] = min(lo.get(k, a), a)
            hi[k] = max(hi.get(k, b), b)
    for k, v in feeds_list[0].items():
        v = np.concatenate([np.asarray(f[k], np.float32).reshape(-1) for f in feeds_list])
        lo[k], hi[k] = float(v.min()), float(v.max())
    if method == "minmax":
        return {k: (lo[k], hi[k]) for k in lo}
    hist = {}
    for feeds in feeds_list:
        for k, v in ir.run(g, feeds, all_outputs=True).items():
            if k not in lo or hi[k] <= lo[k]:
                continue
            h, _ = np.histogram(_finite(np.asarray(v, np.float64)).reshape(-1), bins=bins, range=(lo[k], hi[k]))
            hist[k] = hist.get(k, 0) + h
    out = {}
    if method == "mse":
        from .quant import mse_range
        for k in lo:
            out[k] = mse_range(hist[k], lo[k], hi[k]) if k in hist else (lo[k], hi[k])
        return out
    for k in lo:
        if k not in hist:
            out[k] = (lo[k], hi[k])
            continue
        c = np.cumsum(hist[k]) / hist[k].sum()
        edges = np.linspace(lo[k], hi[k], bins + 1)
        a = edges[int(np.searchsorted(c, (100 - pct) / 100))]
        b = edges[min(bins, int(np.searchsorted(c, pct / 100)) + 1)]
        out[k] = (float(min(a, 0.0) if lo[k] < 0 else lo[k]), float(b))
    return out


def calibrate_channels(g, feeds_list, names, method="minmax", bins=2048, pct=99.999):
    """{tensor: (lo, hi)} of arrays, a range per channel (axis 1): the
    tensors' own method, channel by channel (what a convolution whose output
    only the CPU reads is quantized with, npu.plan's pc_outputs)."""
    names = [n for n in names if len(g.shape.get(n, [])) >= 2]
    lo, hi = {}, {}
    for feeds in feeds_list:
        vals = ir.run(g, feeds, all_outputs=True)
        for n in names:
            v = np.moveaxis(np.asarray(vals[n], np.float64), 1, 0).reshape(g.shape[n][1], -1)
            ok = np.isfinite(v)
            a = np.where(ok, v, np.inf).min(1)
            b = np.where(ok, v, -np.inf).max(1)
            a, b = np.where(ok.any(1), a, 0.0), np.where(ok.any(1), b, 0.0)
            lo[n] = np.minimum(lo.get(n, a), a)
            hi[n] = np.maximum(hi.get(n, b), b)
    if method == "minmax":
        return {n: (lo[n], hi[n]) for n in names}
    hist = {n: np.zeros((len(lo[n]), bins)) for n in names}
    for feeds in feeds_list:
        vals = ir.run(g, feeds, all_outputs=True)
        for n in names:
            v = np.moveaxis(np.asarray(vals[n], np.float64), 1, 0).reshape(g.shape[n][1], -1)
            for c in range(len(v)):
                if hi[n][c] > lo[n][c]:
                    hist[n][c] += np.histogram(_finite(v[c]), bins=bins, range=(lo[n][c], hi[n][c]))[0]
    if method == "mse":
        from .quant import mse_range
        return {n: tuple(np.array(x) for x in zip(*(
            mse_range(hist[n][c], lo[n][c], hi[n][c]) if hi[n][c] > lo[n][c] else (lo[n][c], hi[n][c])
            for c in range(len(lo[n]))))) for n in names}
    out = {}
    for n in names:
        a, b = lo[n].copy(), hi[n].copy()
        for c in range(len(a)):
            if hist[n][c].sum() <= 0:
                continue
            cdf = np.cumsum(hist[n][c]) / hist[n][c].sum()
            edges = np.linspace(lo[n][c], hi[n][c], bins + 1)
            a[c] = edges[int(np.searchsorted(cdf, (100 - pct) / 100))]
            b[c] = edges[min(bins, int(np.searchsorted(cdf, pct / 100)) + 1)]
        out[n] = (a, b)
    return out


def qparams(lo, hi):
    """uint8 asymmetric (scale, zero point) covering [lo, hi] and 0."""
    lo, hi = min(float(lo), 0.0), max(float(hi), 0.0)
    if hi - lo < 1e-12:
        return 1.0 / 255.0, 0 if lo >= 0 else 255
    s = (hi - lo) / 255.0
    zp = int(min(255, max(0, round(-lo / s))))
    return s, zp


def strip_qdq(g):
    """Removes onnxruntime's QuantizeLinear / DequantizeLinear pairs:
    returns ({activation: (scale, zp)}, {weight const: (int8 values, scales,
    zps)}), the graph left in float with the weights dequantized."""
    from .ir import Node
    prod = g.producers()
    act, wq = {}, {}
    keep = []
    cons = g.consumers()
    # A QuantizeLinear is a mark where nothing but DequantizeLinears read it
    # (one scale); any other, and a DequantizeLinear of what no such one made
    # and no constant is, computes values and stays.
    marks = {n.outputs[0] for n in g.nodes if n.op == "QuantizeLinear" and n.outputs[0] not in g.outputs and
             n.inputs[1] in g.consts and np.size(g.consts[n.inputs[1]]) == 1 and cons.get(n.outputs[0]) and
             all(c.op == "DequantizeLinear" for c in cons[n.outputs[0]])}
    marked = set(marks)  # (their names, and what they are renamed to)
    nonneg = set()  # tensors that cannot be negative
    keeps_sign = {"MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "Reshape", "Flatten", "Squeeze",
                  "Unsqueeze", "Resize", "Split", "Slice", "Transpose", "Concat", "Identity", "Upsample"}
    for n in g.nodes:
        if n.op in ("Relu", "Sigmoid", "Softmax", "HardSigmoid") or \
                (n.op in keeps_sign and all(i in nonneg for i in n.inputs[:1 if n.op != "Concat" else None] if i)):
            nonneg.update(n.outputs)
        if n.op == "QuantizeLinear" and n.outputs[0] in marks:
            s = float(np.asarray(g.consts[n.inputs[1]]).reshape(-1)[0])
            zpa = np.asarray(g.consts[n.inputs[2]]) if len(n.inputs) > 2 and n.inputs[2] else np.zeros(1, np.uint8)
            zp = int(zpa.reshape(-1)[0])
            x = n.inputs[0]
            p = prod.get(x)
            # The quantizer drops a ReLU before a uint8 quantization with
            # zero point 0 (the clamp at 0 is the ReLU): put it back.
            if zpa.dtype == np.uint8 and zp == 0 and p is not None and x not in nonneg and p.op != "Clip":
                r = x + ":relu"
                keep.append(Node("Relu", [x], [r], name=n.name + ":relu"))
                x = r
            nonneg.add(x) if zp == 0 and zpa.dtype == np.uint8 else None
            if x in nonneg:
                nonneg.add(n.outputs[0])
            act[x] = (s, zp)
            g.rename(n.outputs[0], x)
            marked.add(x)
            continue
        if n.op == "DequantizeLinear" and n.inputs[1] in g.consts and \
                ((n.inputs[0] in g.consts and not n.attr("block_size", 0)) or n.inputs[0] in marked):
            x = n.inputs[0]
            if x in g.consts:  # a quantized weight
                q = np.asarray(g.consts[x])
                s = np.asarray(g.consts[n.inputs[1]], np.float64)
                zp = np.asarray(g.consts[n.inputs[2]]) if len(n.inputs) > 2 and n.inputs[2] else np.zeros_like(s)
                axis = n.attr("axis", 1)
                shp = [1] * q.ndim
                if s.size > 1:
                    shp[axis] = -1
                w = (q.astype(np.float64) - zp.reshape(shp)) * s.reshape(shp)
                g.consts[n.outputs[0]] = w.astype(np.float32)
                wq[n.outputs[0]] = (q, s, zp)
            else:
                if x in nonneg:
                    nonneg.add(n.outputs[0])
                g.rename(n.outputs[0], x)
            continue
        keep.append(n)
    g.nodes = keep
    return act, wq
