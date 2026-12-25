# SPDX-License-Identifier: Apache-2.0
"""fp16: operators the NPU has no unit for, written with the ones it has.

forms() gives a node's replacement, ONNX as it is (the CPU would compute the
same from it), over [1, C, H, W] maps. legalize() rewrites only the nodes
whose input the NPU makes, and keeps a replacement only if the planner then
takes all of it: a graph is never left with more work for the CPU.
"""
import copy
import os

import numpy as np

from . import ir
from .ir import Node

F32 = np.dtype(np.float32)


def key(n):
    """A node's name for the rewriting: its first output it has."""
    return next((o for o in n.outputs if o), "")


class _Build:
    """A replacement under construction: nodes, and the tensors they make."""

    def __init__(self, g, n):
        self.g, self.n, self.k, self.nodes, self.consts, self.shape = g, n, 0, [], {}, {}
        self.base = key(n) + "::l"

    def const(self, v):
        self.k += 1
        name = f"{self.base}c{self.k}"
        v = np.asarray(v)
        self.consts[name] = v.astype(np.float32) if v.dtype.kind == "f" else v
        return name

    def add(self, op, ins, shape, out=None, **attrs):
        self.k += 1
        t = out or f"{self.base}{self.k}"
        self.nodes.append(Node(op, ins, [t], dict(attrs, rnpu_from=key(self.n)), t))
        self.shape[t] = [int(v) for v in shape]
        return t

    # -- the NPU's operators ---------------------------------------------
    def conv(self, x, w, shape, out=None, b=None, **a):
        ins = [x, self.const(np.asarray(w, np.float32))]
        if b is not None:
            ins.append(self.const(np.asarray(b, np.float32)))
        return self.add("Conv", ins, shape, out, kernel_shape=list(np.shape(w)[2:]), **a)

    def scale(self, x, v, shape, out=None):
        """x times a constant, one number or one per channel: a Mul."""
        v = np.asarray(v, np.float32).reshape(-1)
        if shape[1] == 1:
            return self.conv(x, v.reshape(1, 1, 1, 1), shape, out)
        return self.add("Mul", [x, self.const(v.reshape(1, -1, 1, 1) if v.size > 1 else np.full((1, shape[1], 1, 1), v[0]))],
                        shape, out)

    def shift(self, x, v, shape, out=None):
        v = np.asarray(v, np.float32).reshape(-1)
        if shape[1] == 1:
            return self.conv(x, np.ones((1, 1, 1, 1)), shape, out, b=v)
        return self.add("Add", [x, self.const(v.reshape(1, -1, 1, 1) if v.size > 1 else np.full((1, shape[1], 1, 1), v[0]))],
                        shape, out)

    def channels(self, x, M, shape, out=None):
        """The channels of x mixed by a matrix [out, in]: a 1x1 convolution."""
        M = np.asarray(M, np.float32)
        return self.conv(x, M.reshape(M.shape + (1, 1)), shape, out)

    def unary(self, op, x, shape, out=None, **a):
        """An elementwise function in a table of its own: an identity
        convolution first, read by it alone."""
        return self.add(op, [self.scale(x, 1.0, shape)], shape, out, **a)

    def step(self, x, shape, out=None, inv=False):
        """1 where x > 0, else 0 (or with inv the other way round): the
        ceiling of x held within [0, 1]."""
        C = shape[1]
        one = self.conv(x, np.zeros((C, C, 1, 1)), shape, b=np.ones(C))
        t = self.add("Ceil", [self.add("Min", [self.add("Relu", [self.scale(x, 1.0, shape)], shape), one], shape)], shape,
                     None if inv else out)
        return self.shift(self.scale(t, -1.0, shape), 1.0, shape, out) if inv else t

    def alone(self, x, shape):
        """x in real units, in a tensor of its own."""
        return self.scale(x, 1.0, shape)


def _ints(g, n, k, name):
    v = n.attr(name)
    if v is None and len(n.inputs) > k and n.inputs[k]:
        if n.inputs[k] not in g.consts:
            return None
        v = np.asarray(g.consts[n.inputs[k]]).reshape(-1)
    return None if v is None else [int(t) for t in v]


def _num(g, t):
    return float(np.asarray(g.consts[t]).reshape(-1)[0]) if t in g.consts and np.size(g.consts[t]) == 1 else None


def lower_bound(g, t, depth=12):
    """The least value tensor t can take, from the operators that make it."""
    if t in g.consts:
        return float(np.min(g.consts[t])) if np.size(g.consts[t]) else -np.inf
    n = g.producers().get(t)
    if n is None or depth == 0:
        return -np.inf
    lb = lambda i: lower_bound(g, n.inputs[i], depth - 1)
    if n.op in ("Relu", "Sqrt", "Softplus", "Exp", "Sigmoid", "Abs", "Softmax", "HardSigmoid", "ReduceL1", "ReduceL2",
                "ReduceSumSquare"):
        return max(0.0, lb(0)) if n.op == "Relu" else 0.0
    if n.op == "Clip":
        lo = n.attr("min", _num(g, n.inputs[1]) if len(n.inputs) > 1 and n.inputs[1] else None)
        return -np.inf if lo is None else max(float(lo), lb(0))
    if n.op == "Max":
        return max(lb(i) for i in range(len(n.inputs)))
    if n.op == "Add":
        return lb(0) + lb(1)
    if n.op == "Mul":
        if n.inputs[0] == n.inputs[1] or (lb(0) >= 0 and lb(1) >= 0):
            return 0.0 if n.inputs[0] == n.inputs[1] else lb(0) * lb(1) if np.isfinite(lb(0) * lb(1)) else 0.0
        return -np.inf
    if n.op in ("ReduceMean", "ReduceMax", "ReduceMin", "GlobalAveragePool", "GlobalMaxPool", "MaxPool", "Reshape", "Transpose",
                "Squeeze", "Unsqueeze", "Identity", "Flatten", "Expand", "Slice"):
        return lb(0)
    if n.op == "Conv":
        w, b = g.consts.get(n.inputs[1]), g.consts.get(n.inputs[2]) if len(n.inputs) > 2 and n.inputs[2] else 0.0
        return float(np.min(b)) if w is not None and b is not None and np.min(w) >= 0 and lb(0) >= 0 else -np.inf
    if n.op in ("ReduceSum", "AveragePool"):
        return 0.0 if lb(0) >= 0 else -np.inf
    if n.op == "Pow" and _num(g, n.inputs[1]) is not None and _num(g, n.inputs[1]) % 2 == 0:
        return 0.0
    return -np.inf


# Smooth (or with kinks on the table's grid) over all of the sample's range:
# a table of their values runs them.
TABLE = {"Abs", "Exp", "Log", "Sqrt", "Reciprocal", "Sin", "Cos", "Erf", "Softplus", "Softsign", "Selu", "Celu", "Atan",
         "Asinh", "Sinh", "Cosh", "Tanh", "Sigmoid", "Elu", "Mish", "Gelu", "HardSwish", "Clip", "Pow"}


def _stages(L, most=16, step=None):
    """L as factors (windows that tile, one after another: of up to `step`
    places but the last, of up to `most`), or None."""
    out, step = [], step or most
    while L > most:
        f = next((f for f in range(step, 1, -1) if L % f == 0), None)
        if f is None:
            return None
        out.append(f)
        L //= f
    return out + ([L] if L > 1 else [])


def _pool_avg(B, x, s, axes, weight, out):
    """The sum of weight * x over the spatial axes, by depthwise convolutions
    of windows that tile them: (weight split over them)."""
    C = s[1]
    cur, sh = x, list(s)
    todo = []
    for ax in axes:
        st = _stages(s[ax], 16, 7)
        if st is None:
            return None
        todo += [(ax, f) for f in st]
    if len(axes) == 2 and s[2] <= 16 and s[3] <= 16:
        todo = [(None, None)]
    total = 1.0
    for ax in axes:
        total *= s[ax]
    if not todo:
        return B.scale(x, weight * total, s, out)
    for i, (ax, f) in enumerate(todo):
        k = [s[2], s[3]] if ax is None else [f, 1] if ax == 2 else [1, f]
        v = (weight * total) if i == len(todo) - 1 else 1.0
        sh = [1, C, sh[2] // k[0], sh[3] // k[1]]
        cur = B.conv(cur, np.full((C, 1, k[0], k[1]), v / (k[0] * k[1])), sh, out if i == len(todo) - 1 else None,
                     group=C, strides=[1 if sh[2 + i_] == 1 else k[i_] for i_ in (0, 1)])
    return cur


def _reduce(g, n, B):
    x, y = n.inputs[0], n.outputs[0]
    s = g.shape[x]
    ax = _ints(g, n, 1, "axes")
    if len(s) != 4 or s[0] != 1 or ax is None or n.attr("keepdims", 1) != 1:
        return None
    ax = sorted(a % 4 for a in ax)
    so = g.shape[y]
    op = n.op

    def total(t, w, out):
        if ax == [1]:
            return B.conv(t, np.full((1, s[1], 1, 1), w), so, out)
        if ax in ([2], [3], [2, 3]):
            return _pool_avg(B, t, s, ax, w, out)
        return None
    count = float(np.prod([s[a] for a in ax]))
    if op == "ReduceMean":
        return total(x, 1.0 / count, y)
    if op == "ReduceSum":
        return total(x, 1.0, y)
    if op == "ReduceL1":
        return total(B.unary("Abs", x, s), 1.0, y)
    if op in ("ReduceSumSquare", "ReduceL2"):
        sq = total(B.add("Mul", [x, x], s), 1.0, y if op == "ReduceSumSquare" else None)
        return sq if sq is None or op == "ReduceSumSquare" else \
            B.unary("Sqrt", B.add("Relu", [sq], so), so, y)
    if op == "ReduceLogSumExp":
        return _log_sum_exp(B, x, s, ax, so, y) if ax in ([1], [2], [3], [2, 3]) else None
    if op in ("ReduceMax", "ReduceMin") and ax in ([2, 3],) and s[2] == s[3]:
        st = _stages(s[2], 8)
        if not st:
            return None
        neg = op == "ReduceMin"
        cur, sh = (B.scale(x, -1.0, s) if neg else x), list(s)
        for i, f in enumerate(st):
            sh = [1, s[1], sh[2] // f, sh[3] // f]
            cur = B.add("MaxPool", [cur], sh, y if i == len(st) - 1 and not neg else None, kernel_shape=[f, f],
                        strides=[f, f])
        return B.scale(cur, -1.0, so, y) if neg else cur
    if op in ("ReduceMax", "ReduceMin") and ax in ([1], [2], [3]):
        return _axis_max(B, x, s, ax, y, -1.0 if op == "ReduceMin" else 1.0)
    return None


def _crop(B, x, s, ax, start, stop, step, out):
    """x[start:stop:step] along a spatial axis: depthwise convolutions whose
    kernel is one at the first place kept."""
    C, L = s[1], s[ax]
    cur, sh, lo, hi = x, list(s), start, L - stop
    if step > 7:
        return None
    if step > 1:
        hi = L - (start + ((stop - start - 1) // step) * step + 1)
    ops = []
    while lo + hi > 15:
        a = min(lo, 15)
        b = min(hi, 15 - a)
        ops.append((a, b, 1))
        lo, hi = lo - a, hi - b
    ops.append((lo, hi, step))
    if len(ops) > 4:
        return None
    for i, (a, b, st) in enumerate(ops):
        k = a + b + 1
        w = np.zeros((C, 1, k, 1) if ax == 2 else (C, 1, 1, k))
        w[(slice(None), 0, a, 0) if ax == 2 else (slice(None), 0, 0, a)] = 1
        sh = list(sh)
        sh[ax] = (sh[ax] - k) // st + 1
        cur = B.conv(cur, w, sh, out if i == len(ops) - 1 else None, group=C, strides=[st, 1] if ax == 2 else [1, st])
    return cur


POW2 = (1, 2, 4, 8)
LAYOUT = ("Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten", "Identity")  # the strides of the NPU's deconvolution


def _expand(B, x, C, H, W, out=None):
    """[1, C, 1, 1] over H x W pixels: a convolution whose every window holds
    the one pixel (up to 16 a side), then blocks of it. None where the size is
    not a product of such."""
    def parts(L):
        for a in range(16, 0, -1):  # (the largest first factor: the fewest blocks)
            if L % a == 0:
                q, st = L // a, []
                while q > 1:
                    f = next((f for f in (8, 4, 2) if q % f == 0), None)
                    if f is None:
                        break
                    st.append(f)
                    q //= f
                if q == 1:
                    return a, st
        return None
    ph, pw = parts(H), parts(W)
    if ph is None or pw is None:
        return None
    (ah, sh_), (aw, sw_) = ph, pw
    m = max(len(sh_), len(sw_))
    cur, sh = x, [1, C, ah, aw]
    if (ah, aw) != (1, 1) or not m:
        cur = B.conv(x, np.ones((C, 1, ah, aw)), sh, out if not m else None, group=C, pads=[ah - 1, aw - 1, ah - 1, aw - 1])
    for i in range(m):
        kh, kw = (sh_[i] if i < len(sh_) else 1), (sw_[i] if i < len(sw_) else 1)
        cur = _blocks(B, cur, sh, kh, kw, out if i == m - 1 else None)
        sh = [1, C, sh[2] * kh, sh[3] * kw]
    return cur


def _spread(B, x, sx, s, out=None):
    """x, of size 1 along some of the channel, row and column axes, over the
    shape s (its other axes s's)."""
    cur, sh = x, list(sx)
    if sh[1] == 1 and s[1] != 1:
        sh = [1, s[1]] + sh[2:]
        cur = B.conv(cur, np.ones((s[1], 1, 1, 1)), sh, out if sh == list(s) else None)
    if sh[2:] == list(s[2:]):
        return cur if cur != x else B.scale(x, 1.0, s, out)
    if sh[2:] == [1, 1]:
        return _expand(B, cur, s[1], s[2], s[3], out)
    for ax in (2, 3):
        L, C = s[ax], s[1]
        if sh[ax] == L:
            continue
        if sh[ax] != 1 or sh[5 - ax] != s[5 - ax]:
            return None
        # along one axis: windows that hold the one pixel (up to 16), then blocks
        a = next((a for a in range(16, 0, -1) if L % a == 0 and not (L // a) & (L // a - 1)), None)
        if a is None:
            return None
        q, fs = L // a, []
        while q > 1:
            fs.append(next(f for f in (8, 4, 2) if q % f == 0))
            q //= fs[-1]
        sh = list(sh)
        sh[ax] = a
        k, p = ([a, 1], [a - 1, 0]) if ax == 2 else ([1, a], [0, a - 1])
        cur = B.conv(cur, np.ones((C, 1, *k)), sh, out if not fs else None, group=C, pads=p + p)
        for i, f in enumerate(fs):
            kh, kw = (f, 1) if ax == 2 else (1, f)
            cur = _blocks(B, cur, sh, kh, kw, out if i == len(fs) - 1 else None)
            sh = [1, C, sh[2] * kh, sh[3] * kw]
    return cur


def _axis_max(B, x, s, axes, out, sgn=1.0):
    """The largest value over axes 1, 2, 3 (one of them, or 2 and 3), each by
    halves: the larger of the first and the last half, the middle twice."""
    cur, sh = (B.scale(x, -1.0, s) if sgn < 0 else x), list(s)
    for ax in axes:
        while sh[ax] > 1:
            L, h = sh[ax], (sh[ax] + 1) // 2
            st = list(sh)
            st[ax] = h
            if ax == 1:
                A, E = np.zeros((h, L)), np.zeros((h, L))
                A[np.arange(h), np.arange(h)] = 1
                E[np.arange(h), L - h + np.arange(h)] = 1
                a, b = B.channels(cur, A, st), B.channels(cur, E, st)
            else:
                a, b = _crop(B, cur, sh, ax, 0, h, 1, None), _crop(B, cur, sh, ax, L - h, L, 1, None)
                if a is None or b is None:
                    return None
            last = sgn > 0 and h == 1 and ax == axes[-1]
            cur, sh = B.add("Max", [a, b], st, out if last else None), st
    return B.scale(cur, -1.0, sh, out) if sgn < 0 else cur


def _first_max(B, x, s, out=None):
    """1 at the first channel of the largest value of each pixel, else 0:
    where x equals the maximum (the same fp16 number: the maximum is one of
    them), and of those where the count from channel 0 on is 1."""
    so1 = [1, 1] + list(s[2:])
    m = _axis_max(B, x, s, [1], None)
    if m is None:
        return None
    w = _spread(B, m, so1, s)
    if w is None:
        return None
    top = B.step(B.add("Sub", [w, x], s), s, inv=True)
    C = s[1]
    count = B.channels(top, np.tril(np.ones((C, C))), s)
    return B.add("Mul", [B.alone(top, s), B.step(B.shift(count, -1.0, s), s, inv=True)], s, out)


def _gather_elements(B, x, s, idx, ax, out):
    """GatherElements by constant indices along axis 1, 2 or 3, the indices
    as large as x on the other axes: for every place k of that axis, x's slice
    at k spread over the output's length there, times the constant 0 / 1 mask
    of where the index is k, summed. Exact in fp16 (each value times 1 or 0,
    one term per place)."""
    so = list(idx.shape)
    L = s[ax]
    if L > 64 or len(so) != 4 or so[0] != 1 or any(so[a] != s[a] for a in (1, 2, 3) if a != ax):
        return None
    acc = None
    for k in range(L):
        m = (np.asarray(idx) % L == k)
        if not m.any():
            continue
        if ax == 1:
            sel = np.zeros((1, s[1]))
            sel[0, k] = 1
            col = B.channels(x, sel, [1, 1] + s[2:])
            t = _spread(B, col, [1, 1] + s[2:], so)
        else:
            sc = list(s)
            sc[ax] = 1
            col = _crop(B, x, s, ax, k, k + 1, 1, None)
            if col is None:
                return None
            t = _spread(B, col, sc, so)
        if t is None:
            return None
        term = B.add("Mul", [t, B.const(m.astype(np.float32).reshape(so))], so)
        acc = term if acc is None else B.add("Add", [acc, term], so)
    return None if acc is None else B.scale(acc, 1.0, so, out)


def _recurrent(g, n, B):
    """LSTM or GRU, forward, one sequence, the default activations, no initial
    state or a zero one: step by step on [1, C, 1, 1] maps. The input as
    [1, T I, 1, 1], so that x_t is a slice of channels; each step two 1x1
    convolutions (x_t by W, h by R) and their sum, the gates slices of its
    channels through their tables, the state by products and sums; the h of
    every step joined along the channels, then shaped as Y."""
    op, ins, outs = n.op, list(n.inputs) + [""] * 8, list(n.outputs) + ["", "", ""]
    X = ins[0]
    xs = g.shape.get(X)
    if not xs or len(xs) != 3 or xs[1] != 1 or n.attr("direction", "forward") != "forward" or n.attr("layout", 0) or \
            n.attr("activations") or n.attr("clip") is not None or (op == "LSTM" and n.attr("input_forget", 0)) or \
            ins[4] or not all(i in g.consts for i in ins[1:3]) or (ins[3] and ins[3] not in g.consts):
        return None
    for k in ((5, 6, 7) if op == "LSTM" else (5,)):
        if ins[k] and (ins[k] not in g.consts or np.any(np.asarray(g.consts[ins[k]]))):
            return None  # (an initial state or peepholes that are not zero)
    T, I = int(xs[0]), int(xs[2])
    Hs = int(n.attr("hidden_size"))
    G = 4 if op == "LSTM" else 3
    if I % 16 or Hs % 16 or T < 1 or T * I > 8176 or T * Hs > 8176:
        return None
    W = np.asarray(g.consts[ins[1]], np.float32).reshape(G * Hs, I)
    R = np.asarray(g.consts[ins[2]], np.float32).reshape(G * Hs, Hs)
    bb = np.asarray(g.consts[ins[3]], np.float32).reshape(2 * G * Hs) if ins[3] else np.zeros(2 * G * Hs, np.float32)
    Wb, Rb = bb[:G * Hs], bb[G * Hs:]
    lbr = op == "GRU" and n.attr("linear_before_reset", 0)
    one = lambda c: [1, c, 1, 1]
    xflat = B.add("Reshape", [X, B.const(np.array([1, T * I, 1, 1], np.int64))], one(T * I))

    def piece(t, c0, c1, s):
        return B.add("Slice", [t, B.const(np.array([c0])), B.const(np.array([c1])), B.const(np.array([1]))], one(c1 - c0))

    def sl(t, k, width=Hs):  # gate k of a [1, G H, 1, 1] map
        return piece(t, k * width, (k + 1) * width, None)
    act = lambda fn, t: B.alone(B.unary(fn, t, one(Hs)), one(Hs))  # (in real units: products of them fit fp16)
    hs, h, c = [], None, None
    for t in range(T):
        xt = piece(xflat, t * I, (t + 1) * I, None)
        if op == "LSTM":
            pre = B.conv(xt, W.reshape(G * Hs, I, 1, 1), one(G * Hs), b=Wb + Rb)
            if h is not None:
                pre = B.add("Add", [pre, B.conv(h, R.reshape(G * Hs, Hs, 1, 1), one(G * Hs))], one(G * Hs))
            i_, o_, f_, c_ = (sl(pre, k) for k in range(4))
            ig = act("Sigmoid", i_)
            og = act("Sigmoid", o_)
            cg = act("Tanh", c_)
            c = B.add("Mul", [ig, cg], one(Hs)) if c is None else \
                B.add("Add", [B.add("Mul", [act("Sigmoid", f_), c], one(Hs)), B.add("Mul", [ig, cg], one(Hs))],
                      one(Hs))
            h = B.add("Mul", [og, act("Tanh", c)], one(Hs))
        else:
            px = B.conv(xt, W.reshape(G * Hs, I, 1, 1), one(G * Hs), b=Wb)
            ph = B.conv(h, R.reshape(G * Hs, Hs, 1, 1), one(G * Hs), b=Rb) if h is not None else None
            zr = B.add("Add", [piece(px, 0, 2 * Hs, None), piece(ph, 0, 2 * Hs, None)], one(2 * Hs)) if ph else \
                B.shift(piece(px, 0, 2 * Hs, None), Rb[:2 * Hs], one(2 * Hs))
            z = act("Sigmoid", sl(zr, 0))
            r = act("Sigmoid", sl(zr, 1))
            xn = sl(px, 2)
            if ph is None:  # (h = 0: R h is its bias alone)
                hn = B.shift(B.scale(r, 0.0, one(Hs)), Rb[2 * Hs:], one(Hs)) if lbr else None
                nn = act("Tanh", B.add("Add", [xn, B.add("Mul", [r, hn], one(Hs))], one(Hs)) if lbr else
                         B.shift(xn, Rb[2 * Hs:], one(Hs)))
                h = B.add("Sub", [nn, B.add("Mul", [z, nn], one(Hs))], one(Hs))
            else:
                if lbr:
                    inner = B.add("Mul", [r, sl(ph, 2)], one(Hs))
                else:
                    inner = B.conv(B.add("Mul", [r, h], one(Hs)), R[2 * Hs:].reshape(Hs, Hs, 1, 1), one(Hs), b=Rb[2 * Hs:])
                nn = act("Tanh", B.add("Add", [xn, inner], one(Hs)))
                h = B.add("Add", [nn, B.add("Mul", [z, B.add("Sub", [h, nn], one(Hs))], one(Hs))], one(Hs))
        hs.append(h)
    if outs[0]:
        cat = hs[0] if T == 1 else B.add("Concat", hs, one(T * Hs), axis=1)
        B.add("Reshape", [cat, B.const(np.array([T, 1, 1, Hs], np.int64))], [T, 1, 1, Hs], outs[0])
    if outs[1]:
        B.add("Reshape", [h, B.const(np.array([1, 1, Hs], np.int64))], [1, 1, Hs], outs[1])
    if op == "LSTM" and outs[2]:
        B.add("Reshape", [c, B.const(np.array([1, 1, Hs], np.int64))], [1, 1, Hs], outs[2])
    return next(o for o in outs if o)


def _log_sum_exp(B, x, s, ax, so, out):
    """The maximum, and the logarithm of the sum of e^(x - maximum), which is
    1 or more: (the result, the sum's shape)."""
    m = _axis_max(B, x, s, ax, None)
    if m is None:
        return None
    w = _spread(B, B.scale(m, 1.0, so), so, s)
    if w is None:
        return None
    e = B.unary("Exp", B.add("Sub", [x, w], s), s)
    t = B.conv(e, np.ones((1, s[1], 1, 1)), so) if ax == [1] else _pool_avg(B, e, s, ax, 1.0, None)
    if t is None:
        return None
    t = B.shift(B.add("Relu", [B.shift(t, -1.0, so)], so), 1.0, so)
    return B.add("Add", [m, B.alone(B.unary("Log", t, so), so)], so, out)


def _tall(B, x, s, ax, lo, hi, out=None):
    """x with lo and hi zeros before and after along a spatial axis."""
    cur, sh, C = x, list(s), s[1]
    steps = []
    while lo + hi > 0:
        a, b = min(lo, 15), min(hi, 15)
        steps.append((a, b))
        lo, hi = lo - a, hi - b
    if not steps:
        return B.scale(x, 1.0, s, out)
    if len(steps) > 6:
        return None
    for i, (a, b) in enumerate(steps):
        sh = list(sh)
        sh[ax] += a + b
        cur = B.conv(cur, np.ones((C, 1, 1, 1)), sh, out if i == len(steps) - 1 else None, group=C,
                     pads=[a, 0, b, 0] if ax == 2 else [0, a, 0, b])
    return cur


def _border(B, x, s, p, mode, out):
    """Edge or reflect padding of rows and columns: the zero-padded map, plus
    each border line: the map shifted so that the line it copies lies there,
    times a mask of that line."""
    cur, sh = x, list(s)
    todo = [(ax, p[ax], p[4 + ax]) for ax in (2, 3) if p[ax] or p[4 + ax]]
    for i, (ax, lo, hi) in enumerate(todo):
        L, C = sh[ax], sh[1]
        if lo + hi > 8 or max(lo, hi) >= L:
            return None
        z = _tall(B, cur, sh, ax, lo, hi)
        sh = list(sh)
        sh[ax] += lo + hi
        N = sh[ax]
        lines = [(k, lo if mode == "edge" else 2 * lo - k) for k in range(lo)] + \
            [(N - 1 - k, N - 1 - hi if mode == "edge" else N - 1 - (2 * hi - k)) for k in range(hi)]
        shifts = {}
        for at, src in lines:
            shifts.setdefault(src - at, []).append(at)
        acc = z
        for j, (d, ats) in enumerate(shifts.items()):
            # y[at] = z[at + d]
            k = abs(d) + 1
            w = np.zeros((C, 1, k, 1) if ax == 2 else (C, 1, 1, k))
            idx = k - 1 if d > 0 else 0
            w[(slice(None), 0, idx, 0) if ax == 2 else (slice(None), 0, 0, idx)] = 1
            pd = (0, abs(d)) if d > 0 else (abs(d), 0)
            t = B.conv(z, w, sh, group=C, pads=[pd[0], 0, pd[1], 0] if ax == 2 else [0, pd[0], 0, pd[1]])
            m = np.zeros((1, 1, sh[2], sh[3]), np.float32)
            m[(slice(None), slice(None), ats) if ax == 2 else (slice(None), slice(None), slice(None), ats)] = 1
            t = B.add("Mul", [t, B.const(m)], sh)
            acc = B.add("Add", [acc, t], sh, out if i == len(todo) - 1 and j == len(shifts) - 1 else None)
        cur = acc
    return cur


def _unpool(B, x, s, kh, kw, out=None):
    """x's pixels kh, kw apart, zeros between: a ConvTranspose of one-hot
    weights."""
    C = s[1]
    w = np.zeros((C, C, kh, kw), np.float32)
    w[np.arange(C), np.arange(C), 0, 0] = 1
    return B.add("ConvTranspose", [x, B.const(w)], [1, C, s[2] * kh, s[3] * kw], out, kernel_shape=[kh, kw],
                 strides=[kh, kw])


def _blocks(B, x, s, kh, kw, out=None):
    """Every pixel as a kh x kw block: the nearest upsampling."""
    C = s[1]
    w = np.zeros((C, C, kh, kw), np.float32)
    w[np.arange(C), np.arange(C)] = 1
    return B.add("ConvTranspose", [x, B.const(w)], [1, C, s[2] * kh, s[3] * kw], out, kernel_shape=[kh, kw],
                 strides=[kh, kw])


def _deconv1d(g, n, B):
    """A 1-D ConvTranspose the NPU's deconvolution does not take (a stride
    other than 2, 4 or 8, depthwise: Kokoro's generator, kernels 20 and 12
    at strides 10 and 6, and its depthwise 3 at 2), by its output phases:
    phase r of stride s is an ordinary convolution with taps r, r + s, ...
    The ConvTranspose's padding p = a s + b gives output phase r' the phase
    (r' + b) mod s shifted by a or a + 1 inputs: one kernel of M + 1 taps
    holds either shift (M = ceil(K / s)). All the phases as the channels of
    one convolution (depthwise: one each, joined), then interleaved
    (Reshape, Transpose, Reshape: the CPU's layout). None where the output
    is not a whole number of phases or the padding does not fit."""
    x, y = n.inputs[0], n.outputs[0]
    s, so = g.shape[x], g.shape[y]
    if len(s) != 3 or s[0] != 1 or n.inputs[1] not in g.consts or (len(n.inputs) > 2 and n.inputs[2] and
                                                                   n.inputs[2] not in g.consts):
        return None
    if n.attr("auto_pad", "NOTSET") not in ("NOTSET", "VALID") or n.attr("output_shape") is not None or \
            list(n.attr("dilations", [1])) != [1]:
        return None
    w = np.asarray(g.consts[n.inputs[1]], np.float32)  # [Cin, Cout / group, K]
    Cin, L, grp = s[1], s[2], n.attr("group", 1)
    st, pads = int(n.attr("strides", [1])[0]), list(n.attr("pads", [0, 0]))
    K = w.shape[2]
    dw = grp == Cin and w.shape[1] == 1 and grp > 1
    if not (grp == 1 or dw) or st < 2 or pads[0] != pads[1]:
        return None
    Cout, Lout = w.shape[1] * grp, so[2]
    if Lout % st:
        return None
    Q, M = Lout // st, -(-K // st)
    a, b_ = divmod(pads[0], st)
    P, Pr = M - 1 - a, Q - L + 1 + a
    if P < 0 or Pr < 0 or P > 15 or Pr > 15:
        return None
    bias = np.asarray(g.consts[n.inputs[2]], np.float32).reshape(-1) if len(n.inputs) > 2 and n.inputs[2] else None

    def taps(rp):
        """[Cin, Cout / group, M + 1] of output phase rp: tap t is w[..., (M - 1 - t + e) s + r]."""
        r, e = (rp + b_) % st, 1 if rp + b_ >= st else 0
        k = np.zeros(w.shape[:2] + (M + 1,), np.float32)
        for t in range(M + 1):
            m = M - 1 - t + e
            if 0 <= m < M and m * st + r < K:
                k[:, :, t] = w[:, :, m * st + r]
        return k
    if dw:
        parts = [B.conv(x, taps(rp), [1, Cin, Q], b=bias, group=Cin, pads=[P, Pr]) for rp in range(st)]
        cat = B.add("Concat", parts, [1, st * Cout, Q], axis=1, rnpu_layout=1)
    else:
        wc = np.concatenate([taps(rp).transpose(1, 0, 2) for rp in range(st)], 0)  # [s Cout, Cin, M + 1]
        cat = B.conv(x, wc, [1, st * Cout, Q], b=None if bias is None else np.tile(bias, st), pads=[P, Pr])
    r4 = B.add("Reshape", [cat, B.const(np.array([1, st, Cout, Q], np.int64))], [1, st, Cout, Q])
    tr = B.add("Transpose", [r4], [1, Cout, Q, st], perm=[0, 2, 3, 1])
    return B.add("Reshape", [tr, B.const(np.array([1, Cout, Lout], np.int64))], so, y)


def _deconv(g, n, B):
    x, y = n.inputs[0], n.outputs[0]
    s, so = g.shape[x], g.shape[y]
    if len(s) == 3:
        return _deconv1d(g, n, B)
    if len(s) != 4 or s[0] != 1 or n.inputs[1] not in g.consts or (len(n.inputs) > 2 and n.inputs[2] and
                                                                   n.inputs[2] not in g.consts):
        return None
    w = np.asarray(g.consts[n.inputs[1]], np.float32)  # [C, O / group, kh, kw]
    C, grp = s[1], n.attr("group", 1)
    st, pads = list(n.attr("strides", [1, 1])), list(n.attr("pads", [0] * 4))
    op, dil = list(n.attr("output_padding", [0, 0])), list(n.attr("dilations", [1, 1]))
    if dil != [1, 1] or n.attr("auto_pad", "NOTSET") not in ("NOTSET", "VALID") or n.attr("output_shape") is not None:
        return None
    kh, kw = w.shape[2:]
    b = np.asarray(g.consts[n.inputs[2]]).reshape(-1) if len(n.inputs) > 2 and n.inputs[2] else None
    if grp == 1:
        wc = w.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1]
    elif grp == C and w.shape[1] == 1:
        wc = w[:, :, ::-1, ::-1]
    else:
        return None
    cur, sh = x, s
    if st != [1, 1]:
        if st[0] not in POW2 or st[1] not in POW2:
            return None
        cur = _unpool(B, x, s, st[0], st[1])
        sh = [1, C, s[2] * st[0], s[3] * st[1]]
    p = [kh - 1 - pads[0], kw - 1 - pads[1], kh - 1 - pads[2] + op[0] - (st[0] - 1), kw - 1 - pads[3] + op[1] - (st[1] - 1)]
    if min(p) < 0 or max(p) > 15 or max(kh, kw) > 16:
        return None
    if sh[2] + p[0] + p[2] - kh + 1 != so[2] or sh[3] + p[1] + p[3] - kw + 1 != so[3]:
        return None
    return B.conv(cur, wc.copy(), so, y, b=b, pads=p, group=grp)


def _conv(g, n, B):
    """Dilations: zeros in the kernel. Groups: their weights in one kernel,
    zero between them (or, of 16 channels and more, a convolution each)."""
    x, y = n.inputs[0], n.outputs[0]
    s, so = g.shape[x], g.shape[y]
    if len(s) == 3 and s[0] == 1 and n.inputs[1] in g.consts and not (len(n.inputs) > 2 and n.inputs[2] and
                                                                      n.inputs[2] not in g.consts) and \
            n.attr("auto_pad", "NOTSET") == "NOTSET" and max(n.attr("pads", [0, 0])) > 15:
        # 1-D, padding past the NPU's 15 (Kokoro's 11 taps 5 apart: 25 a
        # side): the excess first, by a depthwise convolution of one tap of
        # ones that pads, then the convolution with the rest.
        pads = [int(v) for v in n.attr("pads", [0, 0])]
        e = [max(0, pads[0] - 15), max(0, pads[1] - 15)]
        if max(e) > 15:
            return None
        C, L = s[1], s[2]
        xp = B.conv(x, np.ones((C, 1, 1), np.float32), [1, C, L + e[0] + e[1]], group=C, pads=e)
        a = {k: n.attr(k) for k in ("dilations", "strides", "group") if n.attr(k) is not None}
        ins = [xp] + list(n.inputs[1:])
        return B.add("Conv", ins, so, y, kernel_shape=list(np.shape(g.consts[n.inputs[1]])[2:]),
                     pads=[pads[0] - e[0], pads[1] - e[1]], **a)
    if len(s) != 4 or s[0] != 1 or n.inputs[1] not in g.consts or (len(n.inputs) > 2 and n.inputs[2] and
                                                                   n.inputs[2] not in g.consts):
        return None
    if n.attr("auto_pad", "NOTSET") not in ("NOTSET", "VALID"):
        return None
    w = np.asarray(g.consts[n.inputs[1]], np.float32)
    b = np.asarray(g.consts[n.inputs[2]]).reshape(-1) if len(n.inputs) > 2 and n.inputs[2] else None
    O, I, kh, kw = w.shape
    C, grp, d = s[1], n.attr("group", 1), list(n.attr("dilations", [1, 1]))
    a = dict(strides=list(n.attr("strides", [1, 1])), pads=list(n.attr("pads", [0] * 4)))
    dw = grp == C and I == 1 and O == C
    if d == [1, 1] and (grp == 1 or dw) and max(kh, kw) > 16 and min(kh, kw) <= 16:
        # Past 16 taps along one axis (SegNeXt's 1 x 21 and 21 x 1
        # depthwise strips), stride 1 there: the taps up to the leading
        # padding's end, and the rest after one zero tap with no leading
        # padding, two convolutions added.
        ax = 2 if kh > 16 else 3
        K, pl, pr = (kh, a["pads"][0], a["pads"][2]) if ax == 2 else (kw, a["pads"][1], a["pads"][3])
        if a["strides"][ax - 2] != 1 or pl + 1 > 16 or K - pl > 16 or pr > 15 or pr < K - pl - 1:
            return None
        wa, wb = np.split(w, [pl + 1], axis=ax)
        zero = np.zeros(wb.shape[:ax] + (1,) + wb.shape[ax + 1:], np.float32)
        wb = np.concatenate([zero, wb], axis=ax)
        pa, pb = list(a["pads"]), list(a["pads"])
        pa[ax] = pr - (K - pl - 1)  # (pads: top, left, bottom, right; ax 2 -> bottom, 3 -> right)
        pb[ax - 2] = 0
        ya = B.conv(x, wa, so, b=b, group=grp, strides=a["strides"], pads=pa)
        yb = B.conv(x, wb, so, group=grp, strides=a["strides"], pads=pb)
        return B.add("Add", [ya, yb], so, y)
    if d == [1, 1] and (grp == 1 or dw):
        return None
    if d != [1, 1]:
        K = [(kh - 1) * d[0] + 1, (kw - 1) * d[1] + 1]
        if max(K) > 16:
            return None
        z = np.zeros((O, I, K[0], K[1]), np.float32)
        z[:, :, ::d[0], ::d[1]] = w
        w = z
    if grp == 1 or dw:
        return B.conv(x, w, so, y, b=b, group=grp, **a)
    ci, co = C // grp, O // grp
    if ci % 16 == 0 and co % 16 == 0:
        parts = [B.add("Slice", [x, B.const(np.array([k * ci])), B.const(np.array([(k + 1) * ci])), B.const(np.array([1]))],
                       [1, ci] + s[2:]) for k in range(grp)]
        outs = [B.conv(p, w[k * co:(k + 1) * co], [1, co] + so[2:], b=None if b is None else b[k * co:(k + 1) * co], **a)
                for k, p in enumerate(parts)]
        return B.add("Concat", outs, so, y, axis=1)
    z = np.zeros((O, C) + w.shape[2:], np.float32)
    for k in range(grp):
        z[k * co:(k + 1) * co, k * ci:(k + 1) * ci] = w[k * co:(k + 1) * co]
    return B.conv(x, z, so, y, b=b, **a)


def _resize(g, n, B):
    x, y = n.inputs[0], n.outputs[0]
    s, so = g.shape[x], g.shape[y]
    if len(s) != 4 or s[0] != 1 or s[:2] != so[:2]:
        return None
    (H, W), (OH, OW), C = s[2:], so[2:], s[1]
    mode, ctm = n.attr("mode", "nearest"), n.attr("coordinate_transformation_mode", "half_pixel")
    if n.attr("antialias", 0) or n.attr("exclude_outside", 0):
        return None
    if mode == "nearest" and OH % H == 0 and OW % W == 0 and OH // H in POW2 and OW // W in POW2 and (
            (ctm == "asymmetric" and n.attr("nearest_mode", "round_prefer_floor") == "floor") or
            (ctm in ("half_pixel", "pytorch_half_pixel", "half_pixel_symmetric") and
             n.attr("nearest_mode", "round_prefer_floor") in ("round_prefer_floor", "round_prefer_ceil"))):
        return _blocks(B, x, s, OH // H, OW // W, y)
    half = ctm in ("half_pixel", "pytorch_half_pixel", "half_pixel_symmetric")
    if mode == "linear" and half and H % OH == 0 and W % OW == 0 and H // OH == 2 and W // OW == 2:
        return B.conv(x, np.full((C, 1, 2, 2), 0.25), so, y, group=C, strides=[2, 2])
    if mode != "linear" or OH % H or OW % W or not (half or ctm == "asymmetric"):
        return None
    f = [OH // H, OW // W]
    if f[0] not in POW2 or f[1] not in POW2 or f == [1, 1] or (half and any(v > 1 and v % 2 for v in f)):
        return None
    # Pixels f apart, then the triangle of each axis: a depthwise convolution;
    # at the borders, where the clamped neighbour is the edge pixel itself,
    # what the triangle keeps of it is divided out.
    u = _unpool(B, x, s, f[0], f[1])
    taps, pads, fac = [], [], []
    for L, o, v in ((H, OH, f[0]), (W, OW, f[1])):
        if v == 1:
            taps.append(np.ones(1))
            pads.append((0, 0))
            fac.append(np.ones(o))
            continue
        # out[i] = sum over j of x[j] t(i - j v): t the triangle around c,
        # nonzero within c +- v (half pixels: past v itself for factors of 4
        # and 8, as -v..v left out)
        c = (v - 1) / 2.0 if half else 0.0
        off = np.arange(int(np.floor(c - v)), int(np.ceil(c + v)) + 1)
        t = np.maximum(0.0, 1.0 - np.abs(off - c) / v)
        nz = np.nonzero(t)[0]
        lo, hi = int(off[nz[0]]), int(off[nz[-1]])
        t = t[nz[0]:nz[-1] + 1]
        taps.append(t[::-1])  # (the input at i - off: the kernel turned)
        pads.append((hi, -lo))
        keep = np.zeros(o)
        for j in range(L):
            for q, val in zip(range(lo, hi + 1), t):
                if 0 <= j * v + q < o:
                    keep[j * v + q] += val
        fac.append(1.0 / keep)
    w = np.broadcast_to(np.outer(taps[0], taps[1]), (C, 1, taps[0].size, taps[1].size))
    if max(w.shape[2:]) > 16 or max(max(p) for p in pads) > 15:
        return None
    plain = all(np.allclose(v, 1.0) for v in fac)
    t = B.conv(u, w.copy(), so, y if plain else None, group=C, pads=[pads[0][0], pads[1][0], pads[0][1], pads[1][1]])
    return t if plain else B.add("Mul", [t, B.const(np.outer(fac[0], fac[1]).reshape(1, 1, OH, OW))], so, y)


def forms(g, n):
    """(nodes, constants, shapes) a node can be replaced by, or None."""
    for i in n.inputs:  # (a constant made by a rewrite, a folded BatchNorm's weights, may have no shape yet)
        if i and i not in g.shape and i in g.consts:
            g.shape[i], g.dtype[i] = list(np.shape(g.consts[i])), np.asarray(g.consts[i]).dtype
    if not n.inputs or key(n) not in g.shape or any(i and i not in g.shape for i in n.inputs) or \
            n.attr("rnpu_from") is not None:
        return None
    if n.op in ("LSTM", "GRU"):
        B = _Build(g, n)
        return (B.nodes, B.consts, B.shape) if _recurrent(g, n, B) is not None else None
    x, y = n.inputs[0], n.outputs[0]
    s, so, op, B = list(g.shape[x]), list(g.shape[y]), n.op, _Build(g, n)
    if np.dtype(g.dtype.get(y, F32)) != F32:
        return None
    four = len(s) == 4 and s[0] == 1
    act = [i for i in n.inputs if i and i not in g.consts]
    num = [(_num(g, i) if i in g.consts else None) for i in n.inputs]
    r = None
    if op in TABLE and four and s == so and len(act) == 1 and act[0] == x:
        r = B.unary(op, x, s, y, **{k: v for k, v in n.attrs.items()})
        B.nodes[-1].inputs += list(n.inputs[1:])
    elif op in ("InstanceNormalization",) and four and all(i in g.consts for i in n.inputs[1:3]):
        C = s[1]
        r = _normalize(B, x, s, y, None, float(n.attr("epsilon", 1e-5)), np.asarray(g.consts[n.inputs[1]]).reshape(-1),
                       np.asarray(g.consts[n.inputs[2]]).reshape(-1))
    elif op == "Reshape" and len(so) == 4 and so[0] == 1 and _group_norm(g, n) is not None:
        x, G, eps, gamma, beta = _group_norm(g, n)
        r = _normalize(B, x, so, y, G, eps, gamma, beta)
    elif op == "Reshape" and len(so) == 4 and so[0] == 1 and (p := g.producers().get(x)) is not None and \
            p.op == "GatherND" and p.inputs[1] in g.consts and p.attr("batch_dims", 0) == 0 and \
            len(g.consumers().get(x, [])) == 1 and x not in g.outputs:
        q, xs = np.asarray(g.consts[p.inputs[1]]), list(g.shape[p.inputs[0]])
        if q.ndim == 2 and q.shape[1] == 2 and len(xs) == 4 and xs[0] == 1 and not np.any(q[:, 0] % 1) and \
                np.all(q[:, 0] == 0) and so == [1, q.shape[0]] + xs[2:]:
            M = np.zeros((q.shape[0], xs[1]))
            M[np.arange(q.shape[0]), q[:, 1] % xs[1]] = 1
            r = B.channels(p.inputs[0], M, so, y)
    elif op == "LpNormalization" and four and n.attr("axis", -1) % 4 == 1 and n.attr("p", 2) == 2:
        q = B.conv(B.add("Mul", [x, x], s), np.ones((1, s[1], 1, 1)), [1, 1] + s[2:])
        k = B.unary("Reciprocal", B.unary("Sqrt", B.add("Relu", [q], [1, 1] + s[2:]), [1, 1] + s[2:]), [1, 1] + s[2:])
        r = B.add("Mul", [x, B.conv(k, np.ones((s[1], 1, 1, 1)), s)], s, y)
    elif op == "ReduceMean" and len(s) == 3 and s[0] == 1 and (_ints(g, n, 1, "axes") or [0])[0] % 3 == 1 and \
            len(_ints(g, n, 1, "axes") or []) == 1 and n.attr("keepdims", 1) == 1:
        t = B.add("Transpose", [x], [1, s[2], s[1]], perm=[0, 2, 1])
        r = B.add("Transpose", [B.add("GlobalAveragePool", [t], [1, s[2], 1])], so, y, perm=[0, 2, 1])
    elif op == "Einsum" and len(act) == 2 and len(s) == 3 and n.attr("equation", "").replace(" ", "") == "bnc,bmc->bnm":
        sb = g.shape[n.inputs[1]]
        r = B.add("MatMul", [x, B.add("Transpose", [n.inputs[1]], [sb[0], sb[2], sb[1]], perm=[0, 2, 1])], so, y)
    elif op == "LogSoftmax" and four and n.attr("axis", -1) % 4 in (1, 2, 3):
        ax = [n.attr("axis", -1) % 4]
        so1 = list(s)
        so1[ax[0]] = 1
        t = _log_sum_exp(B, x, s, ax, so1, None)
        t = None if t is None else _spread(B, B.alone(t, so1), so1, s)
        r = None if t is None else B.add("Sub", [x, t], s, y)
    elif op == "Softmax" and four and n.attr("axis", -1) % 4 in (2, 3):
        ax = n.attr("axis", -1) % 4
        so1 = list(s)
        so1[ax] = 1
        m = _axis_max(B, x, s, [ax], None)
        w = None if m is None else _spread(B, m, so1, s)
        if w is not None:
            e = B.unary("Exp", B.add("Sub", [x, w], s), s)
            t = _pool_avg(B, e, s, [ax], 1.0, None)
            t = B.shift(B.add("Relu", [B.shift(t, -1.0, so1)], so1), 1.0, so1)
            k = _spread(B, B.alone(B.unary("Reciprocal", t, so1), so1), so1, s)
            r = None if k is None else B.add("Mul", [B.alone(e, s), k], s, y)
    elif op == "Neg" and four:
        r = B.scale(x, -1.0, s, y)
    elif op in ("Floor", "Ceil") and four:
        r = B.add(op, [B.alone(x, s)], s, y)
    elif op == "Round" and four:
        # floor(x + 1/2), and where that is odd ceil(x - 1/2): the two differ
        # at a half only, which goes to the even one
        u = B.alone(x, s)
        a, b = B.add("Floor", [B.shift(u, 0.5, s)], s), B.add("Ceil", [B.shift(u, -0.5, s)], s)
        odd = B.add("Sub", [B.alone(a, s), B.scale(B.add("Floor", [B.scale(a, 0.5, s)], s), 2.0, s)], s)
        r = B.add("Sub", [B.alone(a, s), B.add("Mul", [odd, B.add("Sub", [a, b], s)], s)], s, y)
    elif op == "Sign" and four:
        r = B.add("Sub", [B.step(x, s), B.step(B.scale(x, -1.0, s), s)], s, y)
    elif op == "ThresholdedRelu" and four:
        a = n.attr("alpha", 1.0)
        r = B.add("Mul", [B.alone(x, s), B.step(B.shift(x, -a, s), s)], s, y)
    elif op == "GatherElements" and four and n.inputs[1] in g.consts and n.attr("axis", 0) % 4 in (1, 2, 3):
        r = _gather_elements(B, x, s, np.asarray(g.consts[n.inputs[1]]).astype(np.int64), n.attr("axis", 0) % 4, y)
    elif op == "Hardmax" and four and n.attr("axis", -1) % 4 == 1:
        r = _first_max(B, x, s, y)
    elif op == "Cast" and four and n.attr("to") == 1 and x not in g.consts and \
            (p := g.producers().get(x)) is not None and p.op in ("ArgMax", "ArgMin") and \
            p.attr("axis", 0) % 4 == 1 and p.attr("keepdims", 1) == 1 and not p.attr("select_last_index", 0) and \
            len(g.consumers().get(x, [])) == 1 and x not in g.outputs and len(g.shape.get(p.inputs[0], [])) == 4 and \
            np.dtype(g.dtype.get(p.inputs[0], F32)) == F32:
        # the index of the first largest (smallest) channel, as a number
        xs = list(g.shape[p.inputs[0]])
        v = p.inputs[0] if p.op == "ArgMax" else B.scale(p.inputs[0], -1.0, xs)
        oh = _first_max(B, v, xs)
        r = None if oh is None else B.conv(oh, np.arange(xs[1], dtype=np.float32).reshape(1, xs[1], 1, 1), so, y)
    elif op == "Cast" and four and n.attr("to") == 1 and x not in g.consts:
        # a comparison and its cast to numbers, as one
        p = g.producers().get(x)
        if p is not None and p.op in ("Greater", "Less", "GreaterOrEqual", "LessOrEqual", "Equal") and \
                len(g.consumers().get(x, [])) == 1 and x not in g.outputs and \
                all(i in g.shape and list(g.shape[i]) == s and i not in g.consts and np.dtype(g.dtype.get(i, F32)) == F32
                    for i in p.inputs):
            a, b = p.inputs
            d = B.add("Sub", [a, b] if p.op in ("Greater", "LessOrEqual") else [b, a], s)
            if p.op == "Equal":
                d = B.add("Abs", [d], s)
            r = B.step(d, s, y, inv=p.op in ("GreaterOrEqual", "LessOrEqual", "Equal"))
    elif op == "Mod" and four and n.attr("fmod", 0) and len(act) == 1 and num[1] is not None and num[1] > 0:
        u = B.alone(x, s)  # x - trunc(x / m) m
        v = B.scale(u, 1.0 / num[1], s)
        a = B.add("Floor", [B.add("Relu", [v], s)], s)
        if lower_bound(g, x) < 0:
            a = B.add("Sub", [a, B.add("Floor", [B.add("Relu", [B.scale(v, -1.0, s)], s)], s)], s)
        r = B.add("Sub", [u, B.scale(a, num[1], s)], s, y)
    elif op == "Where" and len(so) == 4 and so[0] == 1 and all(i in g.shape and list(g.shape[i]) == so for i in n.inputs[1:]) and \
            n.inputs[1] not in g.consts and n.inputs[2] not in g.consts:
        p = g.producers().get(x)
        if p is not None and p.op in ("Greater", "Less", "GreaterOrEqual", "LessOrEqual") and len(p.inputs) == 2 and \
                x not in g.outputs and np.dtype(g.dtype.get(p.inputs[0], F32)) == F32:
            a, b = p.inputs
            d = None
            if a not in g.consts and b in g.consts and _num(g, b) is not None and list(g.shape[a]) == so:
                d = B.scale(B.shift(a, -_num(g, b), so), 1.0 if p.op in ("Greater", "LessOrEqual") else -1.0, so)
            elif a not in g.consts and b not in g.consts and list(g.shape[a]) == so == list(g.shape[b]):
                d = B.add("Sub", [a, b] if p.op in ("Greater", "LessOrEqual") else [b, a], so)
            if d is not None:
                c = B.step(d, so)
                nc = B.shift(B.scale(c, -1.0, so), 1.0, so)
                t, f_ = (nc, c) if p.op in ("GreaterOrEqual", "LessOrEqual") else (c, nc)
                r = B.add("Add", [B.add("Mul", [B.alone(n.inputs[1], so), t], so),
                                  B.add("Mul", [B.alone(n.inputs[2], so), f_], so)], so, y)
    elif op == "Concat" and len(so) == 4 and so[0] == 1 and n.attr("axis", 0) % 4 in (2, 3) and len(act) == len(n.inputs) <= 4:
        ax, at, parts = n.attr("axis", 0) % 4, 0, []
        for k, i in enumerate(n.inputs):
            L = g.shape[i][ax]
            parts.append(_tall(B, i, list(g.shape[i]), ax, at, so[ax] - at - L))
            at += L
        if all(p is not None for p in parts):
            cur = parts[0]
            for k, p in enumerate(parts[1:]):
                cur = B.add("Add", [cur, p], so, y if k == len(parts) - 2 else None)
            r = cur
    elif op == "Tile" and four and n.inputs[1] in g.consts:
        rep = [int(v) for v in np.asarray(g.consts[n.inputs[1]]).reshape(-1)]
        if len(rep) == 4 and rep[:2] == [1, 1] and max(rep) <= 3 and max(rep) > 1:
            cur, sh = x, list(s)
            for ax in (2, 3):
                if rep[ax] == 1:
                    continue
                L = sh[ax]
                parts = [_tall(B, cur, sh, ax, k * L, (rep[ax] - 1 - k) * L) for k in range(rep[ax])]
                if any(p is None for p in parts):
                    return None
                sh = list(sh)
                sh[ax] *= rep[ax]
                done = ax == 3 or rep[3] == 1
                cur = parts[0]
                for k, p in enumerate(parts[1:]):
                    cur = B.add("Add", [cur, p], sh, y if done and k == len(parts) - 2 else None)
            r = cur
    elif op == "Split" and four and n.attr("axis", 0) % 4 in (2, 3):
        ax, at, ok = n.attr("axis", 0) % 4, 0, True
        for o in n.outputs:
            L = g.shape[o][ax]
            ok = ok and _crop(B, x, s, ax, at, at + L, 1, o) == o
            at += L
        r = y if ok else None
    elif op == "Pad" and four and n.attr("mode", "constant") in ("edge", "reflect"):
        p = _ints(g, n, 1, "pads")
        if p is not None and len(p) == 8 and min(p) >= 0 and not any(p[k] for k in (0, 1, 4, 5)) and any(p):
            r = _border(B, x, s, p, n.attr("mode"), y)
    elif op == "Slice" and len(s) == 3 and s[0] == 1 and len(n.inputs) >= 4 and all(i in g.consts for i in n.inputs[1:] if i) and \
            [int(v) % 3 for v in np.asarray(g.consts[n.inputs[3]]).reshape(-1)] == [1] and \
            (len(n.inputs) < 5 or not n.inputs[4] or _num(g, n.inputs[4]) == 1):
        # rows of a token tensor: its transpose's pixels
        b, e, _ = slice(int(_num(g, n.inputs[1])), int(_num(g, n.inputs[2]))).indices(s[1])
        if 0 < e - b and b + s[1] - e <= 15:
            K, k = s[2], b + s[1] - e + 1
            w = np.zeros((K, 1, k))
            w[:, 0, b] = 1
            t = B.add("Transpose", [x], [1, K, s[1]], perm=[0, 2, 1])
            t = B.conv(t, w, [1, K, e - b], group=K)
            r = B.add("Transpose", [t], so, y, perm=[0, 2, 1])
    elif op == "Div" and len(so) == 4 and _mvn(g, n) is not None:
        x, eps = _mvn(g, n)
        r = _normalize(B, x, so, y, None, eps, np.ones(so[1]), np.zeros(so[1]))
    elif op == "PRelu" and four:
        r = None
    elif op == "Sub" and four and len(act) == 2 and list(g.shape[n.inputs[1]]) == s == so:
        r = B.add("Sub", [x, n.inputs[1]], s, y)
    elif op == "Sub" and len(act) == 1 and x in g.consts and len(so) == 4 and list(g.shape[n.inputs[1]]) == so and so[0] == 1:
        v = ir._per_channel(g, x, so[1])
        r = None if v is None else B.shift(B.scale(n.inputs[1], -1.0, so), v, so, y)
    elif op == "Div" and len(so) == 4 and so[0] == 1 and n.inputs[1] in act and list(g.shape[n.inputs[1]]) == so and \
            lower_bound(g, n.inputs[1]) > 0:
        q = B.unary("Reciprocal", n.inputs[1], so)
        if x in act and s == so:
            r = B.add("Mul", [x, B.alone(q, so)], so, y)
        elif x in g.consts and ir._per_channel(g, x, so[1]) is not None:
            r = B.scale(q, ir._per_channel(g, x, so[1]), so, y)
    elif op in ("Sum", "Mean") and four and len(act) == len(n.inputs) >= 2 and all(list(g.shape[i]) == so for i in act):
        cur = x
        for k, i in enumerate(n.inputs[1:]):
            cur = B.add("Add", [cur, i], s, y if op == "Sum" and k == len(n.inputs) - 2 else None)
        r = cur if op == "Sum" else B.scale(cur, 1.0 / len(n.inputs), s, y)
    elif op in ("Max", "Min") and len(n.inputs) == 2 and len(so) == 4 and so[0] == 1:
        if len(act) == 2 and all(list(g.shape[i]) == so for i in act):
            r = B.add(op, list(n.inputs), so, y)
        elif len(act) == 1 and list(g.shape[act[0]]) == so:
            c = next(i for i in n.inputs if i in g.consts)
            v = ir._per_channel(g, c, so[1])
            if v is not None:
                sg = 1.0 if op == "Max" else -1.0
                t = B.add("Relu", [B.shift(B.scale(act[0], sg, so), -sg * np.asarray(v), so)], so)
                r = B.shift(B.scale(t, sg, so), v, so, y)
            elif n.inputs.index(c) == 1 or op in ("Max", "Min"):
                m = np.asarray(g.consts[c], np.float32)
                try:
                    m = np.broadcast_to(m, so if m.size > np.prod(so[2:]) else [1, 1] + so[2:])
                except ValueError:
                    return None
                sg = 1.0 if op == "Max" else -1.0  # x + relu(m - x), x - relu(x - m)
                t = B.add("Add", [B.scale(act[0], -sg, so), B.const(sg * m)], so)
                r = B.add("Add", [act[0], B.scale(B.add("Relu", [t], so), sg, so)], so, y)
    elif op in ("Add", "Mul", "Sub", "Div") and len(act) == 1 and len(so) == 4 and so[0] == 1 and \
            list(g.shape[act[0]]) == so and ir._per_channel(g, next(i for i in n.inputs if i in g.consts), so[1]) is None:
        # A constant map: converted to the NPU once a run, like an input.
        c = next(i for i in n.inputs if i in g.consts)
        v = np.asarray(g.consts[c], np.float32)
        ci = list(n.inputs).index(c)
        if op == "Sub" and ci == 1:
            op2, v, src = "Add", -v, act[0]
        elif op == "Div" and ci == 1 and np.all(v != 0):
            op2, v, src = "Mul", 1.0 / v, act[0]
        elif op == "Sub":
            op2, src = "Add", B.scale(act[0], -1.0, so)
        else:
            op2, src = (op, act[0]) if op in ("Add", "Mul") else (None, None)
        if op2 is not None:
            try:
                v = np.broadcast_to(v, so if v.size > np.prod(so[2:]) else [1, 1] + so[2:])
            except ValueError:
                return None
            r = B.add(op2, [src, B.const(v.copy())], so, y)
    elif op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceL1", "ReduceL2", "ReduceSumSquare",
                "ReduceLogSumExp"):
        r = _reduce(g, n, B)
    elif op == "GlobalMaxPool" and four and s[2] == s[3]:
        st, cur, sh = _stages(s[2], 8), x, list(s)
        for i, f in enumerate(st or []):
            sh = [1, s[1], sh[2] // f, sh[3] // f]
            cur = r = B.add("MaxPool", [cur], sh, y if i == len(st) - 1 else None, kernel_shape=[f, f], strides=[f, f])
    elif op == "Conv":
        r = _conv(g, n, B)
    elif op == "ConvTranspose":
        r = _deconv(g, n, B)
    elif op == "Resize" or op == "Upsample":
        r = _resize(g, n, B)
    elif op == "AveragePool" and four and not n.attr("count_include_pad", 0) and not n.attr("ceil_mode", 0) and \
            n.attr("auto_pad", "NOTSET") == "NOTSET" and list(n.attr("dilations", [1, 1])) == [1, 1] and \
            any(n.attr("pads", [0] * 4)):
        (kh, kw), st, p = n.attr("kernel_shape"), list(n.attr("strides", [1, 1])), list(n.attr("pads", [0] * 4))
        cnt = [np.array([sum(0 <= o * st[i] - p[i] + j < s[2 + i] for j in range(k)) for o in range(so[2 + i])], np.float64)
               for i, k in enumerate((kh, kw))]
        t = B.conv(x, np.full((s[1], 1, kh, kw), 1.0 / (kh * kw)), so, group=s[1], strides=st, pads=p)
        r = B.add("Mul", [t, B.const((kh * kw / np.outer(cnt[0], cnt[1])).reshape(1, 1, *so[2:]))], so, y)
    elif op == "LpPool" and four and n.attr("p", 2) == 2 and not any(n.attr("pads", [0] * 4)) and \
            n.attr("auto_pad", "NOTSET") == "NOTSET" and not n.attr("ceil_mode", 0):
        kh, kw = n.attr("kernel_shape")
        t = B.conv(B.add("Mul", [x, x], s), np.ones((s[1], 1, kh, kw)), so, group=s[1],
                   strides=list(n.attr("strides", [1, 1])))
        r = B.unary("Sqrt", B.add("Relu", [t], so), so, y)
    elif op == "Slice" and four and all(i in g.consts for i in n.inputs[1:] if i) and len(n.inputs) >= 3:
        st, en = (np.asarray(g.consts[n.inputs[k]]).reshape(-1) for k in (1, 2))
        axes = np.asarray(g.consts[n.inputs[3]]).reshape(-1) if len(n.inputs) > 3 and n.inputs[3] else np.arange(st.size)
        sp = np.asarray(g.consts[n.inputs[4]]).reshape(-1) if len(n.inputs) > 4 and n.inputs[4] else np.ones(st.size, int)
        cut = [(int(a) % 4, range(*slice(int(b), int(e), int(p)).indices(s[int(a) % 4]))) for a, b, e, p in zip(axes, st, en, sp)]
        cut = [c for c in cut if len(c[1]) != s[c[0]] or c[1].step != 1]
        cur, sh, ok = x, list(s), all(len(c[1]) > 0 for c in cut)
        for k, (a, rg) in enumerate(cut if ok else []):
            out = y if k == len(cut) - 1 else None
            if a == 1:
                M = np.zeros((len(rg), s[1]))
                M[np.arange(len(rg)), list(rg)] = 1
                cur = B.channels(cur, M, [1, len(rg)] + sh[2:], out)
            elif a in (2, 3) and rg.step > 0:
                cur = _crop(B, cur, sh, a, rg.start, rg.stop, rg.step, out)
            else:
                cur = None
            if cur is None:
                break
            sh[a] = len(rg)
        r = cur if ok and cut and cur is not None and cur == y else None
    elif op in ("Gather", "GatherND", "ReverseSequence") and four:
        idx = None
        if op == "GatherND" and n.inputs[1] in g.consts and n.attr("batch_dims", 0) == 0:
            q = np.asarray(g.consts[n.inputs[1]])
            if q.ndim == 2 and q.shape[1] == 2 and not np.any(q[:, 0]):
                # ([M, 2]: M channels, [M, H, W]; only where a Reshape makes it a map again)
                c = g.consumers().get(y, [])
                if len(c) == 1 and c[0].op == "Reshape" and list(g.shape[c[0].outputs[0]]) == [1, q.shape[0]] + s[2:]:
                    return None
        if op == "Gather" and n.attr("axis", 0) % 4 == 1 and n.inputs[1] in g.consts and np.ndim(g.consts[n.inputs[1]]) == 1:
            idx = np.asarray(g.consts[n.inputs[1]]).reshape(-1) % s[1]
        elif op == "ReverseSequence" and n.inputs[1] in g.consts and n.attr("batch_axis", 1) == 0 and n.attr("time_axis", 0) == 1:
            L = int(np.asarray(g.consts[n.inputs[1]]).reshape(-1)[0])
            idx = np.concatenate([np.arange(L)[::-1], np.arange(L, s[1])])
        if idx is not None:
            M = np.zeros((idx.size, s[1]))
            M[np.arange(idx.size), idx] = 1
            r = B.channels(x, M, so, y)
    elif op == "SpaceToDepth" and four:
        bl, C = n.attr("blocksize"), s[1]
        w = np.zeros((C * bl * bl, C, bl, bl))
        for c in range(C):
            for i in range(bl):
                for j in range(bl):
                    k = (i * bl + j) * C + c if n.attr("mode", "DCR") == "DCR" else c * bl * bl + i * bl + j
                    w[k, c, i, j] = 1
        r = B.conv(x, w, so, y, strides=[bl, bl])
    elif op == "Pad" and four and n.attr("mode", "constant") == "constant":
        p = _ints(g, n, 1, "pads")
        v = n.attr("value", _num(g, n.inputs[2]) if len(n.inputs) > 2 and n.inputs[2] else 0.0)
        if p is not None and len(p) == 8 and v == 0 and min(p) >= 0 and p[0] == p[4] == 0 and not (len(n.inputs) > 3 and n.inputs[3]):
            cur, C = x, s[1]
            if p[1] or p[5]:
                M = np.zeros((C + p[1] + p[5], C))
                M[p[1] + np.arange(C), np.arange(C)] = 1
                cur = B.channels(x, M, [1, so[1]] + s[2:], None if any(p[2:4] + p[6:]) else y)
            if any(p[2:4] + p[6:]) and max(p[2:4] + p[6:]) <= 15:
                # (a kernel that covers the padding: NPU windows hold a pixel)
                cur = B.conv(cur, np.eye(1).reshape(1, 1, 1, 1).repeat(so[1], 0), so, y, group=so[1],
                             pads=[p[2], p[3], p[6], p[7]]) if False else _pad(B, cur, [1, so[1]] + s[2:], p, y)
            r = cur if cur == y else None
    elif op == "Expand" and four and s[2:] == [1, 1] and so[:2] == s[:2]:
        r = _expand(B, x, s[1], so[2], so[3], y)
    elif op == "CumSum" and four and num[1] is not None and not n.attr("exclusive", 0):
        ax = int(num[1]) % 4
        L = s[ax]
        if ax in (2, 3) and L <= 16:
            rev = n.attr("reverse", 0)
            p = ([L - 1, 0] if not rev else [0, L - 1])
            r = B.conv(x, np.ones((s[1], 1, L, 1) if ax == 2 else (s[1], 1, 1, L)), so, y, group=s[1],
                       pads=[p[0], 0, p[1], 0] if ax == 2 else [0, p[0], 0, p[1]])
        elif ax == 1:
            r = B.channels(x, np.triu(np.ones((L, L))) if n.attr("reverse", 0) else np.tril(np.ones((L, L))), so, y)
    elif op == "Trilu" and four:
        k = int(num[1]) if len(n.inputs) > 1 and num[1] is not None else 0
        m = np.triu(np.ones(s[2:]), k) if n.attr("upper", 1) else np.tril(np.ones(s[2:]), k)
        r = B.add("Mul", [x, B.const(m.reshape(1, 1, *s[2:]))], so, y)
    elif op == "LRN" and four and n.attr("bias", 1.0) > 0:
        size, C = n.attr("size"), s[1]
        M = np.zeros((C, C))
        for c in range(C):
            M[c, max(0, c - (size - 1) // 2):min(C, c + size // 2 + 1)] = n.attr("alpha", 1e-4) / size
        q = B.add("Relu", [B.conv(B.add("Mul", [x, x], s), M.reshape(C, C, 1, 1), s)], s)
        p = B.add("Pow", [B.shift(q, n.attr("bias", 1.0), s), B.const(np.float32(-n.attr("beta", 0.75)))], s)
        r = B.add("Mul", [x, B.alone(p, s)], s, y)
    if r is None or r != y:
        return None
    if op == "Div" and any(i in n.outputs for m in B.nodes for i in m.inputs):
        return None
    return B.nodes, B.consts, B.shape


def _pad(B, x, s, p, out):
    """Zero padding: a depthwise convolution that keeps the pixel, as large as
    the padding needs, the padding its own."""
    t, l, b, r = p[2], p[3], p[6], p[7]
    C = s[1]
    # out[i] = x[i - t]: a kernel of t + b + 1 under padding 2 t would read the
    # padding; one of size 1 with the padding asked is the plain form.
    return B.conv(x, np.ones((C, 1, 1, 1)), [1, C, s[2] + t + b, s[3] + l + r], out, group=C, pads=[t, l, b, r])


def _group_norm(g, n):
    """A Reshape that ends Reshape([1, G, -1]) -> InstanceNormalization (what
    GroupNorm is exported as): (x, G, eps, scale, bias per group) or None."""
    prod, cons = g.producers(), g.consumers()
    a = prod.get(n.inputs[0])
    if a is None or a.op != "InstanceNormalization" or len(cons.get(a.outputs[0], [])) != 1 or a.outputs[0] in g.outputs or \
            not all(i in g.consts for i in a.inputs[1:3]):
        return None
    b = prod.get(a.inputs[0])
    if b is None or b.op != "Reshape" or len(cons.get(b.outputs[0], [])) != 1 or b.outputs[0] in g.outputs:
        return None
    s, m = g.shape[b.inputs[0]], g.shape[b.outputs[0]]
    if len(s) != 4 or s[0] != 1 or list(g.shape[n.outputs[0]]) != list(s) or len(m) != 3 or m[0] != 1 or s[1] % m[1]:
        return None
    return b.inputs[0], int(m[1]), float(a.attr("epsilon", 1e-5)), np.asarray(g.consts[a.inputs[1]]).reshape(-1), \
        np.asarray(g.consts[a.inputs[2]]).reshape(-1)


def _mvn(g, n):
    """(x - mean) / (sqrt(mean(x^2) - mean^2) + eps) over a map's pixels, as
    MeanVarianceNormalization is defined: (x, eps as the variance's) or None."""
    prod = g.producers()
    P = lambda t, op: prod.get(t) if prod.get(t) is not None and prod[t].op == op else None
    a, b = P(n.inputs[0], "Sub"), P(n.inputs[1], "Add")
    if a is None or b is None:
        return None
    x, m = a.inputs
    mean = P(m, "ReduceMean")
    k = next((i for i in b.inputs if _num(g, i) is not None), None)
    r = P(next((i for i in b.inputs if i != k), ""), "Sqrt")
    v = P(r.inputs[0], "Sub") if r is not None else None
    if mean is None or mean.inputs[0] != x or k is None or v is None or _num(g, k) > 1e-6 or len(g.shape.get(x, [])) != 4:
        return None
    ax = _ints(g, mean, 1, "axes")
    m2, mm = P(v.inputs[0], "ReduceMean"), P(v.inputs[1], "Pow")
    sq = P(m2.inputs[0], "Pow") if m2 is not None else None
    if ax is None or sorted(i % 4 for i in ax) != [2, 3] or mm is None or sq is None or mm.inputs[0] != m or \
            sq.inputs[0] != x or _num(g, mm.inputs[1]) != 2 or _num(g, sq.inputs[1]) != 2 or g.shape[x][0] != 1:
        return None
    return x, 1e-8


def _normalize(B, x, s, y, G, eps, gamma, beta):
    """(x - mean) / sqrt(variance + eps) * gamma + beta, the statistics over a
    channel's pixels (or, with G, over the pixels of each of G groups)."""
    C = s[1]
    one = [1, C, 1, 1]
    group = None
    if G is not None:
        k = C // G
        group = np.zeros((C, C))
        for j in range(G):
            group[j * k:(j + 1) * k, j * k:(j + 1) * k] = 1.0 / k
        gamma, beta = np.repeat(gamma, k), np.repeat(beta, k)

    def mean(t, v):
        m = _pool_avg(B, t, s, [2, 3], v / float(s[2] * s[3]), None)
        return m if m is None or group is None else B.channels(m, group, one)
    m = mean(x, -1.0)
    cur = None if m is None else _expand(B, m, C, s[2], s[3])
    if cur is None:
        return None
    d = B.add("Add", [x, cur], s)
    v = mean(B.add("Mul", [d, d], s), 1.0)
    v = B.shift(B.add("Relu", [v], one), eps, one)
    k = B.scale(B.unary("Reciprocal", B.unary("Sqrt", v, one), one), gamma, one)
    t = B.add("Mul", [d, k], s)
    return B.shift(t, beta, s, y)


def apply(g, n, f):
    nodes, consts, shape = f
    for k, v in consts.items():
        g.consts[k], g.shape[k], g.dtype[k] = v, list(np.shape(v)), np.asarray(v).dtype
    for k, v in shape.items():
        g.shape[k] = v
        g.dtype[k] = F32
    i = g.nodes.index(n)
    g.nodes[i:i + 1] = nodes


# Forms that are right and, measured over maps of 40 to 160 pixels a side
# (RK3588S), take longer than the CPU's operator: left to the CPU unless
# RNPU_LEGAL=all asks for everything that can run on the NPU.
_SLOWER = {"Round", "Sign", "ThresholdedRelu", "InstanceNormalization", "Expand", "CumSum", "ReduceMin", "ReduceL1",
           "Hardmax", "LSTM", "GRU", "GatherElements"}


def slower(g, n):
    """Whether the form of node n is one of those."""
    if n.op in _SLOWER:
        return True
    s = g.shape.get(n.inputs[0], []) if n.inputs else []
    ax = (_ints(g, n, 1, "axes") or []) if n.op.startswith("Reduce") else []  # (input 1 is axes only there)
    if n.op in ("Max", "Min"):  # (with a constant: x + relu(c - x))
        return any(i in g.consts for i in n.inputs)
    if n.op in ("Softmax", "LogSoftmax", "Concat", "Split"):
        return n.attr("axis", -1 if n.op in ("Softmax", "LogSoftmax") else 0) % 4 in (2, 3)
    if n.op == "ReduceMax":
        return sorted(a % 4 for a in ax) != [2, 3]
    if n.op == "ReduceL2":
        return sorted(a % 4 for a in ax) == [1]
    if n.op == "Cast":  # (a comparison and its cast)
        return True
    if n.op == "Reshape":  # (GroupNorm: no longer faster from 80 pixels a side on)
        return _group_norm(g, n) is not None
    if n.op == "Div":
        return _mvn(g, n) is not None
    if n.op == "Resize":  # (linear, by 4 and 8)
        so = g.shape.get(n.outputs[0], [])
        return n.attr("mode", "nearest") == "linear" and len(s) == len(so) == 4 and s[2] and so[2] // s[2] > 2
    return False


def _copy(g):
    h = copy.copy(g)
    h.nodes = [Node(n.op, n.inputs, n.outputs, n.attrs, n.name, n.domain) for n in g.nodes]
    h.consts, h.shape, h.dtype = dict(g.consts), {k: list(v) for k, v in g.shape.items()}, dict(g.dtype)
    h.inputs, h.outputs, h.psa, h.origin = list(g.inputs), list(g.outputs), set(g.psa), dict(g.origin)
    return h


def legalize(g, plan, rounds=4, log=None, mode=None):
    """g with what can be on the NPU written so. plan(graph) returns (the
    planned graph, its Plan) and leaves its argument alone. A replacement
    stays only if the planner takes all of it and loses nothing it had (a
    node may be part of a pattern recognised later, a LayerNorm spelled out)."""
    mode = mode or os.environ.get("RNPU_LEGAL", "1")  # 0: none, all: the slower ones too
    if mode == "0":
        return g

    def made_by(h, P):
        return {o for n in h.nodes if id(n) in P.member_of for o in n.outputs}

    def attempt(todo):
        """(graph, the planner's outputs, replacements it did not take whole)"""
        t = _copy(g)
        for n in list(t.nodes):
            if key(n) in todo:
                f = forms(t, n)
                if f is not None:
                    apply(t, n, f)
        t.prune()
        t.toposort()
        h, P = plan(t)
        made = made_by(h, P)
        # (a layout's Reshape on the CPU is no work: a recurrent network's
        # input and output put into shape)
        # (and a join a rewrite marks as its layout: _deconv1d's phases)
        gone = {n.attr("rnpu_from") for n in h.nodes if n.attr("rnpu_from") is not None and id(n) not in P.member_of
                and n.op not in LAYOUT and not n.attr("rnpu_layout")}
        return t, made, gone

    refused = set()
    for _ in range(rounds):
        h, P = plan(g)
        made = made_by(h, P)
        present = {o for n in h.nodes for o in n.outputs}
        todo = []
        for n in g.nodes:
            if not key(n) or key(n) in refused or key(n) in made or key(n) not in present:
                continue
            # (heavy enough to be worth an input brought over: a recurrent
            # network, a transposed convolution, Kokoro's upsamplers after
            # their LeakyReLU)
            heavy = n.op in ("LSTM", "GRU", "ConvTranspose")
            if not any(i in made for i in n.inputs) and n.op not in ("Reshape", "Cast", "Where", "Div") and not heavy:
                continue
            if mode != "all" and slower(g, n):
                continue
            f = forms(g, n)
            if f is not None and (any(i in made for m in f[0] for i in m.inputs) or heavy):
                todo.append(key(n))
        # What the planner has no unit for whole is dropped, until every
        # replacement is whole.
        while todo:
            t, after, gone = attempt(todo)
            if gone.isdisjoint(todo):  # (all whole, or only what an earlier round wrote is not: below)
                break
            refused |= gone
            todo = [y for y in todo if y not in gone]
        if not todo:
            return g
        # ... and none may take from the NPU what was on it: where the
        # whole set does, the ones that do it, one at a time.
        if gone or made & {o for n in t.nodes for o in n.outputs} - after:
            kept, base = [], made
            for y in todo:
                t1, after1, gone1 = attempt(kept + [y])
                if gone1 or (base & {o for n in t1.nodes for o in n.outputs}) - after1:
                    refused.add(y)
                else:
                    kept.append(y)
            todo = kept
            if not todo:
                return g
            t, after, gone = attempt(todo)
        if log:
            log(f"{len(todo)} operators written with the NPU's")
        g = t
    return g
