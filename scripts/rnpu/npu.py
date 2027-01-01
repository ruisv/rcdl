# SPDX-License-Identifier: Apache-2.0
"""What runs on the NPU, int8: convolutions (with ReLU, sigmoid or SiLU, and
a residual addition, fused), max pools, global average pools, additions,
nearest x2 upsampling, and concatenation / splitting along channels in
multiples of 16 (no copy: the tensors are channel slices of one buffer).
Everything else stays on the CPU in float32, the tensors converted where
the two meet.

plan() decides; the emission is interleaved with the CPU nodes, in the
graph's order, by __main__.emit().

NPU tensors are NCHW with N = 1 (a [1, C] tensor is C x 1 x 1), stored as
[C/16][H][W][16] int8 with a per-tensor scale and zero point.
"""
import collections
import math
import os

import numpy as np

from .calib import qparams
from .ir import _per_channel as ir_per_channel, along
from .ir import die

ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_SILU = 0, 1, 2, 3
ACT_HARDSWISH, ACT_HARDSIGMOID, ACT_LEAKY, ACT_GELU, ACT_TANH, ACT_MISH, ACT_ELU, ACT_CLIP, ACT_EXP = \
    4, 5, 6, 7, 8, 9, 10, 11, 12
# The deconvolution mode's strides: at any other it inserts no zeros, as if
# at 1 (3, 5, 6 and 7 measured: another result, no error).
_DECONV_STRIDES = (2, 4, 8)
ACT_TABLE = 13  # any function, by its values at the table's points

# Elementwise operators a table chain may hold (table_chain): unary ones, and
# binary ones whose other operand is the chain's own or one constant number.
_TABLE_UNARY = {
    "Abs": np.abs, "Neg": np.negative, "Relu": lambda v: np.maximum(v, 0.0), "Exp": np.exp, "Sin": np.sin,
    "Cos": np.cos, "Tanh": np.tanh, "Sigmoid": lambda v: 1.0 / (1.0 + np.exp(-v)),
    "Softplus": lambda v: np.logaddexp(0.0, v), "Sqrt": np.sqrt, "Reciprocal": lambda v: 1.0 / v, "Log": np.log,
}
# With attributes of their own, or not among a chain's: each a table by itself.
_TABLE_ALONE = {
    "Erf": lambda v, n: np.array([math.erf(t) for t in np.ravel(v)]).reshape(np.shape(v)),
    "Softsign": lambda v, n: v / (1.0 + np.abs(v)), "Atan": lambda v, n: np.arctan(v),
    "Asinh": lambda v, n: np.arcsinh(v), "Sinh": lambda v, n: np.sinh(v), "Cosh": lambda v, n: np.cosh(v),
    "Selu": lambda v, n: n.attr("gamma", 1.0507009873554805) *
    np.where(v > 0, v, n.attr("alpha", 1.6732632423543772) * np.expm1(np.minimum(v, 0.0))),
    "Celu": lambda v, n: np.maximum(v, 0.0) + n.attr("alpha", 1.0) * np.expm1(np.minimum(v, 0.0) / n.attr("alpha", 1.0)),
}
_TABLE_SINGLE = set(_TABLE_ALONE) | (set(_TABLE_UNARY) - {"Relu"}) | {"Pow", "Clip"}
_TABLE_BINARY = {"Add": np.add, "Sub": np.subtract, "Mul": np.multiply, "Div": np.divide, "Pow": np.power,
                 "Max": np.maximum, "Min": np.minimum}


def gate_values(act, a=0.0):
    """x f(x) = x g(x) with g bounded by [0, 1] (GELU, SiLU, Mish, HardSwish):
    g at the table's points -8 + k / 64 (flat past them), or None."""
    u = -8.0 + np.arange(1025) / 64.0
    if act == ACT_GELU:
        if a == 1.0:  # the tanh form
            v = 0.5 * (1.0 + np.tanh(0.7978845608028654 * (u + 0.044715 * u ** 3)))
        else:
            import math
            v = np.array([0.5 * (1.0 + math.erf(t / math.sqrt(2.0))) for t in u])
    elif act == ACT_SILU:
        v = 1.0 / (1.0 + np.exp(-u))
    elif act == ACT_MISH:
        v = np.tanh(np.logaddexp(0.0, u))
    elif act == ACT_HARDSWISH:
        v = np.clip(u / 6.0 + 0.5, 0.0, 1.0)
    else:
        return None
    return [float(t) for t in v]


def table_eval(g, nodes, t, y, v):
    """The chain `nodes` (in order) from tensor t to y, run on the values v."""
    env = {t: np.asarray(v, np.float64)}

    def val(i):
        return env[i] if i in env else float(np.asarray(g.consts[i]).reshape(-1)[0])
    with np.errstate(all="ignore"):
        for n in nodes:
            if n.op in _TABLE_ALONE:
                env[n.outputs[0]] = _TABLE_ALONE[n.op](val(n.inputs[0]), n)
            elif n.op in _TABLE_UNARY:
                env[n.outputs[0]] = _TABLE_UNARY[n.op](val(n.inputs[0]))
            elif n.op == "Clip":
                lo = float(np.asarray(g.consts[n.inputs[1]]).reshape(-1)[0]) if len(n.inputs) > 1 and n.inputs[1] \
                    else n.attr("min", -np.inf)
                hi = float(np.asarray(g.consts[n.inputs[2]]).reshape(-1)[0]) if len(n.inputs) > 2 and n.inputs[2] \
                    else n.attr("max", np.inf)
                env[n.outputs[0]] = np.clip(val(n.inputs[0]), lo, hi)
            else:
                env[n.outputs[0]] = _TABLE_BINARY[n.op](val(n.inputs[0]), val(n.inputs[1]))
    return np.broadcast_to(env[y], np.shape(v))


def table_values(g, nodes, t, y, amax):
    """A chain as a table activation: (1025 values at u = -8 + k / 64, the
    slopes below and past, kappa), the table's input u being t / kappa, a
    power of two that puts the sample's range of t (or the part where the
    function still changes) within [-8, 8]; or None (not finite)."""
    A = max(float(amax), 1e-3) * 1.25
    xs = np.linspace(-A, A, 8193)
    if len(nodes) == 1 and nodes[0].op in _TABLE_SINGLE:
        return _single_values(g, nodes, t, y, A, xs)
    f = table_eval(g, nodes, t, y, xs)
    if not np.all(np.isfinite(f)):
        return None
    moving = np.nonzero(np.abs(np.diff(f)) > 1e-9 * max(1.0, float(np.abs(f).max())))[0]
    R = max(abs(xs[moving[0]]), abs(xs[moving[-1] + 1])) if moving.size else 1.0
    kappa = 2.0 ** int(np.clip(np.ceil(np.log2(max(min(R, A), 1e-3) / 8.0)), -6, 10))
    u = -8.0 + np.arange(1025) / 64.0
    v = table_eval(g, nodes, t, y, u * kappa)
    if not np.all(np.isfinite(v)):
        return None
    lo = max(0.0, float(v[1] - v[0]) * 64.0)  # (per unit of u; the table takes no falling slope)
    hi = max(0.0, float(v[1024] - v[1023]) * 64.0)
    return [float(x) for x in v], lo, hi, kappa


def _single_values(g, nodes, t, y, A, xs):
    """table_values() of one function: defined from the least value t can
    take (Log, Sqrt, Reciprocal: below it the value there), and only where
    the table's straight pieces stay within 0.4% of the function."""
    from .legal import lower_bound
    lb = lower_bound(g, t)
    u = -8.0 + np.arange(1025) / 64.0
    best = None
    # (from a least value on, the table centred on what is left: twice the points)
    for lo_x, c in ((-A, 0.0),) if not np.isfinite(lb) or lb <= -A else \
            ((float(lb), 0.0), (float(lb), round(8.0 * (float(lb) + A) / 2.0) / 8.0)):
        R = max(abs(lo_x - c), abs(A - c))
        f = table_eval(g, nodes, t, y, np.linspace(lo_x, A, 8193))
        if not np.all(np.isfinite(f)):
            continue
        if lo_x == -A:
            moving = np.nonzero(np.abs(np.diff(f)) > 1e-9 * max(1.0, float(np.abs(f).max())))[0]
            R = min(R, max(abs(xs[moving[0]]), abs(xs[moving[-1] + 1]))) if moving.size else 1.0
        kappa = 2.0 ** int(np.clip(np.ceil(np.log2(max(R, 1e-3) / 8.0)), -6, 10))
        x = u * kappa + c
        # below the least value: the function where it goes on to the next
        # point of the table, then flat
        first = x[np.searchsorted(x, lo_x + 1e-12) - 1] if x[0] < lo_x else x[0]
        if not np.all(np.isfinite(table_eval(g, nodes, t, y, np.array([first, lo_x])))):
            first = lo_x
        v = table_eval(g, nodes, t, y, np.maximum(x, first))
        if not np.all(np.isfinite(v)):
            continue
        fine = np.linspace(max(lo_x, x[0]), min(A, x[-1]), 65537)
        err = np.abs(np.interp(fine, x, v) - table_eval(g, nodes, t, y, fine)).max() / max(float(np.abs(f).max()), 1e-6)
        if err <= 4e-3 and (best is None or err < 0.5 * best[0]):
            best = err, [float(q) for q in v], max(0.0, float(v[1] - v[0]) * 64.0), \
                max(0.0, float(v[1024] - v[1023]) * 64.0), kappa, c
    return None if best is None else best[1:]


def lut_act(g, n):
    """(code, alpha, beta) of a unary ONNX node the DPU's lookup table runs,
    or None."""
    op = n.op
    if op == "Relu":
        return ACT_RELU, 0.0, 0.0
    if op == "Sigmoid":
        return ACT_SIGMOID, 0.0, 0.0
    if op == "HardSwish":
        return ACT_HARDSWISH, 0.0, 0.0
    if op == "HardSigmoid":
        return ACT_HARDSIGMOID, float(n.attr("alpha", 0.2)), float(n.attr("beta", 0.5))
    if op == "LeakyRelu":
        return ACT_LEAKY, float(n.attr("alpha", 0.01)), 0.0
    if op == "Gelu":  # act_alpha 1: the tanh form
        return ACT_GELU, 1.0 if n.attr("approximate", "none") == "tanh" else 0.0, 0.0
    if op == "Tanh":
        return ACT_TANH, 0.0, 0.0
    if op == "Mish":
        return ACT_MISH, 0.0, 0.0
    if op == "Elu":
        return ACT_ELU, float(n.attr("alpha", 1.0)), 0.0
    if op == "Clip":
        lo, hi = n.attr("min", -np.inf), n.attr("max", np.inf)
        if len(n.inputs) > 1 and n.inputs[1]:
            if n.inputs[1] not in g.consts:
                return None
            lo = float(np.asarray(g.consts[n.inputs[1]]).reshape(-1)[0])
        if len(n.inputs) > 2 and n.inputs[2]:
            if n.inputs[2] not in g.consts:
                return None
            hi = float(np.asarray(g.consts[n.inputs[2]]).reshape(-1)[0])
        if lo == 0 and hi == np.inf:
            return ACT_RELU, 0.0, 0.0
        if -8 <= lo < hi <= 8:
            return ACT_CLIP, float(lo), float(hi)
    return None


def chw(shape):
    """The NPU (C, H, W) of an ONNX shape, or None. A 3-D [1, C, L] (1-D
    convolutions) is a row of L pixels."""
    if len(shape) == 4 and shape[0] == 1:
        return shape[1], shape[2], shape[3]
    if len(shape) == 3 and shape[0] == 1:
        return shape[1], 1, shape[2]
    if len(shape) == 2 and shape[0] == 1:
        return shape[1], 1, 1
    return None


def tokens_hw(M):
    """H x W = M pixels for M tokens: one row, or (past the 2047 the 11-bit
    width and height registers hold) the widest divisor that fits; None
    where none does. The memory is the same either way ([C/atom][M][atom])."""
    M = int(M)
    if M <= 2047:
        return 1, M
    w = max(d for d in range(1, 2048) if M % d == 0)
    return (M // w, w) if M // w <= 2047 else None


def attn_hw(M):
    """An attention's scores: its M queries as one row of pixels (the
    softmax's maxima are one value per pixel of a row). Past 2047 the
    convolutions run the row in column bands and the DPU's width register
    holds 8191; None past that. The memory is a token tensor's either way."""
    M = int(M)
    return (1, M) if 2 <= M <= 8191 else None


def attn_bands(M):
    """M queries split into column bands, each a legal attn_hw row (width
    2..8191): [(start, width)] else None. The softmax runs per query, so the
    bands are independent and the split is exact; M <= 8191 stays the single
    band [(0, M)], which attn_hw would have used anyway. Bands are split as
    evenly as possible, so no band is ever narrower than 2."""
    M = int(M)
    if M < 2:
        return None
    nb = -(-M // 8191)          # ceil(M / 8191)
    base, rem = M // nb, M % nb
    bands, start = [], 0
    for i in range(nb):
        w = base + (1 if i < rem else 0)
        bands.append((start, w))
        start += w
    return bands


def rows_chw(shape):
    """The NPU (C, H, W) of a tensor in the rows layout: [..., M, K] on the
    CPU (row-major, K innermost) is K channels of M pixels on the NPU. A
    channels-last image [1, H, W, C] keeps its H and W (the memory is the
    same: [C/atom][H*W][atom])."""
    if len(shape) == 4 and int(shape[0]) == 1 and 1 < int(shape[1]) <= 2047 and int(shape[2]) <= 2047:
        return int(shape[3]), int(shape[1]), int(shape[2])
    h, w = tokens_hw(np.prod(shape[:-1]))
    return int(shape[-1]), h, w


def tchw(P, t):
    """The NPU (C, H, W) of tensor t as the plan holds it."""
    if t in P.fold:
        return P.fold[t]
    return rows_chw(P.g.shape[t]) if t in P.rows else chw(P.g.shape[t])


class Op:
    """One NPU node: kind, the ONNX nodes it replaces, inputs, output.
    rows: whether it takes and makes its tensors as token rows (rows_chw)
    rather than as channels first (chw); an alias has rows_in too, as a free
    transpose reads one and gives the other. settle_layouts goes by it."""

    def __init__(self, kind, anchor, members, ins, out, **kw):
        self.rows = False
        self.kind, self.anchor, self.members, self.ins, self.out = kind, anchor, members, ins, out
        self.__dict__.update(kw)


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


class Views:
    """Tensors that are channel slices of another: root and channel offset.
    `alias` (Plan.alias): a tensor another one holds counts as that one."""

    def __init__(self, alias):
        self.parent, self.off, self.alias = {}, {}, alias

    def find(self, t):
        while t in self.alias:
            t = self.alias[t]
        self.parent.setdefault(t, t)
        self.off.setdefault(t, 0)
        if self.parent[t] == t:
            return t, 0
        root, o = self.find(self.parent[t])
        self.parent[t], self.off[t] = root, self.off[t] + o
        return root, self.off[t]

    def link(self, child, parent, off):
        rc, oc = self.find(child)
        rp, op = self.find(parent)
        if rc == rp:
            return oc == op + off
        delta = op + off - oc
        if delta >= 0:
            self.parent[rc], self.off[rc] = rp, delta
        else:
            self.parent[rp], self.off[rp] = rc, -delta
        return True


def align(v, a):
    return (v + a - 1) // a * a


def f16_eligible(op):
    """Whether an int8 convolution can be computed in fp16 between its int8
    input and output (--fp16-ops): a plain convolution or depthwise one,
    ReLU at most, nothing fused that the int8 path alone knows."""
    if op.kind != "conv" or getattr(op, "w", None) is None or getattr(op, "pix", False) or getattr(op, "add", None) or \
            getattr(op, "prelu", None) or getattr(op, "act", ACT_NONE) != ACT_NONE or getattr(op, "deconv", 0):
        return False
    return not any(getattr(op, k, None) for k in ("gap", "ones", "ident", "gn", "row_scale", "col_scale", "post_mul",
                                                  "post_add", "dyn_w", "regions"))


def mean_stages(C, H, W, fp16):
    """A map's mean as means of equal blocks, each axis its own factor of 2 to
    7 (kernel == stride), until the rest is a window of 16 x 16 or less that
    fits the buffer: ([(h, w, kh, kw)], h, w), no stages when there is no
    way. The mean of equal blocks' means is the mean (PP-OCRv6's 30 x 30,
    15 x 15 over 896 channels, 3 x 80)."""
    stages, h, w = [], H, W
    fits = lambda: h <= 16 and w <= 16 and fits_cbuf(C, w, h, w, 0, C, fp16, True)
    factor = lambda v: next((f for f in (4, 5, 6, 7, 3, 2) if v % f == 0), 1)
    while not fits():
        big = h > 16 or w > 16  # an axis over 16, or (all under) whichever divides
        kh = factor(h) if (h > 16 or not big) else 1
        kw = factor(w) if (w > 16 or not big) else 1
        if kh * kw == 1 or len(stages) > 5 or not fits_cbuf(C, w, kh, kw, kh, C, fp16, True, H=h):
            return [], H, W
        stages.append((h, w, kh, kw))
        h, w = h // kh, w // kw
    return stages, h, w


def fits_cbuf(C, W, kh, kw, sh, O, fp16, dw, H=None, ekh=None, ekw=None):
    """Whether the convolution buffer (12 banks of 32 KiB) can run a
    convolution at all: two groups of kernels streamed (one when they are
    all one group) beside the rows of one output row's window. Mirrors the
    runtime's tiling (src/npu/conv.cc) closely enough to keep the NPU from
    being given what it cannot take; the CPU runs the rest. ekh, ekw: the
    rows and columns a dilated kernel's taps span (default kh, kw)."""
    eb = 2 if fp16 else 1
    atom = 16 // eb
    wa = 16 if fp16 else 32
    cin = align(max(C, atom), atom) if not dw else align(C, 64 // eb)
    group = kh * kw * cin * eb * (1 if dw else min(O, wa))
    gbanks = -(-group // 32768)
    total_banks = -(-(group * max(1, -(-O // wa)) if not dw else group) // 32768)
    # Streamed: two groups of kernels, but no more than 11 banks (the
    # runtime's min(2 groups, max(1 group, 11))).
    wbanks = total_banks if total_banks < 12 else min(2 * gbanks, max(gbanks, 11))
    # A row wider than one buffer line (2048 64-byte entries) runs in column
    # bands (src/npu/conv.cc): what has to fit is one band's rows.
    ekh, ekw = ekh or kh, ekw or kw
    need_rows = ekh + sh if H is None else min(ekh + sh, H)  # (a task never takes more rows than there are)
    # Column bands (src/npu/conv.cc): as narrow as one output column, so what
    # has to fit is kw input columns of the task's rows.
    row = min(W, ekw) * -(-cin // atom) * 16
    return wbanks < 12 and (12 - wbanks) * 32768 >= need_rows * row


class Plan:
    def __init__(self, g, ranges, act_q, wq, pixel_input, fp16=False):
        self.fp16 = fp16          # the NPU's float path: fp16 tensors, no quantization
        self.g = g
        self.ranges = ranges      # {tensor: (lo, hi)} from calibration
        self.act_q = act_q        # {tensor: (scale, zp)} from QDQ (wins)
        self.wq = wq              # {weight const: (int8, scales, zps)} from QDQ
        self.pixel_input = pixel_input  # the normalised image tensor, if the NPU may read its pixels
        self.ops = []
        self.by_anchor = {}
        self.member_of = {}
        self.quant = {}
        self.alias = {}           # an NPU reshape's output -> its input
        self.views = Views(self.alias)
        self.rows = set()         # tensors in the rows layout (linear layers on token sequences)
        self.relaid = {}          # a tensor's copy in the other layout -> the tensor (settle_layouts)
        self.f16s = {}            # fp16 tensors that hold values / scale (a lookup table's integers)
        self.f16t = set()
        self.pc_out = {}  # a convolution output only the CPU reads: (scales, zero points) per channel
        self.post = {}            # int8 tensors a converter's post_add ends: the addend, in real units
        self.fold = {}            # (C, H, W) of a channel tensor a token tensor aliases (pixels folded past 2047)         # fp16 tensors of an int8 plan (an fp16 LayerNorm's output the CPU takes)

    # -- quantization --------------------------------------------------------
    def q(self, t):
        if self.fp16:
            return float(self.f16s.get(self.resolve(t), 1.0)), 0
        t = self.resolve(t)
        if t in self.quant:
            return self.quant[t]
        if t in self.act_q:
            return self.act_q[t]
        if t in self.ranges:
            return qparams(*self.ranges[t])
        die(f"{t}: no calibration range")

    def has_q(self, t):
        if self.fp16:
            return True
        t = self.resolve(t)
        return t in self.quant or t in self.act_q or t in self.ranges

    def resolve(self, t):
        while t in self.alias:
            t = self.alias[t]
        return t


def _weights_q(plan, wname, w, bias=None, xs=None):
    """Per output channel uint8 (int8 + 128) weights and scales. With the
    bias and the input scale, a channel's scale is raised where the bias
    would not fit int32 at input scale x weight scale."""
    if wname in plan.wq:
        q, s, zp = plan.wq[wname]
        q = np.asarray(q)
        if q.dtype != np.int8:
            die(f"{wname}: QDQ weights must be int8")
        s = np.broadcast_to(np.asarray(s, np.float64).reshape(-1), (q.shape[0],)) if np.size(s) > 1 else \
            np.full(q.shape[0], float(np.asarray(s).reshape(-1)[0]))
        zp = np.broadcast_to(np.asarray(zp, np.int64).reshape(-1), (q.shape[0],)) if np.size(zp) > 1 else \
            np.full(q.shape[0], int(np.asarray(zp).reshape(-1)[0]))
        return (q.astype(np.int16) + 128).astype(np.uint8), s.astype(np.float64), (zp + 128).astype(np.int64)
    w = np.asarray(w, np.float64)
    o = w.shape[0]
    m = np.abs(w.reshape(o, -1)).max(axis=1)
    s = np.where(m > 0, m / 127.0, 1.0)
    # A channel whose weights are all multiples of half its largest (a
    # bilinear filter's 1/2 and 1) takes 126 steps for it: exact.
    for c in range(o):
        if m[c] > 0:
            r = w[c].reshape(-1) / m[c] * 126.0
            if np.all(np.abs(r - np.round(r)) < 1e-6) and not np.all(np.abs(r * 127.0 / 126.0 - np.round(r * 127.0 / 126.0)) < 1e-6):
                s[c] = m[c] / 126.0
    if bias is not None and xs:
        need = np.abs(np.asarray(bias, np.float64).reshape(-1)) / (xs * (2**31 - 1) * 0.5)
        s = np.maximum(s, need)
    # The DPU requantizes per channel with a 16-bit multiplier, the largest
    # channel's near 2^15: a channel scale under 1/1024 of the largest would
    # keep under 8 bits of it, or none (a channel of near-zero weights and a
    # real bias, common after folding BatchNormalization, came out 0); 1/1024
    # keeps 5 bits there and costs the channels that carry signal nothing
    # measurable (1/128 cost YOLO26n 0.012 of cosine).
    # Coarser steps for such small weights cost far less.
    s = np.maximum(s, s.max() / float(__import__("os").environ.get("RNPU_PC_SPREAD", "1024")))
    q = np.clip(np.round(w / s.reshape(-1, *([1] * (w.ndim - 1)))), -127, 127).astype(np.int16)
    return (q + 128).astype(np.uint8), s, np.full(o, 128, np.int64)


def _integers(g, n):
    return any(np.dtype(g.dtype.get(t, np.float32)).kind not in "fV" for t in (n.inputs[0], n.outputs[0]))


def _linear(g, n):
    """(activation, weights [N, K], bias or None) of a MatMul / Gemm whose
    second operand is constant, else None (also over integers: fp16 holds
    them to 2048)."""
    if _integers(g, n):
        return None
    if n.op == "MatMul" and len(n.inputs) == 2 and g.is_const(n.inputs[1]) and \
            np.ndim(g.consts[n.inputs[1]]) == 2:
        return n.inputs[0], np.asarray(g.consts[n.inputs[1]], np.float64).T, None
    if n.op == "Gemm" and g.is_const(n.inputs[1]) and n.attr("transA", 0) == 0 and n.attr("alpha", 1.0) == 1.0 and \
            n.attr("beta", 1.0) == 1.0 and (len(n.inputs) < 3 or not n.inputs[2] or g.is_const(n.inputs[2])):
        w = np.asarray(g.consts[n.inputs[1]], np.float64)
        w = w if n.attr("transB", 0) else w.T
        b = None
        if len(n.inputs) > 2 and n.inputs[2]:
            b = along(g, n.inputs[2], n.outputs[0], -1)
            if b is None:  # (it differs between the rows)
                return None
        return n.inputs[0], w, b
    return None


def _matmul_dyn(g, n):
    """A product of two activations, A [..., M, K] x B [..., K, N] with the
    same batch dimensions (attention's scores and values): one fp16 1x1
    convolution per batch element, B's slice its run-time weights. The
    geometry, else None."""
    if n.op != "MatMul" or len(n.inputs) != 2 or _integers(g, n) or any(g.is_const(i) for i in n.inputs):
        return None
    sa, sb = g.shape.get(n.inputs[0]), g.shape.get(n.inputs[1])
    if not sa or not sb or len(sa) < 2 or len(sa) != len(sb) or list(sa[:-2]) != list(sb[:-2]):
        return None
    M, K, N = int(sa[-2]), int(sa[-1]), int(sb[-1])
    batch = int(np.prod(sa[:-2])) if len(sa) > 2 else 1
    if int(sb[-2]) != K or M < 2 or K < 2 or N < 2 or batch > 64 or K > 8191 or N > 8191 or tokens_hw(M) is None:
        return None
    if not fits_cbuf(K, tokens_hw(M)[1], 1, 1, 1, N, True, False, H=tokens_hw(M)[0]):
        return None
    return dict(batch=batch, M=M, K=K, N=N)


def plan(g, ranges, act_q, wq, pixel_input=None, fp16=False, float_outputs=False, big=(), npu_attention=True,
         amax=None, int8_linear=False, pc_outputs=False, int8_gates=False, lut_once=False, npu_until=None,
         int8_se16=False, gate_step_max=None, ksplit_linear=0, apart=()):
    """Decides which ONNX nodes become NPU nodes. Returns the Plan. With
    fp16, the float path: the activations' tables hold multiples of a step
    (P.f16s), and a sum goes into its convolution at the end (fuse_sums).
    apart: by their output, concats whose inputs do not share a buffer, and
    additions no convolution takes in."""
    P = Plan(g, ranges, act_q, wq, pixel_input, fp16)
    atom = 8 if fp16 else 16  # channels per 16-byte atom
    # --float-outputs: the convolutions that make a graph output (through
    # reshapes / concats / activations only) stay on the CPU in float32, so
    # no output passes an int8 quantization (what a hybrid build keeps in
    # float: the heads that the decoders threshold).
    head = set()
    if float_outputs and not fp16:
        prod0 = g.producers()
        passthru = {"Concat", "Reshape", "Transpose", "Sigmoid", "Flatten", "Squeeze", "Unsqueeze", "Mul", "Add",
                    "Slice", "Split"}
        stack = list(g.outputs)
        seen = set()
        while stack:
            t = stack.pop()
            if t in seen or t not in prod0:
                continue
            seen.add(t)
            n = prod0[t]
            if n.op == "Conv":
                head.add(id(n))
            elif n.op in passthru:
                stack.extend(i for i in n.inputs if i and i not in g.consts)
    prod, cons = g.producers(), g.consumers()
    order = {id(n): i for i, n in enumerate(g.nodes)}
    outputs = set(g.outputs)

    def readers(t):
        return len(cons.get(t, [])) + (t in outputs)

    def is_act4(t, long_rows=False):
        # A [1, C, L] row is fp16's (1-D convolutions); in int8 a token
        # sequence would only gain requantizations. Widths and heights past
        # 2047 do not fit their 11-bit registers; with long_rows, a row of
        # any length (what becomes a convolution, which runs it in column
        # bands, or the DPU's sum of two, which bands it too: Kokoro's
        # generator, 61441 positions).
        if t not in g.shape or t in g.consts or t in P.rows or \
                np.issubdtype(np.dtype(g.dtype.get(t, np.float32)), np.integer):  # (indices are not maps)
            return False
        c = chw(g.shape[t])
        if c is None or not (fp16 or len(g.shape[t]) != 3):
            return False
        if long_rows and fp16 and len(g.shape[t]) == 3:
            return True
        return c[1] <= 2047 and c[2] <= 2047

    mm_nodes = set()  # products of two activations: their results are made on the CPU side

    def residual_add(n):
        """fp16: x + f(x) over token rows where only f(x) is made on the NPU
        and what reads the sum (a LayerNorm, the next block) already runs
        there: the CPU operand is converted once, and the stream stays on the
        NPU from then on."""
        if n.op != "Add" or any(t in g.consts for t in n.inputs):
            return False
        made = [npu_made(t) for t in n.inputs]
        if made.count(True) != 1 or n.inputs[made.index(True)] not in P.rows:
            return False
        return any(id(c) in taken for c in cons.get(n.outputs[0], []))

    def f16_binary(n):
        """fp16: a + b or a * b of two tensors the NPU makes (or a residual
        sum, residual_add): an "add" op, True when taken."""
        if not (fp16 and n.op in ("Add", "Mul") and len(n.inputs) == 2 and id(n) not in taken and
                all(t in g.shape for t in n.inputs) and n.outputs[0] in g.shape and
                g.shape[n.inputs[0]] == g.shape[n.inputs[1]] == g.shape[n.outputs[0]] and
                ((all(npu_made(t) for t in n.inputs) and
                  (all(is_act4(t, True) for t in n.inputs) or all(t in P.rows for t in n.inputs))) or
                 residual_add(n))):
            return False
        # fp16: a + b or a * b of two tensors the NPU makes (DPU alone);
        # between CPU tensors it would only add two conversions. A sum
        # needs both in one unit; a product's unit is theirs multiplied.
        # A transformer's residual stream joins on the NPU too (its CPU
        # operand converted once, residual_add).
        for t in n.inputs:
            if t in P.rows or residual_add(n):
                P.rows.add(t)
        sa, sb = P.q(n.inputs[0])[0], P.q(n.inputs[1])[0]
        if n.op == "Add" and sa != sb and not all(npu_made(t) and is_act4(t) and t not in P.rows and
                                                  len(g.shape[t]) == 4 for t in n.inputs):
            return False
        # (two units, maps: the finer operand converted to the coarser unit on
        # the NPU, emit; YOLOX's residual sums of a SiLU in a table's step and
        # one in real units had gone to the CPU with the concats after them)
        so = sa * sb if n.op == "Mul" else max(sa, sb)
        if so != 1.0 and peak(n.outputs[0]) / so > 30000.0:
            return False
        relu = False
        out = n.outputs[0]
        members = [n]
        r = single_reader(out, "Relu") if n.op == "Add" else None
        if r is not None and id(r) not in taken:
            members.append(r)
            out, relu = r.outputs[0], True
        take(Op("add", members[-1], members, list(n.inputs), out, relu=relu, mul=n.op == "Mul",
                rows=n.inputs[0] in P.rows))
        if so != 1.0:
            P.f16s[out] = so
        if n.inputs[0] in P.rows:  # token sequences: elementwise, the same layout out
            P.rows.update(m.outputs[0] for m in members)
        return True

    def input_made(t):
        """fp16: t a CPU tensor only this reads that is a map's pixels
        flattened, [1, C, H W] from a Reshape / Flatten of [1, C, H, W]
        (EdgeSAM's decoder makes its image embedding tokens): converted to the
        NPU as it is (the conversion happens either way), its transpose costs
        nothing. (A [1, T, C] token tensor transposed for a Conv1d is not
        one.)"""
        p = prod.get(t)
        if not fp16 or t in g.consts or t in outputs or len(cons.get(t, [])) != 1 or npu_made(t) or \
                p is None or p.op not in ("Reshape", "Flatten"):
            return False
        src, ts = g.shape.get(p.inputs[0], []), g.shape.get(t, [])
        return len(src) == 4 and len(ts) == 3 and src[0] == 1 and ts[0] == 1 and src[1] == ts[1] and \
            src[2] * src[3] == ts[2]

    def same_pads(n, hw, k, st, dil):
        """ONNX pads [t, l, b, r] of a SAME_UPPER / SAME_LOWER window over the
        spatial sizes hw: the output ceil(in / stride), the odd one of an
        even total at the end (SAME_UPPER) or the start."""
        lo, hi = [], []
        for i in range(2):
            out = -(-int(hw[i]) // int(st[i]))
            tot = max(0, (out - 1) * int(st[i]) + (int(k[i]) - 1) * int(dil[i]) + 1 - int(hw[i]))
            a = tot // 2 if n.attr("auto_pad") == "SAME_UPPER" else tot - tot // 2
            lo.append(a)
            hi.append(tot - a)
        return [lo[0], lo[1], hi[0], hi[1]]

    def reduce_hw(n):
        """A ReduceMean over a map's two spatial axes, keeping them."""
        r = len(g.shape.get(n.inputs[0], []))
        axes = n.attr("axes", None)
        if axes is None and len(n.inputs) > 1 and n.inputs[1] in g.consts:
            axes = [int(v) for v in np.asarray(g.consts[n.inputs[1]]).reshape(-1)]
        return r == 4 and axes is not None and sorted(a % 4 for a in axes) == [2, 3] and n.attr("keepdims", 1) == 1

    def chan_mul(n):
        """fp16: x [1, C, H, W] times g [1, C, 1, 1], both made on the NPU (a
        squeeze-and-excitation's gate): one DPU task, BN multiplying by g read
        from memory. True when taken."""
        if n.op != "Mul" or len(n.inputs) != 2 or id(n) in taken or n.outputs[0] in outputs:
            return False
        for x, gt in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
            xs, gs = g.shape.get(x), g.shape.get(gt)
            if xs and gs and len(xs) == 4 and xs[0] == 1 and list(gs) == [1, xs[1], 1, 1] and npu_made(x) and \
                    npu_made(gt) and is_act4(x) and x not in P.rows and g.shape.get(n.outputs[0]) == xs and \
                    not P.views.find(P.resolve(gt))[1] and P.views.find(P.resolve(gt))[0] == P.resolve(gt) and \
                    (fp16 or (P.has_q(x) and P.has_q(gt) and P.has_q(n.outputs[0]))):
                take(Op("chmul", n, [n], [x, gt], n.outputs[0]))
                if fp16 and P.q(x)[0] != 1.0:
                    P.f16s[n.outputs[0]] = P.q(x)[0]
                return True
        return False

    def peak(t):
        """The largest |value| of t on the sample. A tensor the sample did not
        show has no bound (no table, no unit, is chosen for it)."""
        return float(amax.get(t, np.inf)) if amax and t else 8.0

    def npu_made(t):
        """Whether the NPU makes t (an NPU op's output, not a product of two
        activations, whose result is gathered on the CPU)."""
        return t in prod and id(prod[t]) in taken and id(prod[t]) not in mm_nodes

    taken = set()
    gn_maps = set()  # tensors a planned group normalisation reads as channels of positions
    # npu_until: the nodes after the one that makes this tensor (graph order)
    # stay on the CPU: a model whose head is a few large convolutions and
    # whose rest is many small operators the NPU would cut into segments
    # (a streaming keyword spotter: 94 segments, slower than the CPU alone).
    if npu_until:
        at = [i for i, n in enumerate(g.nodes) if npu_until in n.outputs]
        if not at:
            die(f"--npu-until {npu_until}: no node makes it")
        taken.update(id(n) for n in g.nodes[at[0] + 1:])

    table_cache = {}

    def table_chain(t):
        """fp16: the elementwise operators only t (and constant numbers)
        feed, two at least, ending in the one tensor read past them, t read
        by them alone (Matcha's sin^2 of a SnakeBeta activation, exported as
        Abs, Clip, Sub and a polynomial): (nodes in order, output) or None."""
        if not fp16 or t in outputs:
            return None
        if t in table_cache:
            return table_cache[t]
        ts = g.shape.get(t)
        vals, nodes, ids = {t}, [], set()

        def ok(c):
            if id(c) in taken or id(c) in ids or g.shape.get(c.outputs[0]) != ts or len(c.outputs) != 1:
                return False
            if c.op in _TABLE_ALONE:  # (one by itself)
                return c.inputs[0] == t and not nodes and len(cons.get(t, [])) == 1
            if nodes and nodes[0].op in _TABLE_ALONE:
                return False
            if c.op in _TABLE_UNARY:
                return len(c.inputs) == 1 and c.inputs[0] in vals
            if c.op == "Clip":
                return c.inputs[0] in vals and all(not i or _cval(g, i) is not None for i in c.inputs[1:])
            if c.op in _TABLE_BINARY and len(c.inputs) == 2:
                return any(i in vals for i in c.inputs) and all(i in vals or _cval(g, i) is not None for i in c.inputs) \
                    and (c.op != "Pow" or _cval(g, c.inputs[1]) is not None)
            return False
        grown = True
        while grown:
            grown = False
            for v in list(vals):
                for c in cons.get(v, []):
                    if ok(c):
                        nodes.append(c)
                        ids.add(id(c))
                        vals.add(c.outputs[0])
                        grown = True
        res = None
        if (len(nodes) >= 2 or (len(nodes) == 1 and nodes[0].op in _TABLE_SINGLE)) and \
                all(id(c) in ids for c in cons.get(t, [])):
            esc = [v for v in vals if v != t and (v in outputs or any(id(c) not in ids for c in cons.get(v, [])))]
            if len(esc) == 1:
                order = {id(n): k for k, n in enumerate(g.nodes)}
                nodes.sort(key=lambda m: order[id(m)])
                # (every node feeds the output: none left over)
                need, keep = {esc[0]}, []
                for m in reversed(nodes):
                    if m.outputs[0] in need:
                        keep.append(m)
                        need.update(i for i in m.inputs if i in vals)
                if len(keep) == len(nodes):
                    res = (nodes, esc[0])
        table_cache[t] = res
        return res

    def fuse_table(members, out, conv):
        """The table chain after `out` into `conv`'s activation: (out, act
        fields) or None."""
        ch = table_chain(out)
        if ch is None or not np.isfinite(peak(out)) or lut_step(ACT_TABLE, ch[1]) is None:  # (values past what a table's integers reach)
            return None
        tv = table_values(g, ch[0], out, ch[1], peak(out))
        if tv is None:
            return None
        values, lo, hi, kappa = tv[:4]
        members += ch[0]
        conv["w"] = np.asarray(conv["w"], np.float64) / kappa
        if len(tv) > 4 and tv[4]:
            nb = np.shape(conv["w"])[0]
            conv["b"] = (np.zeros(nb) if conv.get("b") is None else np.asarray(conv["b"], np.float64)) - tv[4]
        if conv.get("b") is not None:
            conv["b"] = np.asarray(conv["b"], np.float64) / kappa
        conv["table"] = values
        return ch[1], lo, hi

    def fused_conv(n, members, out, conv, x=None):
        """The conv op for `conv`, with the activation that alone reads its
        output fused: Relu, Mul(x, Sigmoid(x)) = SiLU, any lookup-table one,
        a chain of elementwise operators as a table of their values."""
        act, relu, act_a, act_b = ACT_NONE, False, 0.0, 0.0
        cs = cons.get(out, [])
        # int8: a Mul by a positive factor per output row or column (a
        # bilinear Resize's edges: ir.bilinear_convs) in the BS stage's
        # multipliers, per region (Conv2dDesc::row_scale / col_scale)
        if not fp16 and out not in outputs and len(cs) == 1 and cs[0].op == "Mul" and id(cs[0]) not in taken and \
                conv.get("add") is None and not conv.get("pix") and not conv.get("deconv") and \
                not conv.get("row_scale") and not conv.get("col_scale") and len(g.shape.get(out, [])) == 4:
            other = [i for i in cs[0].inputs if i != out]
            f = np.asarray(g.consts[other[0]], np.float64) if len(other) == 1 and g.is_const(other[0]) else None
            OH_, OW_ = g.shape[out][2:]
            if f is not None and f.size and np.all(f > 0) and np.all(np.isfinite(f)) and \
                    g.shape.get(cs[0].outputs[0]) == g.shape.get(out):
                if f.shape in ((1, 1, OH_, 1), (OH_, 1)):
                    conv["row_scale"] = [float(v) for v in f.reshape(-1)]
                elif f.shape in ((1, 1, 1, OW_), (OW_,), (1, OW_)):
                    conv["col_scale"] = [float(v) for v in f.reshape(-1)]
                if conv.get("row_scale") or conv.get("col_scale"):
                    members.append(cs[0])
                    out = cs[0].outputs[0]
                    cs = cons.get(out, [])
        if (conv.get("row_scale") or conv.get("col_scale")) and not (len(cs) == 1 and (act_ok(cs[0]) or [0])[0] == ACT_RELU):
            cs = []  # (beside these factors the runtime takes ReLU only)
        prelu = None
        # (a PReLU per channel: fp16, and int8 in the BN stage without an
        # addend, its slopes as int16 round(slope 2^14), so in [-2, 2); one
        # outside [0, 1) has the BS stage scale the value before it up to
        # 2^L units per output step, L >= 15, which its range bounds)
        def prelu8_ok(v, pre, post):
            if all(0.0 <= float(t) < 1.0 for t in v):
                return True
            if not all(-2.0 <= float(t) < 2.0 for t in v) or not P.has_q(pre):
                return False
            return prelu_absmax(pre) / P.q(post)[0] <= 16384.0
        # (on the image too, but for a strided one the emitter may turn
        # into a space-to-depth copy and a convolution after it)
        if (fp16 or (conv.get("add") is None and not conv.get("dw") and
                     not (conv.get("pix") and max(conv["sh"], conv["sw"]) > 1) and
                     P.has_q(cs[0].outputs[0] if len(cs) == 1 else out))) and \
                out not in outputs and len(cs) == 1 and id(cs[0]) not in taken and cs[0].op == "PRelu" and \
                cs[0].inputs[0] == out and (v := ir_per_channel(g, cs[0].inputs[1], out)) is not None and \
                (fp16 or prelu8_ok(v, out, cs[0].outputs[0])):
            members.append(cs[0])
            if not fp16 and not all(0.0 <= float(t) < 1.0 for t in v):
                conv["prelu_in"] = prelu_absmax(out)
            out = cs[0].outputs[0]
            prelu = [float(t) for t in v]
        elif out not in outputs and len(cs) == 1 and id(cs[0]) not in taken and (la := act_ok(cs[0])) is not None \
                and is_act4(cs[0].outputs[0]) and \
                (not fp16 or la[0] in (ACT_RELU, ACT_LEAKY) or lut_step(la[0], cs[0].outputs[0]) is not None):
            members.append(cs[0])
            out = cs[0].outputs[0]
            if la[0] == ACT_RELU:
                relu = True
            else:
                act, act_a, act_b = la
        elif out not in outputs and len(cs) == 2 and \
                (not fp16 or lut_step(ACT_SILU, next((c.outputs[0] for c in cs if c.op == "Mul"), "")) is not None):
            sig = next((c for c in cs if c.op == "Sigmoid"), None)
            mul = next((c for c in cs if c.op == "Mul"), None)
            if sig is not None and mul is not None and sig.outputs[0] in mul.inputs and out in mul.inputs and \
                    readers(sig.outputs[0]) == 1 and id(sig) not in taken and id(mul) not in taken:
                members += [sig, mul]
                out, act = mul.outputs[0], ACT_SILU
        # int8: w x + b after a hard swish (PP-LCNetV3's learnable affine
        # blocks) in its output converter: one quantization, not two.
        if not fp16 and act == ACT_HARDSWISH and out not in outputs and os.environ.get("RNPU_POST_AFFINE", "1") != "0":
            def scalar_of(n_, t):
                o = [i for i in n_.inputs if i != t]
                return float(np.asarray(g.consts[o[0]]).reshape(-1)[0]) if len(o) == 1 and o[0] in g.consts and \
                    np.size(g.consts[o[0]]) == 1 else None
            c1 = cons.get(out, [])
            if len(c1) == 1 and c1[0].op == "Mul" and id(c1[0]) not in taken and c1[0].outputs[0] not in outputs and \
                    (pm := scalar_of(c1[0], out)) is not None and pm > 0:
                mo_ = c1[0].outputs[0]
                c2 = cons.get(mo_, [])
                if len(c2) == 1 and c2[0].op == "Add" and id(c2[0]) not in taken and \
                        (pa := scalar_of(c2[0], mo_)) is not None and P.has_q(c2[0].outputs[0]) and \
                        c2[0].outputs[0] not in outputs and \
                        all(c.op == "Conv" for c in cons.get(c2[0].outputs[0], [])):
                    members += [c1[0], c2[0]]
                    out = c2[0].outputs[0]
                    conv["post_mul"], conv["post_add"] = pm, pa
                    P.post[out] = pa  # (its rounding, taken out of the readers' biases: conv_attrs)
        if act == ACT_NONE and not relu and prelu is None and fp16:
            ft = fuse_table(members, out, conv)
            if ft is not None:
                out, act_a, act_b = ft
                act = ACT_TABLE
        # lut_once (fp16): a hard sigmoid of a small output (a squeeze-and-
        # excitation's gate) in no table: alpha and beta in the weights and
        # bias, then the EW stage's minimum with ones and its ReLU, clip(x,
        # 0, 1) exactly; and every hard swish with one step (hs_amax). The
        # table is then loaded once, not before every gate (PP-OCR's
        # direction classifier: 125 -> 103 tasks, 4.8% faster). Not the
        # default: elsewhere the coarser steps cost up to 2e-4 of cosine.
        add, add_min = None, False
        if fp16 and act == ACT_HARDSIGMOID and conv.get("w") is not None and len(g.shape.get(out, [])) == 4 and \
                int(np.prod(g.shape[out])) <= 65536 and not any(conv.get(k) for k in ("gap", "ones", "ident", "deconv",
                                                                                         "pix", "row_scale", "col_scale")) \
                and lut_once:
            OC = int(np.asarray(conv["w"]).shape[0])
            conv["w"] = np.asarray(conv["w"], np.float32) * np.float32(act_a)
            b0 = np.zeros(OC, np.float32) if conv.get("b") is None else np.asarray(conv["b"], np.float32).reshape(-1)
            conv["b"] = b0 * np.float32(act_a) + np.float32(act_b)
            conv["wname"] = None
            add, add_min = out + ":one", True
            g.consts[add] = np.ones(g.shape[out], np.float32)
            g.shape[add] = list(g.shape[out])
            act, relu, act_a, act_b = ACT_NONE, True, 0.0, 0.0
        conv["act_a"], conv["act_b"] = act_a, act_b
        step = lut_step(act, out)
        if step is not None:
            P.f16s[out] = step
        elif fp16 and act not in (ACT_NONE, ACT_RELU, ACT_LEAKY):
            die(f"{members[-1].name}: a table without a step for {out}: a fault of the compiler")
        return Op("conv", members[-1], members, [x or n.inputs[0]], out, act=act, relu=relu, add=add, prelu=prelu,
                  lut_step=step, add_min=add_min, **conv)

    def prelu_absmax(t):
        """The largest |value| of int8 tensor t: its calibrated range."""
        s, zp = P.q(t)
        return float(s) * max(int(zp), 255 - int(zp))

    def act_ok(n):
        """lut_act(), limited to what the precision runs."""
        return lut_act(g, n)

    # With lut_once, the largest hard swish output of the sample: their
    # common step's (a table per step, and a load before every layer whose
    # table differs).
    lut_once = fp16 and (lut_once or bool(os.environ.get("RNPU_LUT_ONCE")))
    hs_amax = max([float((amax or {}).get(n.outputs[0], 0.0)) for n in g.nodes if n.op == "HardSwish"] or [0.0]) \
        if lut_once else 0.0

    def folds_step(t):
        """Some reader of t (past layout operators) takes its step into fp16
        weights: a convolution's, or a product's in a convolution's EW
        stage. A step of 2^-15 there puts weights of 0.1 among fp16's
        subnormals: 2^-10 of error per weight in real units, 0.005 over 128
        channels; 2^-12 keeps that and the table's own rounding near 1e-4."""
        lay = ("Reshape", "Transpose", "Squeeze", "Unsqueeze", "Flatten", "Identity", "Concat", "Split", "Slice")
        todo, seen = [t], set()
        while todo:
            u = todo.pop()
            if u in seen:
                continue
            seen.add(u)
            for c in cons.get(u, []):
                if c.op in ("Conv", "ConvTranspose", "Gemm", "MatMul", "Mul"):
                    return True
                if c.op in lay:
                    todo.extend(o for o in c.outputs if o)
        return False

    def lut_step(act, out):
        """fp16 through the lookup table: the output's step (its tensor's
        scale), a power of two from the function's own (2^-12; 2^-15 for
        those bounded by 1 unless a reader takes it into weights:
        folds_step), coarser where the sample took the output past
        15000 steps (fp16 ends at 65504; a sum of two still fits); None past
        2^-4."""
        if not fp16 or act in (ACT_NONE, ACT_RELU, ACT_LEAKY):
            return None
        step = 2.0 ** -15 if act in (ACT_SIGMOID, ACT_TANH, ACT_HARDSIGMOID, ACT_TABLE) else 2.0 ** -12
        if step < 2.0 ** -12 and folds_step(out):
            step = 2.0 ** -12
        m = peak(out)
        if act == ACT_HARDSWISH and hs_amax:
            m = max(m, hs_amax)  # (one step for every hard swish: one table, loaded once)
        if not np.isfinite(m):
            return None
        while m / step > 15000.0:  # room for a sum of two such outputs as well
            step *= 2.0
        if gate_step_max and step > gate_step_max and gate_values(act) is not None:
            # (the table's integers are its output truncated: past this step
            # that is a bias, x g(x) with g in steps of 2^-13 is not)
            return None
        return step if step <= 2.0 ** -4 else None

    def take(op):
        P.ops.append(op)
        if op.kind == "alias":  # (at once: the passes after it ask for its unit and quantization, its input's)
            P.alias[op.out] = op.ins[0]
        for n in op.members:
            taken.add(id(n))

    def single_reader(t, op_type):
        c = cons.get(t, [])
        return c[0] if len(c) == 1 and c[0].op == op_type and t not in outputs else None

    # 1. Convolutions (and Gemm / MatMul of a [1, K] vector), with their
    #    activation fused.
    for n in g.nodes:
        if id(n) in taken:
            continue
        conv = None
        if id(n) in head:
            continue
        # fp16: values the sample run took past half of fp16's range stay on
        # the CPU in float32 (PP-OCRv4's recognizer reaches -95272 in its neck).
        if big and any(t in big for t in list(n.inputs) + list(n.outputs) if t):
            continue
        if n.op == "Conv" and len(g.shape[n.inputs[0]]) in (3, 4) and chw(g.shape[n.inputs[0]]) and g.is_const(n.inputs[1]) and \
                (len(n.inputs) < 3 or not n.inputs[2] or g.is_const(n.inputs[2])):
            w = g.consts[n.inputs[1]]
            one_d = np.ndim(w) == 3  # Conv1d: a 1 x k kernel over a row
            if one_d:
                w = np.asarray(w)[:, :, None, :]
            O, I, kh, kw = w.shape
            C = g.shape[n.inputs[0]][1]
            grp = n.attr("group", 1)
            dw = grp == C and I == 1 and O == C and grp > 1
            dil = n.attr("dilations", [1] if one_d else [1, 1])
            st = n.attr("strides", [1] if one_d else [1, 1])
            pads = n.attr("pads", [0, 0] if one_d else [0, 0, 0, 0])
            if one_d:
                dil, st, pads = [1] + list(dil), [1] + list(st), [0, pads[0], 0, pads[1]]
            if n.attr("auto_pad", "NOTSET") in ("SAME_UPPER", "SAME_LOWER") and len(g.shape[n.inputs[0]]) == 4:
                pads = same_pads(n, g.shape[n.inputs[0]][2:], [kh, kw], st, dil)  # (PP-OCRv6's even 2 x 2)
            elif n.attr("auto_pad", "NOTSET") not in ("NOTSET", "VALID"):
                pads = None
            pix = n.inputs[0] == pixel_input and C == 3 and not dw
            if pix and pads is not None:
                # Image rows not whole 16-byte cells (deeplabv3's 513 RGB
                # pixels): the NPU's tasks start on rows A apart, and the
                # output rows (o s - pad) only reach such rows when
                # gcd(s, A) divides the top padding; else the CPU converts.
                A = 16 // int(np.gcd(int(chw(g.shape[n.inputs[0]])[2]) * 3, 16))
                if A > 1 and pads[0] % int(np.gcd(st[0], A)):
                    pix = False
            # A ViT's patch embedding on the image (kernel == stride, even,
            # past the NPU's 7: Depth-Anything's 14): space_to_depth's 2x2
            # copy, then kernel and stride halved over 4C channels.
            Hi, Wi = chw(g.shape[n.inputs[0]])[1:]
            patch = pix and not fp16 and kh == kw == st[0] == st[1] and 7 < kh <= 14 and kh % 2 == 0 and \
                pads is not None and not any(pads) and Hi % kh == 0 and Wi % kw == 0 and \
                fits_cbuf(4 * C, Wi // 2, kh // 2, kw // 2, st[0] // 2, O, False, False, H=Hi // 2)
            # fp16 dilated (atrous): the taps dil apart, CONV_CON3's fields (Kokoro's generator: 7 and 11
            # taps 3 and 5 apart along its 61441 positions)
            atrous = list(dil) != [1, 1] and fp16 and not pix and not patch and 1 <= min(dil) and max(dil) <= 31
            ekh, ekw = (kh - 1) * dil[0] + 1, (kw - 1) * dil[1] + 1
            ok = (grp == 1 or dw) and (list(dil) == [1, 1] or atrous) and 1 <= kh <= 16 and 1 <= kw <= 16 and \
                (patch or (max(st) <= 7 and fits_cbuf(C, Wi, kh, kw, st[0], O, fp16, dw, H=Hi, ekh=ekh, ekw=ekw))) and \
                pads is not None and max(pads) <= 15 and g.shape[n.inputs[0]][0] == 1
            # fp16, weights past the convolution buffer (RTMW's 7 x 7 over 512
            # channels): over slices of the input channels that fit, each
            # convolution adding the one before in its EW stage.
            if not ok and fp16 and grp == 1 and not pix and list(dil) == [1, 1] and 1 <= kh <= 16 and \
                    1 <= kw <= 16 and max(st) <= 7 and pads is not None and max(pads) <= 15 and \
                    g.shape[n.inputs[0]][0] == 1 and C >= 32 and n.outputs[0] not in outputs:
                # 16 kernels of a slice within three of the RK3576's 64 KiB
                # banks: past them it runs them as twice eight, each task a
                # pass over the input. The RK3588 is faster so as well (7 x 7
                # over 512 channels: slices of 96, not 128).
                ck = next((c for c in (256, 192, 128, 96, 64, 32, 16) if c < C and kh * kw * c * 16 * 2 <= 3 * 65536 and
                           fits_cbuf(c, Wi, kh, kw, st[0], O, True, False, H=Hi)), None)
                if ck is not None:
                    b = g.consts[n.inputs[2]] if len(n.inputs) > 2 and n.inputs[2] else None
                    parts = [(c0, min(C, c0 + ck)) for c0 in range(0, C, ck)]
                    take(Op("ksplit", n, [n], [n.inputs[0]], n.outputs[0], w=np.asarray(w), b=b, kh=kh, kw=kw,
                            sh=st[0], sw=st[1], pads=list(pads), parts=parts))
                    continue
            # (int8 one input channel: two, the second's weights zero, the
            # runtime's; not a squeeze-and-excitation's gate, whose sigmoid
            # in int8 steps the CPU's product would take: OSNet x0.25's lost
            # 0.0009 of cosine)
            gate = any(c.op in ("Sigmoid", "HardSigmoid") for c in cons.get(n.outputs[0], []))
            if ok and (C >= 2 or pix or fp16 or (not dw and not gate)):
                b = g.consts[n.inputs[2]] if len(n.inputs) > 2 and n.inputs[2] else None
                conv = dict(w=w, wname=n.inputs[1], b=b, kh=kh, kw=kw, sh=st[0], sw=st[1], pads=list(pads),
                            dw=dw, pix=pix, copy=bool(n.attr("rnpu_copy", 0)))
                if atrous:
                    conv["dil"] = [int(dil[0]), int(dil[1])]
        elif n.op == "ConvTranspose" and len(g.shape[n.inputs[0]]) == 3 and g.is_const(n.inputs[1]) and \
                (len(n.inputs) < 3 or not n.inputs[2] or g.is_const(n.inputs[2])) and g.shape[n.inputs[0]][0] == 1:
            # 1-D, along a row (Matcha's upsampler: kernel 4, stride 2,
            # padding 1): the deconvolution mode takes a kernel past the
            # stride and the ConvTranspose's padding as they are on one row.
            w = np.asarray(g.consts[n.inputs[1]])
            Ci, O, k = w.shape
            C, H, W = chw(g.shape[n.inputs[0]])
            st = list(n.attr("strides", [1]))
            pads = list(n.attr("pads", [0, 0]))
            atoms = -(-C // (8 if fp16 else 16))
            atoms += atoms % 4 == 3
            if n.attr("group", 1) == 1 and st[0] in _DECONV_STRIDES and st[0] <= k <= 16 and max(pads) < k and \
                    not any(n.attr("output_padding", [0])) and list(n.attr("dilations", [1])) == [1] and \
                    n.attr("auto_pad", "NOTSET") in ("NOTSET", "VALID") and not n.attr("output_shape", None) and \
                    (C >= 2 or fp16) and -(-W * atoms // 4) <= 2048 and fits_cbuf(C, W, 1, k, 1, O, fp16, False):
                b = g.consts[n.inputs[2]] if len(n.inputs) > 2 and n.inputs[2] else None
                wc = np.ascontiguousarray(w.reshape(Ci, O, 1, k).transpose(1, 0, 2, 3)[:, :, :, ::-1])
                conv = dict(w=wc, wname=None, b=b, kh=1, kw=k, sh=1, sw=1, pads=[0, int(pads[0]), 0, int(pads[1])],
                            dw=False, pix=False, deconv=int(st[0]), deconv_h=1)
        elif n.op == "ConvTranspose" and len(g.shape[n.inputs[0]]) == 4 and g.shape[n.inputs[0]][0] == 1 and g.is_const(n.inputs[1]) and \
                (len(n.inputs) < 3 or not n.inputs[2] or g.is_const(n.inputs[2])):
            # Kernel == stride, no padding: each input pixel becomes a k x k
            # block of the output (the NPU's DECONV mode). The weights are
            # the convolution's over the input with zeros inserted: in and
            # out swapped, the kernel turned by 180 degrees.
            w = np.asarray(g.consts[n.inputs[1]])
            Ci, O, kh, kw = w.shape
            C, H, W = chw(g.shape[n.inputs[0]])
            st = list(n.attr("strides", [1, 1]))
            atoms = -(-C // (8 if fp16 else 16))
            atoms += atoms % 4 == 3
            # (or along one axis, kernel == stride on it and 1 on the other:
            # a pixel shuffle's halves, pixel_shuffle)
            sq = kh == kw == st[0] == st[1] and kh in _DECONV_STRIDES
            row = kh == st[0] == 1 and kw == st[1] and kw in _DECONV_STRIDES
            col = kw == st[1] == 1 and kh == st[0] and kh in _DECONV_STRIDES
            if n.attr("group", 1) == 1 and (sq or row or col) and \
                    not any(n.attr("pads", [0, 0, 0, 0])) and not any(n.attr("output_padding", [0, 0])) and \
                    list(n.attr("dilations", [1, 1])) == [1, 1] and \
                    n.attr("auto_pad", "NOTSET") in ("NOTSET", "VALID") and not n.attr("output_shape", None) and \
                    (C >= 2 or fp16) and -(-W * atoms // 4) <= 2048 and fits_cbuf(C, W, kh, kw, 1, O, fp16, False):
                b = g.consts[n.inputs[2]] if len(n.inputs) > 2 and n.inputs[2] else None
                wc = np.ascontiguousarray(w.transpose(1, 0, 2, 3)[:, :, ::-1, ::-1])
                conv = dict(w=wc, wname=None, b=b, kh=kh, kw=kw, sh=1, sw=1, pads=[0, 0, 0, 0], dw=False, pix=False,
                            deconv=kw, **({"deconv_h": kh} if kh != kw else {}),
                            copy=bool(n.attr("rnpu_copy", 0)))
        elif n.op == "AveragePool" and is_act4(n.inputs[0]) and len(g.shape[n.inputs[0]]) == 4 and \
                g.shape[n.inputs[0]][0] == 1 and len(n.attr("kernel_shape", [])) == 2:
            # A depthwise convolution of weights 1 / (kh kw): exact when no
            # window reaches the padding, or the padding counts (zeros).
            # Excluded padding a window reaches (PP-LiteSeg's 3 x 3, stride
            # 2) divides those windows by fewer: in int8 the output rows and
            # columns take kh / (rows counted) and kw / (columns counted)
            # (Conv2dDesc::row_scale / col_scale, tasks split where they change).
            kh, kw = n.attr("kernel_shape")
            st = list(n.attr("strides", [1, 1]))
            pt, pl, pb, pr = list(n.attr("pads", [0, 0, 0, 0]))
            C, H, W = chw(g.shape[n.inputs[0]])
            OH, OW = g.shape[n.outputs[0]][2:]
            reach = pt > 0 or pl > 0 or (OH - 1) * st[0] - pt + kh > H or (OW - 1) * st[1] - pl + kw > W
            excl = reach and not n.attr("count_include_pad", 0)
            rows = [sum(0 <= y * st[0] - pt + i < H for i in range(kh)) for y in range(OH)]
            cols = [sum(0 <= x * st[1] - pl + j < W for j in range(kw)) for x in range(OW)]
            if n.attr("auto_pad", "NOTSET") in ("NOTSET", "VALID") and (not excl or (not fp16 and min(rows + cols) > 0)) and \
                    list(n.attr("dilations", [1, 1])) == [1, 1] and max(st) <= 7 and kh <= 16 and kw <= 16 and \
                    OH == (H + pt + pb - kh) // st[0] + 1 and OW == (W + pl + pr - kw) // st[1] + 1 and \
                    max(pt, pl, pb, pr) <= 15 and \
                    (C >= 2 or fp16) and fits_cbuf(C, W, kh, kw, st[0], C, fp16, True, H=H):
                conv = dict(w=np.full((C, 1, kh, kw), 1.0 / (kh * kw), np.float32), wname=None, b=None, kh=kh, kw=kw,
                            sh=st[0], sw=st[1], pads=[pt, pl, pb, pr], dw=True, pix=False,
                            copy=n.outputs[0].endswith("::pool"))  # (split_pools' middle has no range of its own)
                if excl:
                    conv["row_scale"] = [kh / r for r in rows] if any(r != kh for r in rows) else []
                    conv["col_scale"] = [kw / c for c in cols] if any(c != kw for c in cols) else []
        elif n.op == "Gemm" and g.is_const(n.inputs[1]) and len(g.shape[n.inputs[0]]) == 2 and \
                g.shape[n.inputs[0]][0] == 1 and n.attr("transA", 0) == 0 and n.attr("alpha", 1.0) == 1.0 and \
                n.attr("beta", 1.0) == 1.0 and (len(n.inputs) < 3 or not n.inputs[2] or g.is_const(n.inputs[2])):
            w = np.asarray(g.consts[n.inputs[1]])
            w = w if n.attr("transB", 0) else w.T
            if g.shape[n.inputs[0]][1] >= 2:
                b = np.asarray(g.consts[n.inputs[2]]).reshape(-1) if len(n.inputs) > 2 and n.inputs[2] else None
                if b is not None and b.size == 1:
                    b = np.full(w.shape[0], float(b[0]))
                conv = dict(w=w.reshape(w.shape[0], w.shape[1], 1, 1), wname=None if n.attr("transB", 0) == 0
                            else n.inputs[1], b=b, kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0], dw=False, pix=False)
        elif n.op == "MatMul" and g.is_const(n.inputs[1]) and len(g.shape[n.inputs[0]]) == 2 and \
                g.shape[n.inputs[0]][0] == 1 and np.ndim(g.consts[n.inputs[1]]) == 2 and g.shape[n.inputs[0]][1] >= 2:
            w = np.asarray(g.consts[n.inputs[1]]).T
            conv = dict(w=w.reshape(w.shape[0], w.shape[1], 1, 1), wname=None, b=None, kh=1, kw=1, sh=1, sw=1,
                        pads=[0, 0, 0, 0], dw=False, pix=False)
        elif (n.op == "GlobalAveragePool" or (n.op == "ReduceMean" and reduce_hw(n))) and is_act4(n.inputs[0]):
            C, H, W = chw(g.shape[n.inputs[0]])
            # The whole map in the buffer at once: a window of all H rows.
            if H <= 16 and W <= 16 and (C >= 2 or fp16) and fits_cbuf(C, W, H, W, 0, C, fp16, True):
                conv = dict(gap=True, kh=H, kw=W, sh=1, sw=1, pads=[0, 0, 0, 0], dw=True, pix=False, b=None)
            elif C >= 2 and n.outputs[0] not in outputs and (fp16 or (P.has_q(n.inputs[0]) and P.has_q(n.outputs[0]))):
                # A larger map (EdgeSAM's squeeze-and-excitation over 256 x
                # 256): means of 4 x 4 (depthwise, stride 4) until it is 16
                # or less, then the whole map's.
                # (or a map of 16 x 16 or less whose window does not fit the
                # buffer: PP-LiteSeg's 1024 channels)
                stages, h, w = [], H, W
                while (h > 16 or w > 16 or not fits_cbuf(C, w, h, w, 0, C, fp16, True)) and h % 4 == 0 and \
                        w % 4 == 0 and h >= 4 and w >= 4 and fits_cbuf(C, w, 4, 4, 4, C, fp16, True, H=h):
                    stages.append((h, w))
                    h, w = h // 4, w // 4
                stages = [(a, b_, 4, 4) for a, b_ in stages]
                if not (stages and h <= 16 and w <= 16 and fits_cbuf(C, w, h, w, 0, C, fp16, True)):
                    # fp16 only: in int8 every stage requantizes at the map's
                    # scale (PP-OCRv6's detector then led to other text than
                    # PP-OCRv4's on the test page, its cosine no lower).
                    stages, h, w = mean_stages(C, H, W, fp16) if fp16 else ([], H, W)
                if stages:
                    take(Op("gapc", n, [n], [n.inputs[0]], n.outputs[0], stages=stages, last=(h, w)))
                    continue
        if conv is None:
            continue
        if not conv.get("gap") and "w" in conv:
            cw = np.shape(conv["w"])
            xin = g.shape[n.inputs[0]]
            Win = chw(xin)[2] if chw(xin) else 1
            Hin = chw(xin)[1] if chw(xin) else 1
            dh_, dw_ = conv.get("dil", (1, 1))
            if not fits_cbuf(cw[1] if not conv["dw"] else cw[0], Win, conv["kh"], conv["kw"], conv["sh"], cw[0], fp16,
                             conv["dw"], H=Hin, ekh=(conv["kh"] - 1) * dh_ + 1, ekw=(conv["kw"] - 1) * dw_ + 1):
                continue
        members = [n]
        out = n.outputs[0]
        take(fused_conv(n, members, out, conv))

    def ln_wide(x, eps):
        """A LayerNorm keeps bf16 sums (layernorm_steps' wide) unless the
        sample shows fp16 holds them: |x| under 100 (squares under 40000)
        and the smallest variance, times the prescale, clear of fp16's
        subnormals."""
        a, vmin = float((amax or {}).get(x, 1e9)), (amax or {}).get(x + "#varmin")
        if a > 100.0 or vmin is None or os.environ.get("RNPU_LN_WIDE"):  # (a debugging switch)
            return True
        s = 4.0 ** int(np.floor(np.log(8192.0 / (4.0 * max(a, 1e-3) ** 2)) / np.log(4.0)))
        if os.environ.get("RNPU_LN_DEBUG"):
            print(f"rnpu: LN {x}: amax {a:.4g} var min {float(vmin):.3g} s {s:g}")
        # (of values this small the mean's weights, s / K, pass fp16's end)
        return (float(vmin) + eps) * s < 1e-3 or s / g.shape[x][-1] > 32768.0

    # A group normalisation exported elementwise (Matcha's decoder: masked):
    # its statistics on the CPU (GroupNormCoef, two passes over the group's
    # values), the per-channel scale and shift they make a depthwise 1x1
    # convolution on the NPU with run-time weights and bias, taking the
    # activation after it (Mish) in its lookup table.
    for n in g.nodes if fp16 else []:
        if n.op != "Sqrt" or id(n) in taken:
            continue
        gn = _groupnorm(g, prod, cons, n)
        if gn is None or any(id(m) in taken for m in gn["members"]) or gn["out"] in outputs:
            continue
        x = gn["x"]
        xs = g.shape[x]
        C = int(xs[1])
        c3 = chw(xs)
        if c3 is None or C < 2 or C > 8191 or not fits_cbuf(C, c3[2], 1, 1, 1, C, True, True, H=c3[1]):
            continue
        conv = dict(w=np.ones((C, 1, 1, 1)), wname=None, b=np.zeros(C), kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0],
                    dw=True, pix=False)
        op = fused_conv(gn["members"][-1], list(gn["members"]), gn["out"], conv, x=x)
        op.gn = gn
        gn_maps.add(x)
        take(op)

    # LayerNorm over a token sequence's channels (fp16), as the vendor
    # runtime runs it (layernorm_steps): before the linear layers, so they
    # take its output in the rows layout.
    for n in g.nodes if (fp16 or int8_linear) and not os.environ.get("RNPU_CPU_LAYERNORM") else []:  # (debug switch)
        if id(n) in taken or n.op != "LayerNormalization" or len(n.inputs) < 2:
            continue
        x, y = n.inputs[0], n.outputs[0]
        # int8 (--int8-linear): the fp16 LayerNorm (layernorm_steps) between
        # int8 tensors: its input as fp16 (uploaded so from the CPU, or the
        # NPU's integers converted), its output converted to int8.
        if not fp16 and not P.has_q(y):
            continue
        xs = g.shape.get(x)
        if not xs or len(xs) < 2 or x in g.consts or int(n.attr("axis", -1)) % len(xs) != len(xs) - 1:
            continue
        K, M = int(xs[-1]), int(np.prod(xs[:-1]))
        hw = tokens_hw(M)
        if K < 8 or K > 8191 or hw is None or (npu_made(x) and x not in P.rows) or (fp16 and P.q(x)[0] != 1.0) or \
                (big and (x in big or y in big)) or not g.is_const(n.inputs[1]) or \
                (len(n.inputs) > 2 and n.inputs[2] and not g.is_const(n.inputs[2])) or \
                not fits_cbuf(K, hw[1], 1, 1, 1, 16, True, False, H=hw[0]) or \
                not fits_cbuf(16, hw[1], 1, 1, 1, K, True, False, H=hw[0]):
            continue
        gamma = np.broadcast_to(np.asarray(g.consts[n.inputs[1]], np.float64).reshape(-1), (K,))
        beta = np.broadcast_to(np.asarray(g.consts[n.inputs[2]], np.float64).reshape(-1), (K,)) \
            if len(n.inputs) > 2 and n.inputs[2] else None
        P.rows.update((x, y))
        _, H, W = tchw(P, x) if not npu_made(x) or x in P.rows else (K, hw[0], hw[1])
        eps = float(n.attr("epsilon", 1e-5))
        # int8: an fp16 residual stream (stream_add, planned later) as it is,
        # else the CPU's float uploaded as fp16 or the NPU's int8 converted.
        int8 = None if fp16 else "npu" if npu_made(x) else "cpu"
        if int8 == "npu" and not P.has_q(x):
            continue
        take(Op("ln", n, [n], [x], y, K=K, M=M, H=H, W=W, eps=eps, gamma=gamma, beta=beta, rows=True,
                wide=True if int8 else ln_wide(x, eps=eps), amax=float((amax or {}).get(x, 100.0)), int8=int8))

    # Linear layers on token sequences (transformers, speech): an activation
    # [..., M, K] times constant weights [K, N] (MatMul, Gemm) is a 1x1
    # convolution over M pixels of K channels, its tensors in the rows
    # layout (rows_chw). A constant bias Add after it folds in. fp16 only:
    # the activations of attention blocks are what int8 handles worst.
    # PSA (ir.psa_attention): the qkv map's pixels as tokens, the same memory.
    for n in g.nodes if int8_linear and not fp16 else []:
        if n.outputs[0] in g.psa and id(n) not in taken and npu_made(n.inputs[0]):
            rows_in = n.inputs[0] in P.rows  # (the map transposed, then its rows reshaped)
            P.rows.add(n.outputs[0])
            take(Op("alias", n, [n], [n.inputs[0]], n.outputs[0], rows_in=rows_in, rows=True))
    for n in g.nodes if fp16 or int8_linear else []:
        if id(n) in taken or (big and any(t in big for t in list(n.inputs) + list(n.outputs) if t)):
            continue
        lin = _linear(g, n)
        if lin is None:
            att = _attention(g, n, cons, lambda t: _cval(g, t)) if npu_attention else None
            hv = None
            if att is not None and (fp16 or int8_linear) and not os.environ.get("RNPU_ATTENTION_CPU_HEADS"):  # (debug switch)
                members, scale, mm1, mm2, bias = att
                H, Mq, D, Nk, Dv = mm1["batch"], mm1["M"], mm1["K"], mm1["N"], mm2["N"]
                q = _heads_source(g, prod, cons, n.inputs[0])
                kk = _heads_source(g, prod, cons, n.inputs[1], k_side=True)
                vv = _heads_source(g, prod, cons, members[-1].inputs[1])
                y = members[-1].outputs[0]
                t1 = cons.get(y, [])
                t2 = cons.get(t1[0].outputs[0], []) if len(t1) == 1 else []
                ok = q is not None and kk is not None and vv is not None and D % 8 == 0 and Dv % 16 == 0 and \
                    attn_hw(mm1["M"]) is not None and npu_made(q[0]) and q[0] in P.rows and y not in outputs and \
                    len(t1) == 1 and \
                    t1[0].op == "Transpose" and list(t1[0].attr("perm", [])) == [0, 2, 1, 3] and \
                    t1[0].outputs[0] not in outputs and len(t2) == 1 and t2[0].op == "Reshape" and \
                    g.shape.get(t2[0].outputs[0], [0])[-1] == H * Dv and \
                    int(np.prod(g.shape[t2[0].outputs[0]][:-1])) == Mq
                # int8: Q converted to fp16 from its int8 channels (a 16-channel
                # boundary), the merged heads back to int8 in its quantization.
                if ok and not fp16:
                    ok = P.has_q(q[0]) and P.has_q(t2[0].outputs[0]) and \
                        (P.views.find(P.resolve(q[0]))[1] + q[1]) % 16 == 0 and (H * D) % 16 == 0
                if ok:
                    extra = q[3] + kk[3] + vv[3] + [t1[0], t2[0]]
                    if not any(id(m) in taken for m in members + extra):
                        hv = dict(members=members + extra, q=q[:2], k=kk[:2], v=vv[:2],
                                  scale=scale * q[2] * kk[2], vscale=vv[2], out=t2[0].outputs[0])
            if hv is not None:
                take(Op("attention", hv["members"][-1], hv["members"], [hv["q"][0], hv["k"][0], hv["v"][0]],
                        hv["out"], scale=hv["scale"], mm1=att[2], mm2=att[3], bias=att[4],
                        heads=dict(q=hv["q"], k=hv["k"], v=hv["v"], vscale=hv["vscale"]), rows=True))
                P.rows.add(hv["out"])
                continue
            if att is not None and not any(id(m) in taken for m in att[0]) and \
                    not os.environ.get("RNPU_CPU_SOFTMAX"):  # (a debugging switch)
                members, scale, mm1, mm2, bias = att
                take(Op("attention", members[-1], members, [n.inputs[0], n.inputs[1], members[-1].inputs[1]],
                        members[-1].outputs[0], scale=scale, mm1=mm1, mm2=mm2, bias=bias,
                        bands=attn_bands(mm1["M"])))
                mm_nodes.add(id(members[-1]))
                continue
            mm = _matmul_dyn(g, n) if npu_attention else None  # (fp16 on its own, in an int8 model too)
            if mm is not None:
                take(Op("matmul", n, [n], list(n.inputs[:2]), n.outputs[0], **mm))
                mm_nodes.add(id(n))
            continue
        x, w, b = lin
        xs = g.shape.get(x)
        if not xs or len(xs) < 2 or x in g.consts or (npu_made(x) and x not in P.rows):
            continue
        K, N = int(xs[-1]), int(w.shape[0])
        M = int(np.prod(xs[:-1]))
        if M < 2 or K < 2 or N > 8 * 8176 or tokens_hw(M) is None or \
                not fits_cbuf(K, tokens_hw(M)[1], 1, 1, 1, min(N, 8176), fp16, False, H=tokens_hw(M)[0]):
            continue
        members, out = [n], n.outputs[0]
        cs = cons.get(out, [])
        if out not in outputs and len(cs) == 1 and cs[0].op == "Add" and id(cs[0]) not in taken:
            other = [i for i in cs[0].inputs if i != out]
            if len(other) == 1 and g.is_const(other[0]) and (bv := along(g, other[0], out, -1)) is not None and \
                    g.shape.get(cs[0].outputs[0]) == g.shape.get(out):
                b = bv if b is None else b + bv
                members.append(cs[0])
                out = cs[0].outputs[0]
        # fp16: a constant per-channel multiply after it (a ViT's layer
        # scale) folds into its weights and bias. (Not in int8: the channels
        # it makes small would share the others' quantization step;
        # stream_add applies it in fp16.)
        cs = cons.get(out, [])
        if fp16 and out not in outputs and len(cs) == 1 and cs[0].op == "Mul" and id(cs[0]) not in taken:
            other = [i for i in cs[0].inputs if i != out]
            ls = along(g, other[0], out, -1) if len(other) == 1 and g.is_const(other[0]) else None
            # (factors within 2^+-8: the scaled fp16 weights stay clear of its subnormals and its end)
            if ls is not None and g.shape.get(cs[0].outputs[0]) == g.shape.get(out) and \
                    np.all((np.abs(ls) >= 2.0 ** -8) & (np.abs(ls) <= 2.0 ** 8)):
                w = np.asarray(w, np.float64) * ls.reshape((N,) + (1,) * (np.ndim(w) - 1))
                b = None if b is None else np.asarray(b, np.float64) * ls
                members.append(cs[0])
                out = cs[0].outputs[0]
        relu, act, step, la_a, la_b = False, ACT_NONE, None, 0.0, 0.0
        cs = cons.get(out, [])
        if out not in outputs and len(cs) == 1 and id(cs[0]) not in taken and (la := act_ok(cs[0])) is not None and \
                g.shape.get(cs[0].outputs[0]) == g.shape.get(out):
            if la[0] == ACT_RELU:
                members.append(cs[0])
                out, relu = cs[0].outputs[0], True
            elif not fp16 or lut_step(la[0], cs[0].outputs[0]) is not None:  # GELU after a ViT's MLP
                members.append(cs[0])
                step = lut_step(la[0], cs[0].outputs[0])
                out, (act, la_a, la_b) = cs[0].outputs[0], la
                if step is not None:
                    P.f16s[out] = step
        conv = dict(w=w.reshape(N, K, 1, 1), wname=None, b=b, kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0],
                    dw=False, pix=False, act_a=la_a, act_b=la_b)
        # fp16, ksplit_linear: a linear layer over more input channels than
        # that (a ViT MLP's second layer, 4304 -> 1152) over slices of half
        # as many or fewer, each convolution adding the one before in its EW
        # stage. Whole, its weights are streamed through the convolution
        # buffer again for each narrow column band the inputs leave room for
        # (SigLIP's 4304 over 1024 tokens: 441 tasks, 51.5 ms; in five slices
        # 7.6 ms), the partial sums rounded to fp16 on the way (relative error
        # 2.1e-4 -> 3.6e-4). An activation after it (the EW stage is the
        # last slice's addition) is a depthwise convolution of its own. Over
        # few tokens there is nothing to gain (2816 to 768 over 8: 0.44 ms on
        # one core of the RK3588 whole, 4 % more in slices).
        if fp16 and ksplit_linear and K > ksplit_linear and N <= 8191 and M >= 64:
            al = 32 if K % 32 == 0 else 16
            ns = -(-K // max(al, ksplit_linear // 2))
            kb = -(-(K // al) // ns) * al
            if K % al == 0 and kb >= 32 and all(fits_cbuf(min(kb, K - c0), tokens_hw(M)[1], 1, 1, 1, min(N, 8176), True,
                                                          False, H=tokens_hw(M)[0]) for c0 in range(0, K, kb)):
                then = act != ACT_NONE or relu
                pre = f"{out}:pre" if then else out
                if then:
                    g.shape[pre] = list(g.shape[out])
                    P.rows.add(pre)
                take(Op("ksplit", members[-2] if then else members[-1], members[:-1] if then else members, [x], pre,
                        w=np.asarray(conv["w"]), b=b, kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0],
                        parts=[(c0, min(K, c0 + kb)) for c0 in range(0, K, kb)], rows=True,
                        renamed={members[-2].outputs[0]: pre} if then else {}))
                if then:
                    take(Op("conv", members[-1], members[-1:], [pre], out, act=act, relu=relu, add=None, prelu=None,
                            lut_step=step, w=np.ones((N, 1, 1, 1), np.float32), wname=None, b=None, kh=1, kw=1, sh=1,
                            sw=1, pads=[0, 0, 0, 0], dw=True, pix=False, act_a=la_a, act_b=la_b, rows=True))
                P.rows.update((x, out))
                continue
        if N <= 8191:
            take(Op("conv", members[-1], members, [x], out, act=act, relu=relu, add=None, prelu=None, lut_step=step,
                    rows=True, **conv))
            P.rows.update((x, out))
            continue
        # Past the 8191 channels a DPU cube holds (Paraformer's 8404-token
        # vocabulary): convolutions of 8176 outputs (a multiple of 16), each
        # writing its channel slice of the output.
        parts = []
        for j, c0 in enumerate(range(0, N, 8176)):
            c1 = min(N, c0 + 8176)
            nm = f"{out}:n{j}"
            g.shape[nm] = list(g.shape[out][:-1]) + [c1 - c0]
            sub = dict(conv, w=conv["w"][c0:c1], b=None if b is None else np.asarray(b)[c0:c1])
            parts.append((Op("conv", None, [], [x], nm, act=act, relu=relu, add=None, prelu=None, lut_step=step,
                             **sub), c0))
            P.rows.add(nm)
            if step is not None:
                P.f16s[nm] = step
        take(Op("linear_split", members[-1], members, [x], out, parts=[p for p, _ in parts], rows=True,
                offs=[c0 for _, c0 in parts]))
        P.rows.update((x, out))
        for p, c0 in parts:
            P.views.link(p.out, out, c0)
            if not fp16:
                P.quant[p.out] = P.q(out)

    # int8 (--int8-linear): a transformer's residual stream x + f(x) kept on
    # the NPU in fp16, where f(x) is an int8 token tensor the NPU makes and
    # what reads the sum is LayerNorms (fp16 inside, layernorm_steps) and the
    # next such sums: the int8 rounding never touches the stream (its
    # outliers are what int8 handles worst), and no Add, Mul or conversion of
    # it runs on the CPU. f(x) as fp16 (its integers q - zp), then x + s f.
    def stream_end(t):
        """Every consumer of t a LayerNorm or an Add not yet planned."""
        cs = cons.get(t, [])
        return bool(cs) and all(c.op == "LayerNormalization" or (c.op == "Add" and id(c) not in taken) for c in cs)

    for n in g.nodes if int8_linear and not fp16 else []:
        if id(n) in taken or n.op != "Add" or len(n.inputs) != 2 or any(t in g.consts for t in n.inputs):
            continue
        y = n.outputs[0]
        ys = g.shape.get(y)
        if not ys or len(ys) < 2 or any(g.shape.get(t) != ys for t in n.inputs) or y in outputs:
            continue
        hw, K = tokens_hw(int(np.prod(ys[:-1]))), int(ys[-1])

        def branch(t):
            """t as (int8 NPU token tensor, its constant per-channel factor,
            members) or None: the tensor, or a Mul of it by a constant (a
            layer scale)."""
            if npu_made(t) and t in P.rows and t not in P.f16t and P.has_q(t):
                return t, np.ones(K), []
            m = prod.get(t)
            if m is None or m.op != "Mul" or id(m) in taken or len(cons.get(t, [])) != 1:
                return None
            u = next((i for i in m.inputs if npu_made(i) and i in P.rows and i not in P.f16t and P.has_q(i)), None)
            c = next((i for i in m.inputs if i != u), None)
            if u is None or c is None or not g.is_const(c) or along(g, c, t, -1) is None or \
                    len(cons.get(u, [])) != 1 or g.shape.get(u) != ys:
                return None
            return u, along(g, c, t, -1), [m]

        bx = [(i, branch(t)) for i, t in enumerate(n.inputs)]
        j, br = next(((i, b) for i, b in bx if b is not None), (None, None))
        if hw is None or br is None or K < 8:
            continue
        f, ls, extra = br
        x = n.inputs[1 - j]
        if not ((x in P.f16t and npu_made(x)) or (not npu_made(x) and stream_end(x))) or \
                not stream_end(y) or not any(c.op == "LayerNormalization" and id(c) in taken for c in cons[y]):
            continue
        P.f16t.update((x, y))
        P.rows.update((x, y))
        take(Op("stream_add", n, extra + [n], [x, f], y, ls=ls, rows=True))

    # Elementwise operators on their own (not after a convolution): an
    # activation, a per-channel scale / shift (BatchNormalization, Mul / Add
    # / Sub / Div by a constant): a 1x1 depthwise convolution, which also
    # takes the activation after it. Only where its input is made on the
    # NPU: between CPU operators (an attention block's scaling) it would add
    # two conversions and a quantization to float work.
    def rows_elementwise(n):
        """fp16: an activation of a token tensor, or a multiply / add of it by
        one constant number: the same in its rows layout (K channels of M
        pixels). The token input, else None."""
        if not fp16 or not n.inputs or n.outputs[0] not in g.shape:
            return None
        x = next((t for t in n.inputs if t in P.rows and npu_made(t)), None)
        if x is None or g.shape[x] != g.shape[n.outputs[0]] or rows_chw(g.shape[x])[0] < 2:
            return None
        if act_ok(n) is not None and len(n.inputs) == 1:
            return x
        others = [t for t in n.inputs if t != x]
        K = rows_chw(g.shape[x])[0]
        if n.op in ("Mul", "Add") and len(others) == 1 and rows_const(others[0], K) is not None:
            return x
        if n.op in ("Div", "Sub") and n.inputs[0] == x and rows_const(n.inputs[1], K) is not None:
            return x
        return None

    def rows_const(t, K):
        """A constant over a token tensor's features: one number, or K
        values broadcast along the last axis ([K], [1, .., 1, K]); its K
        values or None."""
        if t not in g.consts:
            return None
        v = np.asarray(g.consts[t], np.float64)
        if v.size == 1:
            return np.full(K, float(v.reshape(-1)[0]))
        if v.size == K and v.ndim >= 1 and v.shape[-1] == K:
            return v.reshape(-1)
        return None

    def token_mask(n):
        """fp16: x * m, m one number per pixel the CPU makes (a mask from a
        length) and x a tensor the NPU makes: a token tensor [..., M, K] by
        [..., M, 1] (Paraformer's decoder), or [1, C, ...] by [1, 1, ...]
        (Matcha's frames): a 1 -> K convolution of m by ones, times x in its
        EW stage (x's unit folded into the ones). (x, m, K, rows) or None."""
        if not fp16 or n.op != "Mul" or len(n.inputs) != 2 or n.outputs[0] in outputs:
            return None
        for x, m in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
            xs, ms = g.shape.get(x), g.shape.get(m)
            if not npu_made(x) or m in g.consts or not xs or not ms or len(ms) != len(xs) or \
                    g.shape.get(n.outputs[0]) != xs:
                continue
            if x in P.rows and list(ms[:-1]) == list(xs[:-1]) and int(ms[-1]) == 1 and int(xs[-1]) >= 2:
                return x, m, int(xs[-1]), True
            if x not in P.rows and len(xs) >= 3 and int(xs[0]) == 1 and int(ms[0]) == 1 and int(ms[1]) == 1 and \
                    list(ms[2:]) == list(xs[2:]) and int(xs[1]) >= 2 and chw(xs) is not None and \
                    fits_cbuf(1, chw(xs)[2], 1, 1, 1, int(xs[1]), True, False, H=chw(xs)[1]):
                return x, m, int(xs[1]), False
        return None

    def const_map(n):
        """fp16: x * m or x + m, m a constant map [1, 1, H, W] or the whole
        tensor (legal.forms): a convolution of m (ones, or the identity),
        x in its EW stage. (x, m, its weights) or None."""
        if not fp16 or n.attr("rnpu_from") is None or n.op not in ("Mul", "Add") or len(n.inputs) != 2 or \
                n.outputs[0] in outputs:
            return None
        x, m = n.inputs
        xs, ms = g.shape.get(x), g.shape.get(m)
        if n.op == "Add" and P.q(x)[0] != 1.0:  # (the EW stage adds x as it is)
            return None
        if m not in g.consts or not npu_made(x) or not is_act4(x) or len(xs) != 4 or list(ms[2:]) != list(xs[2:]) or \
                ms[0] != 1 or ms[1] not in (1, xs[1]) or not fits_cbuf(ms[1], xs[3], 1, 1, 1, xs[1], True, False, H=xs[2]):
            return None
        w = np.ones((xs[1], 1, 1, 1), np.float32) if ms[1] == 1 else np.eye(xs[1], dtype=np.float32).reshape(
            xs[1], xs[1], 1, 1)
        return x, m, w

    EW_ALGO = {"Max": 0, "Min": 1, "Sub": 4, "Abs": 5, "Floor": 7, "Ceil": 8}

    def elementwise(n):
        """fp16: max, min or a difference of two maps the NPU makes, or the
        absolute value, floor or ceiling of one: the EW unit's own, on two
        tensors of one unit."""
        if not fp16 or n.op not in EW_ALGO or n.outputs[0] in outputs or n.attr("rnpu_from") is None:
            return False
        two = n.op in ("Max", "Min", "Sub")
        if len(n.inputs) != (2 if two else 1) or any(not npu_made(t) or not is_act4(t) or len(g.shape[t]) != 4
                                                     for t in n.inputs):
            return False
        y = n.outputs[0]
        ss = {P.q(t)[0] for t in n.inputs}
        if any(g.shape[t] != g.shape[y] for t in n.inputs) or len(ss) != 1:
            return False
        s = ss.pop()
        if s != 1.0 and n.op in ("Floor", "Ceil"):
            return False
        take(Op("ew", n, [n], list(n.inputs), y, algo=EW_ALGO[n.op]))
        if s != 1.0:
            P.f16s[y] = s
        return True

    def newton(n):
        """fp16: Sqrt or Reciprocal of a map (real units, nothing below zero)
        that no table holds, from the bits of its values (newton_steps)."""
        from .legal import lower_bound
        if not fp16 or n.op not in ("Sqrt", "Reciprocal") or not npu_made(n.inputs[0]) or n.outputs[0] in outputs:
            return False
        x = n.inputs[0]
        if not is_act4(x) or len(g.shape[x]) != 4 or P.q(x)[0] != 1.0 or lower_bound(g, x) < 0 or \
                float((amax or {}).get(x, 1e9)) > 30000.0 or P.views.find(P.resolve(x))[1]:
            return False
        take(Op("newton", n, [n], [x], n.outputs[0], fn=n.op))
        return True

    def softmax(n):
        """fp16: a softmax over a map's channels (or a token tensor's last
        axis): softmax_steps over its pixels as one row."""
        if not fp16 or n.op != "Softmax" or not npu_made(n.inputs[0]) or n.outputs[0] in outputs:
            return False
        x = n.inputs[0]
        s, ax = g.shape[x], g.softmax_axis(n)
        rows = x in P.rows
        if P.q(x)[0] != 1.0 or (ax != len(s) - 1 if rows else not (is_act4(x) and len(s) == 4 and ax == 1)) or \
                P.views.find(P.resolve(x))[1]:
            return False
        C, H, W = rows_chw(s) if rows else chw(s)
        # (one row of pixels: the DPU's width is a 13-bit register; the
        # convolutions run it in column bands of at most 2047)
        if C < 2 or C > 8176 or H * W > 8191 or not fits_cbuf(C, H * W, 1, 1, 1, C, True, True, H=1) or \
                not fits_cbuf(C, H * W, 1, 1, 1, 16, True, False, H=1) or not fits_cbuf(8, H * W, 1, 1, 1, C, True, False, H=1):
            return False
        if rows:
            P.rows.add(n.outputs[0])
        take(Op("softmax", n, [n], [x], n.outputs[0], C=C, H=H, W=W, rows=rows))
        return True

    def elementwise_pass():
        for n in g.nodes:
            if id(n) in taken or not n.inputs:
                continue
            if elementwise(n) or newton(n) or softmax(n):
                continue
            cm = const_map(n)
            if cm is not None:
                x, m, w = cm
                take(Op("conv", n, [n], [m], n.outputs[0], w=w, wname=None, b=None,
                        kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0], dw=False, pix=False, act=ACT_NONE, relu=False,
                        add=x, add_mul=n.op == "Mul", prelu=None, lut_step=None))
                continue
            tm = token_mask(n)
            if tm is not None:
                x, m, K, rows = tm
                take(Op("conv", n, [n], [m], n.outputs[0], w=np.ones((K, 1, 1, 1), np.float32), wname=None, b=None,
                        kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0], dw=False, pix=False, act=ACT_NONE, relu=False,
                        add=x, add_mul=True, prelu=None, lut_step=None, rows=rows))
                if rows:
                    P.rows.update((m, n.outputs[0]))
                continue
            xr = rows_elementwise(n)
            if xr is None and not is_act4(n.outputs[0], True):
                continue
            x = xr if xr is not None else n.inputs[0] if is_act4(n.inputs[0], True) else \
                n.inputs[1] if len(n.inputs) > 1 and is_act4(n.inputs[1], True) else None
            if x is None or not npu_made(x):
                continue
            C = rows_chw(g.shape[x])[0] if xr is not None else g.shape[x][1]
            if C < 2 or g.shape[n.outputs[0]] != g.shape[x]:
                continue
            k = b = None
            la = act_ok(n)
            # (an activation by itself over a row past 2047: the CPU's, as
            # before rows that long were taken; in a table its every value
            # is rounded to the output's step, and wav2vec2's feature
            # encoder, four GELUs over 64000 to 8000 positions in a row,
            # fell from 0.9995 to 0.966 of cosine)
            if la is not None and xr is None and not is_act4(x):
                continue
            # int8: an activation by itself whose result is a model output
            # stays on the CPU, where the runtime looks it up as the int8 input
            # comes over (Model::tabulateUnary): YOLOP's two sigmoids over
            # 640 x 640 x 2 took 13.9 ms each as NPU convolutions.
            if la is not None and not fp16 and n.outputs[0] in outputs and la[0] != ACT_RELU and \
                    os.environ.get("RNPU_INT8_HEAD_ACT", "1") != "0":
                continue
            if la is not None:
                k, b = np.ones(C), None
            elif n.op == "BatchNormalization" and all(g.is_const(i) for i in n.inputs[1:5]):
                sc, bi, mu, var = (np.asarray(g.consts[i], np.float64).reshape(-1) for i in n.inputs[1:5])
                k = sc / np.sqrt(var + n.attr("epsilon", 1e-5))
                b = bi - mu * k
            elif n.op in ("Mul", "Add") and len(n.inputs) == 2 and n.inputs[0] in g.consts and \
                    (is_act4(n.inputs[1], True) or xr is not None):
                x = n.inputs[1]  # constant first: the same, commuted
                v = rows_const(n.inputs[0], C) if xr is not None else ir_per_channel(g, n.inputs[0], x)
                if v is None:
                    continue
                k, b = (v, None) if n.op == "Mul" else (np.ones(C), v)
            elif n.op in ("Mul", "Add", "Sub", "Div") and len(n.inputs) == 2 and n.inputs[1] in g.consts:
                v = rows_const(n.inputs[1], C) if xr is not None else ir_per_channel(g, n.inputs[1], x)
                if v is None:
                    continue
                if n.op == "Mul":
                    k, b = v, None
                elif n.op == "Div":
                    if np.any(v == 0):
                        continue
                    k, b = 1.0 / v, None
                elif n.op == "Add":
                    k, b = np.ones(C), v
                else:
                    k, b = np.ones(C), -v
            if k is None:
                continue
            w = np.asarray(k, np.float32).reshape(C, 1, 1, 1)
            conv = dict(w=w, wname=None, b=None if b is None else np.asarray(b, np.float32), kh=1, kw=1, sh=1, sw=1,
                        pads=[0, 0, 0, 0], dw=True, pix=False)
            if la is not None:
                # The activation is the op itself: an identity convolution with it.
                act, a, bb = la
                step = lut_step(act, n.outputs[0])
                if fp16 and act not in (ACT_RELU, ACT_LEAKY) and step is None:
                    # Past the table's reach (its integers would pass fp16:
                    # NeuFlow's MLP GELU in the hundreds): x times its gate,
                    # bounded by 1, in real units.
                    gv = gate_values(act, a)
                    if gv is not None and P.q(x)[0] == 1.0:
                        take(Op("gated", n, [n], [x], n.outputs[0], gate=gv, rows=xr is not None))
                        if xr is not None:
                            P.rows.add(n.outputs[0])
                    continue
                if step is not None:
                    P.f16s[n.outputs[0]] = step
                op = Op("conv", n, [n], [x], n.outputs[0], act=ACT_NONE if act == ACT_RELU else act, lut_step=step,
                        relu=act == ACT_RELU, add=None, act_a=a, act_b=bb, rows=xr is not None, **conv)
                take(op)
            else:
                members, out = [n], n.outputs[0]
                # int8: a scale and the constant added after it (PP-LCNetV3's
                # learnable affine blocks, w x + b, scalars) are one op
                cs = cons.get(out, [])
                if not fp16 and n.op == "Mul" and b is None and xr is None and out not in outputs and len(cs) == 1 and \
                        cs[0].op == "Add" and id(cs[0]) not in taken and len(cs[0].inputs) == 2 and \
                        g.shape.get(cs[0].outputs[0]) == g.shape[x]:
                    oth = [i for i in cs[0].inputs if i != out]
                    v = ir_per_channel(g, oth[0], out) if len(oth) == 1 and g.is_const(oth[0]) else None
                    if v is not None:
                        conv["b"] = np.asarray(v, np.float32)
                        members.append(cs[0])
                        out = cs[0].outputs[0]
                op = fused_conv(n, members, out, conv, x)
                if not fp16 and op.act == ACT_NONE and not op.relu and not op.prelu:
                    # int8: alone, only between two NPU ops (its input made
                    # there, all its readers there): the CPU's round trip
                    # would quantize once too, after it (PP-LCNetV3's affine
                    # blocks: PP-OCRv4 / v5's detectors). Else with the
                    # activation after it, see below.
                    rd = cons.get(op.out, [])
                    if op.out in outputs or not rd or not all(id(c) in taken for c in rd):
                        continue
                op.rows = xr is not None
                take(op)
            if xr is not None:
                P.rows.add(P.ops[-1].out)

    elementwise_pass()

    # A residual Add(conv, other) [+ Relu] goes into the convolution that
    # finishes last (its other input is then ready), if it has no
    # activation and nothing else reads it; else it is an NPU Add of its own.
    # (int8. In fp16 once every unit is settled: fuse_sums.)
    conv_by_out = {op.out: op for op in P.ops if op.kind == "conv"}
    for n in g.nodes:
        if fp16 or id(n) in taken or n.op != "Add" or len(n.inputs) != 2 or n.outputs[0] in apart:
            continue
        cands = []
        for t, other in ((n.inputs[0], n.inputs[1]), (n.inputs[1], n.inputs[0])):
            op = conv_by_out.get(t)
            if op is not None and op.act == ACT_NONE and not op.relu and not getattr(op, "prelu", None) and \
                    op.add is None and readers(t) == 1 and \
                    other != t and other in g.shape and g.shape[other] == g.shape[n.outputs[0]] == g.shape[t] and \
                    is_act4(other) and not getattr(op, "gap", False) and not op.dw:
                # (A depthwise convolution with an addend hangs the NPU: measured.)
                cands.append((order[id(op.anchor)], op, other))
        if not cands:
            continue
        _, op, other = max(cands, key=lambda c: c[0])
        op.members.append(n)
        taken.add(id(n))
        op.add, op.out = other, n.outputs[0]
        op.ins = op.ins[:1] + [other]
        r = single_reader(op.out, "Relu")
        if r is not None and id(r) not in taken:
            op.members.append(r)
            taken.add(id(r))
            op.out, op.relu = r.outputs[0], True
        op.anchor = op.members[-1]

    # 2. Pools, additions, upsampling, concat / split views, reshapes.
    for n in g.nodes:
        if id(n) in taken:
            continue
        x = n.inputs[0] if n.inputs else None
        if x is not None and (np.issubdtype(np.dtype(g.dtype.get(x, np.float32)), np.integer) or any(
                np.issubdtype(np.dtype(g.dtype.get(o, np.float32)), np.integer) for o in n.outputs if o)):
            continue  # (integers stay on the CPU: fp16 holds token ids only to 2048, int8 not at all)
        if n.op == "MaxPool" and is_act4(x) and len(n.outputs) == 1:
            k = n.attr("kernel_shape")
            st = n.attr("strides", [1, 1])
            ap = n.attr("auto_pad", "NOTSET")
            # (ceil_mode changes nothing at stride 1: HGNetv2's 2 x 2 stem pool, D-FINE)
            if len(k) == 2 and k[0] == k[1] and st[0] == st[1] and (not n.attr("ceil_mode", 0) or st[0] == 1) and \
                    ap in ("NOTSET", "SAME_UPPER", "SAME_LOWER") and list(n.attr("dilations", [1, 1])) == [1, 1] and \
                    g.shape[x][1] >= 2:
                pp = list(n.attr("pads", [0] * 4)) if ap == "NOTSET" else \
                    same_pads(n, g.shape[x][2:], list(k), list(st), [1, 1])
                take(Op("pool", n, [n], [x], n.outputs[0], k=k[0], stride=st[0], pads=pp))
                if fp16 and P.q(x)[0] != 1.0:  # a maximum keeps the unit
                    P.f16s[n.outputs[0]] = P.q(x)[0]
        elif f16_binary(n):
            pass
        elif not fp16 and n.op in (("Add", "Mul", "Max") if os.environ.get("RNPU_INT8_EW2", "1") != "0" else ("Add",)) and \
                len(n.inputs) == 2 and \
                all(is_act4(t) for t in n.inputs) and n.inputs[0] != n.inputs[1] and \
                g.shape[n.inputs[0]] == g.shape[n.inputs[1]] == g.shape[n.outputs[0]] and g.shape[x][1] >= 2:
            # (int8: a + b, a * b in the EW multiplier, max(a, b) in its ALU)
            relu = False
            out = n.outputs[0]
            members = [n]
            r = single_reader(out, "Relu") if n.op == "Add" else None
            if r is not None and id(r) not in taken:
                members.append(r)
                out, relu = r.outputs[0], True
            take(Op("add", members[-1], members, list(n.inputs), out, relu=relu, mul=n.op == "Mul",
                    max=n.op == "Max"))
        elif n.op == "Resize" and is_act4(x) and n.attr("mode", "nearest") == "nearest":
            s_in, s_out = g.shape[x], g.shape[n.outputs[0]]
            f = s_out[2] // s_in[2] if len(s_in) == 4 and len(s_out) == 4 and s_in[2] else 0
            if f in (2, 4, 8, 16) and s_out[:2] == s_in[:2] and s_out[2] == f * s_in[2] and \
                    s_out[3] == f * s_in[3] and s_in[1] >= 2:
                # x4 / x8 (Real-ESRGAN's image under its output): x2 ones in
                # a chain, through tensors of their own
                mids = []
                for i in range(1, f.bit_length() - 1):
                    m = f"{n.outputs[0]}::up{i}"
                    g.shape[m] = [s_in[0], s_in[1], s_in[2] << i, s_in[3] << i]
                    mids.append(m)
                take(Op("up", n, [n], [x], n.outputs[0], mids=mids))
                if fp16 and P.q(x)[0] != 1.0:  # a copy keeps the unit
                    for t in mids + [n.outputs[0]]:
                        P.f16s[t] = P.q(x)[0]
        elif n.op == "Concat" and n.attr("axis") in (1, -3) and all(is_act4(t) or t in g.consts for t in n.inputs) \
                and len(g.shape[n.outputs[0]]) == 4 and not any(t in g.consts for t in n.inputs) and \
                not (pc_outputs and not fp16 and n.outputs[0] in outputs and
                     all(t in prod and prod[t].op == "Conv" and len(cons.get(t, [])) == 1 for t in n.inputs)):
            # (an output joined from convolutions alone: the CPU joins it, so
            # each keeps its own steps, pc_outputs)
            op = Op("concat", n, [n], list(n.inputs), n.outputs[0])
            take(op)
            # fp16: one buffer, one unit. Mixed, the scaled members are
            # copied into their slots in real values (a copy with a gain).
            scales = {P.q(t)[0] for t in n.inputs} if fp16 else {1.0}
            if len(scales) == 1 and scales != {1.0}:
                P.f16s[n.outputs[0]] = scales.pop()
            elif len(scales) > 1:
                op.rescale = {t for t in n.inputs if P.q(t)[0] != 1.0}
        elif n.op == "Split" and n.attr("axis", 0) in (1, -3) and is_act4(x) and len(g.shape[x]) == 4 and x not in P.rows:
            take(Op("split", n, [n], [x], None, outs=list(n.outputs)))
            if fp16 and P.q(x)[0] != 1.0:
                P.f16s.update({o: P.q(x)[0] for o in n.outputs})
        elif fp16 and n.op == "Split" and x in P.rows and npu_made(x) and \
                int(n.attr("axis", 0)) % len(g.shape[x]) == len(g.shape[x]) - 1 and \
                all(o in g.shape and o not in outputs for o in n.outputs):
            # A token tensor's features cut along the last axis: channel
            # slices of the same NPU tensor (Paraformer's q / k / v).
            take(Op("split", n, [n], [x], None, outs=list(n.outputs), rows=True))
            P.rows.update(n.outputs)
            if P.q(x)[0] != 1.0:
                P.f16s.update({o: P.q(x)[0] for o in n.outputs})
        elif n.op == "Slice" and is_act4(x) and len(g.shape[x]) == 4 and x not in P.rows and len(n.inputs) >= 3 and \
                all(g.is_const(i) for i in n.inputs[1:] if i):
            st = [int(v) for v in np.asarray(g.consts[n.inputs[1]]).reshape(-1)]
            axes = [int(v) for v in np.asarray(g.consts[n.inputs[3]]).reshape(-1)] if len(n.inputs) > 3 and \
                n.inputs[3] else list(range(len(st)))
            steps = [int(v) for v in np.asarray(g.consts[n.inputs[4]]).reshape(-1)] if len(n.inputs) > 4 and \
                n.inputs[4] else [1] * len(st)
            so, si = g.shape[n.outputs[0]], g.shape[x]
            if [a % 4 for a in axes] == [1] and steps == [1] and so[0] == 1 and so[2:] == si[2:]:
                start = st[0] + si[1] if st[0] < 0 else min(st[0], si[1])
                take(Op("split", n, [n], [x], None, outs=[n.outputs[0]], start=start))
                if fp16 and P.q(x)[0] != 1.0:
                    P.f16s[n.outputs[0]] = P.q(x)[0]
        elif n.op == "ReduceSum" and is_act4(x) and x not in P.rows and g.shape[x][1] >= 2 and n.attr("keepdims", 1) == 1 and \
                (fp16 or P.has_q(n.outputs[0])) and \
                ((len(n.inputs) > 1 and n.inputs[1] and [int(v) % 4 for v in np.asarray(g.consts[n.inputs[1]]).reshape(-1)] == [1])
                 or n.attr("axes") in ([1], [-3])):
            C = g.shape[x][1]
            take(Op("conv", n, [n], [x], n.outputs[0], w=np.ones((1, C, 1, 1), np.float32), wname=None, b=None, kh=1,
                    kw=1, sh=1, sw=1, pads=[0, 0, 0, 0], dw=False, pix=False, act=ACT_NONE, relu=False, add=None,
                    ones=True))
        elif n.op == "Transpose" and x in g.shape and g.shape[x][0] == 1 and (npu_made(x) or input_made(x)) and \
                n.outputs[0] not in outputs and \
                ((len(g.shape[x]) == 3 and list(n.attr("perm", [])) == [0, 2, 1]) or
                 (len(g.shape[x]) == 4 and list(n.attr("perm", [])) == ([0, 3, 1, 2] if x in P.rows else [0, 2, 3, 1]))):
            # [1, M, K] in the rows layout and [1, K, M] as channels are the
            # same NPU tensor (K channels of M pixels): the transpose is free;
            # so are [1, H, W, C] and [1, C, H, W].
            y = n.outputs[0]
            # (not where a reader already planned holds y the other way round: a
            # convolution over the transposed map, a linear layer over the
            # transposed tokens)
            # (or a group normalisation's statistics and depthwise step over it:
            # Kokoro's AdaIN after its LSTM, [1, T, 512] to [1, 512, T])
            maps = any(id(c) in taken and c.op in ("Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool",
                                                   "Resize") for c in cons.get(y, [])) or y in gn_maps
            same = (rows_chw(g.shape[x]) == chw(g.shape[y]) and y not in P.rows) if x in P.rows else \
                chw(g.shape[x]) is not None and rows_chw(g.shape[y]) == chw(g.shape[x]) and not maps
            if not same and not maps and not npu_made(x) and x not in P.rows and chw(g.shape[x]) is not None and \
                    len(g.shape[x]) == 3 and rows_chw(g.shape[y])[0] == chw(g.shape[x])[0] and \
                    np.prod(rows_chw(g.shape[y])[1:]) == np.prod(chw(g.shape[x])[1:]):
                # (the same pixels folded into rows past 2047: the input's
                # NPU tensor takes the token tensor's shape)
                P.fold[x] = rows_chw(g.shape[y])
                same = True
            if same:
                rows_in = x in P.rows
                if not rows_in:
                    P.rows.add(y)
                take(Op("alias", n, [n], [x], y, rows_in=rows_in, rows=not rows_in))
        elif n.op in ("Reshape", "Flatten", "Squeeze", "Unsqueeze") and x in P.rows and npu_made(x) and \
                n.outputs[0] not in outputs and n.outputs[0] in g.shape and len(g.shape[n.outputs[0]]) >= 2 and \
                (rows_chw(g.shape[n.outputs[0]]) == rows_chw(g.shape[x]) or n.outputs[0] in g.psa):
            if n.outputs[0] in g.psa:  # (the merged heads' tokens, held as their map)
                P.fold[x] = rows_chw(g.shape[n.outputs[0]])
            # Token tensors of the same features and tokens ([M, K] and
            # [1, M, K]: a Gemm's input and output reshapes) are one NPU tensor.
            P.rows.add(n.outputs[0])
            take(Op("alias", n, [n], [x], n.outputs[0], rows_in=True, rows=True))
        elif n.op in ("Reshape", "Flatten", "Squeeze", "Unsqueeze") and is_act4(x) and n.outputs[0] not in P.rows and \
                n.outputs[0] in g.shape and chw(g.shape[n.outputs[0]]) == chw(g.shape[x]) and \
                chw(g.shape[x])[1:] == (1, 1):
            take(Op("alias", n, [n], [x], n.outputs[0], rows_in=False))

    # Elementwise ops after what pass 2 put on the NPU (a BatchNormalization
    # after an addition, as ArcFace's blocks end). In int8 only a per-channel
    # scale and shift with an activation after it (YOLOP's BatchNormalization
    # and LeakyReLU after a Concat): alone, each is one more requantization
    # (YOLOE lost 0.006 of cosine to them); with its activation it replaces
    # the round trip through the CPU, which quantizes once too.
    # A squeeze-and-excitation's x * gate in int8 (chan_mul: both to fp16,
    # the product, back to int8) only with int8_gates (--int8-gates,
    # RNPU_INT8_GATES=1; PP-OCRv4's detector: 6% faster): each product is
    # within half a step of its inputs', yet PP-OCR's int8 classifier lost
    # cosine 0.996 -> 0.970 through its nine, for barely any time (OSNet 7.5
    # -> 7.2 ms); on the CPU those products stay float until the next
    # conversion.
    # int8_se16 (--int8-se16): a squeeze-and-excitation block, mean over the
    # map -> 1x1 conv -> ReLU -> 1x1 conv -> HardSigmoid -> x * gate, as one
    # op in fp16 (se16): x to fp16 on the NPU, its mean, the gate and the
    # product in fp16, one quantization at the end, where the CPU's float
    # product is quantized too. The map does not go to the CPU and back, the
    # gate is not int8, and the mean is not requantized at each stage.
    def se16(r):
        if r.op not in ("ReduceMean", "GlobalAveragePool") or (r.op == "ReduceMean" and not reduce_hw(r)):
            return False
        x = r.inputs[0]
        if not npu_made(x) or not P.has_q(x) or not is_act4(x) or x in P.rows:
            return False
        c1 = single_reader(r.outputs[0], "Conv")
        rl = single_reader(c1.outputs[0], "Relu") if c1 is not None else None
        c2 = single_reader(rl.outputs[0], "Conv") if rl is not None else None
        hs = single_reader(c2.outputs[0], "HardSigmoid") if c2 is not None else None
        mu = single_reader(hs.outputs[0], "Mul") if hs is not None else None
        if mu is None or sorted(mu.inputs) != sorted([x, hs.outputs[0]]) or mu.outputs[0] in outputs or \
                not P.has_q(mu.outputs[0]) or id(mu) in taken:
            return False
        for c in (c1, c2):
            if len(c.inputs) < 2 or not g.is_const(c.inputs[1]) or (len(c.inputs) > 2 and c.inputs[2] and
                                                                   not g.is_const(c.inputs[2])) or \
                    np.asarray(g.consts[c.inputs[1]]).shape[2:] != (1, 1) or int(c.attr("group", 1)) != 1:
                return False
        mine = [r, c1, rl, c2, hs, mu]
        ids = {id(m) for m in mine}
        own = [o for o in P.ops if any(id(m) in ids for m in o.members)]
        if any(o.kind not in ("conv", "gapc") or not all(id(m) in ids for m in o.members) for o in own):
            return False
        C, H, W = chw(g.shape[x])
        if not (H <= 16 and W <= 16 and fits_cbuf(C, W, H, W, 0, C, True, True)) and not mean_stages(C, H, W, True)[0]:
            return False
        for o in own:
            P.ops.remove(o)
            for m in o.members:
                taken.discard(id(m))
        take(Op("se16", mu, mine, [x], mu.outputs[0], c1=c1, c2=c2, alpha=float(hs.attr("alpha", 0.2)),
                beta=float(hs.attr("beta", 0.5))))
        return True

    if not fp16 and (int8_se16 or os.environ.get("RNPU_INT8_SE16")):
        for n in list(g.nodes):
            se16(n)

    if not fp16 and not os.environ.get("RNPU_INT8_NO_EW"):  # (a debugging switch)
        elementwise_pass()
        for _ in range(3 if int8_gates or os.environ.get("RNPU_INT8_GATES") else 0):
            if not sum(1 for n in g.nodes if chan_mul(n)):
                break
            elementwise_pass()
    def restep():
        """fp16: the units of what pass 2 cut, joined, pooled, upsampled or
        added before its inputs had theirs. The later passes give a table's
        output, and a product with it, the table's step: RF-DETR's
        x sigmoid(x) before a split, which had handed its readers the
        integers as real values (4096 times too large, past fp16). A view, a
        maximum and an upsampling keep their input's unit; a concat takes its
        inputs' one unit or copies the scaled ones in real values; a sum
        needs one unit, a product's is theirs multiplied. Until nothing
        changes (a split of a concat of a split ...)."""
        def put(t, s):
            if s != 1.0:
                P.f16s[t] = s
            else:
                P.f16s.pop(t, None)
        for _ in range(len(P.ops) + 1):
            before = dict(P.f16s)
            for op in list(P.ops):
                if op.kind == "alias":  # (the same numbers under another name)
                    put(op.out, P.q(op.ins[0])[0])
                elif op.kind == "split":
                    for o in op.outs:
                        put(o, P.q(op.ins[0])[0])
                elif op.kind in ("pool", "up", "chmul"):
                    for t in list(getattr(op, "mids", [])) + [op.out]:
                        put(t, P.q(op.ins[0])[0])
                elif op.kind == "concat":
                    scales = {P.q(t)[0] for t in op.ins}
                    put(op.out, next(iter(scales)) if len(scales) == 1 else 1.0)
                    op.rescale = {t for t in op.ins if P.q(t)[0] != 1.0} if len(scales) > 1 else set()
                elif op.kind == "conv" and op.anchor.op == "Add" and op.members == [op.anchor] and \
                        op.add and not getattr(op, "add_mul", False) and P.q(op.add)[0] != 1.0:
                    # (const_map: the EW stage adds x as it is, and x had real values when this was taken)
                    P.ops.remove(op)
                    _untake(P, op, taken)
                    put(op.out, 1.0)
                elif op.kind == "ew":  # (on integers of one step; taken when an input's was not settled yet)
                    scales = {P.q(t)[0] for t in op.ins}
                    if len(scales) > 1 or (scales != {1.0} and op.anchor.op in ("Floor", "Ceil")):
                        P.ops.remove(op)
                        _untake(P, op, taken)
                        put(op.out, 1.0)
                        continue
                    put(op.out, scales.pop())
                elif op.kind == "add" and len(op.ins) == 2:
                    sa, sb = P.q(op.ins[0])[0], P.q(op.ins[1])[0]
                    so = sa * sb if op.mul else max(sa, sb)
                    if so != 1.0 and float((amax or {}).get(op.out, 8.0)) / so > 30000.0:
                        # (integers past fp16: the CPU's)
                        P.ops.remove(op)
                        _untake(P, op, taken)
                        put(op.out, 1.0)
                        continue
                    put(op.out, so)  # (the finer converted, emit)
            if P.f16s == before:
                break

    def fuse_sums():
        """fp16: a sum the NPU makes of a convolution's (or linear layer's)
        output that nothing else reads goes into that convolution's EW stage:
        no pass of its own through the memory, and the convolution's result
        is not rounded to fp16 before the addition. Only here, once restep()
        has settled every unit: the EW stage adds the other operand's numbers
        as they are, and a map cut out of a lookup table's output (YOLO11's
        attention block, a Split) is known to hold multiples of the table's
        step only after the passes above. Of two convolutions the one that
        runs last. Only convolutions by weights, as they are tested: no
        depthwise one (with an addend it hangs the NPU, measured), no
        transposed or dilated one, no mean or copy the planner made."""
        made = {op.out: op for op in P.ops if op.kind == "conv"}
        for s in sorted((op for op in P.ops if op.kind == "add" and not op.mul and len(op.ins) == 2),
                        key=lambda op: order[id(op.anchor)]):
            if s.out in apart or any(P.q(t)[0] != 1.0 for t in (*s.ins, s.out)):
                continue
            cands = []
            for t, other in (s.ins, s.ins[::-1]):
                c = made.get(t)
                if c is None or t == other or t in apart or readers(t) != 1 or c.rows != s.rows or \
                        not any(m.op in ("Conv", "MatMul", "Gemm") for m in c.members) or c.act != ACT_NONE or \
                        c.relu or c.add is not None or c.dw or c.pix or any(
                            getattr(c, a, None) for a in ("prelu", "lut_step", "gap", "ones", "ident", "copy", "gn", "dil",
                                                          "deconv", "row_scale", "col_scale", "post_mul")):
                    continue
                cands.append((order[id(c.anchor)], c, other))
            if not cands:
                continue
            _, c, other = max(cands, key=lambda k: k[0])
            P.ops.remove(c)
            P.ops[P.ops.index(s)] = c
            c.members, c.anchor = c.members + s.members, s.anchor
            c.ins, c.add, c.out, c.relu = [c.ins[0], other], other, s.out, s.relu
            made[c.out] = c

    if fp16:
        restep()
        elementwise_pass()
        # Each pass can put what the other waits for on the NPU (a SnakeBeta's
        # x + a sin^2 once its per-channel multiply is there): until neither
        # takes more (a recurrent network step by step alternates for every
        # step, legal._recurrent).
        for _ in range(64):
            restep()
            took = sum(1 for n in g.nodes if f16_binary(n) or chan_mul(n))
            if not took:
                break
            elementwise_pass()
        restep()
        fuse_sums()

    # 3. Views: concat inputs and split outputs are slices of one buffer, at
    #    channel offsets in multiples of 16, all with one quantization. Drop
    #    any concat / split that cannot be one.
    npu_out = {op.out for op in P.ops if op.out} | {o for op in P.ops if op.kind == "split" for o in op.outs}
    settle_layouts(P)
    # A tensor an NPU op writes occupies [off, off + C) of its root buffer;
    # two writes there must not overlap (a concat slot over a split slice
    # still read later). A concat input that would make them is copied into
    # its slot instead, by an identity convolution.
    # So does one the CPU makes: it is brought over whole.
    gone = set()  # concats and splits that turned out to be no views

    def from_cpu():
        ops = [op for op in P.ops if id(op) not in gone]
        made = {op.out for op in ops if op.out} | {o for op in ops if op.kind == "split" for o in op.outs} | \
            {d for op in ops for _, d in getattr(op, "copies", [])}
        return {P.resolve(t) for op in ops if op.kind in ("concat", "split") for t in getattr(op, "slot_ins", op.ins)} - made

    def channels(t):
        return (tchw(P, t) or (1,))[0]

    def writes_overlap(V, extra=()):
        spans = collections.defaultdict(list)
        written = [t for op in P.ops for t, _ in npu_writes(op, fp16)] + list(extra) + sorted(from_cpu())
        for t in dict.fromkeys(written):
            root, off = V.find(t)
            spans[root].append((off, off + channels(t), t))
        for items in spans.values():
            items.sort()
            for (a0, a1, ta), (b0, b1, tb) in zip(items, items[1:]):
                if b0 < a1:
                    return ta, tb
        return None

    def inside(V):
        """Whether every slice lies within its buffer: joining a slice of
        another tensor makes one buffer of both, and the second half of a
        map, joined first, would have the rest of the join past its end."""
        for t in V.parent:
            root, off = V.find(t)
            if off + tchw(P, t)[0] > tchw(P, root)[0]:
                return False
        return True

    split_outs = {o for op in P.ops if op.kind == "split" for o in op.outs}
    keep = []
    for op in P.ops:
        if op.kind == "concat":
            offs, off = [], 0
            for t in op.ins:
                offs.append(off)
                off += g.shape[t][1]
            good = op.out not in apart and all(o % atom == 0 for o in offs) and all(t in npu_out for t in op.ins) and \
                len(set(op.ins)) == len(op.ins)
            op.copies = []
            if good:
                for attempt in range(2):
                    trial = Views(P.alias)
                    trial.parent, trial.off = dict(P.views.parent), dict(P.views.off)
                    srcs = []
                    for t, o in zip(op.ins, offs):
                        # (an alias is made in the buffer of the tensor it stands for)
                        if (attempt == 1 and t in split_outs) or t in getattr(op, "rescale", ()) or t in P.alias:
                            d = t + ":slot"
                            g.shape[d] = g.shape[t]
                            if fp16:  # (the join's unit)
                                P.f16s[d] = P.q(op.out)[0]
                            srcs.append((t, d))
                            t = d
                        if not trial.link(t, op.out, o):
                            srcs = None
                            break
                    if srcs is None:
                        continue
                    op.copies = srcs
                    if inside(trial) and writes_overlap(trial) is None:
                        break
                    op.copies = []
                else:
                    good = False
            if not good:
                op.copies = []
                gone.add(id(op))
                _untake(P, op, taken)
                continue
            if op.copies:
                if fp16:  # (a slot holds its concat's unit)
                    for _, d in op.copies:
                        P.f16s[d] = P.q(op.out)[0]
                rep = dict(op.copies)
                op.slot_ins = [rep.get(t, t) for t in op.ins]
            else:
                op.slot_ins = list(op.ins)
            for t, o in zip(op.slot_ins, offs):
                P.views.link(t, op.out, o)
            op.offs = offs
        elif op.kind == "split":
            offs, off = [], getattr(op, "start", 0)
            for t in op.outs:
                offs.append(off)
                off += tchw(P, t)[0]  # (a token tensor's channels are its last axis)
            if not all(o % atom == 0 for o in offs):
                gone.add(id(op))
                _untake(P, op, taken)
                continue
            trial = Views(P.alias)
            trial.parent, trial.off = dict(P.views.parent), dict(P.views.off)
            if not all([trial.link(t, P.resolve(op.ins[0]), o) for t, o in zip(op.outs, offs)]):
                gone.add(id(op))  # (slices that already lie elsewhere)
                _untake(P, op, taken)
                continue
            P.views = trial
            op.offs = offs
        keep.append(op)
    P.ops = keep

    def undo(t):
        """A concat in t's buffer goes to the CPU: the last that takes one of
        the two tensors t itself, or else only slices of them. There is one:
        a split writes nothing, so without a concat a buffer has one writer."""
        concats = [op for op in P.ops if op.kind == "concat"]
        root = P.views.find(t[0])[0]
        victim = ([op for op in concats if t[0] in op.slot_ins or t[1] in op.slot_ins] or
                  [op for op in concats if P.views.find(op.out)[0] == root])[-1]
        to_cpu(victim)

    def to_cpu(op):
        P.ops.remove(op)
        _untake(P, op, taken)
        P.views = Views(P.alias)
        for op in P.ops:
            if op.kind == "concat":
                for s, o in zip(op.slot_ins, op.offs):
                    P.views.link(s, op.out, o)
            elif op.kind == "split":
                for s, o in zip(op.outs, op.offs):
                    P.views.link(s, P.resolve(op.ins[0]), o)
            elif op.kind == "linear_split":
                for part, o in zip(op.parts, op.offs):
                    P.views.link(part.out, op.out, o)
    while (clash := writes_overlap(P.views)) is not None:
        undo(clash)

    # 4. One quantization per group of tensors a view, pool or upsample joins.
    uf = UnionFind()

    def join(a, b):
        uf.union(P.resolve(a), P.resolve(b))  # (an alias has the scale of the tensor it stands for, see Plan.q)
    for op in P.ops if not fp16 else []:
        if op.kind == "concat":
            for t in op.slot_ins:
                join(op.out, t)
        elif op.kind == "split":
            for t in op.outs:
                join(op.ins[0], t)
        elif op.kind in ("pool", "up"):
            join(op.ins[0], op.out)
            for t in getattr(op, "mids", []):
                join(op.ins[0], t)
        elif op.kind == "conv" and getattr(op, "copy", False) and op.act == ACT_NONE and not op.relu and \
                getattr(op, "add", None) is None:
            join(op.ins[0], op.out)  # (a pixel shuffle keeps the values)
        # (the tensors ir.fusion_blocks adds: the quantization of their rnpu_q)
        for m in getattr(op, "members", []) or []:
            if m.attr("rnpu_q", None) and op.out and P.has_q(m.attr("rnpu_q")):
                uf.union(m.attr("rnpu_q"), op.out)
    for op in P.ops:  # a sigmoid's range is [0, 1], whatever calibration saw
        if op.kind == "conv" and op.act == ACT_SIGMOID:
            P.quant[op.out] = (1.0 / 255.0, 0)
    groups = collections.defaultdict(list)
    for t in list(uf.parent):
        groups[uf.find(t)].append(t)
    for members in groups.values():
        if len(members) < 2:
            continue
        qs = [P.q(t) for t in members if P.has_q(t)]
        if not qs:
            die(f"{members[0]}: no calibration range")
        lo = min((0 - zp) * s for s, zp in qs)
        hi = max((255 - zp) * s for s, zp in qs)
        sq = qparams(lo, hi)
        for t in members:
            P.quant[t] = sq

    # 5. A convolution writes its channels rounded up (npu_writes): in a shared
    #    buffer that runs into the next slice. Harmless if that slice is
    #    written later (it overwrites what spilled); a concat whose slice
    #    would be clobbered after it was written falls back to the CPU. That
    #    counts whatever writes: an operator, a concat's copies into its slots
    #    (made where the concat is, after its other inputs), and the CPU, whose
    #    tensors come over when they are first needed.
    #    First of all, a part lies in its buffer as the operators see it.
    while True:
        if (op := _misplaced(P, from_cpu())) is not None:
            to_cpu(op)
        elif (bad := _written_over(P, order, from_cpu())) is not None:
            undo(bad)
        else:
            break
    # Convolutions the CPU alone reads (no activation, no addend, not a slice
    # of a shared buffer): each output channel can have its own step and zero
    # point (P.pc_out, filled by the caller from a channel-wise calibration),
    # as the DPU's multiplier is per channel and the CPU undoes it. A pose
    # head's coordinates and visibilities, or a box's 64 bins, share one
    # otherwise.
    outer = {t for op in P.ops if op.kind != "alias" for t in ([op.out] if op.out else []) + list(getattr(op, "outs", []))}
    for op in P.ops if pc_outputs and not fp16 else []:
        if op.kind == "conv" and op.act == ACT_NONE and not op.relu and op.add is None and not op.pix and \
                op.out not in P.rows and P.views.find(op.out)[0] == op.out and \
                not any(P.views.find(t)[0] == op.out for t in outer if t != op.out) and \
                all(id(c) not in taken for c in cons.get(op.out, [])) and not any(
                    getattr(op, a, None) for a in ("prelu", "deconv", "gap", "ones", "ident", "gn", "row_scale",
                                                   "col_scale", "post_mul")):
            op.pc = True
    for op in P.ops:
        op.order = order[id(op.anchor)]
        for n in op.members:
            P.member_of[id(n)] = op
        P.by_anchor[id(op.anchor)] = op
    check_layouts(P)
    check_units(P)
    check_members(P)
    return P


def npu_writes(op, fp16):
    """[(tensor, how many channels at a time)] of what op writes itself: a
    convolution's kernels run in groups of 32 (fp16: 16), a depthwise one's
    channels in twice that, all else writes whole atoms. The last group runs
    past the tensor's own channels."""
    wa, atom = (16, 8) if fp16 else (32, 16)
    if getattr(op, "dw", False) or op.kind == "gapc" or (op.kind == "ln" and op.beta is not None and np.any(op.beta != 0)):
        wa *= 2  # (depthwise, or ending in one: the last mean of a large map, LayerNorm's shift)
    if op.kind == "concat":
        return [(d, wa) for _, d in getattr(op, "copies", [])]
    if op.kind == "linear_split":
        return [(part.out, wa) for part in op.parts]
    if op.kind in ("alias", "split", "matmul") or (op.kind == "attention" and not getattr(op, "heads", None)):
        return []
    return [(op.out, atom if op.kind in ("pool", "add", "up", "ew", "newton", "chmul", "gated", "stream_add", "se16")
             else wa)]


def npu_operands(op):
    """[(tensor, rows)] of what op reads as NPU tensors, and of what it
    writes. (A product of two activations takes and leaves them on the CPU,
    as attention does where its heads are not a token tensor's channels.)"""
    if op.kind == "matmul" or (op.kind == "attention" and not getattr(op, "heads", None)):
        return [], []
    ins = op.ins[:1] if op.kind == "attention" else list(op.ins)  # (K and V are repacked on the CPU)
    if getattr(op, "pix", False):
        ins = ins[1:]  # (the image's own bytes)
    if getattr(op, "add", None) and op.add not in ins:
        ins.append(op.add)
    rows_in = op.rows if op.kind != "alias" else op.rows_in
    return [(t, rows_in) for t in ins], [(t, op.rows) for t in ([op.out] if op.out else []) + list(getattr(op, "outs", []))]


def one_layout(shape):
    """Whether a tensor's rows layout is its channels-first one: a [M, K]
    is only ever K channels, a single number has none."""
    return len(shape) == 2 or int(np.prod(shape)) == 1


def settle_layouts(P):
    """The one place that decides how each tensor lies in the NPU's memory:
    as the operator that makes it writes it. An operator that reads it the
    other way round gets a copy of its own (P.relaid), which the emission
    converts through the CPU. The passes above take operators one by one,
    each by what it knew of its neighbours then: a convolution over a tensor
    a linear layer turned out to make, a linear layer over what a pooling
    made later. P.rows, their note of it, is right for every tensor after
    this."""
    g, made = P.g, {}
    for op in P.ops:
        made.update(npu_operands(op)[1])
    for t, rows in made.items():
        (P.rows.add if rows else P.rows.discard)(t)
    for op in P.ops:
        for t, rows in npu_operands(op)[0]:
            if rows == (t in P.rows) or one_layout(g.shape[t]):
                continue
            c = f"{t}::{'rows' if rows else 'chw'}"
            if c not in P.relaid:
                P.relaid[c] = t
                g.shape[c] = list(g.shape[t])
                if rows:
                    P.rows.add(c)
                if P.fp16:
                    P.f16s[c] = P.q(t)[0]
                elif P.has_q(t):
                    P.quant[c] = P.q(t)
                if P.resolve(t) in P.f16t:
                    P.f16t.add(c)
            if op.kind == "alias" and t in P.fold:
                P.fold[c] = P.fold[t]
            op.ins = [c if i == t else i for i in op.ins]
            if getattr(op, "add", None) == t:
                op.add = c
            if getattr(op, "heads", None):
                op.heads["q"] = (c,) + tuple(op.heads["q"][1:])
            if op.kind == "alias":
                P.alias[op.out] = c


# What an ONNX operator can only mean, whatever the pass that took it said.
CHANNELS_FIRST = {"Conv", "ConvTranspose", "MaxPool", "AveragePool", "GlobalAveragePool", "BatchNormalization",
                  "InstanceNormalization", "Resize", "DepthToSpace", "SpaceToDepth"}
TOKEN_ROWS = {"MatMul", "LayerNormalization"}


# fp16: what an operator takes its inputs' units to be. A lookup table's output holds multiples of its step, and
# a view, a copy or a maximum of it still does. "any": the emission takes each input's unit into its weights or
# multipliers, or converts it (or the CPU does, on the way). "real": values as they are. "one": one unit for all
# inputs and the output. "sum": as `add` converts them.
UNITS = {"conv": "any", "ksplit": "any", "linear_split": "any", "gapc": "any", "ln": "any", "chmul": "any",
         "attention": "any", "matmul": "any", "concat": "any", "alias": "one", "split": "one", "pool": "one",
         "up": "one", "ew": "one", "add": "sum", "softmax": "real", "newton": "real", "gated": "real",
         "se16": None, "stream_add": None}  # (int8 models only)


def check_units(P):
    """Every operator finds its inputs in the units, and in an int8 model in
    the number format, it was planned for: both are settled while the passes
    run, one operator after the other."""
    def wrong(op, t, what):
        die(f"{op.anchor.name} ({op.kind}): {t} {what} (a fault of the compiler)")
    for op in P.ops:
        if op.kind not in UNITS:
            die(f"{op.kind}: an operator without a rule for its inputs' units (a fault of the compiler)")
        outs = ([op.out] if op.out else []) + list(getattr(op, "outs", []))
        if not P.fp16:
            for k, t in enumerate(op.ins):
                if op.kind in ("ln", "alias", "matmul") or (op.kind == "attention" and k):
                    continue  # (either format, or read by the CPU)
                if (P.resolve(t) in P.f16t) != (op.kind == "stream_add" and k == 0):
                    wrong(op, t, "is in another number format than it is read in")
            continue
        rule, u = UNITS[op.kind], [P.q(t)[0] for t in op.ins]
        for t, s in zip(op.ins, u):
            if (rule == "real" and s != 1.0) or (rule == "one" and s != u[0]) or rule is None:
                wrong(op, t, f"holds multiples of {s:g}, read as {'values' if rule == 'real' else f'multiples of {u[0]:g}'}")
        for t in outs:
            s = P.q(t)[0]
            if op.kind in ("conv", "linear_split"):
                conv = op if op.kind == "conv" else op.parts[0]
                want = getattr(conv, "lut_step", None) or 1.0
                if op.kind == "conv" and op.add and not getattr(op, "add_mul", False) and P.q(op.add)[0] != 1.0:
                    wrong(op, op.add, f"holds multiples of {P.q(op.add)[0]:g}, added as values")
            elif rule == "sum":
                want = u[0] * u[1] if op.mul else max(u)
            elif op.kind == "concat":
                want = u[0] if len(set(u)) == 1 else 1.0
            else:
                want = u[0] if rule == "one" or op.kind == "chmul" else 1.0
            if s != want:
                wrong(op, t, f"is taken to hold multiples of {s:g}, and is made in multiples of {want:g}")


def check_members(P):
    """A tensor merged away inside an operator (a convolution's output before
    the activation folded into it) is read by nothing else. `renamed`: one the
    operator does write, under another name, which its reader then takes."""
    readers = P.g.consumers()
    of = {id(n): op for op in P.ops for n in op.members}
    for op in P.ops:
        own = {id(n) for n in op.members}
        kept = {op.out} | set(getattr(op, "outs", []))
        for t in (o for n in op.members for o in n.outputs if o and o not in kept):
            new = getattr(op, "renamed", {}).get(t)
            if t in P.g.outputs or any(id(c) not in own and not (new and id(c) in of and new in of[id(c)].ins)
                                       for c in readers.get(t, [])):
                die(f"{op.anchor.name} ({op.kind}): {t} is still read, and nothing makes it (a fault of the compiler)")


def check_layouts(P):
    """No file is written in which an operator reads a tensor in another
    layout than it was made in, or works in one its ONNX operator does not
    have."""
    made = {}
    for op in P.ops:
        for t, rows in npu_operands(op)[1]:
            made[t] = rows
    for op in P.ops:
        ins, outs = npu_operands(op)
        for t, rows in ins + outs:
            if one_layout(P.g.shape[t]):
                continue
            if rows != (t in P.rows) or rows != made.get(t, rows):
                die(f"{op.anchor.name} ({op.kind}): {t} is taken as {'token rows' if rows else 'channels first'}, "
                    f"but lies the other way round in the NPU's memory (a fault of the compiler)")
        if op.kind == "alias" and not one_layout(P.g.shape[op.out]) and not one_layout(P.g.shape[op.ins[0]]) and \
                (op.rows_in != op.rows) != (op.anchor.op == "Transpose"):
            die(f"{op.anchor.name}: a free {op.anchor.op} {'between two layouts' if op.rows_in != op.rows else 'within one layout'} "
                f"(a fault of the compiler)")
        for m in op.members if ins and op.kind not in ("alias", "attention") else []:
            if m.op in (CHANNELS_FIRST if op.rows else TOKEN_ROWS) and not one_layout(P.g.shape[m.outputs[0]]):
                die(f"{m.name}: {m.op} planned over {'token rows' if op.rows else 'channels first'} "
                    f"(a fault of the compiler)")


def _misplaced(P, from_cpu):
    """The rule for a tensor in another's buffer (a Concat's part, a Split's):
    what writes it, or the CPU's copy, writes it there, under its own name, with
    the buffer's place, picture size, channels and unit. A concat or split of
    which that is not true, or None."""
    made = {op.out for op in P.ops if op.kind != "alias"} | {o for op in P.ops if op.kind == "split" for o in op.outs} | \
        {d for op in P.ops for _, d in getattr(op, "copies", [])} | set(from_cpu)
    for op in P.ops:
        if op.kind not in ("concat", "split"):
            continue
        whole = op.out if op.kind == "concat" else P.resolve(op.ins[0])
        (root, off), (C, H, W) = P.views.find(whole), tchw(P, whole)
        parts = op.slot_ins if op.kind == "concat" else op.outs
        for t, o in zip(parts, op.offs):
            c, h, w = tchw(P, t)
            if t in P.alias or t not in made or whole not in made or P.views.find(t) != (root, off + o) or (h, w) != (H, W) or \
                    o + c > C or P.q(t) != P.q(whole) or (t in P.f16t) != (whole in P.f16t):
                return op
        if op.kind == "concat" and [o + tchw(P, t)[0] for t, o in zip(parts, op.offs)] != list(op.offs[1:]) + [C]:
            return op
    return None


def _written_over(P, order, from_cpu):
    """(tensor, other) where the later written tensor spills over the other, or None."""
    atom = 8 if P.fp16 else 16
    written = collections.defaultdict(list)

    def add(t, at, group):
        root, off = P.views.find(t)
        c = (tchw(P, t) or (1,))[0]
        written[root].append((off, align(c, group), at, t))
    for op in P.ops:
        at = order[id(op.anchor)]
        for k, (t, at_a_time) in enumerate(npu_writes(op, P.fp16)):
            add(t, (at, k), at_a_time)
    first = {}  # a tensor of the CPU comes over before the first operator that takes it
    for op in P.ops:
        for t in map(P.resolve, op.ins):
            first[t] = min(first.get(t, len(order)), order[id(op.anchor)])
    for t in sorted(from_cpu):
        add(t, (first.get(t, 0), -1), atom)
    bad = None
    for items in written.values():
        for off, ext, at, t in items:
            for off2, _, at2, t2 in items:
                if t2 != t and off < off2 < off + ext and at2 < at:
                    bad = (t, t2)
    return bad


def clashes(model):
    """The rule for tensors that share a buffer, checked in a finished file: of
    any two nodes that write into one, the later owns every channel it writes,
    rounding included, both hold the buffer's unit where it is read as one, and
    what is read has been written.
    [(what is wrong, the writer's tensor, the other tensor)]"""
    T, out, before = model["tensors"], [], collections.defaultdict(list)

    def place(t):
        root = T[t].get("root", -1)
        return (t, 0) if root < 0 else (root, T[t]["off"])
    for nd in model["nodes"]:
        for t in nd["in"]:
            if t < 0 or T[t].get("where") != "npu" or T[t].get("fmt") not in ("f16", "i8"):
                continue
            (root, off), c = place(t), T[t]["c"]
            if len({k for _, o0, o1 in before[root] for k in range(max(o0, off), min(o1, off + c))}) < c:
                out.append(("a part that nothing writes", T[t]["name"], T[root]["name"]))
        if nd["op"] == "NpuToCpu" or not (nd["op"].startswith("Npu") or nd["op"] == "CpuToNpu"):
            continue
        for t in nd["out"]:
            if t < 0 or T[t].get("where") != "npu":
                continue
            (root, off), c, f16 = place(t), T[t]["c"], T[t]["fmt"] == "f16"
            atom = 8 if f16 else 16
            exact = nd["op"] in ("NpuPool", "NpuAdd", "NpuUpsample", "CpuToNpu")
            own, end = off + align(c, atom), off + align(c, atom if exact else 4 * atom if nd.get("depthwise") else 2 * atom)
            for u, o0, o1 in before[root]:
                if u != t and o0 < own and off < o1:
                    out.append(("two tensors in one place", T[t]["name"], T[u]["name"]))
                if u != t and own < o1 and o0 < end and own < end:
                    out.append(("written over", T[t]["name"], T[u]["name"]))
            before[root].append((t, off, own))
    for t, e in enumerate(T):
        if e.get("where") == "npu" and e["fmt"] == "f16" and e.get("root", -1) >= 0 and e["q"][0] != T[e["root"]]["q"][0]:
            out.append(("another unit", e["name"], T[e["root"]]["name"]))
    return out


TOO_LARGE = "an addend too large beside the convolution's own values"


def refused(model):
    """What the runtime would refuse when it loads the finished file (model.cc, conv.cc): shapes, formats and
    units that do not belong together, and what no register holds. [(the node's output, what is wrong)]"""
    T, out = model["tensors"], []
    differs = lambda a, b: abs(float(a) / float(b) - 1.0) > 1e-6  # noqa: E731
    for nd in model["nodes"]:
        op = nd["op"]
        if op not in ("NpuConv", "NpuPool", "NpuUpsample", "NpuAdd"):
            continue
        x, y = T[nd["in"][0]], T[nd["out"][0]]
        second = T[nd["in"][1]] if len(nd["in"]) > 1 and nd["in"][1] >= 0 else None
        why = []
        if op == "NpuConv":
            f16, act, factors = bool(nd.get("fp16")), nd["act"], nd.get("row_scale") or nd.get("col_scale")
            table = act not in (ACT_NONE, ACT_RELU, ACT_LEAKY)
            (kh, kw), (dh, dw), p = (nd["kh"], nd["kw"]), nd.get("dil", [1, 1]), nd["pads"]
            if "pixels" not in nd and [nd["in_c"], nd["in_h"], nd["in_w"]] != [x["c"], x["h"], x["w"]]:
                why.append("the input's shape")
            if nd["out_c"] != y["c"]:
                why.append("the output's channels")
            if not nd.get("deconv") and "max_pool" not in nd and \
                    [(nd["in_h"] + p[0] + p[1] - (kh - 1) * dh - 1) // nd["sh"] + 1,
                     (nd["in_w"] + p[2] + p[3] - (kw - 1) * dw - 1) // nd["sw"] + 1] != [y["h"], y["w"]]:
                why.append("the output's shape")
            if ("pixels" not in nd and (x["fmt"] == "f16") != f16) or (y["fmt"] == "f16") != f16:
                why.append("a tensor in another format")
            if f16 and table and (not nd.get("lut_step") or differs(y["q"][0], nd["lut_step"])):
                why.append("a table's output in another unit than its step")
            if f16 and nd["add"] and (second is None or y["q"][0] != 1.0 or (not nd.get("add_mul") and second["q"][0] != 1.0)):
                why.append("an addend or its sum in another unit than 1")
            if not f16 and nd["add"]:  # (computeAddendConvert: 16 bits for the addend's step in the largest channel's)
                unit = nd["in_q"][0] * max(list(nd.get("w_scales") or []) or [nd["w_q"][0]]) * (0.5 if nd.get("w_scales") else 1.0)
                if nd["add_q"][0] > 32767 * unit:
                    why.append(TOO_LARGE)
            if factors and (f16 or nd["add"] or nd.get("deconv") or nd.get("prelu") or act != ACT_NONE):
                why.append("factors per row or column beside an activation or an addend")
            if not (1 <= kh <= 16 and 1 <= kw <= 16 and 1 <= nd["sh"] <= 7 and 1 <= nd["sw"] <= 7 and max(dh, dw) <= 31):
                why.append("a kernel past 16, a stride past 7 or a dilation past 31")
        else:
            if x["fmt"] != y["fmt"] or (second is not None and second["fmt"] != y["fmt"]):
                why.append("tensors in different formats")
            if x["c"] != y["c"]:
                why.append("another number of channels")
            if y["fmt"] == "f16":
                both = [float(t["q"][0]) for t in (x, second) if t is not None]
                want = both[0] * both[1] if nd.get("mul") else both[0]
                if differs(y["q"][0], want) or (not nd.get("mul") and len(set(both)) > 1):
                    why.append("units that do not belong together")
        out += [(y["name"], w) for w in why]
    return out


def _untake(P, op, taken):
    for n in op.members:
        taken.discard(id(n))


def table_room(P, amax):
    """fp16: how far past the sample's largest value each lookup table's output
    still is a number, [(factor, tensor)], the least first. Its integers end at
    65504; an activation that goes further on a real input is infinite, and the
    model's outputs NaN."""
    out = []
    for op in P.ops:
        s = getattr(op, "lut_step", None)
        if s and op.act not in (ACT_SIGMOID, ACT_TANH, ACT_HARDSIGMOID, ACT_EXP) and amax.get(op.out):  # (those end at 1)
            out.append((65504.0 * s / float(amax[op.out]), op.out))
    return sorted(out)


def _f16(a):
    return np.ascontiguousarray(np.asarray(a, np.float32).astype(np.float16)).view(np.uint16).tobytes()


def _bf16(a):
    u = np.ascontiguousarray(np.asarray(a, np.float32)).view(np.uint32).astype(np.uint64)
    return ((u + 0x7fff + ((u >> 16) & 1)) >> 16).astype(np.uint16).tobytes()


def _conv16(C, H, W, OC, w, bias=None, bf16=False, add=False, mul=False, dw=False):
    """A 1x1 convolution's attributes from explicit weights (OC, C), or (C,)
    depthwise: fp16, or bf16 throughout; with `add`, + (or, `mul`, *) a
    second tensor of the output's shape."""
    w = np.asarray(w, np.float32)
    wl = w.reshape(1, 1, -1) if dw else w.reshape(OC, 1, 1, C)
    b = np.zeros(OC, np.float32) if bias is None else np.asarray(bias, np.float32).reshape(OC)
    a = dict(in_h=H, in_w=W, in_c=C, out_c=OC, kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0], depthwise=int(dw), relu=0,
             act=0, act_alpha=0.0, act_beta=0.0, add=int(add), fp16=1, in_q=[1.0, 0], out_q=[1.0, 0], w_q=[1.0, 0],
             w_scales=[], w_zps=[], weights=(_bf16 if bf16 else _f16)(wl),
             bias=np.ascontiguousarray(b, "<f4").tobytes())
    if add:
        a["add_q"] = [1.0, 0]
    if mul:
        a["add_mul"] = 1
    if bf16:
        a["bf16"] = 1
    return a


def layernorm_steps(K, H, W, eps, gamma=None, beta=None, wide=True, amax=None):
    """LayerNorm over the K channels of H x W tokens, as NPU nodes: the
    vendor runtime's recipe (its fp16 SigLIP's exNorm), from RCDL's layers.

        nm = conv(x; -1/K)                      the negated mean (16 channels)
        d  = conv(nm; 1) + x                    x - mean
        s  = d * d                              as bf16 (past fp16's range)
        v  = conv_bf16(s; 1) + K eps            sum of squares (8+ channels:
                                                Newton runs on the whole atom)
        y0 = 0x5f37 - (bits(v) >> 1)            1 / sqrt(v) to 4% (int16 trick)
        y  = y (1.5 - 0.5 v y^2), twice         to fp16's precision
        out = conv(y; sqrt(K) gamma) * d [+ beta]

    Without `wide` (inputs whose squares fit fp16: the sample's |x| under
    100), the squares, their mean and the Newton steps stay in fp16 and its
    11-bit mantissa (0x59ba is fp16's constant): bf16's 8 bits put 0.1% into
    every 1/sqrt (NeuFlow: cosine 0.99910 against 0.99967 on the CPU). The
    mean is taken times s = 4^k, s * 4 amax^2 under 8192 (a variance is at
    most 4 amax^2): small variances stay clear of fp16's subnormals (EdgeSAM's
    decoder lost 2e-4 of cosine to them), and sqrt(s), a power of two, goes
    into the last weights.

    Returns [(op, input keys, output key, attributes)] over the keys x, y
    and internal ones, and {internal key: channels}."""
    g = np.ones(K) if gamma is None else np.asarray(gamma, np.float64).reshape(K)
    s = 1.0
    if not wide:
        s = 4.0 ** int(np.floor(np.log(8192.0 / (4.0 * max(float(amax or 100.0), 1e-3) ** 2)) / np.log(4.0)))
    w_bc = np.zeros((K, 16))
    w_bc[:, 0] = 1.0
    w_out = np.zeros((K, 8))
    w_out[:, 0] = (np.sqrt(K) if wide else np.sqrt(s)) * g
    steps = [
        ("NpuConv", ["x"], "nm", _conv16(K, H, W, 16, np.full((16, K), -1.0 / K))),
        ("NpuConv", ["nm", "x"], "d", _conv16(16, H, W, K, w_bc, add=True)),
        ("NpuAdd", ["d", "d"], "s", dict(a_q=[1.0, 0], b_q=[1.0, 0], out_q=[1.0, 0], relu=0, mul=1, bf16=int(wide))),
        # wide: the sum (weights 1, + K eps) in bf16; else the mean (1 / K, + eps) in fp16
        ("NpuConv", ["s"], "v", _conv16(K, H, W, 16, np.ones((16, K)), bias=np.full(16, K * eps), bf16=True) if wide
         else _conv16(K, H, W, 16, np.full((16, K), s / K), bias=np.full(16, eps * s))),
        ("NpuDpu", ["v"], "y0", dict(data_format=0x24000011, rdma_mode=0xf821, bs_cfg=0x42, bs_alu=0,
                                     bs_mul=0xffff0100, bn_cfg=0x20050, bn_alu=0x5f37 if wide else 0x59ba, bn_mul=0,
                                     ew_cfg=0x383, out_scale=1)),
    ]
    for it in range(2):  # (the second step is at fp16's precision already: measured 7e-4, a third 8e-4)
        y, yn, bf = f"y{it}", f"y{it + 1}", it == 0 and wide  # (wide: y0 holds bf16 bits, the first step in bf16)
        base = dict(data_format=0x4c000003 if bf else 0x48000002, bs_alu=0, bn_cfg=0x53, bn_alu=0, bn_mul=0,
                    ew_cfg=0x108003c4, out_scale=0x10001)
        steps += [
            ("NpuDpu", ["v", y], "t1", dict(base, rdma_mode=0x1f869 if wide else 0x17849, bs_cfg=0x42,
                                            bs_mul=0xbf000000 if bf else 0xb8000000)),
            ("NpuDpu", ["t1", y], "t2", dict(base, rdma_mode=0x17849, bs_cfg=0x53, bs_mul=0)),
            ("NpuDpu", ["t2", y], yn, dict(base, rdma_mode=0x17849, bs_cfg=0x20050, bs_alu=0x3fc00000, bs_mul=0)),
        ]
    shift = beta is not None and np.any(np.asarray(beta) != 0)
    steps.append(("NpuConv", ["y2", "d"], "yb" if shift else "y", _conv16(8, H, W, K, w_out, add=True, mul=True)))
    if shift:
        steps.append(("NpuConv", ["yb"], "y", _conv16(K, H, W, K, np.ones(K), bias=beta, dw=True)))
    chans = dict(nm=16, d=K, s=K, v=16, y0=8, y1=8, y2=8, t1=8, t2=8)
    if shift:
        chans["yb"] = K
    return steps, chans


def newton_steps(fn, C):
    """1 / x (x > 0) or sqrt(x) (x >= 0) of a map, fp16: a first guess from
    the bits (int16), Newton steps for 1 / x or 1 / sqrt(x), and for the root
    x times that. [(inputs, output, attributes)] over x, y and internal keys,
    all of the map's shape."""
    base = dict(data_format=0x48000002, rdma_mode=0x17849, bn_cfg=0x53, bn_alu=0, bn_mul=0, ew_cfg=0x108003c4,
                out_scale=0x10001)
    guess = dict(rdma_mode=0xf821, bs_cfg=0x42, bn_cfg=0x20050, bn_mul=0, ew_cfg=0x383, out_scale=1, bs_alu=0)
    steps = []
    if fn == "Reciprocal":
        steps.append((["x"], "r0", dict(guess, data_format=0x24000001, bs_mul=0xffff0000, bn_alu=0x7800)))
        for it in range(3):
            r, rn = f"r{it}", "y" if it == 2 else f"r{it + 1}"
            steps += [(["x", r], "t", dict(base, bs_cfg=0x42, bs_alu=0, bs_mul=0xbc000000)),
                      (["t", r], rn, dict(base, bs_cfg=0x20050, bs_alu=0x40000000, bs_mul=0))]
        return steps
    steps.append((["x"], "r0", dict(guess, data_format=0x24000011, bs_mul=0xffff0100, bn_alu=0x59ba)))
    for it in range(2):
        r = f"r{it}"
        steps += [(["x", r], "t", dict(base, bs_cfg=0x42, bs_alu=0, bs_mul=0xb8000000)),
                  (["t", r], "t2", dict(base, bs_cfg=0x53, bs_alu=0, bs_mul=0)),
                  (["t2", r], f"r{it + 1}", dict(base, bs_cfg=0x20050, bs_alu=0x3fc00000, bs_mul=0))]
    steps.append((["r2", "x"], "y", dict(base, bs_cfg=0x53, bs_alu=0, bs_mul=0)))
    return steps


def softmax_steps(N, H, W):
    """A softmax over the N channels of H x W pixels (attention scores: keys
    as channels, queries as pixels), as NPU nodes, fp16:

        mx = max over the channels      DPU MINMAX_CTL: one value per pixel,
                                        packed (tasks of <= 128 pixels)
        d  = conv(mx; -1) + x           mx read as one-element pixels
        e  = exp(d)                     the table, over d / 2 (e^(2t) on
                                        [-8, 0]: down to e^-16), its integers
                                        in steps of 2^-14
        z  = conv(e; 2^-14)             the sums
        r  = 1 / z                      0x7800 - bits(z) (int16, 12%), three
                                        Newton steps r (2 - z r)
        p  = conv(r; 2^-14 / 8) * e     (r's 8 lanes are equal)

    Returns [(op, input keys, output key, attributes)] over the keys x, y and
    internal ones, {internal key: channels} and {key: tensor scale}."""
    if H != 1:
        raise ValueError("softmax_steps: one row of pixels")
    st = 1.0 / 16384.0
    bc = np.zeros((N, 8))
    bc[:, :] = st / 8
    steps = [
        ("NpuDpu", ["x"], "mx", dict(data_format=0x48000002, rdma_mode=0x17841, bs_cfg=0x53, bs_alu=0, bs_mul=0,
                                     bn_cfg=0x53, bn_alu=0, bn_mul=0, ew_cfg=0x383, out_scale=1,
                                     out_shift=0x40000000, minmax=7, offset_pend=0xfbff, reduce=1)),
        ("NpuConv", ["mx", "x"], "d", dict(_conv16(1, H, W, N, -np.ones((N, 1)), add=True), packed_input=1)),
        ("NpuConv", ["d"], "e", dict(_conv16(N, H, W, N, np.full(N, 0.5), dw=True), act=ACT_EXP, act_alpha=2.0,
                                     lut_step=st, out_q=[st, 0])),
        ("NpuConv", ["e"], "z", _conv16(N, H, W, 16, np.full((16, N), st))),
        ("NpuDpu", ["z"], "r0", dict(data_format=0x24000001, rdma_mode=0xf821, bs_cfg=0x42, bs_alu=0,
                                     bs_mul=0xffff0000, bn_cfg=0x20050, bn_alu=0x7800, bn_mul=0, ew_cfg=0x383,
                                     out_scale=1)),
    ]
    base = dict(data_format=0x48000002, rdma_mode=0x17849, bn_cfg=0x53, bn_alu=0, bn_mul=0, ew_cfg=0x108003c4,
                out_scale=0x10001)
    for it in range(3):
        r, rn = f"r{it}", f"r{it + 1}"
        steps += [("NpuDpu", ["z", r], "t", dict(base, bs_cfg=0x42, bs_alu=0, bs_mul=0xbc000000)),
                  ("NpuDpu", ["t", r], rn, dict(base, bs_cfg=0x20050, bs_alu=0x40000000, bs_mul=0))]
    steps.append(("NpuConv", ["r3", "e"], "y", _conv16(8, H, W, N, bc, add=True, mul=True)))
    chans = dict(mx=1, d=N, e=N, z=16, r0=8, r1=8, r2=8, r3=8, t=8)
    return steps, chans, {"e": st}


def _groupnorm(g, prod, cons, sq):
    """A group normalisation exported elementwise, from its Sqrt node:
    x [1, C, S...] -> Reshape [1, G, C/G, S...] = r; mean = ReduceSum(r [* m])
    / cnt or ReduceMean(r); d = r - mean; var = ReduceSum((d [* m])^2) / cnt
    or ReduceMean(d^2); y = d / Sqrt(var [+ eps]) -> Reshape to x's shape
    [* gamma] [+ beta], the reductions over every axis from 2 on, m one value
    per position (Matcha's decoder: its frames' mask, cnt their count times
    C/G). Returns dict(x, mask, cnt, G, eps, gamma, beta, members, out) or
    None."""
    members = []

    def only(t, op=None):
        cs = cons.get(t, [])
        return cs[0] if len(cs) == 1 and t not in g.outputs and (op is None or cs[0].op == op) else None

    def other(n, t):
        return next((i for i in n.inputs if i != t), None)

    def reduce_of(t):
        """t's producer as a reduction over axes 2.. with keepdims: (node,
        input, mean?) or None."""
        p = prod.get(t)
        if p is None or p.op not in ("ReduceSum", "ReduceMean") or not p.attr("keepdims", 1):
            return None
        r = len(g.shape.get(p.inputs[0], []))
        axes = p.attr("axes", None)
        if axes is None and len(p.inputs) > 1 and p.inputs[1] in g.consts:
            axes = [int(v) for v in np.asarray(g.consts[p.inputs[1]]).reshape(-1)]
        if axes is None or sorted(a % r for a in axes) != list(range(2, r)):
            return None
        return p, p.inputs[0], p.op == "ReduceMean"

    def stat(t):
        """t = ReduceSum(u) / cnt or ReduceMean(u): (u, cnt or None, nodes)."""
        p = prod.get(t)
        if p is not None and p.op == "Div" and p.inputs[0] in prod:
            red = reduce_of(p.inputs[0])
            if red is not None and not red[2] and only(p.inputs[0]) is p:
                return red[1], p.inputs[1], [red[0], p]
        red = reduce_of(t)
        if red is not None and red[2]:
            return red[1], None, [red[0]]
        return None

    y = only(sq.outputs[0], "Div")
    if y is None or y.inputs[1] != sq.outputs[0]:
        return None
    members.append(sq)
    a = prod.get(sq.inputs[0])
    eps, var = 0.0, sq.inputs[0]
    if a is not None and a.op == "Add" and only(a.outputs[0]) is sq:
        e = next((i for i in a.inputs if _cval(g, i) is not None), None)
        if e is not None:
            eps, var = _cval(g, e), other(a, e)
            members.append(a)
    st = stat(var)
    if st is None:
        return None
    sq_in, cnt, nodes = st
    members += nodes
    pw = prod.get(sq_in)
    if pw is None or not ((pw.op == "Pow" and _cval(g, pw.inputs[1]) == 2.0) or
                          (pw.op == "Mul" and pw.inputs[0] == pw.inputs[1])):
        return None
    members.append(pw)
    dm, mask = pw.inputs[0], None
    p = prod.get(dm)
    d = y.inputs[0]
    if p is not None and p.op == "Mul" and d in p.inputs and dm != d:
        mask = other(p, d)
        members.append(p)
    elif dm != d:
        return None
    sub = prod.get(d)
    if sub is None or sub.op != "Sub":
        return None
    members.append(sub)
    r, mean = sub.inputs
    st = stat(mean)
    if st is None:
        return None
    rm, cnt2, nodes = st
    members += nodes
    if (cnt is None) != (cnt2 is None) or cnt != cnt2:
        return None
    if rm != r:
        pm = prod.get(rm)
        if pm is None or pm.op != "Mul" or r not in pm.inputs or other(pm, r) != mask or mask is None:
            return None
        members.append(pm)
    elif mask is not None:
        return None
    rs = prod.get(r)
    if rs is None or rs.op != "Reshape":
        return None
    x = rs.inputs[0]
    xs, rsh = g.shape.get(x), g.shape.get(r)
    if not xs or not rsh or len(xs) < 3 or xs[0] != 1 or len(rsh) != len(xs) + 1 or rsh[0] != 1 or \
            rsh[1] * rsh[2] != xs[1] or list(rsh[3:]) != list(xs[2:]):
        return None
    G, C, S = int(rsh[1]), int(xs[1]), int(np.prod(xs[2:]))
    members.append(rs)
    if mask is not None and (mask not in g.shape or int(np.prod(g.shape[mask])) != S or
                             any(int(v) != 1 for v in g.shape[mask][:-len(xs[2:])])):
        return None
    if cnt is not None and int(np.prod(g.shape.get(cnt, np.shape(g.consts.get(cnt, 0))))) != 1:
        return None
    members.append(y)
    back = only(y.outputs[0], "Reshape")
    if back is None or g.shape.get(back.outputs[0]) != xs:
        return None
    members.append(back)
    out = back.outputs[0]
    gamma, beta, rt = np.ones(C), np.zeros(C), {}
    for opn in ("Mul", "Add"):
        c = only(out, opn)
        if c is None or g.shape.get(c.outputs[0]) != xs:
            continue
        o = other(c, out)
        v = ir_per_channel(g, o, c.outputs[0])
        if v is None:
            # (made at run time, one per channel: Kokoro's AdaIN, its scale
            # and shift from the style; GroupNormCoef applies them)
            so = g.shape.get(o)
            if o in g.consts or not so or len(so) != len(xs) or so[1] != C or any(int(d) != 1 for k, d in enumerate(so)
                                                                                      if k != 1):
                continue
            rt["gamma_t" if opn == "Mul" else "beta_t"] = o
        elif opn == "Mul":
            gamma = np.asarray(v, np.float64)
        else:
            beta = np.asarray(v, np.float64)
        members.append(c)
        out = c.outputs[0]
    # every value made inside is read inside, but the output
    inside = {id(m) for m in members}
    for m in members:
        for o in m.outputs:
            if o != out and (o in g.outputs or any(id(c) not in inside for c in cons.get(o, []))):
                return None
    order = {id(n): k for k, n in enumerate(g.nodes)}
    members.sort(key=lambda m: order[id(m)])
    return dict(x=x, mask=mask, cnt=cnt, G=G, eps=float(eps), gamma=gamma, beta=beta, members=members, out=out,
                gamma_t=rt.get("gamma_t"), beta_t=rt.get("beta_t"))


def _cval(g, name):
    if name in g.consts and np.size(g.consts[name]) == 1:
        return float(np.asarray(g.consts[name]).reshape(-1)[0])
    return None


def _attention(g, n, cons, cval):
    """attention: MatMul(Q, K^T) [* / by a constant] [+ a mask per key]
    -> Softmax(last axis) -> MatMul(., V), both products per batch element
    (_matmul_dyn), the scores one row of queries (attn_hw): (members,
    scale, scores geometry, values geometry, bias), or None. The bias: None,
    a constant per head and key [batch, N], or a tensor the run computes
    (Matcha's mask from its frames' lengths) as dict(t, per_head), shaped
    [..., 1, N] and the same for every query."""
    mm1 = _matmul_dyn(g, n)
    if mm1 is None or attn_bands(mm1["M"]) is None:
        return None
    members, scale, s = [n], 1.0, n.outputs[0]
    c = cons.get(s, [])
    if len(c) == 1 and c[0].op in ("Mul", "Div") and s not in g.outputs:
        k = next((cval(t) for t in c[0].inputs if t != s), None)
        if k is None or k == 0:
            return None
        scale = k if c[0].op == "Mul" else 1.0 / k
        members.append(c[0])
        s = c[0].outputs[0]
        c = cons.get(s, [])
    # A constant added to the scores per key (a mask: Paraformer's), the same
    # for every query: each head's convolution takes it as its bias.
    bias = None
    if len(c) == 1 and c[0].op == "Add" and s not in g.outputs:
        k = next((t for t in c[0].inputs if t != s), None)
        sh = g.shape[s]
        if k is None:
            return None
        if k not in g.consts:
            ks = list(g.shape.get(k, []))
            ks = [1] * (len(sh) - len(ks)) + ks
            nb = int(np.prod(ks[:-2])) if len(ks) > 2 else 1
            if len(ks) != len(sh) or ks[-2] != 1 or ks[-1] != mm1["N"] or nb not in (1, mm1["batch"]) or \
                    any(a not in (1, b) for a, b in zip(ks[:-2], sh[:-2])):
                return None
            members.append(c[0])
            return _attention_rest(g, cons, members, scale, mm1, c[0].outputs[0], dict(t=k, per_head=nb > 1))
        kv = np.asarray(g.consts[k], np.float64)
        kv = kv.reshape((1,) * (len(sh) - kv.ndim) + kv.shape)
        # An attention mask an export broadcast to every query (a full
        # [..., M, N] whose rows are identical: a text padding mask) is a
        # per-key bias. Softmax runs per query, so the rows are independent
        # and adding the broadcast rows equals adding one per-key row; the
        # collapse is exact. A mask that varies by query keeps its rows and is
        # not a bias, so it stays None (no wrong fusion).
        if kv.shape[-2] > 1 and bool(np.all(kv[..., :1, :] == kv)):
            kv = kv[..., :1, :]
        if kv.shape[-2] != 1 or kv.shape[-1] not in (1, mm1["N"]):
            return None
        heads = np.broadcast_to(kv, tuple(sh[:-2]) + (1, mm1["N"])).reshape(mm1["batch"], mm1["N"])
        bias = np.maximum(heads, -30000.0)  # (-inf masks: fp16 would make inf - inf)
        members.append(c[0])
        s = c[0].outputs[0]
    return _attention_rest(g, cons, members, scale, mm1, s, bias)


def _attention_rest(g, cons, members, scale, mm1, s, bias):
    """_attention() from the scores s on: their Softmax and the product by V."""
    c = cons.get(s, [])
    if len(c) != 1 or c[0].op != "Softmax" or s in g.outputs or \
            g.softmax_axis(c[0]) != len(g.shape[s]) - 1:
        return None
    members.append(c[0])
    p = c[0].outputs[0]
    c = cons.get(p, [])
    if len(c) != 1 or c[0].op != "MatMul" or c[0].inputs[0] != p or p in g.outputs:
        return None
    mm2 = _matmul_dyn(g, c[0])
    if mm2 is None or mm2["batch"] != mm1["batch"] or mm2["M"] != mm1["M"] or mm2["K"] != mm1["N"]:
        return None
    members.append(c[0])
    return members, scale, mm1, mm2, bias


def _heads_source(g, prod, cons, t, k_side=False):
    """Where attention's per-head operand t comes from: [1, H, M, d] (or, for
    K^T, [1, H, d, M]) made by Reshape([1, M, H, d]) and Transpose (perhaps
    two for K^T) from a token tensor [1, M, C], perhaps a channel slice of it
    (Split on the last axis), perhaps times a constant; or a ViT's fused
    projection: Gather(i) of Transpose([2, 0, 3, 1, 4]) of Reshape([1, M, n,
    H, d]) of [1, M, n H d] (K^T a Transpose of that). Returns (source, first
    channel, scale, members) or None."""
    members, scale = [], 1.0

    def only(x):
        return len(cons.get(x, [])) == 1 and x not in g.outputs

    def packed(x):
        """x = Gather(i, axis 0) of a fused projection's Transpose: (source,
        first channel, members) or None. Every consumer of the Transpose is
        such a Gather (Q, K and V: all of them this attention's)."""
        p = prod.get(x)
        if p is None or p.op != "Gather" or not only(x) or int(p.attr("axis", 0)) != 0 or len(p.inputs) < 2:
            return None
        i = _cval(g, p.inputs[1])
        tr = prod.get(p.inputs[0])
        if i is None or tr is None or tr.op != "Transpose" or list(tr.attr("perm", [])) != [2, 0, 3, 1, 4] or \
                tr.outputs[0] in g.outputs or \
                not all(c.op == "Gather" and int(c.attr("axis", 0)) == 0 for c in cons.get(tr.outputs[0], [])):
            return None
        r = prod.get(tr.inputs[0])
        if r is None or r.op != "Reshape" or not only(tr.inputs[0]):
            return None
        rs, src = g.shape.get(r.outputs[0], []), r.inputs[0]
        xs = g.shape.get(src)
        if len(rs) != 5 or rs[0] != 1 or not xs or int(np.prod(xs[:-1])) != int(rs[1]) or \
                int(xs[-1]) != int(rs[2]) * int(rs[3]) * int(rs[4]) or not 0 <= int(i) < int(rs[2]):
            return None
        return src, int(i) * int(rs[3]) * int(rs[4]), [p, tr, r]

    def scalar(n, x):
        o = next((i for i in n.inputs if i != x), None)
        v = _cval(g, o) if o is not None else None
        return None if v is None or v == 0 else (v if n.op == "Mul" else 1.0 / v)

    def take_scale(x):
        nonlocal scale
        p = prod.get(x)
        if p is not None and p.op in ("Mul", "Div") and only(x):
            src = next((i for i in p.inputs if i not in g.consts), None)
            v = scalar(p, src) if src is not None and (p.op == "Mul" or p.inputs[0] == src) else None
            if v is not None:
                scale *= v
                members.append(p)
                return src
        return x

    t = take_scale(t)
    pk = packed(t) if not k_side else None
    if pk is not None:
        return pk[0], pk[1], scale, members + pk[2]
    p = prod.get(t)
    if p is None or p.op != "Transpose" or not only(t):
        return None
    perm = list(p.attr("perm", []))
    if k_side and perm == [0, 1, 3, 2]:  # K^T as a transpose of the heads' [1, H, M, d]
        members.append(p)
        t = take_scale(p.inputs[0])
        pk = packed(t)
        if pk is not None:
            return pk[0], pk[1], scale, members + pk[2]
        p = prod.get(t)
        if p is None or p.op != "Transpose" or not only(t) or list(p.attr("perm", [])) != [0, 2, 1, 3]:
            return None
    elif perm != ([0, 2, 3, 1] if k_side else [0, 2, 1, 3]):
        return None
    members.append(p)
    t = take_scale(p.inputs[0])
    r = prod.get(t)
    if r is None or r.op != "Reshape" or not only(t) or len(g.shape.get(t, [])) != 4:
        return None
    members.append(r)
    x = take_scale(r.inputs[0])
    xs, rs = g.shape.get(x), g.shape[t]
    if not xs or int(np.prod(xs)) != int(np.prod(rs)) or int(xs[-1]) != int(rs[2]) * int(rs[3]) or \
            int(np.prod(xs[:-1])) != int(rs[1]):
        return None
    base = 0
    sp = prod.get(x)
    if sp is not None and sp.op == "Split" and int(sp.attr("axis", 0)) % len(g.shape[sp.inputs[0]]) == \
            len(g.shape[sp.inputs[0]]) - 1:
        for o in sp.outputs:
            if o == x:
                break
            base += int(g.shape[o][-1])
        x = sp.inputs[0]
    return x, base, scale, members


def conv_attrs_f16(P, op):
    """An fp16 convolution's runtime attributes: fp16 weights (OHWI, or
    [kh][kw][C] depthwise), a float32 bias, the activation."""
    g = P.g
    C, H, W = tchw(P, P.resolve(op.ins[0]))
    OC = tchw(P, op.out)[0]
    if getattr(op, "ones", False):
        w = np.ones((OC, C, 1, 1), np.float32)
    elif getattr(op, "gap", False):
        w = np.full((C, 1, op.kh, op.kw), 1.0 / (op.kh * op.kw), np.float32)
    elif getattr(op, "ident", False):
        w = np.zeros((C, C, 1, 1), np.float32)
        w[np.arange(C), np.arange(C)] = float(getattr(op, "gain", 1.0))
    else:
        w = np.asarray(op.w, np.float32)
    # An input that holds values / s (a lookup table's integers): s goes into
    # the weights.
    s_in = P.q(P.resolve(op.ins[0]))[0]
    if s_in != 1.0 and not getattr(op, "ident", False):  # (a copy keeps the unit)
        w = w * np.float32(s_in)
    # A product by the addend in the EW stage takes the addend's unit in the
    # weights too (a mask times a lookup table's output).
    if getattr(op, "add", None) and getattr(op, "add_mul", False):
        s_add = P.q(P.resolve(op.add))[0]
        if s_add != 1.0:
            w = w * np.float32(s_add)
    wl = w.transpose(2, 3, 1, 0)[:, :, 0, :] if op.dw else w.transpose(0, 2, 3, 1)
    b = np.zeros(OC, np.float32) if getattr(op, "b", None) is None else np.asarray(op.b, np.float32).reshape(-1)
    pt, pl, pb, pr = op.pads
    a = dict(in_h=H, in_w=W, in_c=C, out_c=OC, kh=op.kh, kw=op.kw, sh=op.sh, sw=op.sw, pads=[pt, pb, pl, pr],
             depthwise=int(op.dw), relu=int(op.relu), act=op.act, act_alpha=float(getattr(op, "act_a", 0.0)),
             act_beta=float(getattr(op, "act_b", 0.0)), add=0, fp16=1, in_q=[1.0, 0], out_q=[1.0, 0], w_q=[1.0, 0],
             w_scales=[], w_zps=[],
             weights=_f16(wl), bias=np.ascontiguousarray(b, "<f4").tobytes())
    if getattr(op, "prelu", None):
        a["prelu"] = list(op.prelu)
    if getattr(op, "lut_step", None):
        a["lut_step"] = float(op.lut_step)
    if op.act == ACT_TABLE:
        a["lut_table"] = [float(v) for v in op.table]
    if getattr(op, "add", None):  # (fp16: + or, add_mul, * a tensor of the output's shape in the EW stage)
        a["add"], a["add_q"] = 1, [1.0, 0]
        if getattr(op, "add_mul", False):
            a["add_mul"] = 1
        if getattr(op, "add_min", False):
            a["add_min"] = 1
    if getattr(op, "dil", None):
        a["dil"] = [int(v) for v in op.dil]
    if getattr(op, "deconv", 0):
        a["deconv"] = int(op.deconv)
        if getattr(op, "deconv_h", 0):
            a["deconv_h"] = int(op.deconv_h)
    a["out_q"] = [float(P.q(op.out)[0]), 0]
    return a


def conv_attrs(P, op, in_q, override=None):
    """The runtime attributes of an NPU convolution. `override` replaces
    the geometry and integer weights (the space-to-depth rewrite)."""
    if P.fp16:
        return conv_attrs_f16(P, op)
    g = P.g
    xs, xzp = in_q
    os_, ozp = P.q(op.out)
    C, H, W = tchw(P, P.resolve(op.ins[0])) if not op.pix else chw(g.shape[op.ins[0]])
    OC = tchw(P, op.out)[0]
    if override is not None:
        o = override
        C, H, W, OC = o["C"], o["H"], o["W"], o["OC"]
        os_, ozp = o.get("out_q", (os_, ozp))
        q = o["q"]  # int16 OIHW, int8 range
        s = np.asarray(o["s"], np.float64)
        wq = (q + 128).astype(np.uint8).transpose(0, 2, 3, 1)
        ch_s = [float(v) for v in s] if s.size > 1 else []
        wscale = float(s.mean())
        bias = o["bias"]
        a = dict(in_h=H, in_w=W, in_c=C, out_c=OC, kh=o["k"], kw=o["k"], sh=o["stride"], sw=o["stride"],
                 pads=[o["pads"][0], o["pads"][2], o["pads"][1], o["pads"][3]], depthwise=0,
                 relu=int(o.get("relu", 0)), act=o.get("act", ACT_NONE), add=0, in_q=[xs, xzp], out_q=[os_, ozp],
                 w_q=[wscale, 128], w_scales=ch_s, w_zps=[], weights=np.ascontiguousarray(wq).tobytes(),
                 bias=np.asarray(bias, "<i4").tobytes())
        return a
    if getattr(op, "ones", False):
        wq = np.full((OC, 1, 1, C), 129, np.uint8)  # 1 with zero point 128, weight scale 1
        a = dict(in_h=H, in_w=W, in_c=C, out_c=OC, kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0], depthwise=0, relu=0,
                 act=ACT_NONE, add=0, in_q=[xs, xzp], out_q=[os_, ozp], w_q=[1.0, 128], w_scales=[], w_zps=[],
                 weights=wq.tobytes(), bias=np.zeros(OC, "<i4").tobytes())
        return a
    if getattr(op, "gap", False):
        k = H * W
        wq = np.full((H, W, C), 129, np.uint8)  # 1 with zero point 128
        ch_s, ch_zp, wscale, wzp = [], [], 1.0 / k, 128
        bias = np.zeros(C, np.int32)
    else:
        q, s, zp = _weights_q(P, op.wname, op.w, op.b, xs)
        q = q.reshape(np.shape(op.w))
        if op.dw:
            wq = q.transpose(2, 3, 1, 0)[:, :, 0, :]  # [C][1][kh][kw] -> [kh][kw][C]
        else:
            wq = q.transpose(0, 2, 3, 1)  # OIHW -> OHWI
        ch_s = [float(v) for v in s]
        ch_zp = [int(v) for v in zp] if np.any(zp != 128) else []
        wscale, wzp = float(np.mean(s)), 128
        if op.b is None:
            bias = np.zeros(OC, np.int32)
        else:
            bias = np.round(np.asarray(op.b, np.float64).reshape(-1) / (xs * s)).astype(np.int64)
            if np.any(np.abs(bias) > 2**31 - 1):
                die(f"{op.anchor.name}: the quantized bias overflows int32")
        # The input's converter rounded its post_add to whole steps: that
        # many steps more or less on every value, known, out of the bias.
        pa = P.post.get(P.resolve(op.ins[0]))
        if pa is not None:
            t = pa / xs
            e = np.sign(t) * np.floor(abs(t) + 0.5) - t  # (lround, as the runtime)
            qs = (q.astype(np.int64) - np.asarray(zp, np.int64).reshape(-1, 1, 1, 1)).reshape(OC, -1).sum(1)
            bias = np.asarray(bias, np.int64) - np.round(e * qs).astype(np.int64)
            bias = bias.astype(np.int32)
    pt, pl, pb, pr = op.pads
    a = dict(in_h=H, in_w=W, in_c=C, out_c=OC, kh=op.kh, kw=op.kw, sh=op.sh, sw=op.sw, pads=[pt, pb, pl, pr],
             depthwise=int(op.dw), relu=int(op.relu), act=op.act, act_alpha=float(getattr(op, "act_a", 0.0)),
             act_beta=float(getattr(op, "act_b", 0.0)), add=int(op.add is not None),
             in_q=[xs, xzp], out_q=[os_, ozp], w_q=[wscale, wzp], w_scales=ch_s, w_zps=ch_zp,
             weights=np.ascontiguousarray(wq).tobytes(), bias=bias.astype("<i4").tobytes())
    pc = P.pc_out.get(op.out)
    if pc is not None:
        # An output step and zero point per channel: the step goes into the
        # channel's multiplier (the weights' scale as the runtime sees it,
        # the integers unchanged), the zero point's distance from the shared
        # one into the bias.
        so, zo = (np.asarray(v, np.float64) for v in pc)
        s_w = np.broadcast_to(np.asarray(ch_s, np.float64), (OC,))
        # The multiplier is 16 bits, the largest channel's near 2^15: a
        # channel far below it would keep few of them, so the finest steps
        # widen until none is over 128 times the coarsest.
        m = s_w / so
        so = np.maximum(so, s_w / (m.min() * 128.0))
        S = float(so.max())
        a["w_scales"] = [float(v) for v in s_w * S / so]
        a["w_q"] = [float(np.mean(s_w * S / so)), 128]
        a["out_q"] = [S, 128]
        bias = np.round(np.asarray(bias, np.int64) + (zo - 128.0) * so / (xs * s_w)).astype(np.int64)
        if np.any(np.abs(bias) > 2**31 - 1):
            die(f"{op.anchor.name}: a per-channel zero point overflows the bias")
        a["bias"] = bias.astype("<i4").tobytes()
        P.pc_out[op.out] = (so, zo)
    if op.add is not None:
        a["add_q"] = list(P.q(op.add))
    for k in ("row_scale", "col_scale"):  # (an average pool that excludes its padding)
        if getattr(op, k, None):
            a[k] = [float(v) for v in getattr(op, k)]
    if getattr(op, "prelu", None):
        a["prelu"] = [float(v) for v in op.prelu]
        if getattr(op, "prelu_in", 0.0):
            a["prelu_in_absmax"] = float(op.prelu_in)
    if getattr(op, "post_mul", None) is not None:
        a["post_mul"], a["post_add"] = float(op.post_mul), float(op.post_add)
    if getattr(op, "dil", None):
        a["dil"] = [int(v) for v in op.dil]
    if getattr(op, "deconv", 0):
        a["deconv"] = int(op.deconv)
        if getattr(op, "deconv_h", 0):
            a["deconv_h"] = int(op.deconv_h)
    return a


def space_to_depth(P, op, in_q):
    """A stride-2 first convolution of k >= 5 on the image as two NPU
    convolutions computing the same integers with a third of the
    multiply-accumulates:

    1. a 2x2 stride-2 copy of the (padded) image into 4x the channels,
       channel (r * 2 + s) * C + c holding pixel (2y + r, 2x + s) of colour
       c (identity weights, the input's own quantization: exact);
    2. the convolution, k x k stride 2 over C channels becoming
       ceil(k/2) x ceil(k/2) stride 1 over 4C, the weights rearranged.

    The image's 3 channels fill 3 of the 16 lanes the convolution engine
    reads per pixel; after the rewrite the big convolution fills 12. Only
    for kernels of 5 and up: a 3x3 stem is bound by its output, not its
    multiplies (measured: copy 1.26 ms + convolution 2.03 ms against 1.94).
    Returns (copy attrs, convolution attrs, the copy's output shape), or
    None when the rewrite does not apply.
    """
    g = P.g
    # (a stride 2s with s up to 7, kernel == stride: a patch embedding, the
    # second convolution of stride s)
    patch = op.kh == op.kw == op.sh == op.sw and op.sh % 2 == 0 and 2 < op.sh <= 14 and not any(op.pads)
    if not op.pix or op.dw or op.kh != op.kw or op.sh != op.sw or op.add is not None or getattr(op, "gap", False) or \
            not (patch or (op.sh == 2 and op.kh >= 5)):
        return None
    s2 = op.sh // 2
    C, H, W = chw(g.shape[op.ins[0]])
    _, OH, OW = chw(g.shape[op.out])
    O = op.w.shape[0]
    k, kb = op.kh, (op.kh + 1) // 2
    pt, pl, pbt, prt = op.pads
    cpt, cpl, bpt, bpl = pt % 2, pl % 2, pt // 2, pl // 2
    Hb, Wb = (H + cpt + 1) // 2, (W + cpl + 1) // 2
    pb, pr = 2 * Hb - H - cpt, 2 * Wb - W - cpl
    bpb, bpr = (OH - 1) * s2 + kb - bpt - Hb, (OW - 1) * s2 + kb - bpl - Wb
    if bpb < 0 or bpr < 0 or bpb > 15 or bpr > 15:
        return None
    cq = np.zeros((4 * C, C, 2, 2), np.int16)
    for r in range(2):
        for s_ in range(2):
            for c in range(C):
                cq[(r * 2 + s_) * C + c, c, r, s_] = 1
    copy = dict(C=C, H=H, W=W, OC=4 * C, k=2, stride=2, pads=[cpt, cpl, pb, pr], q=cq, s=np.array(1.0),
                bias=np.zeros(4 * C, np.int32), out_q=tuple(in_q))
    q, s, zp = _weights_q(P, op.wname, op.w)
    q = q.reshape(np.shape(op.w)).astype(np.int16) - 128
    if np.any(zp != 128):
        return None
    q2 = np.zeros((O, 4 * C, kb, kb), np.int16)
    for kby in range(kb):
        for kbx in range(kb):
            for r in range(2):
                for s_ in range(2):
                    ky, kx = 2 * kby + r, 2 * kbx + s_
                    if ky < k and kx < k:
                        q2[:, (r * 2 + s_) * C:(r * 2 + s_ + 1) * C, kby, kbx] = q[:, :, ky, kx]
    xs = in_q[0]
    bias = np.zeros(O, np.int64) if op.b is None else \
        np.round(np.asarray(op.b, np.float64).reshape(-1) / (xs * s)).astype(np.int64)
    main = dict(C=4 * C, H=Hb, W=Wb, OC=O, k=kb, stride=s2, pads=[bpt, bpl, bpb, bpr], q=q2, s=s,
                bias=bias.astype(np.int32), relu=op.relu, act=op.act)
    return copy, main, [1, 4 * C, Hb, Wb]


def copy_attrs(P, src, dst):
    """An identity 1x1 convolution: src's values into dst (exact when the
    two share a quantization)."""
    g = P.g
    if P.fp16:  # (the gain turns src's unit into dst's)
        return conv_attrs_f16(P, Op("conv", None, [], [src], dst, pix=False, dw=False, act=ACT_NONE, relu=False,
                                    add=None, ident=True, gain=P.q(src)[0] / P.q(dst)[0], kh=1, kw=1, sh=1, sw=1,
                                    pads=[0, 0, 0, 0]))
    C, H, W = chw(g.shape[src])
    q = np.zeros((C, C, 1, 1), np.int16)
    q[np.arange(C), np.arange(C), 0, 0] = 1
    o = dict(C=C, H=H, W=W, OC=C, k=1, stride=1, pads=[0, 0, 0, 0], q=q, s=np.array(1.0),
             bias=np.zeros(C, np.int32), out_q=P.q(dst))
    op = Op("conv", None, [], [src], dst, pix=False, dw=False, act=ACT_NONE, relu=False, add=None)
    return conv_attrs(P, op, P.q(src), o)
