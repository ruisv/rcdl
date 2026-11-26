#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile a QDQ-quantized ONNX model for RCDL's open NPU backend.

    python3 scripts/npu_compile.py model_qdq.onnx out.rnpu \\
        [--mean 0.485,0.456,0.406 --std 0.229,0.224,0.225] [--no-stem-s2d]

The input is the format onnxruntime's static quantization writes (QDQ:
QuantizeLinear / DequantizeLinear around float operators), uint8
activations, int8 weights per tensor or per output channel. The output is
the layer list rcdl::npu::Network loads (include/rcdl/npu/network.h).

The model's input is the normalised image; --mean / --std (in 0..1 units)
say how it was normalised, and the first convolution takes RGB pixels and
normalises them in the NPU's input converter instead.

A stride-2 first convolution (ResNet's 7x7) runs as a 2x2 space-to-depth
copy and a stride-1 convolution over four times the channels: the same
integers, and about a third of the NPU time, since the image's 3 channels
fill only 3 of the 16 lanes the convolution engine reads per pixel.

Supported: Conv (any kernel, stride, padding; groups 1 or depthwise),
with Relu, Sigmoid or SiLU (Sigmoid + Mul) after it, fused; Add (fused into
the Conv that produces one input when that Conv has no activation, the
vendor runtime's ConvAddRelu, else a DPU addition); Concat and Split along
channels, in multiples of 16 (no copy: the tensors are views of one buffer,
and every tensor they join shares one quantization); MaxPool;
GlobalAveragePool (a depthwise convolution of ones); Resize (nearest, x2);
ReduceSum over channels followed by Clip(0, 1) (a 1x1 convolution of ones,
the clip its [0, 1] output range); Flatten; Gemm (a 1x1 convolution); any
number of outputs. Anything else stops the compiler with the node it met.
"""
import argparse
import collections
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

KIND_CONV, KIND_POOL, KIND_ADD, KIND_UP = 1, 2, 3, 4
ACT_NONE, ACT_RELU, ACT_SIGMOID, ACT_SILU = 0, 1, 2, 3


def die(msg):
    sys.exit("npu_compile: " + msg)


class Graph:
    def __init__(self, model):
        model = shape_inference.infer_shapes(model)
        g = model.graph
        self.init = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        for n in g.node:
            if n.op_type == "Constant":
                self.init[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
        self.nodes = [n for n in g.node if n.op_type != "Constant"]
        self.order = {id(n): i for i, n in enumerate(self.nodes)}
        self.producer = {o: n for n in self.nodes for o in n.output}
        self.consumers = collections.defaultdict(list)
        for n in self.nodes:
            for i in n.input:
                self.consumers[i].append(n)
        self.shapes = {}
        for vi in list(g.value_info) + list(g.input) + list(g.output):
            self.shapes[vi.name] = [d.dim_value for d in vi.type.tensor_type.shape.dim]
        self.inputs = [i.name for i in g.input if i.name not in self.init]
        self.outputs = [o.name for o in g.output]

    def attr(self, node, name, default=None):
        for a in node.attribute:
            if a.name == name:
                return onnx.helper.get_attribute_value(a)
        return default

    def qparams(self, q):
        """(scale, zero point, axis) of a QuantizeLinear / DequantizeLinear."""
        s = self.init[q.input[1]].astype(np.float64)
        zp = self.init[q.input[2]] if len(q.input) > 2 and q.input[2] else np.zeros_like(s, np.uint8)
        return s, zp, self.attr(q, "axis", 1)

    def act(self, name):
        """The quantized activation a float tensor is the dequantization of,
        through shape-only operators: the QuantizeLinear output's name."""
        n = self.producer.get(name)
        while n is not None and n.op_type in ("Flatten", "Reshape", "Squeeze"):
            n = self.producer.get(n.input[0])
        if n is None or n.op_type != "DequantizeLinear" or n.input[0] in self.init:
            die(f"{name}: expected the dequantization of an activation")
        return n.input[0]

    def const(self, name):
        """A dequantized constant: (int values, scale, zero point, axis)."""
        n = self.producer.get(name)
        if n is None or n.op_type != "DequantizeLinear" or n.input[0] not in self.init:
            die(f"{name}: expected a dequantized initializer")
        s, zp, axis = self.qparams(n)
        return self.init[n.input[0]], s, zp, axis


class Layer:
    def __init__(self, kind, **kw):
        self.kind = kind
        self.__dict__.update(kw)


def stem_space_to_depth(layers, qt, image):
    """Rewrites a stride-2 first convolution on the image as two layers that
    compute the same integers with a third of the multiply-accumulates:

    1. a 2x2 stride-2 copy of the (padded) image into 4x as many channels,
       channel (r * 2 + s) * C + c holding pixel (2y + r, 2x + s) of colour
       c. Identity weights and the input's own quantization make it exact.
    2. the convolution, k x k stride 2 over C channels becoming
       ceil(k/2) x ceil(k/2) stride 1 over 4C, weights rearranged to match.

    The pixel-input first layer fills 3 of the 16 lanes of every input atom;
    after the rewrite the big convolution fills 12. Only for kernels of 5 and
    up: a 3x3 stem (YOLO's, 16 output channels at 320x320) is bound by its
    output, not its multiplies, and the copy costs more than it saves
    (measured: 1.26 ms copy + 2.03 ms convolution against 1.94 ms).
    """
    L = layers[0]
    if L.kind != KIND_CONV or L.x != image or getattr(L, "gap", False) or L.stride != 2 or L.group != 1 or L.k < 5:
        return False
    xs, xzp, shape = qt[image]
    _, C, H, W = shape
    O = L.w.shape[0]
    k, kb = L.k, (L.k + 1) // 2
    pt, pl, _, _ = L.pads
    OH = (H + L.pads[0] + L.pads[2] - k) // 2 + 1
    OW = (W + L.pads[1] + L.pads[3] - k) // 2 + 1
    # Odd padding goes to the copy (a pixel row or column), whole blocks of
    # it to the convolution as its own padding: a block of padding pixels
    # holds the zero point in every channel, the convolution's padding value.
    # The copy covers the image (plus at most one padding row / column at
    # each edge); the convolution pads by whole blocks past that.
    cpt, cpl, bpt, bpl = pt % 2, pl % 2, pt // 2, pl // 2
    Hb, Wb = (H + cpt + 1) // 2, (W + cpl + 1) // 2
    pb, pr = 2 * Hb - H - cpt, 2 * Wb - W - cpl
    bpb, bpr = OH + kb - 1 - bpt - Hb, OW + kb - 1 - bpl - Wb
    if bpb < 0 or bpr < 0:
        return False
    copy_w = np.zeros((4 * C, C, 2, 2), np.int8)
    for r in range(2):
        for s_ in range(2):
            for c in range(C):
                copy_w[(r * 2 + s_) * C + c, c, r, s_] = 1
    s2d = image + ":s2d"
    qt[s2d] = (xs, xzp, [1, 4 * C, Hb, Wb])
    copy = Layer(KIND_CONV, name=L.name + ":s2d", x=image, out=s2d, w=copy_w, ws=np.array(1.0),
                 wzp=np.array(0, np.int8), b=np.zeros(4 * C, np.int32), k=2, stride=2, pads=[cpt, cpl, pb, pr],
                 group=1, relu=False, act=ACT_NONE, add=None, at=L.at - 0.5)
    w2 = np.zeros((O, 4 * C, kb, kb), np.int8)
    for kby in range(kb):
        for kbx in range(kb):
            for r in range(2):
                for s_ in range(2):
                    ky, kx = 2 * kby + r, 2 * kbx + s_
                    if ky < k and kx < k:
                        w2[:, (r * 2 + s_) * C:(r * 2 + s_ + 1) * C, kby, kbx] = L.w[:, :, ky, kx]
    L.x, L.w, L.k, L.stride, L.pads = s2d, w2, kb, 1, [bpt, bpl, bpb, bpr]
    layers.insert(0, copy)
    return True


def align(v, a):
    return (v + a - 1) // a * a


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
    """Tensors that are slices of another's channels: each has a root and a
    channel offset in it (a weighted union-find)."""

    def __init__(self):
        self.parent, self.off = {}, {}

    def find(self, t):
        self.parent.setdefault(t, t)
        self.off.setdefault(t, 0)
        if self.parent[t] == t:
            return t, 0
        root, o = self.find(self.parent[t])
        self.parent[t], self.off[t] = root, self.off[t] + o
        return root, self.off[t]

    def link(self, child, parent, off):
        """`child` is channels [off, off + c) of `parent`."""
        rc, oc = self.find(child)
        rp, op = self.find(parent)
        if rc == rp:
            if oc != op + off:
                die(f"{child}: placed at two channel offsets of the same buffer")
            return
        delta = op + off - oc
        if delta >= 0:
            self.parent[rc], self.off[rc] = rp, delta
        else:
            self.parent[rp], self.off[rp] = rc, -delta


def compile_graph(g, mean, std, stem_s2d=False):
    # Quantized activations: QuantizeLinear output -> (scale, zp, shape NCHW).
    qt = {}
    for n in g.nodes:
        if n.op_type == "QuantizeLinear":
            s, zp, _ = g.qparams(n)
            shape = g.shapes.get(n.output[0]) or g.shapes.get(n.input[0])
            qt[n.output[0]] = (float(s), int(zp), shape)
    image = None
    for name in g.inputs:
        for c in g.consumers[name]:
            if c.op_type == "QuantizeLinear":
                image = c.output[0]
    if image is None:
        die("the model input is not quantized")

    def conv_layer(n, **kw):
        base = dict(name=n.name, add=None, relu=False, act=ACT_NONE, at=g.order[id(n)])
        base.update(kw)
        return Layer(KIND_CONV, **base)

    layers = []
    alias = {}  # a quantized shape-only operator's output -> its input
    for q in g.nodes:
        if q.op_type != "QuantizeLinear" or q.output[0] == image:
            continue
        out = q.output[0]
        n = g.producer[q.input[0]]
        relu = False
        if n.op_type == "Relu":
            relu = True
            n = g.producer[n.input[0]]
        op = n.op_type
        at = g.order[id(n)]
        if op in ("Flatten", "Reshape"):
            src = g.act(n.input[0])
            if qt[src][:2] != qt[out][:2]:
                die(f"{n.name}: a reshape must keep the quantization")
            alias[out] = src
            continue
        if op == "Conv":
            if (g.attr(n, "dilations") or [1, 1]) != [1, 1]:
                die(f"{n.name}: dilated convolutions are not supported")
            w, ws, wzp, _ = g.const(n.input[1])
            b, bs = g.const(n.input[2])[:2] if len(n.input) > 2 and n.input[2] else (None, None)
            k = g.attr(n, "kernel_shape")
            st = g.attr(n, "strides", [1, 1])
            if k[0] != k[1] or st[0] != st[1]:
                die(f"{n.name}: non-square kernel or unequal strides")
            layers.append(conv_layer(n, x=g.act(n.input[0]), out=out, w=w, ws=ws, wzp=wzp, b=b, bs=bs, k=k[0], stride=st[0],
                                     pads=g.attr(n, "pads", [0, 0, 0, 0]), group=g.attr(n, "group", 1), relu=relu))
        elif op == "Gemm":
            if g.attr(n, "transB", 0) != 1 or g.attr(n, "transA", 0) != 0:
                die(f"{n.name}: Gemm must be x * W^T")
            w, ws, wzp, _ = g.const(n.input[1])
            b, bs = g.const(n.input[2])[:2] if len(n.input) > 2 and n.input[2] else (None, None)
            layers.append(conv_layer(n, x=g.act(n.input[0]), out=out, w=w.reshape(w.shape[0], w.shape[1], 1, 1),
                                     ws=ws, wzp=wzp, b=b, bs=bs, k=1, stride=1, pads=[0, 0, 0, 0], group=1,
                                     relu=relu))
        elif op == "GlobalAveragePool":
            layers.append(conv_layer(n, x=g.act(n.input[0]), out=out, gap=True, relu=relu))
        elif op == "MaxPool":
            k = g.attr(n, "kernel_shape")
            st = g.attr(n, "strides", [1, 1])
            if relu or k[0] != k[1] or st[0] != st[1] or g.attr(n, "ceil_mode", 0):
                die(f"{n.name}: max pool must be square, equal strides, floor mode, no ReLU")
            layers.append(Layer(KIND_POOL, name=n.name, x=g.act(n.input[0]), out=out, k=k[0], stride=st[0],
                                pads=g.attr(n, "pads", [0, 0, 0, 0]), at=at))
        elif op == "Add":
            layers.append(Layer("add", name=n.name, a=g.act(n.input[0]), b=g.act(n.input[1]), out=out, relu=relu,
                                at=at))
        elif op == "Sigmoid" and not relu:
            layers.append(Layer("sigmoid", name=n.name, x=g.act(n.input[0]), out=out, at=at))
        elif op == "Mul" and not relu:
            layers.append(Layer("mul", name=n.name, a=g.act(n.input[0]), b=g.act(n.input[1]), out=out, at=at))
        elif op == "Concat" and not relu:
            if g.attr(n, "axis") != 1:
                die(f"{n.name}: concat along channels only")
            layers.append(Layer("concat", name=n.name, xs=[g.act(i) for i in n.input], out=out, at=at))
        elif op == "Split" and not relu:
            if g.attr(n, "axis", 0) != 1:
                die(f"{n.name}: split along channels only")
            sizes = g.attr(n, "split")
            if sizes is None and len(n.input) > 1 and n.input[1]:
                sizes = [int(v) for v in g.init[n.input[1]]]
            k = list(n.output).index(q.input[0])
            layers.append(Layer("split", name=n.name, x=g.act(n.input[0]), out=out, off=sum(sizes[:k]), at=at))
        elif op == "Resize" and not relu:
            mode = g.attr(n, "mode", b"nearest")
            scales = g.init.get(n.input[2]) if len(n.input) > 2 and n.input[2] else None
            if mode != b"nearest" or scales is None or list(np.asarray(scales).astype(float)) != [1, 1, 2, 2]:
                die(f"{n.name}: Resize must be nearest x2")
            layers.append(Layer(KIND_UP, name=n.name, x=g.act(n.input[0]), out=out, at=at))
        else:
            die(f"{n.name}: {op} is not supported")

    # Outputs: the dequantization of a layer's output, or ReduceSum over
    # channels then Clip(0, 1), left in float by the quantizer: a 1x1
    # convolution of ones whose [0, 1] output range is the clip.
    outputs = []
    for o in g.outputs:
        n = g.producer[o]
        if n.op_type == "DequantizeLinear":
            outputs.append(n.input[0])
        elif n.op_type == "Clip" and g.producer.get(n.input[0]) is not None and \
                g.producer[n.input[0]].op_type == "ReduceSum":
            rs = g.producer[n.input[0]]
            lo, hi = float(g.init[n.input[1]]), float(g.init[n.input[2]])
            axes = g.attr(rs, "axes") or ([int(v) for v in g.init[rs.input[1]]] if len(rs.input) > 1 else None)
            if (lo, hi) != (0.0, 1.0) or axes != [1] or g.attr(rs, "keepdims", 1) != 1:
                die(f"{rs.name}: only ReduceSum over channels, kept, then Clip(0, 1)")
            x = g.act(rs.input[0])
            _, c, h, w = qt[x][2]
            name = o + ":q"
            qt[name] = (1.0 / 255.0, 0, [1, 1, h, w])
            layers.append(conv_layer(rs, x=x, out=name, w=np.ones((1, c, 1, 1), np.int8), ws=np.array(1.0),
                                     wzp=np.array(0, np.int8), b=np.zeros(1, np.int32), k=1, stride=1,
                                     pads=[0, 0, 0, 0], group=1))
            outputs.append(name)
        else:
            die(f"output {o}: produced by {n.op_type}")

    def resolve(t):
        while t in alias:
            t = alias[t]
        return t

    for L in layers:
        for f in (("a", "b") if L.kind in ("add", "mul") else () if L.kind == "concat" else ("x",)):
            setattr(L, f, resolve(getattr(L, f)))
        if hasattr(L, "xs"):
            L.xs = [resolve(t) for t in L.xs]
    outputs = [resolve(t) for t in outputs]

    def inputs_of(L):
        if hasattr(L, "xs"):
            return list(L.xs)
        if L.kind in ("add", "mul", KIND_ADD):
            return [L.a, L.b]
        return [L.x] + ([L.add] if getattr(L, "add", None) else [])

    def readers():
        r = collections.Counter(t for L in layers for t in inputs_of(L))
        for t in outputs:
            r[t] += 1
        return r

    def plain_conv(L):
        return (L is not None and L.kind == KIND_CONV and not getattr(L, "gap", False) and L.act == ACT_NONE and
                not L.relu and L.add is None)

    # SiLU: Mul(c, Sigmoid(c)) of a convolution's output c.
    fused = 0
    by_out = {L.out: L for L in layers}
    rd = readers()
    drop = set()
    for L in layers:
        if L.kind != "mul":
            continue
        for c, s in ((L.a, L.b), (L.b, L.a)):
            sig, conv = by_out.get(s), by_out.get(c)
            if sig is not None and sig.kind == "sigmoid" and sig.x == c and plain_conv(conv) and rd[c] == 2 and \
                    rd[s] == 1:
                conv.act, conv.out, conv.at = ACT_SILU, L.out, L.at
                drop.update((id(sig), id(L)))
                fused += 1
                break
    layers = [L for L in layers if id(L) not in drop]
    # Sigmoid of a convolution's output that nothing else reads.
    by_out, rd, drop = {L.out: L for L in layers}, readers(), set()
    for L in layers:
        if L.kind == "sigmoid":
            conv = by_out.get(L.x)
            if plain_conv(conv) and rd[L.x] == 1:
                conv.act, conv.out, conv.at = ACT_SIGMOID, L.out, L.at
                drop.add(id(L))
                fused += 1
    layers = [L for L in layers if id(L) not in drop]
    # Add: into the convolution that produces one input and runs last, if it
    # has no activation and nothing else reads it; else an Add of its own.
    by_out, rd, drop = {L.out: L for L in layers}, readers(), set()
    for L in layers:
        if L.kind != "add":
            continue
        cands = [(by_out.get(t), o) for t, o in ((L.a, L.b), (L.b, L.a))]
        cands = [(c, o) for c, o in cands if plain_conv(c) and rd[c.out] == 1]
        if cands:
            conv, other = max(cands, key=lambda co: co[0].at)
            conv.add, conv.out, conv.relu, conv.at = other, L.out, L.relu, L.at
            drop.add(id(L))
            fused += 1
        else:
            L.kind = KIND_ADD
    layers = [L for L in layers if id(L) not in drop]
    for L in layers:
        if L.kind in ("sigmoid", "mul"):
            die(f"{L.name}: a {L.kind} that is not part of a convolution's activation")
    # A sigmoid's range is [0, 1] whatever the calibration saw: a calibrated
    # range clips the confident scores a detector ranks by.
    for L in layers:
        if L.kind == KIND_CONV and L.act == ACT_SIGMOID:
            qt[L.out] = (1.0 / 255.0, 0, qt[L.out][2])

    # One quantization for every tensor a concat, split, pool or upsample
    # joins: the union of their ranges.
    uf = UnionFind()
    for L in layers:
        if L.kind == "concat":
            for t in L.xs:
                uf.union(L.out, t)
        elif L.kind in ("split", KIND_POOL, KIND_UP):
            uf.union(L.x, L.out)
    groups = collections.defaultdict(list)
    for t in list(uf.parent):
        groups[uf.find(t)].append(t)
    for members in groups.values():
        if len(members) < 2:
            continue
        lo = min((0 - qt[t][1]) * qt[t][0] for t in members)
        hi = max((255 - qt[t][1]) * qt[t][0] for t in members)
        s = (hi - lo) / 255.0
        zp = int(min(255, max(0, round(-lo / s))))
        for t in members:
            qt[t] = (s, zp, qt[t][2])

    # Concat inputs and split outputs are channel slices of one buffer.
    views = Views()
    for L in layers:
        if L.kind == "concat":
            off = 0
            for t in L.xs:
                views.link(t, L.out, off)
                off += qt[t][2][1]
        elif L.kind == "split":
            views.link(L.out, L.x, L.off)
    for t in list(views.parent):
        root, off = views.find(t)
        if off % 16:
            die(f"{t}: at channel {off} of its buffer, not a multiple of 16")
        if qt[t][2][2:] != qt[root][2][2:]:
            die(f"{t}: a different spatial size from the buffer it is a slice of")
    layers = [L for L in layers if L.kind not in ("concat", "split")]
    layers.sort(key=lambda L: L.at)
    # A change of lookup table starts a new NPU submission: run the sigmoid
    # layers (YOLO's class scores) and what reads them after the rest, so
    # SiLU and sigmoid need one table each instead of alternating.
    late = set()
    for L in layers:
        if (L.kind == KIND_CONV and L.act == ACT_SIGMOID) or any(views.find(t)[0] in late or t in late
                                                                  for t in inputs_of(L)):
            late.add(L.out)
            late.add(views.find(L.out)[0])
    if late:
        early = [L for L in layers if L.out not in late]
        layers = early + [L for L in layers if L.out in late]
    s2d = stem_s2d and stem_space_to_depth(layers, qt, image)

    # A convolution writes its channels rounded up to 32: in a shared buffer
    # that must not run into a slice another layer writes.
    written = collections.defaultdict(list)
    for L in layers:
        root, off = views.find(L.out)
        c = qt[L.out][2][1]
        ext = align(max(c, 32), 32) if L.kind == KIND_CONV else align(c, 16)
        written[root].append((off, c, ext, L.out))
    for root, items in written.items():
        for off, c, ext, t in items:
            for off2, c2, _, t2 in items:
                if t2 != t and off < off2 < off + ext:
                    die(f"{t}: its 32-channel write would overwrite {t2} in their shared buffer")

    tid = {image: 0}
    for L in layers:
        for t in inputs_of(L) + [L.out]:
            tid.setdefault(views.find(t)[0], len(tid))
            tid.setdefault(t, len(tid))
    for t in outputs:
        if t not in tid:
            die(f"output {t}: produced by no layer")

    def hwc(t):
        shape = qt[t][2]
        if shape is None:
            die(f"{t}: unknown shape")
        if len(shape) == 4:
            return shape[2], shape[3], shape[1]
        if len(shape) == 2:
            return 1, 1, shape[1]
        die(f"{t}: shape {shape}")

    blob = bytearray(b"RNPU") + struct.pack("<I", 2)
    blob += struct.pack("<I", len(tid))
    for t, i in sorted(tid.items(), key=lambda kv: kv[1]):
        root, off = views.find(t)
        blob += struct.pack("<5i", *hwc(t), tid[root], off)
    blob += struct.pack("<I", len(layers))
    for L in layers:
        if L.kind == KIND_ADD:
            h, w, c = hwc(L.out)
            (sa, za, _), (sb, zb, _), (so, zo, _) = qt[L.a], qt[L.b], qt[L.out]
            blob += struct.pack("<I3i", KIND_ADD, tid[L.a], tid[L.b], tid[L.out])
            blob += struct.pack("<3i", h, w, c) + struct.pack("<fifififi", sa, za, sb, zb, so, zo, 0.0, 0)
            blob += struct.pack("<i", int(L.relu))
            continue
        h, w, c = hwc(L.x)
        xs, xzp, _ = qt[L.x]
        os_, ozp, _ = qt[L.out]
        if L.kind == KIND_UP:
            blob += struct.pack("<I3i", KIND_UP, tid[L.x], tid[L.out], -1) + struct.pack("<3i", h, w, c)
            continue
        if L.kind == KIND_POOL:
            pt, pl, pb, pr = L.pads
            blob += struct.pack("<I3i", KIND_POOL, tid[L.x], tid[L.out], -1)
            blob += struct.pack("<9i", h, w, c, L.k, L.stride, pt, pb, pl, pr)
            blob += struct.pack("<fi", xs, xzp)
            continue
        oh, ow, oc = hwc(L.out)
        if getattr(L, "gap", False):
            # A k x k depthwise convolution of ones, weight scale 1/(k*k).
            if h != w or oc != c:
                die(f"{L.name}: global average pool of a non-square map")
            k, stride, pads, dw = h, 1, [0, 0, 0, 0], 1
            wq = np.full((k, k, c), 129, np.uint8)  # 1 with zero point 128
            ch_scales, ch_zps, wscale, wzp_t = [], [], 1.0 / (k * k), 128
            bias = np.zeros(c, np.int32)
        else:
            k, stride, pads = L.k, L.stride, L.pads
            I = L.w.shape[1]
            dw = 1 if (L.group == c and I == 1 and L.group > 1) else 0
            if L.group != 1 and not dw:
                die(f"{L.name}: grouped convolution")
            if L.w.dtype != np.int8:
                die(f"{L.name}: weights must be int8")
            # OIHW int8 -> OHWI uint8 (+128), zero points likewise.
            wq = (L.w.astype(np.int16) + 128).astype(np.uint8)
            # Depthwise: [C][1][k][k] -> [k][k][C]; otherwise OIHW -> OHWI.
            wq = wq.transpose(2, 3, 1, 0)[:, :, 0, :] if dw else wq.transpose(0, 2, 3, 1)
            wzp = np.atleast_1d(L.wzp).astype(np.int32) + 128
            ws = np.atleast_1d(L.ws).astype(np.float64)
            if ws.size == 1:
                ch_scales, ch_zps, wscale, wzp_t = [], [], float(ws[0]), int(wzp[0])
            else:
                ch_scales = ws.tolist()
                ch_zps = wzp.tolist() if np.any(wzp != 128) else []
                wscale, wzp_t = float(ws.mean()), 128
            # The bias is int32 at input scale * weight scale. The quantizer
            # used the input's own scale; a concat or split may have given
            # the input another, so requantize for the one it has now.
            if L.b is None:
                bias = np.zeros(oc, np.int32)
            elif getattr(L, "bs", None) is None:
                bias = L.b.astype(np.int32)
            else:
                bs = np.broadcast_to(np.asarray(L.bs, np.float64), L.b.shape)
                want = xs * np.broadcast_to(ws, (oc,))
                bias = np.round(L.b.astype(np.float64) * bs / want).astype(np.int64)
                same = np.abs(bs - want) <= 1e-6 * np.abs(want)  # the scale the quantizer used
                bias[same] = L.b[same]
                if np.any(np.abs(bias) > 2**31 - 1):
                    die(f"{L.name}: the requantized bias overflows int32")
                bias = bias.astype(np.int32)
        pt, pl, pb, pr = pads
        adds, addzp = (qt[L.add][0], qt[L.add][1]) if L.add else (1.0, 0)
        pixel = int(tid[L.x] == 0)
        blob += struct.pack("<I3i", KIND_CONV, tid[L.x], tid[L.out], tid[L.add] if L.add else -1)
        blob += struct.pack("<14i", h, w, c, oc, k, stride, pt, pb, pl, pr, dw, int(L.relu), int(L.add is not None),
                            L.act)
        blob += struct.pack("<fifififi", xs, xzp, os_, ozp, adds, addzp, wscale, wzp_t)
        blob += struct.pack("<i", len(ch_scales)) + struct.pack(f"<{len(ch_scales)}f", *ch_scales)
        blob += struct.pack("<i", len(ch_zps)) + struct.pack(f"<{len(ch_zps)}i", *ch_zps)
        m = [v * 255 for v in mean] + [0.0] * (4 - len(mean))
        sd = [v * 255 for v in std] + [1.0] * (4 - len(std))
        blob += struct.pack("<i4f4fi", pixel, *m, *sd, c)
        blob += struct.pack("<I", wq.size) + wq.tobytes()
        blob += struct.pack(f"<{oc}i", *bias.tolist())
    blob += struct.pack("<I", len(outputs))
    for t in outputs:
        os_, ozp, _ = qt[t]
        blob += struct.pack("<ifi", tid[t], os_, ozp)
    names = [(i, t, hwc(t), qt[t][0], qt[t][1]) for t, i in sorted(tid.items(), key=lambda kv: kv[1])]
    return blob, layers, fused, s2d, names


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--mean", default="0.485,0.456,0.406")
    ap.add_argument("--std", default="0.229,0.224,0.225")
    ap.add_argument("--names", help="also write each tensor's id, ONNX name, shape and quantization here")
    ap.add_argument("--no-stem-s2d", dest="stem_s2d", action="store_false",
                    help="keep a stride-2 first layer as it is (by default it runs as space-to-depth "
                         "+ a stride-1 convolution: the same integers, a third of the work)")
    args = ap.parse_args()
    g = Graph(onnx.load(args.model))
    mean = [float(v) for v in args.mean.split(",")]
    std = [float(v) for v in args.std.split(",")]
    blob, layers, fused, s2d, names = compile_graph(g, mean, std, args.stem_s2d)
    with open(args.out, "wb") as f:
        f.write(blob)
    if args.names:
        with open(args.names, "w") as f:
            for i, t, (h, w, c), s, zp in names:
                f.write(f"{i} {t} {c} {h} {w} {s:.9g} {zp}\n")
    kinds = collections.Counter({KIND_CONV: "conv", KIND_POOL: "pool", KIND_ADD: "add", KIND_UP: "upsample"}[L.kind]
                                for L in layers)
    print(f"{args.out}: {len(layers)} layers ({', '.join(f'{v} {k}' for k, v in kinds.items())}), {fused} fused"
          f"{', space-to-depth first layer' if s2d else ''}, {len(blob)} bytes")


if __name__ == "__main__":
    main()
