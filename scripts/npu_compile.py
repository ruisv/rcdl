#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compile a QDQ-quantized ONNX model for RCDL's open NPU backend.

    python3 scripts/npu_compile.py model_qdq.onnx out.rnpu \\
        [--mean 0.485,0.456,0.406 --std 0.229,0.224,0.225]

The input is the format onnxruntime's static quantization writes (QDQ:
QuantizeLinear / DequantizeLinear around float operators), uint8
activations, int8 weights per tensor or per output channel. The output is
the layer list rcdl::npu::Network loads (include/rcdl/npu/network.h).

The model's input is the normalised image; --mean / --std (in 0..1 units)
say how it was normalised, and the first convolution takes RGB pixels and
normalises them in the NPU's input converter instead.

Supported: Conv (any kernel, stride, padding; groups 1 or depthwise),
Relu after a Conv or an Add, Add of two tensors one of which a Conv
produces (fused into that Conv: the vendor runtime's ConvAddRelu), MaxPool,
GlobalAveragePool (a depthwise convolution of ones), Flatten, Gemm (a 1x1
convolution). Anything else stops the compiler with the node it met.
"""
import argparse
import collections
import struct
import sys

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference

KIND_CONV, KIND_POOL = 1, 2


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


def compile_graph(g, mean, std):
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
        if op in ("Flatten", "Reshape"):
            src = g.act(n.input[0])
            if qt[src][:2] != qt[out][:2]:
                die(f"{n.name}: a reshape must keep the quantization")
            alias[out] = src  # shape only: the next layer reads its input
            continue
        if op == "Conv":
            if (g.attr(n, "dilations") or [1, 1]) != [1, 1]:
                die(f"{n.name}: dilated convolutions are not supported")
            w, ws, wzp, waxis = g.const(n.input[1])
            group = g.attr(n, "group", 1)
            b = g.const(n.input[2])[0] if len(n.input) > 2 and n.input[2] else None
            k = g.attr(n, "kernel_shape")
            if k[0] != k[1]:
                die(f"{n.name}: non-square kernel")
            st = g.attr(n, "strides", [1, 1])
            if st[0] != st[1]:
                die(f"{n.name}: unequal strides")
            layers.append(Layer(KIND_CONV, name=n.name, x=g.act(n.input[0]), out=out, w=w, ws=ws, wzp=wzp,
                                b=b, k=k[0], stride=st[0], pads=g.attr(n, "pads", [0, 0, 0, 0]),
                                group=group, relu=relu, add=None, at=g.order[id(n)]))
        elif op == "Gemm":
            if g.attr(n, "transB", 0) != 1 or g.attr(n, "transA", 0) != 0:
                die(f"{n.name}: Gemm must be x * W^T")
            w, ws, wzp, waxis = g.const(n.input[1])
            b = g.const(n.input[2])[0] if len(n.input) > 2 and n.input[2] else None
            layers.append(Layer(KIND_CONV, name=n.name, x=g.act(n.input[0]), out=out,
                                w=w.reshape(w.shape[0], w.shape[1], 1, 1), ws=ws, wzp=wzp, b=b, k=1, stride=1,
                                pads=[0, 0, 0, 0], group=1, relu=relu, add=None, at=g.order[id(n)]))
        elif op == "GlobalAveragePool":
            layers.append(Layer(KIND_CONV, name=n.name, x=g.act(n.input[0]), out=out, gap=True, relu=relu,
                                add=None, at=g.order[id(n)]))
        elif op == "MaxPool":
            if relu:
                die(f"{n.name}: ReLU after a max pool")
            k = g.attr(n, "kernel_shape")
            st = g.attr(n, "strides", [1, 1])
            if k[0] != k[1] or st[0] != st[1] or g.attr(n, "ceil_mode", 0):
                die(f"{n.name}: max pool must be square, equal strides, floor mode")
            layers.append(Layer(KIND_POOL, name=n.name, x=g.act(n.input[0]), out=out, k=k[0], stride=st[0],
                                pads=g.attr(n, "pads", [0, 0, 0, 0]), at=g.order[id(n)]))
        elif op == "Add":
            layers.append(Layer("add", name=n.name, a=g.act(n.input[0]), b=g.act(n.input[1]), out=out,
                                relu=relu, at=g.order[id(n)]))
        else:
            die(f"{n.name}: {op} is not supported")

    def resolve(t):
        while t in alias:
            t = alias[t]
        return t

    for L in layers:
        for f in (("a", "b") if L.kind == "add" else ("x",)):
            setattr(L, f, resolve(getattr(L, f)))

    # Fuse every Add into the convolution that produces one of its inputs,
    # the one that runs later (the other input is then ready), as long as
    # nothing else reads that convolution's own output.
    by_out = {L.out: L for L in layers}
    readers = collections.Counter()
    for L in layers:
        for t in ([L.a, L.b] if L.kind == "add" else [L.x]):
            readers[t] += 1
    fused = []
    for L in layers:
        if L.kind != "add":
            continue
        cands = [(by_out.get(t), other) for t, other in ((L.a, L.b), (L.b, L.a))]
        cands = [(c, o) for c, o in cands if c is not None and c.kind == KIND_CONV and not getattr(c, "gap", False)
                 and c.add is None and not c.relu and readers[c.out] == 1]
        if not cands:
            die(f"{L.name}: an Add needs a convolution input that nothing else reads")
        conv, other = max(cands, key=lambda co: co[0].at)
        conv.add = other
        conv.out = L.out
        conv.relu = L.relu
        conv.at = L.at  # runs where the Add was
        fused.append(L)
    layers = sorted((L for L in layers if L.kind != "add"), key=lambda L: L.at)

    # Tensors: the image first, then every layer output.
    tid = {image: 0}
    for L in layers:
        tid.setdefault(L.out, len(tid))
    for L in layers:
        if L.x not in tid or (L.kind == KIND_CONV and L.add is not None and L.add not in tid):
            die(f"{L.name}: an input is produced by no layer")

    def hwc(t):
        shape = qt[t][2]
        if shape is None:
            die(f"{t}: unknown shape")
        if len(shape) == 4:
            return shape[2], shape[3], shape[1]
        if len(shape) == 2:
            return 1, 1, shape[1]
        die(f"{t}: shape {shape}")

    out_name = None
    for o in g.outputs:
        n = g.producer[o]
        out_name = resolve(n.input[0]) if n.op_type == "DequantizeLinear" else None
    if out_name not in tid:
        die("the model output is not the dequantization of a layer's output")

    blob = bytearray(b"RNPU") + struct.pack("<I", 1)
    blob += struct.pack("<I", len(tid))
    for t, i in sorted(tid.items(), key=lambda kv: kv[1]):
        blob += struct.pack("<3i", *hwc(t))
    blob += struct.pack("<I", len(layers))
    for L in layers:
        h, w, c = hwc(L.x)
        xs, xzp, _ = qt[L.x]
        os_, ozp, _ = qt[L.out]
        if L.kind == KIND_POOL:
            pt, pl, pb, pr = L.pads
            blob += struct.pack("<I3i", KIND_POOL, tid[L.x], tid[L.out], -1)
            blob += struct.pack("<9i", h, w, c, L.k, L.stride, pt, pb, pl, pr)
            blob += struct.pack("<fi", xs, xzp)
            if (os_, ozp) != (xs, xzp):
                die(f"{L.name}: a max pool must keep the quantization ({xs},{xzp}) -> ({os_},{ozp})")
            continue
        oh, ow, oc = hwc(L.out)
        if getattr(L, "gap", False):
            # A k x k depthwise convolution of ones, weight scale 1/(k*k).
            if h != w:
                die(f"{L.name}: global average pool of a non-square map")
            k, stride, pads, dw = h, 1, [0, 0, 0, 0], 1
            wq = np.full((k, k, c), 129, np.uint8)  # 1 with zero point 128
            ch_scales, ch_zps, wscale, wzp_t = [], [], 1.0 / (k * k), 128
            bias = np.zeros(c, np.int32)
            if oc != c:
                die(f"{L.name}: channel count changes")
        else:
            k, stride, pads = L.k, L.stride, L.pads
            O, I = L.w.shape[0], L.w.shape[1]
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
            bias = L.b.astype(np.int32) if L.b is not None else np.zeros(oc, np.int32)
        pt, pl, pb, pr = pads
        adds, addzp = (qt[L.add][0], qt[L.add][1]) if L.kind == KIND_CONV and L.add else (1.0, 0)
        pixel = int(tid[L.x] == 0)
        blob += struct.pack("<I3i", KIND_CONV, tid[L.x], tid[L.out], tid[L.add] if L.add else -1)
        blob += struct.pack("<13i", h, w, c, oc, k, stride, pt, pb, pl, pr, dw, int(L.relu), int(L.add is not None))
        blob += struct.pack("<fifififi", xs, xzp, os_, ozp, adds, addzp, wscale, wzp_t)
        blob += struct.pack("<i", len(ch_scales)) + struct.pack(f"<{len(ch_scales)}f", *ch_scales)
        blob += struct.pack("<i", len(ch_zps)) + struct.pack(f"<{len(ch_zps)}i", *ch_zps)
        m = [v * 255 for v in mean] + [0.0] * (4 - len(mean))
        s = [v * 255 for v in std] + [1.0] * (4 - len(std))
        blob += struct.pack("<i4f4fi", pixel, *m, *s, c)
        blob += struct.pack("<I", wq.size) + wq.tobytes()
        blob += struct.pack(f"<{oc}i", *bias.tolist())
    os_, ozp, _ = qt[out_name]
    blob += struct.pack("<ifi", tid[out_name], os_, ozp)
    return blob, layers, len(fused)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--mean", default="0.485,0.456,0.406")
    ap.add_argument("--std", default="0.229,0.224,0.225")
    args = ap.parse_args()
    g = Graph(onnx.load(args.model))
    mean = [float(v) for v in args.mean.split(",")]
    std = [float(v) for v in args.std.split(",")]
    blob, layers, fused = compile_graph(g, mean, std)
    with open(args.out, "wb") as f:
        f.write(blob)
    convs = sum(1 for L in layers if L.kind == KIND_CONV)
    print(f"{args.out}: {len(layers)} layers ({convs} convolutions, {len(layers) - convs} pools, "
          f"{fused} additions fused), {len(blob)} bytes")


if __name__ == "__main__":
    main()
