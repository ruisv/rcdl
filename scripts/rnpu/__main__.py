# SPDX-License-Identifier: Apache-2.0
"""Compile an ONNX model for RCDL's open NPU backend.

    PYTHONPATH=scripts python3 -m rnpu model.onnx out.rnpu \\
        [--shape 1,3,640,640] [--mean 0,0,0 --std 255,255,255] [--input-type u8|f32] \\
        [--precision int8|fp16|cpu] [--calib images.txt [--calib-method minmax|percentile]
        [--equalize] [--float-outputs]] [--sample image.jpg --ref ref.npz]

The input contract is the one rknn-toolkit2 gives a converted model, so a
compiled model is a drop-in for its .rknn: a 4-D input is fed NHWC (as an
image is stored), in u8 or float32 (--input-type), and normalised as
(x - mean) / std per channel (--mean / --std, in the units the input is fed
in) before the network sees it. Other inputs are fed as the ONNX model
declares them. Outputs come back in the ONNX model's shapes (NCHW).

--precision says how the heavy operators run: int8 on the NPU (calibrated
on --calib, a list of image files, or on the QDQ nodes of a model that
onnxruntime quantized), fp16 on the NPU, or everything on the CPU in
float32 (a reference for the other two). What the NPU cannot run stays on
the CPU in float32 either way.

For int8, --calib-method percentile clips each range at its 0.001 % /
99.999 % points, --equalize first balances the channels of each
Conv -> ReLU / LeakyReLU -> Conv pair (cross-layer equalization: exact in
float, and it lets a depthwise layer whose channels differ 100-fold share
one int8 step), and --float-outputs keeps the convolutions that make the
outputs on the CPU in float32. Use calibration images like the ones the
model will see: a driving model's own scenes, text lines for a text-line
classifier. For fp16, a tensor the sample takes past half of fp16's range
stays on the CPU in float32.

--sample runs the float model in onnxruntime on one input (an image file,
an .npy of the raw input, or an .npz of every raw input as in0, in1, ...)
and with --ref saves its outputs, and the raw input the runtime is to be
fed, for checking the compiled model on the board. Feed it what the
application feeds: the range of the values matters to an fp16 build.
"""
import argparse
import copy
import os
import sys

import numpy as np

from . import ir, lower, mpack, verify, version
from .ir import die


def resolve(path, list_file):
    """A path from a list file: as written, else relative to the list's
    directory, else under $RNPU_SRC_ROOT (a copy of another machine's tree)."""
    import os
    if os.path.exists(path):
        return path
    rel = os.path.join(os.path.dirname(os.path.abspath(list_file)), path)
    if os.path.exists(rel):
        return rel
    root = os.environ.get("RNPU_SRC_ROOT")
    if root and os.path.exists(root + path):
        return root + path
    die(f"{path}: not found (listed in {list_file})")


def parse_list(s, typ=float):
    return [typ(v) for v in s.split(",")] if s else None


BGR = False  # --bgr: the model takes BGR images


def load_image(path, h, w, c):
    from PIL import Image
    im = Image.open(path)
    im = im.convert("L" if c == 1 else "RGB").resize((w, h), Image.BILINEAR)
    a = np.asarray(im, np.uint8).reshape(h, w, c)
    return a[:, :, ::-1].copy() if BGR and c == 3 else a


class Inputs:
    """How each model input is fed: raw dtype, layout and normalisation.

    As rknn-toolkit2 presents a converted model: every 4-D input is fed
    NHWC (the first in --input-type, the others float32), normalised by
    --mean / --std (the first input; the others by 0 / 1); every other
    input as the ONNX model declares it, in float32. --plain-input feeds
    the first input as declared, --plain-inputs all of them. A list
    (--input-type u8,u8: a stereo pair) gives each listed input its type
    and the first's --mean / --std."""

    def __init__(self, g, args):
        self.specs = []
        mean, std = parse_list(args.mean), parse_list(args.std)
        types = args.input_type.split(",")
        if any(t not in ("u8", "f32") for t in types):
            die(f"--input-type {args.input_type}: u8 or f32, or a list of them")
        for k, name in enumerate(g.inputs):
            shape = g.shape[name]
            spec = {"name": name, "shape": shape, "layout": "plain", "dtype": "f32", "mean": None, "std": None}
            if len(shape) == 4 and not (args.plain_inputs or (k == 0 and args.plain_input)):
                spec["layout"] = "nhwc"
                c = shape[1]
                if k < len(types):
                    spec["dtype"] = types[k]
                    spec["mean"] = (mean or [0.0]) * (c if mean is None or len(mean) == 1 else 1)
                    spec["std"] = (std or [1.0]) * (c if std is None or len(std) == 1 else 1)
                else:
                    spec["mean"], spec["std"] = [0.0] * c, [1.0] * c
                if len(spec["mean"]) != c or len(spec["std"]) != c:
                    die(f"--mean / --std need {c} values")
            self.specs.append(spec)
        self.onnx_dtype = {name: np.dtype(g.dtype[name]) for name in g.inputs}

    def raw_shape(self, s):
        n, c, h, w = s["shape"] if s["layout"] == "nhwc" else (None,) * 4
        return [n, h, w, c] if s["layout"] == "nhwc" else s["shape"]

    def model_feed(self, raws):
        """The ONNX model's feeds from raw inputs (in the ONNX input types)."""
        feeds = {}
        for s, r in zip(self.specs, raws):
            if s["layout"] == "nhwc":
                x = (r.astype(np.float32) - np.float32(s["mean"])) / np.float32(s["std"])
                feeds[s["name"]] = np.ascontiguousarray(x.transpose(0, 3, 1, 2))
            else:
                feeds[s["name"]] = np.asarray(r).astype(self.onnx_dtype.get(s["name"], np.float32))
        return feeds

    def raw_from(self, s, path):
        if path.endswith(".npy"):
            a = np.load(path)
            if s["layout"] == "nhwc" and list(a.shape) == list(s["shape"]):  # stored NCHW
                a = np.ascontiguousarray(a.transpose(0, 2, 3, 1))
            elif s["layout"] != "nhwc" and list(a.shape) != list(s["shape"]) and a.size == int(np.prod(s["shape"])):
                a = a.reshape(s["shape"])  # ((80, 512) for (1, 80, 512))
            return a.astype(np.uint8 if s["dtype"] == "u8" else np.float32)
        n, c, h, w = s["shape"]
        a = load_image(path, h, w, c)[None]
        return a if s["dtype"] == "u8" else a.astype(np.float32)

    def random_raws(self, g, rng):
        out = []
        for k, s in enumerate(self.specs):
            shp = self.raw_shape(s)
            if s["layout"] == "nhwc" and k == 0:
                a = rng.integers(0, 256, shp).astype(np.uint8 if s["dtype"] == "u8" else np.float32)
            elif np.issubdtype(np.dtype(g.dtype[s["name"]]), np.integer):
                a = np.zeros(shp, np.float32)
            else:
                a = rng.standard_normal(shp).astype(np.float32)
            out.append(a)
        return out


def _ln_source(g, n, known):
    """(sample tensor, axis) a LayerNorm's input takes its values from: itself,
    or what a rewrite made it of (a batch's element, the channels moved last:
    then the sample's axis is 1)."""
    chain = g.origins(n.inputs[0])
    k = next((k for k, t in enumerate(chain) if t in known), len(chain) - 1)
    return chain[k], 1 if any(t.endswith(":chlast") for t in chain[:k]) else -1


def ln_axes(g, known):
    """{tensor: (axis,)}: the sample tensors (known: the names the sample run
    has) whose variance ln_stats needs, each LayerNorm input over the axis it
    normalises."""
    need = {}
    for n in g.nodes:
        if n.op == "LayerNormalization":
            src, ax = _ln_source(g, n, known)
            need.setdefault(src, set()).add(ax)
    return {k: tuple(sorted(v)) for k, v in need.items()}


def ln_stats(g, vals, amax):
    """Each LayerNorm input's smallest variance on the sample (over the axis
    it normalises), into amax as x#varmin: whether fp16 holds its sums
    (npu.layernorm_steps). vals: {tensor: Stat}."""
    for n in g.nodes:
        if n.op == "LayerNormalization":
            src, ax = _ln_source(g, n, vals)
            if src in vals and ax in vals[src].varmin:
                amax[n.inputs[0] + "#varmin"] = vals[src].varmin[ax]


def inherit_ranges(g, amax, big):
    """The largest magnitude, and the place in `big`, of every tensor a
    rewrite made (g.origin), from the tensor its values come from."""
    for t in g.origin:
        src = next((s for s in g.origins(t) if s in amax), None)
        if src is not None and src != t:
            amax[t] = amax[src]
            if src in big:
                big.add(t)


def emit(em, g, inputs, P=None, args_=None):
    """Every node in graph order: the NPU plan's nodes where it has them,
    CPU nodes otherwise, with a conversion wherever a tensor is needed on
    the other side from where it was made."""
    from . import npu as npum
    loc = {}            # ONNX tensor -> {"cpu", "npu"}: where it exists so far
    lazy = {}           # normalised image -> its Preprocess, emitted when the CPU needs it
    in_specs = []
    for s in inputs.specs:
        raw = s["name"] + ":raw" if s["layout"] == "nhwc" else s["name"]
        if s["layout"] == "nhwc":
            g.shape[raw] = inputs.raw_shape(s)
            lazy[s["name"]] = (raw, s)
        tid = em.tensor(raw)
        loc[raw] = {"cpu"}
        if s["layout"] != "nhwc":
            loc[s["name"]] = {"cpu"}
        in_specs.append({"tensor": tid, "dtype": s["dtype"], "layout": s["layout"]})

    def npu_name(t):
        return t + "@npu"

    def npu_entry(t):
        """The runtime tensor holding ONNX tensor t on the NPU."""
        t = P.resolve(t)
        root, off = P.views.find(t)
        if root != t:
            npu_entry(root)
        name = npu_name(t)
        if name not in em.ids:
            C, H, W = npum.tchw(P, t)
            s_, zp = P.q(t)
            em.g.shape[name] = g.shape[t]
            f16 = P.fp16 or t in P.f16t
            em.tensor(name, where="npu", c=C, h=H, w=W, root=em.ids[npu_name(root)] if root != t else -1,
                      off=off, q=[float(s_), int(zp)] if not f16 or P.fp16 else [1.0, 0], fmt="f16" if f16 else "i8")
        return name

    def need_cpu(t):
        t = P.relaid.get(t, t) if P else t
        if not t or t in g.consts:
            return t
        if t in lazy and "cpu" not in loc.get(t, ()):
            raw, s = lazy[t]
            em.node("Preprocess", [raw], [t], mean=s["mean"], std=s["std"])
            loc.setdefault(t, set()).add("cpu")
        if "cpu" in loc.get(t, ()):
            return t
        r = P.resolve(t) if P else t
        if P is None or "npu" not in loc.get(r, ()):
            die(f"{t}: needed before it is computed")
        # The layout of the CPU tensor asked for: an alias of another layout
        # (a free transpose) converts into its own.
        extra = {"rows": 1} if t in P.rows else {}
        if P and r in P.pc_out:  # (a step and a zero point per channel)
            so, zo = P.pc_out[r]
            extra.update(pc_scale=[float(v) for v in so], pc_zp=[float(v) for v in zo])
        em.node("NpuToCpu", [npu_entry(r)], [t], **extra)
        loc.setdefault(t, set()).add("cpu")
        return t

    def need_npu(t):
        r = P.resolve(t)
        if "npu" in loc.get(r, ()):
            return npu_entry(r)
        em.node("CpuToNpu", [need_cpu(r)], [npu_entry(r)], **({"rows": 1} if r in P.rows else {}))
        loc.setdefault(r, set()).add("npu")
        return npu_name(r)

    def made_npu(t):
        loc.setdefault(P.resolve(t), set()).add("npu")
        return npu_entry(t)

    def npu_consumed(t):
        """Whether an NPU node takes tensor t (or a view or alias of it)."""
        r = P.resolve(t)
        same = {k for k in g.shape if P.resolve(k) == r or P.views.find(P.resolve(k))[0] == r}
        return any(id(n) in P.member_of for n in g.nodes if any(i in same for i in n.inputs))

    def static_bias(op, k, Nk):
        """Head k's scores bias as the convolution's constant one (zeros
        when the run computes it)."""
        b = op.bias
        return (np.zeros(Nk) if b is None or isinstance(b, dict) else b[k]).astype("<f4").tobytes()

    def dyn_bias(op, k, Nk):
        """Head k's scores bias the run computes: its CPU tensor and offset
        (per head, or one for all), as run-time bias attributes."""
        b = op.bias
        if not isinstance(b, dict):
            return {}
        return dict(dyn_b=em.tensor(need_cpu(b["t"])), dyn_b_off=k * Nk if b["per_head"] else 0)

    for n in g.nodes:
        op = P.member_of.get(id(n)) if P else None
        if op is None:
            for i in n.inputs:
                need_cpu(i)
            lower.cpu_node(em, n)
            for o in n.outputs:
                if o:
                    loc.setdefault(o, set()).add("cpu")
            continue
        if n is not op.anchor:
            continue
        if op.kind == "conv" and getattr(op, "f16", False):
            # Mixed precision (--fp16-ops): int8 x to fp16 integers (q - zx),
            # the convolution in fp16 with sx in its weights and its own
            # float bias, then y / sy + zy to int8 (the int8 op's output).
            x = need_npu(op.ins[0])
            (sx, zx), (sy, zy) = P.q(op.ins[0]), P.q(op.out)
            C, H, W = npum.tchw(P, P.resolve(op.ins[0]))
            OC, OH, OW = npum.tchw(P, op.out)

            def f16t(nm, c, h, w):
                em.g.shape[nm] = [1, c, h, w]
                P.quant[nm] = (1.0, 0)
                em.tensor(nm, where="npu", c=c, h=h, w=w, root=-1, off=0, q=[1.0, 0], fmt="f16")
                return nm
            xf, yf = f16t(op.out + ":f16x", C, H, W), f16t(op.out + ":f16y", OC, OH, OW)
            em.node("NpuDpu", [x], [xf], data_format=0x40000000, rdma_mode=0x7801, bs_cfg=0x20050,
                    bs_alu=int(np.int32(128 - int(zx)).view(np.uint32)), bs_mul=0, bn_cfg=0x53, bn_alu=0,
                    bn_mul=0, ew_cfg=0x383, out_scale=0x10001, bs_ow_cfg=0x126)
            fop = npum.Op("conv", None, [], [xf], yf, w=np.asarray(op.w, np.float32) * np.float32(sx), wname=None,
                          b=getattr(op, "b0", op.b), kh=op.kh, kw=op.kw, sh=op.sh, sw=op.sw, pads=list(op.pads),
                          dw=op.dw, pix=False, act=npum.ACT_NONE, relu=op.relu, add=None, prelu=None, lut_step=None,
                          act_a=0.0, act_b=0.0, dilations=getattr(op, "dilations", None))
            em.node("NpuConv", [], [], **npum.conv_attrs_f16(P, fop))
            em.nodes[-1]["in"] = [em.ids[xf]]
            em.nodes[-1]["out"] = [em.ids[yf]]
            em.node("NpuDpu", [yf], [made_npu(op.out)], data_format=0x08000002, rdma_mode=0x17b49,
                    feature_mode=0x800001e5, bs_cfg=0x42, bs_alu=0,
                    bs_mul=int(np.float16(1.0 / float(sy)).view(np.uint16)) << 16, bn_cfg=0x20050,
                    bn_alu=int(np.float32(zy - 128).view(np.uint32)), bn_mul=0, ew_cfg=0x383, out_scale=0x10001)
            continue
        if op.kind == "conv":
            if op.pix:
                raw, s = lazy[op.ins[0]]
                em.tensors[em.ids[raw]]["npu_raw"] = 1
                ins = [raw]
                in_q = P.q(op.ins[0])
            else:
                ins = [need_npu(op.ins[0])]
                in_q = P.q(op.ins[0])
            if op.add:
                ins.append(need_npu(op.add))
            s2d = npum.space_to_depth(P, op, in_q) if op.pix and (not args_.no_s2d or op.sh > 7) else None
            if s2d is None and op.sh > 7:
                die(f"{op.out}: a stride-{op.sh} convolution without its space-to-depth rewrite")
            if s2d is not None:
                copy, main, shape = s2d
                mid = op.ins[0] + ":s2d"
                g.shape[mid] = shape
                P.quant[mid] = tuple(in_q)
                a = npum.conv_attrs(P, op, in_q, copy)
                a["pixels"] = {"mean": [float(v) for v in s["mean"]], "std": [float(v) for v in s["std"]],
                               "channels": int(s["shape"][1])}
                em.node("NpuConv", [], [], **a)
                em.nodes[-1]["in"] = [em.ids[raw]]
                em.nodes[-1]["out"] = [em.ids[made_npu(mid)]]
                em.node("NpuConv", [], [], **npum.conv_attrs(P, op, in_q, main))
                em.nodes[-1]["in"] = [em.ids[npu_entry(mid)]]
                em.nodes[-1]["out"] = [em.ids[made_npu(op.out)]]
                continue
            attrs = npum.conv_attrs(P, op, in_q)
            if op.pix:
                attrs["pixels"] = {"mean": [float(v) for v in s["mean"]], "std": [float(v) for v in s["std"]],
                                   "channels": int(s["shape"][1])}
            if getattr(op, "gn", None) is not None:
                # A group normalisation: its statistics on the CPU into the
                # scale and shift per channel (A then B) this depthwise
                # convolution takes as run-time weights (times the input's
                # unit) and bias.
                gn = op.gn
                C = int(g.shape[gn["x"]][1])
                xc = need_cpu(op.ins[0])
                mc = need_cpu(gn["mask"]) if gn["mask"] else ""
                cc = need_cpu(gn["cnt"]) if gn["cnt"] else ""
                coef = op.out + ":gn_coef"
                g.shape[coef] = [2 * C]
                rts = [need_cpu(gn[k]) if gn.get(k) else "" for k in ("gamma_t", "beta_t")]
                em.node("GroupNormCoef", [xc, mc, cc] + (rts if any(rts) else []), [coef], groups=int(gn["G"]),
                        epsilon=float(gn["eps"]),
                        gamma=[float(v) for v in gn["gamma"]], beta=[float(v) for v in gn["beta"]])
                loc.setdefault(coef, set()).add("cpu")
                attrs.update(dyn_w=em.tensor(coef), dyn_off=0, dyn_scale=float(P.q(op.ins[0])[0]),
                             dyn_b=em.tensor(coef), dyn_b_off=C)
            em.node("NpuConv", [], [], **attrs)
            em.nodes[-1]["in"] = [em.ids[i] for i in ins]
            em.nodes[-1]["out"] = [em.ids[made_npu(op.out)]]
        elif op.kind == "linear_split":
            xin = need_npu(op.ins[0])
            in_q = P.q(op.ins[0])
            made_npu(op.out)
            for part in op.parts:
                em.node("NpuConv", [], [], **npum.conv_attrs(P, part, in_q))
                em.nodes[-1]["in"] = [em.ids[xin]]
                em.nodes[-1]["out"] = [em.ids[npu_entry(part.out)]]
        elif op.kind == "ln":
            int8 = getattr(op, "int8", None)
            th, tw = op.H, op.W
            eps, xin = op.eps, None
            if int8:
                # The input as fp16: an fp16 residual stream (stream_add) as it
                # is, the CPU's float uploaded so, or the NPU's int8 integers
                # converted (the vendor runtime's 0x40000000; LN(s (q - zp)) is
                # LN(q - 128 + c) with eps / s^2).
                r = P.resolve(op.ins[0])
                if r in P.f16t:
                    xin = need_npu(r)
                elif "npu" in loc.get(r, ()):
                    xin = "int8"
                    eps /= float(P.q(r)[0]) ** 2
            steps, chans = npum.layernorm_steps(op.K, th, tw, eps, op.gamma, op.beta, wide=op.wide, amax=op.amax)
            if int8 and not npu_consumed(op.out):
                P.f16t.add(P.resolve(op.out))  # the CPU takes it: fp16, not rounded to int8 on the way
            x = need_npu(op.ins[0]) if not int8 or xin is not None else None
            if not int8 and x is not None and float(P.q(op.ins[0])[0]) != 1.0:
                # A table's output (integers times its step) as LayerNorm's
                # input: x is the mean's convolution input and the deviation's
                # addend, which takes its tensor as it is: to unit scale first.
                nm = f"{op.out}:ln_xu@npu"
                em.g.shape[nm] = [1, op.K, th, tw]
                em.tensor(nm, where="npu", c=op.K, h=th, w=tw, root=-1, off=0, q=[1.0, 0], fmt="f16")
                em.node("NpuConv", [x], [nm], **npum._conv16(op.K, th, tw, op.K,
                                                            np.full(op.K, float(P.q(op.ins[0])[0])), dw=True))
                x = nm
            names = {"x": x, "y": made_npu(op.out)}
            if int8:
                if xin is not None and xin != "int8":
                    names["xf"] = xin
                else:
                    nm = f"{op.out}:ln_xf@npu"
                    em.g.shape[nm] = [1, op.K, th, tw]
                    em.tensor(nm, where="npu", c=op.K, h=th, w=tw, root=-1, off=0, q=[1.0, 0], fmt="f16")
                    names["xf"] = nm
                    if xin == "int8":
                        em.node("NpuDpu", [x], [nm], data_format=0x40000000, rdma_mode=0x7801, bs_cfg=0x53, bs_alu=0,
                                bs_mul=0, bn_cfg=0x53, bn_alu=0, bn_mul=0, ew_cfg=0x383, out_scale=0x10001,
                                bs_ow_cfg=0x126)
                    else:
                        r = P.resolve(op.ins[0])
                        em.node("CpuToNpu", [need_cpu(r)], [nm], rows=1)
                yk = "y" if P.resolve(op.out) in P.f16t else "yf"
                steps = [(o, ["xf" if i == "x" else i for i in ins], yk if out == "y" else out, a)
                         for o, ins, out, a in steps]
                if yk == "yf":
                    # back to int8 in the output's quantization (the vendor
                    # runtime's COMB_USE conversion)
                    nm = f"{op.out}:ln_yf@npu"
                    em.g.shape[nm] = [1, op.K, th, tw]
                    em.tensor(nm, where="npu", c=op.K, h=th, w=tw, root=-1, off=0, q=[1.0, 0], fmt="f16")
                    names["yf"] = nm
                    sy, zy = P.q(op.out)
                    steps.append(("NpuDpu", ["yf"], "y", dict(
                        data_format=0x08000002, rdma_mode=0x17b49, feature_mode=0x800001e5, bs_cfg=0x42, bs_alu=0,
                        bs_mul=int(np.float16(1.0 / sy).view(np.uint16)) << 16, bn_cfg=0x20050,
                        bn_alu=int(np.float32(zy - 128).view(np.uint32)), bn_mul=0, ew_cfg=0x383,
                        out_scale=0x10001)))
            for key, c in chans.items():
                nm = f"{op.out}:ln_{key}@npu"
                em.g.shape[nm] = [1, c, th, tw]
                em.tensor(nm, where="npu", c=c, h=th, w=tw, root=-1, off=0, q=[1.0, 0], fmt="f16")
                names[key] = nm
            for opn, ins, out, attrs in steps:
                em.node(opn, [names[i] for i in ins], [names[out]], **attrs)
        elif op.kind == "ksplit":
            # A convolution over slices of its input channels (its weights
            # past the convolution buffer whole, or --ksplit-linear), each
            # adding the last.
            x = need_npu(op.ins[0])
            root, off = P.views.find(P.resolve(op.ins[0]))
            root_id = em.ids[npu_entry(root)]
            C, H, W = npum.tchw(P, P.resolve(op.ins[0]))
            prev = None
            for k, (c0, c1) in enumerate(op.parts):
                vin = f"{op.out}:kin{k}"
                g.shape[vin] = [1, c1 - c0, H, W]
                if P.q(op.ins[0])[0] != 1.0:
                    P.f16s[vin] = P.q(op.ins[0])[0]
                em.tensor(vin + "@npu", where="npu", c=c1 - c0, h=H, w=W, root=root_id, off=int(off + c0),
                          q=[float(P.q(op.ins[0])[0]), 0], fmt="f16")
                last = k == len(op.parts) - 1
                pout = op.out if last else f"{op.out}:kp{k}"
                if not last:
                    g.shape[pout] = list(g.shape[op.out])
                    if op.out in P.rows:  # (a linear layer's token rows)
                        P.rows.add(pout)
                sub = npum.Op("conv", None, [], [vin], pout, w=op.w[:, c0:c1], wname=None,
                              b=op.b if k == 0 else None, kh=op.kh, kw=op.kw, sh=op.sh, sw=op.sw, pads=op.pads,
                              dw=False, pix=False, act=npum.ACT_NONE, relu=False, add=prev, prelu=None, lut_step=None)
                em.node("NpuConv", [], [], **npum.conv_attrs_f16(P, sub))
                em.nodes[-1]["in"] = [em.ids[vin + "@npu"]] + ([em.ids[npu_entry(prev)]] if prev else [])
                em.nodes[-1]["out"] = [em.ids[made_npu(pout)]]
                prev = pout
        elif op.kind == "gapc":
            # A large map's mean: means of blocks (depthwise, kernel ==
            # stride), then the whole remaining map's.
            src = need_npu(op.ins[0])
            C = int(g.shape[op.ins[0]][1])
            cur = op.ins[0]
            for k, (h, w, kh, kw) in enumerate(op.stages):
                nm = f"{op.out}:gap{k}"
                g.shape[nm] = [1, C, h // kh, w // kw]
                if not P.fp16:
                    P.quant[nm] = P.q(op.ins[0])  # (a mean keeps its input's range)
                sop = npum.Op("conv", None, [], [cur], nm, w=np.full((C, 1, kh, kw), 1.0 / (kh * kw), np.float32),
                              wname=None, b=None, kh=kh, kw=kw, sh=kh, sw=kw, pads=[0, 0, 0, 0], dw=True, pix=False,
                              act=npum.ACT_NONE, relu=False, add=None, prelu=None, lut_step=None)
                em.node("NpuConv", [], [], **(npum.conv_attrs_f16(P, sop) if P.fp16 else
                                             npum.conv_attrs(P, sop, P.q(cur))))
                em.nodes[-1]["in"] = [em.ids[src if k == 0 else npu_entry(cur)]]
                em.nodes[-1]["out"] = [em.ids[made_npu(nm)]]
                cur = nm
            h, w = op.last
            lop = npum.Op("conv", None, [], [cur], op.out, gap=True, kh=h, kw=w, sh=1, sw=1, pads=[0, 0, 0, 0],
                          dw=True, pix=False, b=None, act=npum.ACT_NONE, relu=False, add=None, prelu=None,
                          lut_step=None, w=None, wname=None)
            em.node("NpuConv", [], [], **(npum.conv_attrs_f16(P, lop) if P.fp16 else npum.conv_attrs(P, lop, P.q(cur))))
            em.nodes[-1]["in"] = [em.ids[npu_entry(cur)]]
            em.nodes[-1]["out"] = [em.ids[made_npu(op.out)]]
        elif op.kind == "chmul":
            # x times a per-channel gate on the NPU: BS by the gate's unit,
            # BN by the gate per channel, read from its tensor.
            x, gt = need_npu(op.ins[0]), need_npu(op.ins[1])
            if not P.fp16:
                # int8: x and the gate to fp16 integers (q - zp), their product
                # times sx sg / so per channel, back to int8 (+ zo)
                (sx, zx), (sgq, zg), (so, zo) = P.q(op.ins[0]), P.q(op.ins[1]), P.q(op.out)
                C, H, W = npum.tchw(P, P.resolve(op.ins[0]))

                def f16t(nm, c, h, w):
                    em.g.shape[nm] = [1, c, h, w]
                    em.tensor(nm, where="npu", c=c, h=h, w=w, root=-1, off=0, q=[1.0, 0], fmt="f16")
                    return nm
                xf, gf, yf = f16t(op.out + ":xf", C, H, W), f16t(op.out + ":gf", C, 1, 1), f16t(op.out + ":yf", C, H, W)
                for src_, dst_, z in ((x, xf, zx), (gt, gf, zg)):
                    em.node("NpuDpu", [src_], [dst_], data_format=0x40000000, rdma_mode=0x7801, bs_cfg=0x20050,
                            bs_alu=int(np.int32(128 - int(z)).view(np.uint32)), bs_mul=0, bn_cfg=0x53, bn_alu=0,
                            bn_mul=0, ew_cfg=0x383, out_scale=0x10001, bs_ow_cfg=0x126)
                k = float(sx) * float(sgq) / float(so)
                em.node("NpuDpu", [xf, gf], [yf], data_format=0x48000002, rdma_mode=0x17849, bs_cfg=0x42, bs_alu=0,
                        bs_mul=int(np.float16(k).view(np.uint16)) << 16, bn_cfg=0x42, bn_alu=0, bn_mul=0,
                        bn_mul_operand=1, ew_cfg=0x383, out_scale=0x10001)
                em.node("NpuDpu", [yf], [made_npu(op.out)], data_format=0x08000002, rdma_mode=0x17b49,
                        feature_mode=0x800001e5, bs_cfg=0x42, bs_alu=0,
                        bs_mul=int(np.float16(1.0).view(np.uint16)) << 16, bn_cfg=0x20050,
                        bn_alu=int(np.float32(zo - 128).view(np.uint32)), bn_mul=0, ew_cfg=0x383, out_scale=0x10001)
                continue
            sg = float(P.q(op.ins[1])[0])
            em.node("NpuDpu", [x, gt], [made_npu(op.out)], data_format=0x48000002, rdma_mode=0x17849,
                    bs_cfg=0x42 if sg != 1.0 else 0x53, bs_alu=0,
                    bs_mul=(int(np.float16(sg).view(np.uint16)) << 16) if sg != 1.0 else 0, bn_cfg=0x42, bn_alu=0,
                    bn_mul=0, bn_mul_operand=1, ew_cfg=0x383, out_scale=0x10001)
        elif op.kind == "se16":
            # int8 x times its squeeze-and-excitation gate, all in fp16 (npu.py
            # se16): x to fp16 integers (q - zx), their mean (staged), the two
            # small convolutions (sx folded into the first's weights), the hard
            # sigmoid by the table in steps of 2^-11, the product times
            # sx 2^-11 / so per element, back to int8 (+ zo).
            x = need_npu(op.ins[0])
            (sx, zx), (so, zo) = P.q(op.ins[0]), P.q(op.out)
            C, H, W = npum.tchw(P, P.resolve(op.ins[0]))
            gstep = 2.0 ** -11

            def f16t(nm, c, h, w, scale=1.0):
                em.g.shape[nm] = [1, c, h, w]
                P.quant[nm] = (scale, 0)
                em.tensor(nm, where="npu", c=c, h=h, w=w, root=-1, off=0, q=[scale, 0], fmt="f16")
                return nm

            def conv16(src, dst, **kw):
                cop = npum.Op("conv", None, [], [src], dst, **dict(dict(
                    wname=None, b=None, kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0], dw=False, pix=False,
                    act=npum.ACT_NONE, relu=False, add=None, prelu=None, lut_step=None, act_a=0.0, act_b=0.0), **kw))
                em.node("NpuConv", [], [], **npum.conv_attrs_f16(P, cop))
                em.nodes[-1]["in"] = [em.ids[src]]
                em.nodes[-1]["out"] = [em.ids[dst]]

            xf = f16t(op.out + ":xf", C, H, W)
            em.node("NpuDpu", [x], [xf], data_format=0x40000000, rdma_mode=0x7801, bs_cfg=0x20050,
                    bs_alu=int(np.int32(128 - int(zx)).view(np.uint32)), bs_mul=0, bn_cfg=0x53, bn_alu=0,
                    bn_mul=0, ew_cfg=0x383, out_scale=0x10001, bs_ow_cfg=0x126)
            if H <= 16 and W <= 16 and npum.fits_cbuf(C, W, H, W, 0, C, True, True):
                stages, h, w = [], H, W
            else:
                stages, h, w = npum.mean_stages(C, H, W, True)
            cur = xf
            for k, (sh_, sw_, kh, kw) in enumerate(stages):
                nm = f16t(f"{op.out}:se_m{k}", C, sh_ // kh, sw_ // kw)
                conv16(cur, nm, w=np.full((C, 1, kh, kw), 1.0 / (kh * kw), np.float32), kh=kh, kw=kw, sh=kh, sw=kw,
                       dw=True)
                cur = nm
            mf = f16t(op.out + ":se_mean", C, 1, 1)
            conv16(cur, mf, gap=True, kh=h, kw=w, dw=True, w=None)
            w1 = np.asarray(g.consts[op.c1.inputs[1]], np.float32)
            b1 = np.asarray(g.consts[op.c1.inputs[2]], np.float32).reshape(-1) if len(op.c1.inputs) > 2 and \
                op.c1.inputs[2] else None
            w2 = np.asarray(g.consts[op.c2.inputs[1]], np.float32)
            b2 = np.asarray(g.consts[op.c2.inputs[2]], np.float32).reshape(-1) if len(op.c2.inputs) > 2 and \
                op.c2.inputs[2] else None
            h1 = f16t(op.out + ":se_h", int(w1.shape[0]), 1, 1)
            conv16(mf, h1, w=w1 * np.float32(sx), b=b1, relu=True)
            gf = f16t(op.out + ":se_g", C, 1, 1, gstep)
            conv16(h1, gf, w=w2, b=b2, act=npum.ACT_HARDSIGMOID, act_a=op.alpha, act_b=op.beta, lut_step=gstep)
            k = float(sx) * gstep / float(so)
            yf = f16t(op.out + ":se_y", C, H, W)
            em.node("NpuDpu", [xf, gf], [yf], data_format=0x48000002, rdma_mode=0x17849, bs_cfg=0x42, bs_alu=0,
                    bs_mul=int(np.float16(k).view(np.uint16)) << 16, bn_cfg=0x42, bn_alu=0, bn_mul=0,
                    bn_mul_operand=1, ew_cfg=0x383, out_scale=0x10001)
            em.node("NpuDpu", [yf], [made_npu(op.out)], data_format=0x08000002, rdma_mode=0x17b49,
                    feature_mode=0x800001e5, bs_cfg=0x42, bs_alu=0,
                    bs_mul=int(np.float16(1.0).view(np.uint16)) << 16, bn_cfg=0x20050,
                    bn_alu=int(np.float32(zo - 128).view(np.uint32)), bn_mul=0, ew_cfg=0x383, out_scale=0x10001)
        elif op.kind == "gated":
            # x g(x), g bounded by 1 (a GELU whose outputs pass a table's
            # reach): g by the table in an identity depthwise convolution,
            # then times its step and times x on the DPU (EW product).
            x = need_npu(op.ins[0])
            C, th, tw = npum.tchw(P, P.resolve(op.ins[0]))
            gname = op.out + ":gate"
            step = 2.0 ** -13  # (g at most 1: 8192 steps)
            g.shape[gname] = list(g.shape[op.ins[0]])
            if op.ins[0] in P.rows:
                P.rows.add(gname)
            P.f16s[gname] = step
            gop = npum.Op("conv", None, [], [op.ins[0]], gname, w=np.ones((C, 1, 1, 1), np.float32), wname=None,
                          b=None, kh=1, kw=1, sh=1, sw=1, pads=[0, 0, 0, 0], dw=True, pix=False,
                          act=npum.ACT_TABLE, table=op.gate, act_a=0.0, act_b=0.0, relu=False, add=None,
                          prelu=None, lut_step=step)
            em.node("NpuConv", [], [], **npum.conv_attrs_f16(P, gop))
            em.nodes[-1]["in"] = [em.ids[x]]
            em.nodes[-1]["out"] = [em.ids[made_npu(gname)]]
            em.node("NpuDpu", [npu_entry(gname), x], [made_npu(op.out)], data_format=0x48000002, rdma_mode=0x17849,
                    bs_cfg=0x42, bs_alu=0, bs_mul=int(np.float16(step).view(np.uint16)) << 16, bn_cfg=0x53, bn_alu=0,
                    bn_mul=0, ew_cfg=0x108003c4, out_scale=0x10001)
        elif op.kind == "stream_add":
            # x + ls s (q - zp): the int8 f(x) to fp16 integers (q - zp), then
            # times the layer scale ls and its step s per channel (BN, fp16
            # from memory) and plus the fp16 stream x (EW sum).
            xs_ = need_npu(op.ins[0])
            f8 = need_npu(op.ins[1])
            sf, zf = P.q(op.ins[1])
            C, th, tw = npum.tchw(P, P.resolve(op.out))
            ff = f"{op.out}:f16@npu"
            em.g.shape[ff] = [1, C, th, tw]
            em.tensor(ff, where="npu", c=C, h=th, w=tw, root=-1, off=0, q=[1.0, 0], fmt="f16")
            em.node("NpuDpu", [f8], [ff], data_format=0x40000000, rdma_mode=0x7801, bs_cfg=0x20050,
                    bs_alu=int(np.int32(128 - int(zf)).view(np.uint32)), bs_mul=0, bn_cfg=0x53, bn_alu=0, bn_mul=0,
                    ew_cfg=0x383, out_scale=0x10001, bs_ow_cfg=0x126)
            em.node("NpuDpu", [ff, xs_], [made_npu(op.out)], data_format=0x48000002, rdma_mode=0x17849, bs_cfg=0x53,
                    bs_alu=0, bs_mul=0, bn_cfg=0x42, bn_alu=0, bn_mul=0,
                    bn_mul_pc=[float(v) for v in np.asarray(op.ls, np.float64) * float(sf)], ew_cfg=0x108202c0,
                    out_scale=0x10001)
        elif op.kind == "attention" and getattr(op, "heads", None):
            # Heads read where their projections leave them: Q as channel
            # slices of its token tensor on the NPU, K and V repacked from
            # its CPU copy (rows C apart), each head's values written into
            # the merged token tensor's channels. No Split, Reshape or
            # Transpose, no per-head conversion.
            hd = op.heads
            m1, m2 = op.mm1, op.mm2
            H, M, D, Nk, Dv = m1["batch"], m1["M"], m1["K"], m1["N"], m2["N"]
            th, tw = npum.attn_hw(M)
            steps, chans, scales = npum.softmax_steps(Nk, th, tw)
            q_entry = need_npu(hd["q"][0])
            q_root, q_off = P.views.find(P.resolve(hd["q"][0]))
            q_root_id = em.ids[npu_entry(q_root)]
            kc, vc = need_cpu(hd["k"][0]), need_cpu(hd["v"][0])
            Ck, Cv = int(g.shape[hd["k"][0]][-1]), int(g.shape[hd["v"][0]][-1])
            out_entry = made_npu(op.out)
            out_root, out_off = P.views.find(P.resolve(op.out))
            out_root_id = em.ids[npu_entry(out_root)]
            # (the scale times Q's unit: a table's output holds multiples of its step)
            q_base, att_scale = hd["q"][1], float(op.scale) * (P.q(hd["q"][0])[0] if P.fp16 else 1.0)
            if not P.fp16:
                # int8 model: the heads' Q channels converted to fp16 (the
                # integers q - zp, the scale into the scores'), the heads'
                # values merged in fp16 and converted to the output's int8.
                sq, zq = P.q(hd["q"][0])
                q8 = f"{op.out}:q8@npu"
                em.g.shape[q8] = [1, H * D, th, tw]
                em.tensor(q8, where="npu", c=H * D, h=th, w=tw, root=q_root_id, off=int(q_off + q_base),
                          q=[float(sq), int(zq)], fmt="i8")
                qf = f"{op.out}:qf@npu"
                em.g.shape[qf] = [1, H * D, th, tw]
                em.tensor(qf, where="npu", c=H * D, h=th, w=tw, root=-1, off=0, q=[1.0, 0], fmt="f16")
                em.node("NpuDpu", [q8], [qf], data_format=0x40000000, rdma_mode=0x7801, bs_cfg=0x20050,
                        bs_alu=int(np.int32(128 - int(zq)).view(np.uint32)), bs_mul=0, bn_cfg=0x53, bn_alu=0,
                        bn_mul=0, ew_cfg=0x383, out_scale=0x10001, bs_ow_cfg=0x126)
                q_root_id, q_off, q_base, att_scale = em.ids[qf], 0, 0, att_scale * float(sq)
                of = f"{op.out}:of@npu"
                _, oh, ow = npum.tchw(P, P.resolve(op.out))  # (PSA: its map's height and width)
                em.g.shape[of] = [1, H * Dv, oh, ow]
                em.tensor(of, where="npu", c=H * Dv, h=oh, w=ow, root=-1, off=0, q=[1.0, 0], fmt="f16")
                int8_out = out_entry
                out_root_id, out_off = em.ids[of], 0

            def view(nm, c, root_id, off):
                em.g.shape[nm] = [1, c, th, tw]
                em.tensor(nm, where="npu", c=c, h=th, w=tw, root=root_id, off=int(off),
                          q=list(em.tensors[root_id]["q"]), fmt="f16")
                return nm

            def npu_t(nm, c, s=1.0):
                em.g.shape[nm] = [1, c, th, tw]
                em.tensor(nm, where="npu", c=c, h=th, w=tw, root=-1, off=0, q=[float(s), 0], fmt="f16")
                return nm
            wz = lambda o, i: np.zeros((o, 1, 1, i), np.float16).tobytes()
            for k in range(H):
                an = view(f"{op.out}:qh{k}@npu", D, q_root_id, q_off + q_base + k * D)
                yn = view(f"{op.out}:yh{k}@npu", Dv, out_root_id, out_off + k * Dv)
                sn, pn = npu_t(f"{op.out}:s{k}@npu", Nk), npu_t(f"{op.out}:p{k}@npu", Nk)
                names = {"x": sn, "y": pn}
                for key, c in chans.items():
                    names[key] = npu_t(f"{op.out}:sm{k}_{key}@npu", c, scales.get(key, 1.0))
                em.node("NpuConv", [an], [sn], in_h=th, in_w=tw, in_c=D, out_c=Nk, kh=1, kw=1, sh=1, sw=1,
                        pads=[0, 0, 0, 0], depthwise=0, relu=0, act=0, act_alpha=0.0, act_beta=0.0, add=0, fp16=1,
                        in_q=[1.0, 0], out_q=[1.0, 0], w_q=[1.0, 0], w_scales=[], w_zps=[], weights=wz(Nk, D),
                        bias=static_bias(op, k, Nk), dyn_w=em.tensor(kc), dyn_off=hd["k"][1] + k * D,
                        dyn_stride=Ck, dyn_t=1, dyn_scale=att_scale, **dyn_bias(op, k, Nk))
                for opn, ins, out, attrs in steps:
                    em.node(opn, [names[i] for i in ins], [names[out]], **attrs)
                em.node("NpuConv", [pn], [yn], in_h=th, in_w=tw, in_c=Nk, out_c=Dv, kh=1, kw=1, sh=1, sw=1,
                        pads=[0, 0, 0, 0], depthwise=0, relu=0, act=0, act_alpha=0.0, act_beta=0.0, add=0, fp16=1,
                        in_q=[1.0, 0], out_q=[1.0, 0], w_q=[1.0, 0], w_scales=[], w_zps=[], weights=wz(Dv, Nk),
                        bias=np.zeros(Dv, "<f4").tobytes(), dyn_w=em.tensor(vc), dyn_off=hd["v"][1] + k * Dv,
                        dyn_stride=Cv, dyn_scale=float(hd["vscale"]))
            if not P.fp16:
                so, zo = P.q(op.out)
                em.node("NpuDpu", [of], [int8_out], data_format=0x08000002, rdma_mode=0x17b49,
                        feature_mode=0x800001e5, bs_cfg=0x42, bs_alu=0,
                        bs_mul=int(np.float16(1.0 / so).view(np.uint16)) << 16, bn_cfg=0x20050,
                        bn_alu=int(np.float32(zo - 128).view(np.uint32)), bn_mul=0, ew_cfg=0x383, out_scale=0x10001)
        elif op.kind == "attention":
            # Per batch element (head), per column band: its rows of Q to the
            # NPU, the scores by K^T as run-time weights (the scale folded
            # in), the softmax on the NPU, the values by V as run-time
            # weights, its rows back. M > 8191 is split into column bands
            # (attn_bands): the softmax runs per query, so the bands are
            # independent and the split is exact. M <= 8191 is the single
            # band [(0, M)] and emits exactly as before.
            q, kt, v = (need_cpu(t) for t in op.ins)
            m1, m2 = op.mm1, op.mm2
            M, D, Nk, Dv = m1["M"], m1["K"], m1["N"], m2["N"]
            bands = getattr(op, "bands", None) or npum.attn_bands(M)
            nar = len(bands) > 1
            wz = lambda o, i: np.zeros((o, 1, 1, i), np.float16).tobytes()
            for b, (s0, bw) in enumerate(bands):
                suf = f"b{b}" if nar else ""
                th, tw = npum.attn_hw(bw)
                steps, chans, scales = npum.softmax_steps(Nk, th, tw)

                def npu_t(nm, c, s=1.0):
                    em.g.shape[nm] = [1, c, th, tw]
                    em.tensor(nm, where="npu", c=c, h=th, w=tw, root=-1, off=0, q=[float(s), 0], fmt="f16")
                    return nm
                # Every head's rows in, then every head's NPU work (one
                # segment), then every head's rows out.
                heads = [tuple(npu_t(f"{op.out}:{tag}{k}{suf}@npu", c) for tag, c in
                               (("q", D), ("s", Nk), ("p", Nk), ("y", Dv))) for k in range(m1["batch"])]
                for k, (an, _, _, _) in enumerate(heads):
                    em.node("CpuToNpu", [q], [an], rows=1, at=k * M * D + s0 * D)
                for k, (an, sn, pn, yn) in enumerate(heads):
                    names = {"x": sn, "y": pn}
                    for key, c in chans.items():
                        names[key] = npu_t(f"{op.out}:sm{k}_{key}{suf}@npu", c, scales.get(key, 1.0))
                    em.node("NpuConv", [an], [sn], in_h=th, in_w=tw, in_c=D, out_c=Nk, kh=1, kw=1, sh=1, sw=1,
                            pads=[0, 0, 0, 0], depthwise=0, relu=0, act=0, act_alpha=0.0, act_beta=0.0, add=0, fp16=1,
                            in_q=[1.0, 0], out_q=[1.0, 0], w_q=[1.0, 0], w_scales=[], w_zps=[], weights=wz(Nk, D),
                            bias=static_bias(op, k, Nk), dyn_w=em.tensor(kt), dyn_off=k * D * Nk,
                            dyn_scale=float(op.scale), **dyn_bias(op, k, Nk))
                    for opn, ins, out, attrs in steps:
                        em.node(opn, [names[i] for i in ins], [names[out]], **attrs)
                    em.node("NpuConv", [pn], [yn], in_h=th, in_w=tw, in_c=Nk, out_c=Dv, kh=1, kw=1, sh=1, sw=1,
                            pads=[0, 0, 0, 0], depthwise=0, relu=0, act=0, act_alpha=0.0, act_beta=0.0, add=0, fp16=1,
                            in_q=[1.0, 0], out_q=[1.0, 0], w_q=[1.0, 0], w_scales=[], w_zps=[], weights=wz(Dv, Nk),
                            bias=np.zeros(Dv, "<f4").tobytes(), dyn_w=em.tensor(v), dyn_off=k * Nk * Dv)
                for k, (_, _, _, yn) in enumerate(heads):
                    em.node("NpuToCpu", [yn], [op.out], rows=1, at=k * M * Dv + s0 * Dv)
            loc.setdefault(op.out, set()).add("cpu")
        elif op.kind == "matmul":
            # Per batch element: its rows of A to the NPU, a 1x1 fp16
            # convolution with B's slice as run-time weights, its rows back.
            a, b = need_cpu(op.ins[0]), need_cpu(op.ins[1])
            M, K, N = op.M, op.K, op.N
            th, tw = npum.tokens_hw(M)
            names = []
            for k in range(op.batch):
                an, yn = f"{a}@npu:{k}", f"{op.out}@npu:{k}"
                for nm, c in ((an, K), (yn, N)):
                    em.g.shape[nm] = [1, c, th, tw]
                    em.tensor(nm, where="npu", c=c, h=th, w=tw, root=-1, off=0, q=[1.0, 0], fmt="f16")
                names.append((an, yn))
                em.node("CpuToNpu", [a], [an], rows=1, at=k * M * K)
            wz = np.zeros((N, 1, 1, K), np.float16)
            for k, (an, yn) in enumerate(names):
                em.node("NpuConv", [an], [yn], in_h=th, in_w=tw, in_c=K, out_c=N, kh=1, kw=1, sh=1, sw=1,
                        pads=[0, 0, 0, 0], depthwise=0, relu=0, act=0, act_alpha=0.0, act_beta=0.0, add=0, fp16=1,
                        in_q=[1.0, 0], out_q=[1.0, 0], w_q=[1.0, 0], w_scales=[], w_zps=[],
                        weights=wz.tobytes(), bias=np.zeros(N, "<f4").tobytes(), dyn_w=em.tensor(b),
                        dyn_off=k * K * N)
            for k, (an, yn) in enumerate(names):
                em.node("NpuToCpu", [yn], [op.out], rows=1, at=k * M * N)
            loc.setdefault(op.out, set()).add("cpu")
        elif op.kind == "newton":
            x = need_npu(op.ins[0])
            C, H, W = npum.tchw(P, P.resolve(op.ins[0]))
            names = {"x": x, "y": made_npu(op.out)}
            for ins, out, attrs in npum.newton_steps(op.fn, C):
                for k in [out]:
                    if k not in names:
                        names[k] = f"{op.out}:{k}@npu"
                        em.g.shape[names[k]] = [1, C, H, W]
                        em.tensor(names[k], where="npu", c=C, h=H, w=W, root=-1, off=0, q=[1.0, 0], fmt="f16")
                em.node("NpuDpu", [], [], **attrs)
                em.nodes[-1]["in"] = [em.ids[names[i]] for i in ins]
                em.nodes[-1]["out"] = [em.ids[names[out]]]
        elif op.kind == "ew":
            a = need_npu(op.ins[0])
            b = need_npu(op.ins[1]) if len(op.ins) > 1 else a
            em.node("NpuDpu", [], [], data_format=0x48000002, rdma_mode=0x17849, bs_cfg=0x53, bs_alu=0, bs_mul=0,
                    bn_cfg=0x53, bn_alu=0, bn_mul=0, ew_cfg=0x108002c0 | op.algo << 16, out_scale=0x10001)
            em.nodes[-1]["in"] = [em.ids[a], em.ids[b]]
            em.nodes[-1]["out"] = [em.ids[made_npu(op.out)]]
        elif op.kind == "softmax":
            x, y = need_npu(op.ins[0]), made_npu(op.out)
            C, M = op.C, op.H * op.W
            steps, chans, scales = npum.softmax_steps(C, 1, M)

            def row(t, nm):  # (the map's pixels as one row: the same memory)
                em.g.shape[nm] = [1, C, 1, M]
                at = em.tensors[em.ids[t]]  # (itself a slice, after a Split or before a Concat)
                sliced = at["root"] >= 0
                em.tensor(nm, where="npu", c=C, h=1, w=M, root=at["root"] if sliced else em.ids[t],
                          off=at["off"] if sliced else 0, q=[1.0, 0], fmt="f16")
                return nm
            names = {"x": row(x, f"{op.out}:smx@npu"), "y": row(y, f"{op.out}:smy@npu")}
            for key, c in chans.items():
                names[key] = f"{op.out}:sm_{key}@npu"
                em.g.shape[names[key]] = [1, c, 1, M]
                em.tensor(names[key], where="npu", c=c, h=1, w=M, root=-1, off=0, q=[float(scales.get(key, 1.0)), 0],
                          fmt="f16")
            for opn, ins, out, attrs in steps:
                em.node(opn, [names[i] for i in ins], [names[out]], **attrs)
        elif op.kind == "pool":
            x = need_npu(op.ins[0])
            pt, pl, pb, pr = op.pads
            em.node("NpuPool", [], [], k=op.k, stride=op.stride, pads=[pt, pb, pl, pr], q=list(P.q(op.ins[0])))
            em.nodes[-1]["in"] = [em.ids[x]]
            em.nodes[-1]["out"] = [em.ids[made_npu(op.out)]]
        elif op.kind == "add":
            a, b = need_npu(op.ins[0]), need_npu(op.ins[1])
            sa, sb = float(P.q(op.ins[0])[0]), float(P.q(op.ins[1])[0])
            if P.fp16 and sa != sb and not getattr(op, "mul", False) and not getattr(op, "max", False):
                # A sum in one unit: the operand of the finer step converted to
                # the coarser one (stored values times the ratio of the steps) by
                # an identity depthwise convolution.
                k = 0 if sa < sb else 1
                so, sk = max(sa, sb), min(sa, sb)
                C, H, W = npum.tchw(P, P.resolve(op.ins[k]))
                nm = f"{op.out}:unit{k}@npu"
                em.g.shape[nm] = [1, C, H, W]
                em.tensor(nm, where="npu", c=C, h=H, w=W, root=-1, off=0, q=[so, 0], fmt="f16")
                em.node("NpuConv", [a if k == 0 else b], [nm], **npum._conv16(C, H, W, C, np.full(C, sk / so), dw=True))
                a, b = (nm, b) if k == 0 else (a, nm)
            em.node("NpuAdd", [], [], a_q=list(P.q(op.ins[0])), b_q=list(P.q(op.ins[1])), out_q=list(P.q(op.out)),
                    relu=int(op.relu), mul=int(getattr(op, "mul", False)), max=int(getattr(op, "max", False)))
            em.nodes[-1]["in"] = [em.ids[a], em.ids[b]]
            em.nodes[-1]["out"] = [em.ids[made_npu(op.out)]]
        elif op.kind == "up":
            x = need_npu(op.ins[0])
            for o in list(getattr(op, "mids", [])) + [op.out]:  # (x4, x8: x2 in a chain)
                em.node("NpuUpsample", [], [])
                em.nodes[-1]["in"] = [em.ids[x]]
                x = made_npu(o)
                em.nodes[-1]["out"] = [em.ids[x]]
        elif op.kind == "concat":
            for t in op.ins:
                need_npu(t)
            for src, dst in getattr(op, "copies", []):
                if dst in loc:  # (one concat inside another's buffer: they have the slot in common)
                    continue
                em.node("NpuConv", [], [], **npum.copy_attrs(P, src, dst))
                em.nodes[-1]["in"] = [em.ids[need_npu(src)]]
                em.nodes[-1]["out"] = [em.ids[made_npu(dst)]]
            made_npu(op.out)
        elif op.kind == "split":
            need_npu(op.ins[0])
            for t in op.outs:
                made_npu(t)
        elif op.kind == "alias":
            need_npu(op.ins[0])
            loc.setdefault(op.out, set())
        else:
            die(f"unknown NPU op {op.kind}")
    for o in g.outputs:
        need_cpu(o)
    return in_specs


def main(argv=None, apart=()):
    ap = argparse.ArgumentParser(prog="rnpu", description=__doc__.split("\n\n")[0])
    ap.add_argument("onnx")
    ap.add_argument("out")
    ap.add_argument("--shape", action="append", help="static shape of an input, 1,3,640,640 (in input order)")
    ap.add_argument("--inputs", help="compile the part of the model from these tensors (comma-separated, in order; "
                                     "a tensor the model computes becomes an input, its shape from --shape)")
    ap.add_argument("--outputs", help="compile the part of the model up to these tensors (comma-separated)")
    ap.add_argument("--mean")
    ap.add_argument("--std")
    ap.add_argument("--input-type", default="u8", help="u8 or f32, or one per image input: u8,u8")
    ap.add_argument("--plain-input", action="store_true", help="feed the first input as declared, not NHWC")
    ap.add_argument("--fix-input", action="append", metavar="NAME=V[,V...]",
                    help="hold an input at a constant value (folded away): a length that must equal the padded size")
    ap.add_argument("--plain-inputs", action="store_true",
                    help="feed every input as declared (4-D state or cache tensors, not images)")
    ap.add_argument("--precision", default="cpu", choices=["cpu", "int8", "fp16"])
    ap.add_argument("--bgr", action="store_true", help="the model takes BGR images (calibration and --sample "
                                                       "images are converted)")
    ap.add_argument("--calib")
    ap.add_argument("--calib-count", type=int, default=100)
    ap.add_argument("--int8-linear", action="store_true",
                    help="int8: linear layers on token sequences (transformers) on the NPU as well")
    ap.add_argument("--int8-gates", action="store_true",
                    help="int8: a squeeze-and-excitation's x * gate on the NPU (RNPU_INT8_GATES=1): through fp16 and back, "
                         "faster where the maps are large, a requantization more")
    ap.add_argument("--lut-once", action="store_true",
                    help="fp16: hard sigmoids of small outputs without the lookup table, and every hard swish with one "
                         "table step, so the table is loaded once (more tasks saved, coarser steps)")
    ap.add_argument("--npu-until", metavar="TENSOR",
                    help="the NPU takes the graph up to the node that makes TENSOR; every node after it (graph order) "
                         "runs on the CPU (a few large convolutions first, many small operators after)")
    ap.add_argument("--gate-step-max", type=float, default=None, metavar="STEP",
                    help="fp16: an activation x g(x) (GELU, SiLU, Mish, HardSwish) whose table would hold its outputs in "
                         "steps coarser than STEP computed as x times its gate instead (g by a table in fine steps, the "
                         "product on the DPU): the table truncates its interpolated outputs to whole steps")
    ap.add_argument("--int8-se16", action="store_true",
                    help="int8: a squeeze-and-excitation block (mean, two 1x1 convolutions, hard sigmoid, x * gate) on "
                         "the NPU in fp16, quantized once at the end")
    ap.add_argument("--fp16-ops", type=int, default=0, metavar="N",
                    help="int8: mixed precision, the N convolutions that cost the most accuracy (--sensitivity's "
                         "leave-one-out) computed in fp16 between their int8 input and output")
    ap.add_argument("--legal", choices=["0", "1", "all"],
                    help="fp16: operators the NPU has no unit for, written with the ones it has: 0 none, 1 (the "
                         "default, RNPU_LEGAL) those that run faster so, all every one that can (a model whose CPU "
                         "operators would split it: Lite Any Stereo's InstanceNorm before its correlation)")
    ap.add_argument("--cpu-attention", action="store_true",
                    help="fp16: products of two activations (attention) stay on the CPU")
    ap.add_argument("--ksplit-linear", type=int, default=2048, metavar="K",
                    help="fp16: a linear layer over more than K input channels (default 2048) runs over slices of "
                         "K / 2 or fewer, each adding the last (a ViT MLP's 4304 -> 1152: five slices, 6.8x faster "
                         "over 1024 tokens; the partial sums are rounded to fp16, so the outputs change slightly); "
                         "0: whole")
    ap.add_argument("--float-outputs", action="store_true",
                    help="int8: the convolutions that make the graph's outputs run on the CPU in float32")
    ap.add_argument("--pc-outputs", action="store_true",
                    help="int8: a step and zero point per channel for the convolutions only the CPU reads")
    ap.add_argument("--equalize", action="store_true",
                    help="int8: cross-layer equalization of Conv -> ReLU/LeakyReLU -> Conv pairs before calibration")
    ap.add_argument("--calib-method", default="minmax", choices=["minmax", "percentile", "mse"])
    ap.add_argument("--sensitivity", type=int, default=0, metavar="N",
                    help="int8: print which NPU ops cost the most accuracy (leave-one-out in a fake-quantized "
                         "onnxruntime simulation, on N calibration inputs)")
    ap.add_argument("--bias-correct", type=int, default=0, metavar="N",
                    help="int8: correct each NPU convolution's bias for the mean error quantization adds, "
                         "measured on N calibration inputs (fake-quantized in onnxruntime)")
    ap.add_argument("--no-s2d", action="store_true",
                    help="keep a stride-2 first convolution of k >= 5 as it is (by default it runs as a 2x2 "
                         "space-to-depth copy and a stride-1 convolution: the same integers, a third of the work)")
    ap.add_argument("--sample")
    ap.add_argument("--ref")
    args = ap.parse_args(argv)

    global BGR
    BGR = args.bgr
    shapes = [parse_list(s, int) for s in args.shape] if args.shape else None
    if args.inputs or args.outputs:  # (a part of the model: rknn-toolkit's load_onnx(inputs=, outputs=))
        g = ir.load(args.onnx, None if args.inputs else shapes)
        ir.cut(g, args.inputs.split(",") if args.inputs else None, args.outputs.split(",") if args.outputs else None,
               shapes if args.inputs else None)
    else:
        g = ir.load(args.onnx, shapes)
    model_inputs = list(g.inputs)  # (before --fix-input: the sample's in0, in1, ... follow these)
    for spec in args.fix_input or []:
        # An input held at a value (SenseVoice's x_length at the padded
        # length it compiles for: the mask it makes takes that shape).
        name, vals = spec.split("=", 1)
        if name not in g.inputs:
            die(f"--fix-input {name}: not an input of the model")
        g.consts[name] = np.array([float(v) for v in vals.split(",")]).astype(g.dtype[name]).reshape(g.shape[name])
        g.inputs.remove(name)
    inputs = Inputs(g, args)
    rng = np.random.default_rng(0)
    if args.sample and inputs.specs[0]["layout"] == "nhwc" and inputs.specs[0]["shape"][1] in (1, 3, 4) and \
            not args.sample.endswith(".npz"):
        raws = [inputs.raw_from(inputs.specs[0], args.sample)] + inputs.random_raws(g, rng)[1:]
    elif args.sample and args.sample.endswith(".npz"):
        z = np.load(args.sample)
        raws = [np.asarray(z[f"in{model_inputs.index(s['name'])}"]) if s["name"] in model_inputs else
                np.asarray(z[f"in{k}"]) for k, s in enumerate(inputs.specs)]
    else:
        raws = inputs.random_raws(g, rng)
    feeds = inputs.model_feed(raws)
    qdq = None
    if any(n.op in ("QuantizeLinear", "DequantizeLinear") for n in g.nodes):
        from . import calib
        qdq = calib.strip_qdq(g)  # the float graph, its quantization kept aside
        if not qdq[0] and not qdq[1]:
            qdq = None  # (they compute values: no quantization to take)
    ir.probe(g, feeds)
    ir.simplify(g)
    ref = ir.run(g, feeds) if args.ref else None
    if args.precision == "fp16" and os.environ.get("RNPU_GEMM_TOKENS", "1") != "0":
        ir.gemm_on_tokens(g)
    if args.precision == "fp16" and os.environ.get("RNPU_W16", "1") != "0":
        # A large constant Gemm the CPU may run reads its weights in fp16
        # there (half the memory traffic; ArcFace's 25088 -> 512: 51 MB of fp32)
        for n in g.nodes:
            if n.op == "Gemm" and len(n.inputs) > 1 and g.is_const(n.inputs[1]) and \
                    np.asarray(g.consts[n.inputs[1]]).size >= 1 << 20:
                n.attrs["rnpu_w16"] = 1
            # and a MatMul by constant [K, N] weights against a few rows in all
            # (a decoder's one token: Moonshine's 512 -> 32768 logits)
            if n.op == "MatMul" and len(n.inputs) > 1 and g.is_const(n.inputs[1]) and \
                    np.ndim(g.consts[n.inputs[1]]) == 2 and np.asarray(g.consts[n.inputs[1]]).size >= 1 << 18 and \
                    n.inputs[0] in g.shape and int(np.prod(g.shape[n.inputs[0]][:-1] or [1])) <= 16:
                n.attrs["rnpu_w16"] = 1
    if args.precision == "fp16" and os.environ.get("RNPU_WIDE", "1") != "0":
        ir.split_wide_linear(g, width=int(os.environ.get("RNPU_WIDE_COLS", "512")))
    if args.precision == "int8" and args.int8_linear and not qdq and os.environ.get("RNPU_PSA", "1") != "0":
        ir.psa_attention(g)  # (before the calibration: its tensors get ranges)

    if args.precision == "int8" and os.environ.get("RNPU_FOCUS", "1") != "0":
        ir.focus_conv(g)  # (before the calibration: the Concat's range is gone)

    P = None
    ranges = None
    if args.precision == "int8":
        from . import calib, npu
        act_q, wq = qdq if qdq else ({}, {})
        ranges = {}
        cal = []
        if not act_q:
            if not args.calib:
                die("int8 needs --calib (a list of calibration images) or a QDQ model")
            # One sample per line: a file per input in input order (rknn-toolkit's
            # dataset format), the inputs a line leaves out random.
            lines = [ln.split() for ln in open(args.calib) if ln.strip()]
            cal = []
            for ln in lines[:args.calib_count]:
                rs = inputs.random_raws(g, rng)
                for k, p in enumerate(ln[:len(inputs.specs)]):
                    rs[k] = inputs.raw_from(inputs.specs[k], resolve(p, args.calib))
                cal.append(inputs.model_feed(rs))
            if args.equalize:
                ir.equalize(g)
                g.prune()
            ranges = calib.calibrate(g, cal, args.calib_method)
        pix = inputs.specs[0]["name"] if inputs.specs[0]["layout"] == "nhwc" and inputs.specs[0]["dtype"] == "u8" \
            else None
        g_ref = copy.deepcopy(g) if args.bias_correct or args.sensitivity or args.pc_outputs or args.fp16_ops else None  # ORT runs it: before lower_forms
        # (linear Resizes as NPU convolutions, ir.bilinear_convs, and
        # PP-LiteSeg's fusion blocks as NPU operators, ir.fusion_blocks;
        # RNPU_BILINEAR=0 keeps the resizes on the CPU)
        ir.lower_forms(g, bilinear=os.environ.get("RNPU_BILINEAR", "1") != "0",
                       int8=os.environ.get("RNPU_FUSION", "1") != "0")
        P = npu.plan(g, ranges, act_q, wq, pixel_input=pix, float_outputs=args.float_outputs, int8_gates=args.int8_gates,
                     npu_until=args.npu_until, int8_se16=args.int8_se16,
                     int8_linear=args.int8_linear, pc_outputs=args.pc_outputs and bool(cal), apart=apart)
        if args.pc_outputs and cal:
            names = [op.out for op in P.ops if getattr(op, "pc", False)]
            rng_ch = calib.calibrate_channels(g_ref, cal, names, args.calib_method)
            for n, (lo, hi) in rng_ch.items():
                qp = [calib.qparams(a, b) for a, b in zip(lo, hi)]
                P.pc_out[n] = (np.array([q[0] for q in qp]), np.array([q[1] for q in qp]))
            print(f"rnpu: {len(rng_ch)} outputs with a step per channel")
        for op in P.ops:  # (an fp16 op's bias: before the int8 weights' correction)
            if op.kind == "conv" and getattr(op, "b", None) is not None:
                op.b0 = np.array(op.b, np.float32, copy=True)
        if args.bias_correct:
            from . import quant
            if not cal:
                die("--bias-correct needs --calib")
            quant.bias_correct(g_ref, P, cal[:args.bias_correct], log=lambda m: print("rnpu: " + m))
        if args.sensitivity:
            from . import quant
            if not cal:
                die("--sensitivity needs --calib")
            quant.sensitivity(g_ref, P, cal[:args.sensitivity], log=lambda m: print("rnpu: " + m))
        if args.fp16_ops:
            # Mixed precision: the N convolutions whose float copy buys the
            # most (leave-one-out, quant.sensitivity) computed in fp16, their
            # input and output still int8.
            from . import quant
            if not cal:
                die("--fp16-ops needs --calib")
            _, rows = quant.sensitivity(g_ref, P, cal[:max(args.sensitivity, 8)], log=lambda m: None)
            def whole(t):  # (not a view into another buffer, not in the rows layout: the conversions take maps)
                r = P.resolve(t)
                return P.views.find(r) == (r, 0) and r not in P.rows
            picked = [op for gain, op in rows if gain > 0 and npu.f16_eligible(op) and whole(op.ins[0]) and
                      whole(op.out) and P.resolve(op.ins[0]) not in P.post][:args.fp16_ops]  # (post: its readers'
            # biases take the producer's rounding, which the fp16 path does not)
            for op in picked:
                op.f16 = True
                print(f"rnpu: fp16: {op.out} (+{next(gn for gn, o in rows if o is op):.6f})")
    elif args.precision == "fp16":
        from . import legal, npu
        # Each tensor's largest magnitude on the sample: past 32768 it stays on
        # the CPU (fp16 ends at 65504), and a lookup table's output step is
        # chosen to hold it.
        def planned(g):
            gl = legal._copy(g)
            ir.lower_forms(gl, unroll=True)
            known = set(g.inputs) | {o for n in g.nodes for o in n.outputs if o}
            vals = ir.stats(g, feeds, var_axes=ln_axes(gl, known))
            amax = {k: v.amax for k, v in vals.items() if v.dtype.kind == "f" and v.size}
            for k, v in feeds.items():  # (the sample run reports what nodes make, not the inputs)
                if np.asarray(v).dtype.kind == "f" and np.size(v):
                    amax[k] = float(np.abs(v).max())
            big = {k for k, m in amax.items() if m > 32768.0}
            big -= ir.large_negative_scores(g, vals, big)
            g = gl
            inherit_ranges(g, amax, big)
            ln_stats(g, vals, amax)
            del vals
            P = npu.plan(g, {}, {}, {}, pixel_input=None, fp16=True, big=big, npu_attention=not args.cpu_attention,
                         lut_once=args.lut_once, npu_until=args.npu_until,
                         amax=amax, gate_step_max=args.gate_step_max, ksplit_linear=args.ksplit_linear, apart=apart)
            P.amax = amax
            return g, P
        # (operators the NPU has no unit for, written with the ones it has)
        g = legal.legalize(g, planned, log=lambda m: print("rnpu: " + m), mode=args.legal)
        g, P = planned(g)
        room = npu.table_room(P, P.amax)
        if room and room[0][0] < 6.0:
            print(f"rnpu: note: the ranges come from the one sample. {sum(r < 6.0 for r, _ in room)} of {len(room)} activation tables end at "
                  f"less than 6 times its largest value (the first: {room[0][1]}, {room[0][0]:.1f} times); an input that goes further gives "
                  "NaN. Take a sample with the widest range the model will see.")
    else:
        ir.lower_forms(g)

    if args.precision == "int8":
        ir.last_axis_constants(g)
    em = lower.Emitter(g)
    in_specs = emit(em, g, inputs, P, args)
    model = {"inputs": in_specs, "outputs": [em.tensor(o) for o in g.outputs], "tensors": em.tensors,
             "nodes": em.nodes, "compiler": version()}
    # The finished file is checked as well. What the plan missed is planned
    # again, without the concats of that buffer, before any check gives up.
    from . import npu
    shared = npu.clashes(model)[:1]
    for what, a, b in shared:
        root = P.views.find(a.rsplit("@npu", 1)[0])[0]
        more = {op.out for op in P.ops if op.kind == "concat" and P.views.find(op.out)[0] == root} - set(apart)
        if more:
            return main(argv, set(apart) | more)
    faults = npu.refused(model)
    # (such an addition is an operator of its own: MobileViTv2)
    own = {n.outputs[0] for t, what in faults if what == npu.TOO_LARGE for op in P.ops
           if op.out and f"{op.out}@npu" == t for n in op.members if n.op == "Add"} - set(apart)
    if own:
        return main(argv, set(apart) | own)
    verify.verify(model)
    if os.environ.get("RNPU_STRICT") == "1" and mpack.unknown(model):
        ir.die(f"names without a rule for older runtimes, see mpack.py: {', '.join(mpack.unknown(model))}")
    for m in verify.limits(model):
        print("rnpu: warning: the runtime will refuse this file: " + m)
    for what, a, b in shared:
        die(f"{a}: {what}, {b} (a fault of this compiler: please report the model)")
    for t, what in faults[:1]:
        die(f"{t}: {what}; the runtime would refuse this file (a fault of this compiler: please report the model)")
    with open(args.out, "wb") as f:
        f.write(mpack.dumps(model))
    ops = {}
    for nd in em.nodes:
        ops[nd["op"]] = ops.get(nd["op"], 0) + 1
    print(f"rnpu: {args.out}: {len(em.nodes)} nodes, {len(em.tensors)} tensors;",
          " ".join(f"{k}:{v}" for k, v in sorted(ops.items())))
    if args.ref:
        np.savez(args.ref, **{f"in{k}": np.ascontiguousarray(r) for k, r in enumerate(raws)},
                 **{f"out{k}": np.asarray(ref[o], np.float32) for k, o in enumerate(g.outputs)})
        print(f"rnpu: {args.ref}: {len(raws)} inputs, {len(g.outputs)} reference outputs")


if __name__ == "__main__":
    sys.exit(main())
