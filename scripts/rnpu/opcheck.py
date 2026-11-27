# SPDX-License-Identifier: Apache-2.0
"""Checks each NPU convolution of a run on its own: recomputes it in numpy
from the input it actually read (RCDL_NPU_DUMP) and the integer weights in
the .rnpu, and reports the largest difference from what it wrote, in units
of the output's quantization step. Anything past a step or two is the NPU
op, not the quantization.

    python3 -m rnpu.opcheck model.rnpu dump_dir [--top N]
"""
import argparse
import os
import sys

import numpy as np

from . import mpack


def fname(dump, name):
    return os.path.join(dump, name.replace("/", "_").replace(":", "_").replace("@", "_") + ".npy")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("dump")
    ap.add_argument("--top", type=int, default=20)
    args = ap.parse_args(argv)
    m = mpack.loads(open(args.model, "rb").read())
    T = m["tensors"]
    rows = []
    for nd in m["nodes"]:
        if nd["op"] != "NpuConv" or "pixels" in nd:
            continue
        xin, yout = T[nd["in"][0]], T[nd["out"][0]]
        fx, fy = fname(args.dump, xin["name"]), fname(args.dump, yout["name"])
        if not (os.path.exists(fx) and os.path.exists(fy)):
            continue
        x = np.load(fx)[0].astype(np.float64)  # dequantized input, C H W
        y = np.load(fy)[0].astype(np.float64)
        C, H, W = nd["in_c"], nd["in_h"], nd["in_w"]
        O, kh, kw, sh, sw = nd["out_c"], nd["kh"], nd["kw"], nd["sh"], nd["sw"]
        pt, pb, pl, pr = nd["pads"]
        xs, xzp = nd["in_q"]
        ys, yzp = nd["out_q"]
        dw = nd["depthwise"]
        wq = np.frombuffer(nd["weights"], np.uint8).astype(np.float64)
        ws = np.array(nd["w_scales"]) if nd["w_scales"] else np.full(O, nd["w_q"][0])
        wzp = np.array(nd["w_zps"]) if nd["w_zps"] else np.full(O, nd["w_q"][1])
        bias = np.frombuffer(nd["bias"], "<i4").astype(np.float64)
        if dw:
            w = wq.reshape(kh, kw, C).transpose(2, 0, 1)[:, None] - wzp.reshape(-1, 1, 1, 1)
        else:
            w = wq.reshape(O, kh, kw, C).transpose(0, 3, 1, 2) - wzp.reshape(-1, 1, 1, 1)
        w = w * ws.reshape(-1, 1, 1, 1)
        xp = np.pad(x, ((0, 0), (pt, pb), (pl, pr)))
        OH, OW = (H + pt + pb - kh) // sh + 1, (W + pl + pr - kw) // sw + 1
        acc = np.zeros((O, OH, OW))
        for i in range(kh):
            for j in range(kw):
                patch = xp[:, i:i + sh * OH:sh, j:j + sw * OW:sw]
                if dw:
                    acc += patch * w[:, 0, i, j][:, None, None]
                else:
                    acc += np.tensordot(w[:, :, i, j], patch, axes=(1, 0))
        acc += (bias * xs * ws)[:, None, None]
        if nd.get("add"):
            a = np.load(fname(args.dump, T[nd["in"][1]]["name"]))[0].astype(np.float64)
            acc += a
        if nd["relu"]:
            acc = np.maximum(acc, 0)
        a, b = nd.get("act_alpha", 0.0), nd.get("act_beta", 0.0)
        acts = {2: lambda v: 1 / (1 + np.exp(-v)), 3: lambda v: v / (1 + np.exp(-v)),
                4: lambda v: v * np.clip(v / 6 + 0.5, 0, 1), 5: lambda v: np.clip(a * v + b, 0, 1),
                6: lambda v: np.where(v >= 0, v, a * v), 8: np.tanh,
                9: lambda v: v * np.tanh(np.log1p(np.exp(v))), 10: lambda v: np.where(v >= 0, v, a * (np.exp(v) - 1)),
                11: lambda v: np.clip(v, a, b)}
        if nd["act"] == 7:
            from math import erf
            acc = 0.5 * acc * (1 + np.vectorize(erf)(acc / np.sqrt(2)))
        elif nd["act"] in acts:
            acc = acts[nd["act"]](acc)
        lo, hi = (0 - yzp) * ys, (255 - yzp) * ys
        acc = np.clip(acc, lo, hi)
        if acc.shape != y.shape:
            rows.append((1e9, yout["name"], "shape"))
            continue
        err = np.abs(acc - y) / ys
        i = np.unravel_index(np.argmax(err), err.shape)
        desc = (f"{'dw ' if dw else ''}{kh}x{kw}/{sh}x{sw} {C}->{O} {W}x{H} pads {pt},{pb},{pl},{pr}"
                f"{' +add' if nd.get('add') else ''} act {nd['act']}{' relu' if nd['relu'] else ''}")
        rows.append((float(err.max()), yout["name"], f"{desc}  worst at c,y,x={tuple(int(v) for v in i)} "
                     f"want {acc[i]:.4g} got {y[i]:.4g}; {int((err > 2).sum())} values > 2 steps"))
    rows.sort(key=lambda r: -r[0])
    for e, name, d in rows[:args.top]:
        print(f"{e:8.2f} steps  {name}  {d}")


if __name__ == "__main__":
    sys.exit(main())
