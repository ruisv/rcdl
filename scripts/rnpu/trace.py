# SPDX-License-Identifier: Apache-2.0
"""Where a compiled model drifts from the float one: compares every tensor
the runtime dumped (RCDL_NPU_DUMP=dir npu_run ...) with onnxruntime's value
of it, in graph order.

    python3 -m rnpu.trace model.onnx dump_dir ref.npz [--shape ...] [--mean ... --std ...] [--input-type ...]

Takes the compile's own arguments (it rebuilds the graph the same way) and
the --ref file of that compile for the input. Prints each tensor's cosine
and largest difference, marking those below --warn.
"""
import argparse
import os
import sys

import numpy as np

from . import ir
from .__main__ import Inputs, parse_list


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("onnx")
    ap.add_argument("dump")
    ap.add_argument("ref")
    ap.add_argument("--shape", action="append")
    ap.add_argument("--mean")
    ap.add_argument("--std")
    ap.add_argument("--input-type", default="u8")
    ap.add_argument("--plain-input", action="store_true")
    ap.add_argument("--plain-inputs", action="store_true", help="the model was compiled with --plain-inputs")
    ap.add_argument("--bgr", action="store_true")
    ap.add_argument("--equalize", action="store_true", help="the model was compiled with --equalize")
    ap.add_argument("--warn", type=float, default=0.99)
    ap.add_argument("--all", action="store_true", help="print every tensor, not only the drops")
    args, _ = ap.parse_known_args(argv)
    shapes = [parse_list(s, int) for s in args.shape] if args.shape else None
    g = ir.load(args.onnx, shapes)
    if any(n.op in ("QuantizeLinear", "DequantizeLinear") for n in g.nodes):
        from . import calib
        calib.strip_qdq(g)
    inputs = Inputs(g, args)
    ref = np.load(args.ref)
    raws = []
    k = 0
    while f"in{k}" in ref:
        raws.append(ref[f"in{k}"])
        k += 1
    feeds = inputs.model_feed(raws)
    ir.probe(g, feeds)
    ir.simplify(g)
    if args.equalize:  # its intermediate tensors are the equalized graph's
        ir.equalize(g)
        g.prune()
    vals = ir.run(g, feeds, all_outputs=True)
    worst = 1.0
    for n in g.nodes:
        for o in n.outputs:
            fn = os.path.join(args.dump, o.replace("/", "_").replace(":", "_").replace("@", "_") + "_npu.npy")
            if not os.path.exists(fn):
                fn = fn[:-8] + ".npy"
            if not os.path.exists(fn) or o not in vals:
                continue
            got = np.load(fn).astype(np.float64)
            want = np.asarray(vals[o], np.float64)
            if got.size != want.size:
                continue
            # An NPU dump of a token tensor [..., M, K] (the rows layout) is
            # [1, K, H, W] with H * W = M: back to tokens first.
            if fn.endswith("_npu.npy") and got.ndim == 4 and want.ndim >= 2 and got.shape[1] == want.shape[-1] \
                    and got.shape[2] * got.shape[3] == int(np.prod(want.shape[:-1])) and got.shape != want.shape:
                got = got.reshape(got.shape[1], -1).T
            got, want = got.reshape(-1), want.reshape(-1)
            den = np.linalg.norm(got) * np.linalg.norm(want)
            cos = float(got @ want / den) if den else 1.0
            mad = float(np.abs(got - want).max()) if got.size else 0.0
            rng = float(want.max() - want.min()) if want.size else 0.0
            mark = " <<<" if cos < args.warn else ""
            if args.all or mark:
                print(f"{cos:.5f}  {mad:.4g} ({mad / rng * 100 if rng else 0:.1f}%)  {n.op:12s} {o}{mark}")
            worst = min(worst, cos)
    print(f"worst cosine {worst:.5f}")


if __name__ == "__main__":
    sys.exit(main())
