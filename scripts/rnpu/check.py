# SPDX-License-Identifier: Apache-2.0
"""Runs a compiled model on the board and compares it with onnxruntime:

    python3 -m rnpu.check model.rnpu ref.npz [--npu-run build/npu_run] [--core N] [--repeat N]

ref.npz is what `python3 -m rnpu ... --sample IMG --ref ref.npz` saved: the
raw inputs and the float model's outputs. Prints, per output, the cosine
similarity, the largest absolute difference and its share of the output's
range; exits 1 if any cosine is below --min-cos.
"""
import argparse
import os
import subprocess
import sys
import tempfile

import numpy as np


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("ref")
    ap.add_argument("--npu-run", default="build/npu_run")
    ap.add_argument("--core", default="0")
    ap.add_argument("--repeat", default="1")
    ap.add_argument("--min-cos", type=float, default=0.999)
    ap.add_argument("--profile", action="store_true")
    args = ap.parse_args(argv)
    ref = np.load(args.ref)
    with tempfile.TemporaryDirectory() as d:
        ins = []
        k = 0
        while f"in{k}" in ref:
            p = os.path.join(d, f"in{k}.npy")
            np.save(p, np.ascontiguousarray(ref[f"in{k}"]))  # (npu_run reads C order)
            ins.append(p)
            k += 1
        cmd = [args.npu_run, args.model, "--core", args.core, "--repeat", args.repeat, "--out",
               os.path.join(d, "out")] + (["--profile"] if args.profile else []) + ins
        r = subprocess.run(cmd, capture_output=True, text=True)
        sys.stdout.write(r.stdout)
        if r.returncode:
            sys.stderr.write(r.stderr)
            return 1
        worst = 1.0
        k = 0
        while f"out{k}" in ref:
            want = ref[f"out{k}"].astype(np.float64).reshape(-1)
            got = np.load(os.path.join(d, f"out{k}.npy")).astype(np.float64).reshape(-1)
            if got.size != want.size:
                print(f"out{k}: {got.size} values, expected {want.size}")
                return 1
            den = np.linalg.norm(want) * np.linalg.norm(got)
            cos = float(want @ got / den) if den else float(np.array_equal(want, got))
            mad = float(np.abs(want - got).max()) if want.size else 0.0
            rng = float(want.max() - want.min()) if want.size else 0.0
            print(f"out{k} {list(ref[f'out{k}'].shape)}: cos {cos:.6f}, max |diff| {mad:.4g} "
                  f"({mad / rng * 100 if rng else 0:.2f}% of range {rng:.4g})")
            worst = min(worst, cos)
            k += 1
    return 0 if worst >= args.min_cos else 1


if __name__ == "__main__":
    sys.exit(main())
