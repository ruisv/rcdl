#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export Lite Any Stereo V2 (S, M or L; MIT) as the ONNX model StereoMatcher
runs on the open NPU backend.

    python scripts/las2_export.py REPO CHECKPOINT OUT.onnx [--size s]
        [--width 640] [--height 384] [--max-disp 192]

REPO is a checkout of github.com/TomTomTommi/LiteAnyStereo (torch and timm),
CHECKPOINT one of its LAS2_S/M/L.pth (Hugging Face tomtomtommi/
LiteAnyStereoV2). This is the repository's own export_onnx.py, its
replacements included, with one more: the correlation volume. The
repository builds it as 5-D tensors (the left features repeated for every
disparity, the right ones stacked by shift); here it is the same values from
4-D operators the NPU has. The right features move one column at a time (a
depthwise 1 x 3 convolution whose one weight is its first tap, zeros coming
in), each disparity's product with the left features is one elementwise
product, and every 8 disparities' products are summed over channels by one
1 x 1 convolution: 8 output channels, one NPU block of them.

The model takes left and right RGB images, 0..255, [1, 3, H, W] (its
ImageNet normalisation inside), and gives the left image's disparity
[1, 1, H, W] in pixels of the input. Compile with --precision fp16
--input-type u8,u8 --mean 0,0,0 --std 1,1,1 --legal all and a sample pair
(--legal all: the InstanceNorm before the correlation on the NPU too, so
that the correlation's inputs are there)."""
import argparse
import os
import sys

import torch
import torch.nn.functional as F


def correlation(left, right, max_disp, block=8):
    """build_correlation_volume's values, [B, max_disp, H, W]."""
    C = int(right.shape[1])  # (fixed shapes: constant kernels)
    shift = torch.zeros(C, 1, 1, 3)
    shift[:, 0, 0, 0] = 1.0
    blocks, prods, r = [], [], right
    for d in range(max_disp):
        if d:
            r = F.conv2d(r, shift, padding=(0, 1), groups=C)  # r[x] = r[x - 1], a zero at x = 0
        prods.append(left * r)
        if len(prods) == block or d == max_disp - 1:
            k = len(prods)
            mean = torch.zeros(k, k * C, 1, 1)
            for j in range(k):
                mean[j, j * C:(j + 1) * C] = 1.0 / C
            blocks.append(F.conv2d(torch.cat(prods, 1), mean))
            prods = []
    return torch.cat(blocks, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("checkpoint")
    ap.add_argument("out")
    ap.add_argument("--size", default="s", choices=["s", "m", "l"])
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=384)
    ap.add_argument("--max-disp", type=int, default=192)
    a = ap.parse_args()
    sys.path.insert(0, os.path.abspath(a.repo))
    import export_onnx as ex  # (the repository's own replacements)
    import core.liteanystereov2 as las2
    import core.submodule as sub
    from core.models import build_model, load_model_weights

    sub.context_upsample = las2.context_upsample = ex._context_upsample
    las2.build_correlation_volume = correlation
    model = build_model("las2", model_size=a.size, max_disp=a.max_disp)
    load_model_weights(model, torch.load(a.checkpoint, map_location="cpu"), strict=True)
    model = ex.Wrapper(model.eval(), max_disp=a.max_disp).eval()
    left = torch.randint(0, 256, (1, 3, a.height, a.width), dtype=torch.float32)
    right = torch.randint(0, 256, (1, 3, a.height, a.width), dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(model, (left, right), a.out, input_names=["left", "right"], output_names=["disparity"],
                          opset_version=17, do_constant_folding=True, dynamo=False)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
