#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Export SuperPoint's CNN backbone for RCDL's hybrid sparse-feature task.

    python scripts/superpoint_export.py --weights superpoint_v1.pth --out models

The exported ONNX is a straight-line convolutional graph with a fixed input
shape (default 1x1x1024x1024) and two raw outputs:

    logits      [1, 65,  H/8, W/8]   convPb output, before softmax
    descriptors [1, 256, H/8, W/8]   convDb output, before L2 normalization

Everything data-dependent (softmax, simple NMS, border removal, top-k, bilinear
descriptor sampling, L2 normalization) stays on the CPU in
SuperPointFeatureExtractor (src/tasks/features.cc). The input is a normalized
grayscale map in [0, 1] (not image bytes): the task's superpoint_preprocess()
produces it from a BGR uint8 frame.

Compile for the open NPU backend (fp16 recommended; attention-free CNN):

    PYTHONPATH=scripts python3 -m rnpu superpoint_backbone_1024.onnx \
        superpoint_backbone_1024_fp16.rnpu \
        --shape 1,1,1024,1024 --input-type f32 --precision fp16

The SuperPoint weights are not shipped with RCDL. Get them from the LightGlue
release (superpoint_v1.pth) and check their licence before redistribution.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from torch import nn


class SuperPointBackbone(nn.Module):
    """The CNN part of SuperPoint, matching the reference state_dict keys."""

    def __init__(self) -> None:
        super().__init__()
        c1, c2, c3, c4, c5 = 64, 64, 128, 128, 256
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1a = nn.Conv2d(1, c1, kernel_size=3, stride=1, padding=1)
        self.conv1b = nn.Conv2d(c1, c1, kernel_size=3, stride=1, padding=1)
        self.conv2a = nn.Conv2d(c1, c2, kernel_size=3, stride=1, padding=1)
        self.conv2b = nn.Conv2d(c2, c2, kernel_size=3, stride=1, padding=1)
        self.conv3a = nn.Conv2d(c2, c3, kernel_size=3, stride=1, padding=1)
        self.conv3b = nn.Conv2d(c3, c3, kernel_size=3, stride=1, padding=1)
        self.conv4a = nn.Conv2d(c3, c4, kernel_size=3, stride=1, padding=1)
        self.conv4b = nn.Conv2d(c4, c4, kernel_size=3, stride=1, padding=1)
        self.convPa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convPb = nn.Conv2d(c5, 65, kernel_size=1, stride=1, padding=0)
        self.convDa = nn.Conv2d(c4, c5, kernel_size=3, stride=1, padding=1)
        self.convDb = nn.Conv2d(c5, 256, kernel_size=1, stride=1, padding=0)

    def forward(self, image: torch.Tensor):
        x = self.relu(self.conv1a(image))
        x = self.relu(self.conv1b(x))
        x = self.pool(x)
        x = self.relu(self.conv2a(x))
        x = self.relu(self.conv2b(x))
        x = self.pool(x)
        x = self.relu(self.conv3a(x))
        x = self.relu(self.conv3b(x))
        x = self.pool(x)
        x = self.relu(self.conv4a(x))
        x = self.relu(self.conv4b(x))
        cPa = self.relu(self.convPa(x))
        logits = self.convPb(cPa)
        cDa = self.relu(self.convDa(x))
        descriptors = self.convDb(cDa)
        return logits, descriptors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--weights", required=True, help="SuperPoint checkpoint (superpoint_v1.pth)")
    ap.add_argument("--out", default="models", help="output directory")
    ap.add_argument("--size", type=int, default=1024, help="fixed square input size (default 1024)")
    ap.add_argument("--name", default=None, help="output basename (default superpoint_backbone_<size>)")
    ap.add_argument("--check", action="store_true", help="compare ONNX Runtime outputs against PyTorch")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    name = args.name or f"superpoint_backbone_{args.size}"
    onnx_path = os.path.join(args.out, name + ".onnx")

    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model = SuperPointBackbone().eval()
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"checkpoint does not match SuperPointBackbone: missing={sorted(missing)[:6]} "
            f"unexpected={sorted(unexpected)[:6]}"
        )
    model.requires_grad_(False)

    size = int(args.size)
    if size <= 0 or size % 8 != 0:
        raise SystemExit("--size must be a positive multiple of 8 (output maps are 1/8 scale)")
    dummy = torch.rand(1, 1, size, size, dtype=torch.float32)
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            onnx_path,
            input_names=["image"],
            output_names=["logits", "descriptors"],
            opset_version=17,
            do_constant_folding=True,
        )
    print(f"exported {onnx_path} ({os.path.getsize(onnx_path)} bytes)")
    print(f"input image [1,1,{size},{size}]  logits [1,65,{size // 8},{size // 8}]  "
          f"descriptors [1,256,{size // 8},{size // 8}]")
    print("compile with: PYTHONPATH=scripts python3 -m rnpu "
          f"{onnx_path} {os.path.join(args.out, name + '_fp16.rnpu')} "
          f"--shape 1,1,{size},{size} --input-type f32 --precision fp16")

    if args.check:
        try:
            import onnxruntime as ort
        except ImportError:
            print("onnxruntime not installed; skipping --check")
            return
        torch.manual_seed(0)
        sample = torch.rand(1, 1, size, size, dtype=torch.float32)
        with torch.no_grad():
            ref_logits, ref_desc = model(sample)
        sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
        got_logits, got_desc = sess.run(None, {"image": sample.numpy()})
        for label, ref, got in (("logits", ref_logits, got_logits), ("descriptors", ref_desc, got_desc)):
            diff = np.abs(ref.numpy() - got)
            print(f"{label}: shape={tuple(got.shape)} max|diff|={float(diff.max()):.6g} "
                  f"mean|diff|={float(diff.mean()):.6g}")


if __name__ == "__main__":
    main()
