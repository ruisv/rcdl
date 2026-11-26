#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""torchvision ResNet18 (ImageNet weights) to float ONNX, and an evaluation
set for the open NPU backend.

    python export.py --out DIR --imagenette PATH/imagenette2-320

writes DIR/resnet18.onnx (input: the normalised image, NCHW float32
1x3x224x224; output: 1000 logits) and, from Imagenette (fastai's freely
available 10-class subset of ImageNet, Apache-2.0):
  DIR/val_224.u8      every validation image, resized to 256 on the short
                      side and centre-cropped to 224 (torchvision's
                      evaluation transform), RGB uint8 NHWC, back to back
  DIR/val_labels.txt  the ImageNet class index of each, one per line
  DIR/calib_224.u8    --calib training images, the same way (calibration)

The ImageNet indices of the 10 Imagenette classes are checked against the
category names that ship with the torchvision weights.
"""
import argparse
import pathlib
import random

import numpy as np
import torch
import torchvision
from PIL import Image

# Imagenette's WordNet ids, the ImageNet-1k index and torchvision's name.
IMAGENETTE = {
    "n01440764": (0, "tench"),
    "n02102040": (217, "English springer"),
    "n02979186": (482, "cassette player"),
    "n03000684": (491, "chain saw"),
    "n03028079": (497, "church"),
    "n03394916": (566, "French horn"),
    "n03417042": (569, "garbage truck"),
    "n03425413": (571, "gas pump"),
    "n03445777": (574, "golf ball"),
    "n03888257": (701, "parachute"),
}


def crop224(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = 256 / min(w, h)
    im = im.resize((max(256, round(w * s)), max(256, round(h * s))), Image.BILINEAR)
    w, h = im.size
    left, top = (w - 224) // 2, (h - 224) // 2
    return np.asarray(im.crop((left, top, left + 224, top + 224)), dtype=np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--imagenette", required=True, help="the extracted imagenette2-320 directory")
    ap.add_argument("--calib", type=int, default=200, help="training images for calibration")
    args = ap.parse_args()
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1
    cats = weights.meta["categories"]
    for wnid, (idx, name) in IMAGENETTE.items():
        assert cats[idx] == name, (wnid, idx, cats[idx], name)
    model = torchvision.models.resnet18(weights=weights).eval()
    x = torch.zeros(1, 3, 224, 224)
    torch.onnx.export(model, x, str(out / "resnet18.onnx"), input_names=["input"],
                      output_names=["logits"], opset_version=13, do_constant_folding=True,
                      dynamo=False)  # the TorchScript exporter: no onnxscript needed
    print("wrote", out / "resnet18.onnx")

    root = pathlib.Path(args.imagenette)
    val = sorted(root.glob("val/*/*.JPEG"))
    with open(out / "val_224.u8", "wb") as f, open(out / "val_labels.txt", "w") as lf:
        for p in val:
            f.write(crop224(p).tobytes())
            lf.write(f"{IMAGENETTE[p.parent.name][0]}\n")
    print("wrote", len(val), "validation images")

    train = sorted(root.glob("train/*/*.JPEG"))
    random.Random(0).shuffle(train)
    with open(out / "calib_224.u8", "wb") as f:
        for p in train[: args.calib]:
            f.write(crop224(p).tobytes())
    print("wrote", min(args.calib, len(train)), "calibration images")


if __name__ == "__main__":
    main()
