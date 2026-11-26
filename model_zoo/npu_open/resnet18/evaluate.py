#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Accuracy of ResNet18 on the Imagenette validation images (export.py):
the float ONNX model and the QDQ model on onnxruntime (CPU), and any logits
a board run wrote (npu_classify --logits, float32, one row of 1000 per
image), compared with both.

    python evaluate.py --dir DIR [--logits NAME=FILE ...]
"""
import argparse
import pathlib

import numpy as np
import onnxruntime as ort

from quantize import normalise


def run_onnx(path, images):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return np.concatenate([sess.run(None, {"input": normalise(im)})[0] for im in images])


def summary(name, logits, labels, ref):
    top5 = np.argsort(-logits, axis=1)[:, :5]
    t1 = np.mean(top5[:, 0] == labels) * 100
    t5 = np.mean([labels[i] in top5[i] for i in range(len(labels))]) * 100
    line = f"{name:22s} top-1 {t1:6.2f}%  top-5 {t5:6.2f}%"
    for rname, r in ref.items():
        agree = np.mean(np.argmax(r, 1) == top5[:, 0]) * 100
        cos = np.mean(np.sum(r * logits, 1) / (np.linalg.norm(r, axis=1) * np.linalg.norm(logits, axis=1)))
        line += f"  | vs {rname}: top-1 agrees {agree:6.2f}%, cosine {cos:.4f}"
    print(line)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--logits", nargs="*", default=[], help="NAME=FILE (float32, 1000 per image)")
    args = ap.parse_args()
    d = pathlib.Path(args.dir)
    images = np.fromfile(d / "val_224.u8", np.uint8).reshape(-1, 224, 224, 3)
    labels = np.loadtxt(d / "val_labels.txt", dtype=np.int64)
    cache = d / "ref_logits.npz"
    if cache.exists():
        z = np.load(cache)
        fl, qdq = z["float"], z["qdq"]
    else:
        fl = run_onnx(d / "resnet18.onnx", images)
        qdq = run_onnx(d / "resnet18_qdq.onnx", images)
        np.savez(cache, float=fl, qdq=qdq)
    print(f"{len(labels)} Imagenette validation images, 1000-way ImageNet classification")
    summary("float (onnxruntime)", fl, labels, {})
    summary("int8 QDQ (onnxruntime)", qdq, labels, {"float": fl})
    for spec in args.logits:
        name, path = spec.split("=", 1)
        lg = np.fromfile(path, np.float32).reshape(-1, 1000)[: len(labels)]
        summary(name, lg, labels[: len(lg)], {"float": fl[: len(lg)], "QDQ": qdq[: len(lg)]})


if __name__ == "__main__":
    main()
