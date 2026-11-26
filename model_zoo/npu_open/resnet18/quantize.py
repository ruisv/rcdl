#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quantize the float ResNet18 ONNX for the open NPU backend with
onnxruntime's static quantization: QDQ format, weights int8 symmetric per
output channel, activations uint8 asymmetric per tensor, calibrated on
calib_224.u8 (see export.py).

    python quantize.py --dir DIR [--method minmax|percentile|entropy]

writes DIR/resnet18_qdq.onnx, the input of scripts/npu_compile.py.
"""
import argparse
import pathlib

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def normalise(rgb):
    """uint8 NHWC 224x224x3 -> float NCHW, torchvision's normalisation."""
    x = (rgb.astype(np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)[None]


class Reader(CalibrationDataReader):
    def __init__(self, path):
        data = np.fromfile(path, np.uint8).reshape(-1, 224, 224, 3)
        self.it = iter(data)

    def get_next(self):
        img = next(self.it, None)
        return None if img is None else {"input": normalise(img)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--method", default="minmax", choices=["minmax", "percentile", "entropy"])
    args = ap.parse_args()
    d = pathlib.Path(args.dir)
    pre = d / "resnet18_pre.onnx"
    # Folds BatchNorm into the convolutions and infers every shape.
    quant_pre_process(str(d / "resnet18.onnx"), str(pre))
    method = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
              "entropy": CalibrationMethod.Entropy}[args.method]
    quantize_static(str(pre), str(d / "resnet18_qdq.onnx"), Reader(d / "calib_224.u8"),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=method)
    print("wrote", d / "resnet18_qdq.onnx")


if __name__ == "__main__":
    main()
