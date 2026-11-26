#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Quantize YOLOv8 for the open NPU backend with onnxruntime's static
quantization: QDQ, weights int8 symmetric per output channel, activations
uint8 asymmetric per tensor, calibrated on calib_640.u8 (prepare.py).

    python quantize.py --model yolov8n.onnx --dir DIR [--method percentile|minmax|entropy]

The model is rknn_model_zoo's export of YOLOv8 (input: RGB / 255, NCHW
1x3x640x640; per scale a box-distribution, a sigmoid class-score and a
score-sum output). Writes DIR/yolov8n_qdq.onnx.

Percentile calibration (the default) clips the rare extremes MinMax keeps;
on the open backend it scores 0.3998 mAP50-95 on the 500 evaluation images
against MinMax's 0.3926 (float: 0.4001).
"""
import argparse
import pathlib

import numpy as np
from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                      QuantType, quantize_static)
from onnxruntime.quantization.shape_inference import quant_pre_process


def normalise(rgb):
    return (rgb.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]


class Reader(CalibrationDataReader):
    def __init__(self, path, name):
        self.it = iter(np.fromfile(path, np.uint8).reshape(-1, 640, 640, 3))
        self.name = name

    def get_next(self):
        img = next(self.it, None)
        return None if img is None else {self.name: normalise(img)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dir", required=True)
    ap.add_argument("--method", default="percentile", choices=["percentile", "minmax", "entropy"])
    args = ap.parse_args()
    d = pathlib.Path(args.dir)
    pre = d / "yolov8n_pre.onnx"
    quant_pre_process(args.model, str(pre))
    method = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
              "entropy": CalibrationMethod.Entropy}[args.method]
    quantize_static(str(pre), str(d / "yolov8n_qdq.onnx"), Reader(d / "calib_640.u8", "images"),
                    quant_format=QuantFormat.QDQ, per_channel=True,
                    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                    calibrate_method=method)
    print("wrote", d / "yolov8n_qdq.onnx")


if __name__ == "__main__":
    main()
