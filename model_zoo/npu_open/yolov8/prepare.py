#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""COCO val2017 images letterboxed for YOLOv8 on the open NPU backend.

    python prepare.py --coco PATH/coco --out DIR [--eval 500] [--calib 200]

PATH/coco holds val2017/ and annotations/instances_val2017.json. Writes:
  DIR/eval_640.u8      the first --eval images by id, letterboxed to 640x640
                       (scaled to fit, centred, padded with 114), RGB uint8
                       NHWC, back to back
  DIR/eval_meta.json   per image: COCO id, width, height, scale, x / y padding
  DIR/calib_640.u8     the last --calib images, the same way (calibration;
                       none of them is evaluated)
"""
import argparse
import json
import pathlib

import numpy as np
from PIL import Image

SIZE = 640


def letterbox(path):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(SIZE / w, SIZE / h)
    nw, nh = round(w * s), round(h * s)
    canvas = Image.new("RGB", (SIZE, SIZE), (114, 114, 114))
    px, py = (SIZE - nw) // 2, (SIZE - nh) // 2
    canvas.paste(im.resize((nw, nh), Image.BILINEAR), (px, py))
    return np.asarray(canvas, dtype=np.uint8), dict(width=w, height=h, scale=s, pad_x=px, pad_y=py)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--eval", type=int, default=500)
    ap.add_argument("--calib", type=int, default=200)
    args = ap.parse_args()
    coco = pathlib.Path(args.coco)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ann = json.load(open(coco / "annotations" / "instances_val2017.json"))
    images = sorted(ann["images"], key=lambda im: im["id"])
    meta = []
    with open(out / "eval_640.u8", "wb") as f:
        for im in images[: args.eval]:
            pix, m = letterbox(coco / "val2017" / im["file_name"])
            f.write(pix.tobytes())
            meta.append(dict(id=im["id"], **m))
    json.dump(meta, open(out / "eval_meta.json", "w"))
    with open(out / "calib_640.u8", "wb") as f:
        for im in images[-args.calib:]:
            f.write(letterbox(coco / "val2017" / im["file_name"])[0].tobytes())
    print(f"wrote {len(meta)} evaluation and {args.calib} calibration images")


if __name__ == "__main__":
    main()
