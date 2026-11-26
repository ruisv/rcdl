#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""COCO mAP of YOLOv8 on the images prepare.py wrote: the float ONNX model on
onnxruntime (CPU), and the outputs a board run wrote (npu_infer, or any
runner writing the same format: per image every output as uint8 NCHW, and
OUT.txt with "channels height width scale zero_point" per output).

    python evaluate.py --dir DIR --coco PATH/coco [--onnx yolov8n.onnx] [--run NAME=OUT ...]

The decoder is the rknn_model_zoo YOLOv8 one: per scale a 4 x 16 box
distribution (DFL) and 80 sigmoid class scores; the score-sum output is not
needed. Class-wise NMS at IoU 0.7, at most 300 boxes, confidence 0.001.
"""
import argparse
import json
import pathlib

import numpy as np

COCO80_TO_91 = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28,
                31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55,
                56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
                85, 86, 87, 88, 89, 90]


def nms(boxes, scores, iou):
    order = np.argsort(-scores)
    keep = []
    while order.size:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        ov = inter / (area(boxes[i:i + 1]) + area(boxes[order[1:]]) - inter + 1e-9)
        order = order[1:][ov <= iou]
    return keep


def decode(outs, meta, conf=0.001, iou=0.7, max_det=300):
    """outs: the 9 outputs (box, cls, sum per scale), float NCHW without the
    batch axis. Returns COCO detections in source-image pixels."""
    boxes, scores, classes = [], [], []
    for i in range(3):
        box, cls = outs[3 * i], outs[3 * i + 1]
        _, h, w = cls.shape
        stride = 640 // h
        best = cls.max(0)
        ys, xs = np.nonzero(best >= conf)
        if ys.size == 0:
            continue
        dfl = box[:, ys, xs].reshape(4, 16, -1)
        p = np.exp(dfl - dfl.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        d = (p * np.arange(16)[None, :, None]).sum(1)  # l, t, r, b in grid cells
        cx, cy = xs + 0.5, ys + 0.5
        b = np.stack([cx - d[0], cy - d[1], cx + d[2], cy + d[3]], 1) * stride
        boxes.append(b)
        scores.append(best[ys, xs])
        classes.append(cls[:, ys, xs].argmax(0))
    if not boxes:
        return []
    boxes, scores, classes = np.concatenate(boxes), np.concatenate(scores), np.concatenate(classes)
    keep = []
    for c in np.unique(classes):
        idx = np.nonzero(classes == c)[0]
        keep += list(idx[nms(boxes[idx], scores[idx], iou)])
    keep = sorted(keep, key=lambda k: -scores[k])[:max_det]
    dets = []
    for k in keep:
        x1, y1, x2, y2 = boxes[k]
        x1 = np.clip((x1 - meta["pad_x"]) / meta["scale"], 0, meta["width"])
        x2 = np.clip((x2 - meta["pad_x"]) / meta["scale"], 0, meta["width"])
        y1 = np.clip((y1 - meta["pad_y"]) / meta["scale"], 0, meta["height"])
        y2 = np.clip((y2 - meta["pad_y"]) / meta["scale"], 0, meta["height"])
        dets.append(dict(image_id=meta["id"], category_id=COCO80_TO_91[int(classes[k])],
                         bbox=[float(x1), float(y1), float(x2 - x1), float(y2 - y1)], score=float(scores[k])))
    return dets


def board_outputs(path, n_images):
    spec = [list(map(float, l.split())) for l in open(str(path) + ".txt")]
    sizes = [int(c * h * w) for c, h, w, _, _ in spec]
    per = sum(sizes)
    data = np.fromfile(path, np.uint8)
    n = min(n_images, data.size // per)
    for i in range(n):
        off = i * per
        outs = []
        for (c, h, w, s, zp), sz in zip(spec, sizes):
            q = data[off:off + sz].reshape(int(c), int(h), int(w))
            outs.append((q.astype(np.float32) - zp) * s)
            off += sz
        yield i, outs


def coco_map(dets, ann_file, ids):
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    gt = COCO(ann_file)
    if not dets:
        return 0.0, 0.0
    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.imgIds = ids
    ev.evaluate()
    ev.accumulate()
    ev.summarize()
    return ev.stats[0], ev.stats[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--coco", required=True)
    ap.add_argument("--onnx", default=None, help="the float model, to score on onnxruntime")
    ap.add_argument("--run", nargs="*", default=[], help="NAME=OUT: a board run's output file")
    args = ap.parse_args()
    d = pathlib.Path(args.dir)
    meta = json.load(open(d / "eval_meta.json"))
    ann = str(pathlib.Path(args.coco) / "annotations" / "instances_val2017.json")
    results = {}
    if args.onnx:
        import onnxruntime as ort
        sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
        images = np.fromfile(d / "eval_640.u8", np.uint8).reshape(-1, 640, 640, 3)
        dets = []
        for img, m in zip(images, meta):
            x = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
            dets += decode([o[0] for o in sess.run(None, {sess.get_inputs()[0].name: x})], m)
        results["float (onnxruntime)"] = coco_map(dets, ann, [m["id"] for m in meta])
    for spec in args.run:
        name, path = spec.split("=", 1)
        dets, ids = [], []
        for i, outs in board_outputs(path, len(meta)):
            dets += decode(outs, meta[i])
            ids.append(meta[i]["id"])
        results[name] = coco_map(dets, ann, ids)
    print()
    for name, (m, m50) in results.items():
        print(f"{name:24s} mAP50-95 {m:.4f}  mAP50 {m50:.4f}")


if __name__ == "__main__":
    main()
