#!/usr/bin/env python3
"""On-board accuracy + throughput evaluation for the exported MM-Grounding-DINO.

This is the reproducible measurement the review asked for. There are two modes
(`eval` and `bench`), both run on the board against the real `.rnpu` model and
the checked-in float reference tensor set:

    PYTHONPATH=build:python python model_zoo/grounding_dino/evaluate.py \
        eval --model ~/mm-gd-src/mm_gd_tiny_person_bus_fp16.rnpu \
             --ref ~/mm-gd-src/data/grounding_dino/mm_gd_tiny_person_bus_multi_ref.npz \
             --images ~/mm-gd-src/data/images \
             --out /dev/shm/mm_gd_eval.json

    PYTHONPATH=build:python python model_zoo/grounding_dino/evaluate.py \
        bench --model ~/mm-gd-src/mm_gd_tiny_person_bus_fp16.rnpu \
              --image ~/mm-gd-src/data/images/bus.jpg \
              --out /dev/shm/mm_gd_bench.json

eval
----
The reference set is the *float* model's raw outputs (logits + boxes) for the
three images, saved by `export_onnx.py --verify-tensors ./multi_ref.npz`. They
are decoded with exactly the rule the C++ task uses (`decodeGroundingDino`: the
phrase score is the largest sigmoid token probability in its span, kept when it
is >= both the text and box threshold). Decoding the reference at a nominal
threshold gives the ground-truth detection set; the board's detector at a swept
box_thresh is matched to it by IoU (default >= 0.50) within the same phrase, and
TP / FP / FN, precision, recall and F1 are counted per image and overall. A
blank and a random-noise image are run at the reference threshold as negative
samples: the report records how many spurious detections (if any) they produce.

The board inference is several seconds a frame, so the sweep is small by
default; `--thresholds` overrides it.

bench
-----
Times the whole detection call (preprocess + NPU inference + postprocess) for a
single core and for all three, cold (first call after the engine loads) and hot
(after warmup). Reports mean / median / p95 over `--iterations` runs, plus the
peak resident set size of the process. The report is the JSON written to
`--out`, also printed as a compact table.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import numpy as np

# The board environment provides these; on a host without the built bindings the
# whole script is unusable, so fail loudly rather than silently skip the point.
import cv2  # noqa: F401  (only used through rcdl helpers)
import rcdl

_REF_BOXES = (1, 2)      # "person": token span [begin, end) in the 256-token sequence
_REF_PHRASE = ((1, 2), (3, 4))  # person, bus  — the exporter's sidecar for "person . bus ."


# ---------------------------------------------------------------------------
# Reference decoding — mirrors src/tasks/grounding_dino.cc::decodeGroundingDino
# ---------------------------------------------------------------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -80.0, 80.0)))


def decode_reference(logits: np.ndarray, boxes: np.ndarray, w: int, h: int, thresh: float):
    """Decode one image of the float reference set into ground-truth detections.

    `logits` is [1, Q, L] pre-sigmoid, `boxes` [1, Q, 4] (cx, cy, w, h in 0..1).
    Returns a list of (class_id, score, x1, y1, x2, y2) in source pixels, the
    same convention as the C++ task's Detection.
    """
    logits = logits[0]
    boxes = boxes[0]
    probs = _sigmoid(logits)
    out = []
    for phrase, (begin, end) in enumerate(_REF_PHRASE):
        scores = probs[:, begin:end].max(axis=1)
        for query in np.nonzero(scores >= thresh)[0]:
            cx, cy, bw, bh = boxes[query] * [w, h, w, h]
            out.append((phrase, float(scores[query]),
                        float(max(0.0, cx - bw / 2)), float(max(0.0, cy - bh / 2)),
                        float(min(w, cx + bw / 2)), float(min(h, cy + bh / 2))))
    return out


def _iou(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u if u > 0 else 0.0


def match(truth, dets, iou_thresh: float):
    """Match board detections to ground truth (same phrase, IoU >= iou_thresh).

    Greedy best-first: each truth box is claimed by its highest-IoU detection and
    each detection is used once, so one detection cannot satisfy two boxes.
    Returns (tp, fp, fn).
    """
    matched = [False] * len(dets)
    used_t = [False] * len(truth)
    tp = 0
    # Order detections by score so the strongest claim wins.
    order = sorted(range(len(dets)), key=lambda i: -dets[i][1])
    for t_idx, t in enumerate(truth):
        best_d, best_iou = -1, 0.0
        for d_idx in order:
            if matched[d_idx] or dets[d_idx][0] != t[0]:
                continue
            iou = _iou(t[2:], dets[d_idx][2:])
            if iou > best_iou:
                best_iou, best_d = iou, d_idx
        if best_d >= 0 and best_iou >= iou_thresh:
            matched[best_d] = True
            used_t[t_idx] = True
            tp += 1
    fp = sum(1 for i in range(len(dets)) if not matched[i])
    fn = sum(1 for i in range(len(truth)) if not used_t[i])
    return tp, fp, fn


# ---------------------------------------------------------------------------
# eval
# ---------------------------------------------------------------------------
def _load_model(args) -> str:
    model = args.model
    if not model:
        model = os.environ.get("RCDL_MM_GROUNDING_DINO_MODEL", "")
    if not model:
        sys.exit("no model path: pass --model or set RCDL_MM_GROUNDING_DINO_MODEL")
    if not os.path.exists(model):
        sys.exit(f"model not found: {model}")
    return model


def _detect_with_thresholds(engine, image, prompt_, thresholds, text_thresh):
    """Run the board once per box_thresh and return {thresh: [dets]}."""
    out = {}
    for t in thresholds:
        det = engine.grounding_dino_detector(prompt_, box_thresh=t, text_thresh=text_thresh,
                                             backend="cpu")
        out[t] = [(d.class_id, d.score, d.x1, d.y1, d.x2, d.y2)
                  for d in rcdl.detect_grounding_dino(det, image)]
    return out


def run_eval(args) -> dict:
    model = _load_model(args)
    ref = np.load(args.ref)
    images = list(ref["images"])
    engine = rcdl.Engine(model)
    prompt_ = rcdl.GroundingDinoPrompt.from_list(["person", "bus"], [(1, 2), (3, 4)])

    thresholds = [float(x) for x in args.thresholds.split(",")]
    iou_thresh = args.iou
    ref_thresh = args.ref_thresh

    report = {
        "model": model,
        "ref": args.ref,
        "images": images,
        "ref_thresh": ref_thresh,
        "iou_thresh": iou_thresh,
        "box_thresh_sweep": thresholds,
        "per_image": {},
        "overall": {},
        "negative_samples": {},
    }

    overall = {"truth": 0, "tp": 0, "fp": 0, "fn": 0}
    for idx, image in enumerate(images):
        img = cv2.imread(os.path.join(args.images, image))
        if img is None:
            report["per_image"][image] = {"error": f"cannot read {args.images}/{image}"}
            continue
        h, w = img.shape[:2]
        truth = decode_reference(ref[f"out0_{idx}"], ref[f"out1_{idx}"], w, h, ref_thresh)
        report["per_image"][image] = {"truth_count": len(truth), "thresh_rows": {}, "detections": {}}
        overall["truth"] += len(truth)
        boxes = _detect_with_thresholds(engine, img, prompt_, thresholds, args.text_thresh)
        for t in thresholds:
            dets = boxes[t]
            tp, fp, fn = match(truth, dets, iou_thresh)
            report["per_image"][image]["thresh_rows"][f"{t:.3f}"] = {
                "tp": tp, "fp": fp, "fn": fn,
                "precision": tp / (tp + fp) if tp + fp else 0.0,
                "recall": tp / (tp + fn) if tp + fn else 0.0,
                "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
            }
            report["per_image"][image]["detections"][f"{t:.3f}"] = len(dets)
            if abs(t - ref_thresh) < 1e-9:
                overall["tp"] += tp
                overall["fp"] += fp
                overall["fn"] += fn

    tp, fp, fn = overall["tp"], overall["fp"], overall["fn"]
    report["overall"] = {
        "truth": overall["truth"], "tp": tp, "fp": fp, "fn": fn,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0,
    }

    # Negative samples: blank and random noise, at the reference threshold.
    neg_images = {
        "blank": np.zeros((480, 640, 3), np.uint8),
        "noise": np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8),
    }
    for name, arr in neg_images.items():
        det = engine.grounding_dino_detector(prompt_, box_thresh=ref_thresh,
                                             text_thresh=args.text_thresh, backend="cpu")
        dets = rcdl.detect_grounding_dino(det, arr)
        report["negative_samples"][name] = {"num_detections": len(dets),
                                            "max_score": float(max((d.score for d in dets), default=0.0))}
    return report


# ---------------------------------------------------------------------------
# bench
# ---------------------------------------------------------------------------
def _timed(runs, fn):
    """Run fn() `runs` times, return (times, first_result)."""
    times, res = [], None
    for _ in range(runs):
        t0 = time.perf_counter()
        res = fn()
        times.append(time.perf_counter() - t0)
    return times, res


def _percentile(times, p):
    if not times:
        return 0.0
    s = sorted(times)
    k = min(len(s) - 1, int(round(p / 100.0 * (len(s) - 1))))
    return s[k]


def _stats(times):
    return {
        "n": len(times),
        "mean_ms": statistics.fmean(times) * 1000,
        "median_ms": statistics.median(times) * 1000,
        "p50_ms": _percentile(times, 50) * 1000,
        "p95_ms": _percentile(times, 95) * 1000,
        "min_ms": min(times) * 1000,
        "max_ms": max(times) * 1000,
    }


def run_bench(args) -> dict:
    model = _load_model(args)
    img = cv2.imread(args.image)
    if img is None:
        sys.exit(f"cannot read image: {args.image}")
    prompt_ = rcdl.GroundingDinoPrompt.from_list(["person", "bus"], [(1, 2), (3, 4)])

    cores = [("core0", rcdl.NpuCore.CORE_0), ("all", rcdl.NpuCore.ALL)]
    report = {"model": model, "image": args.image, "iterations": args.iterations,
              "warmup": args.warmup, "cores": {}}

    for name, core in cores:
        engine = rcdl.Engine(model, core=core)
        det = engine.grounding_dino_detector(prompt_, backend="auto")
        # Cold: first detection call after the engine loaded (weight load /
        # first-run compile are inside it).
        cold, _ = _timed(1, lambda: rcdl.detect_grounding_dino(det, img))
        # Warm-up.
        for _ in range(args.warmup):
            rcdl.detect_grounding_dino(det, img)
        hot, _ = _timed(args.iterations, lambda: rcdl.detect_grounding_dino(det, img))
        report["cores"][name] = {"core": name, "cold_ms": _stats(cold), "hot_ms": _stats(hot)}

    try:
        import resource
        rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        report["peak_rss_mb"] = round(rss_kb / 1024.0, 2)
    except Exception:
        report["peak_rss_mb"] = None
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _print_eval(report):
    print(f"\nmodel: {report['model']}")
    print(f"ref_thresh={report['ref_thresh']}  iou_thresh={report['iou_thresh']}")
    for image, data in report["per_image"].items():
        if "error" in data:
            print(f"  {image}: ERROR {data['error']}")
            continue
        print(f"  {image}: truth={data['truth_count']}")
        for t, row in data["thresh_rows"].items():
            print(f"    box_thresh={t}: tp={row['tp']} fp={row['fp']} fn={row['fn']} "
                  f"P={row['precision']:.3f} R={row['recall']:.3f} F1={row['f1']:.3f}")
    o = report["overall"]
    print(f"OVERALL({report['ref_thresh']}): truth={o['truth']} tp={o['tp']} fp={o['fp']} fn={o['fn']} "
          f"P={o['precision']:.3f} R={o['recall']:.3f} F1={o['f1']:.3f}")
    for name, ns in report["negative_samples"].items():
        print(f"  negative {name}: detections={ns['num_detections']} max_score={ns['max_score']:.4f}")


def _print_bench(report):
    print(f"\nmodel: {report['model']}")
    print(f"image: {report['image']}  iterations={report['iterations']} warmup={report['warmup']}")
    for name, cd in report["cores"].items():
        print(f"  {name}: cold median={cd['cold_ms']['median_ms']:.1f}ms "
              f"| hot mean={cd['hot_ms']['mean_ms']:.1f}ms median={cd['hot_ms']['median_ms']:.1f}ms "
              f"p95={cd['hot_ms']['p95_ms']:.1f}ms")
    if report.get("peak_rss_mb") is not None:
        print(f"  peak RSS: {report['peak_rss_mb']} MB")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)

    p = sub.add_parser("eval", help="accuracy: threshold sweep + IoU match + negatives")
    p.add_argument("--model", default=os.environ.get("RCDL_MM_GROUNDING_DINO_MODEL", ""))
    p.add_argument("--ref", required=True, help="the float reference .npz (multi_ref)")
    p.add_argument("--images", required=True, help="directory holding bus.jpg/bird.jpg/zidane.jpg")
    p.add_argument("--out", default="/dev/shm/mm_gd_eval.json")
    p.add_argument("--thresholds", default="0.25,0.30,0.35,0.40,0.45,0.50")
    p.add_argument("--text-thresh", type=float, default=0.25)
    p.add_argument("--ref-thresh", type=float, default=0.35)
    p.add_argument("--iou", type=float, default=0.5)
    p.set_defaults(func=run_eval, printer=_print_eval)

    p = sub.add_parser("bench", help="throughput: single/all cores, cold/hot, e2e, peak RSS")
    p.add_argument("--model", default=os.environ.get("RCDL_MM_GROUNDING_DINO_MODEL", ""))
    p.add_argument("--image", required=True)
    p.add_argument("--out", default="/dev/shm/mm_gd_bench.json")
    p.add_argument("--iterations", type=int, default=10)
    p.add_argument("--warmup", type=int, default=3)
    p.set_defaults(func=run_bench, printer=_print_bench)

    args = ap.parse_args(argv)
    report = args.func(args)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, sort_keys=True)
    print(f"wrote {args.out}")
    args.printer(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
