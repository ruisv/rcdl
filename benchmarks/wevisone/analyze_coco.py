"""Score a WeVisOne-VL COCO-subset benchmark (bench_coco.py JSONL) against gt.json.

Usage: python analyze_coco.py bench_coco.jsonl [gt.json]
Reports, per split, detection P/R/F1 at IoU 0.5 under two coordinate mappings:
  direct: pixel = norm * (W, H)           (what rcdl.llm.wevisone currently emits)
  square: pixel = norm * S - pad          (expand2square canvas S = max(W, H))
"""
import json
import os
import sys
from collections import defaultdict

import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, x2 - x1), max(0.0, y2 - y1)
    inter = iw * ih
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / ua if ua > 0 else 0.0


def box_px(norm, w, h, mode):
    if mode == "direct":
        return [norm[0] * w, norm[1] * h, norm[2] * w, norm[3] * h]
    s = max(w, h)
    ox, oy = (s - w) / 2.0, (s - h) / 2.0
    return [norm[0] * s - ox, norm[1] * s - oy, norm[2] * s - ox, norm[3] * s - oy]


def point_px(norm, w, h, mode):
    if mode == "direct":
        return norm[0] * w, norm[1] * h
    s = max(w, h)
    ox, oy = (s - w) / 2.0, (s - h) / 2.0
    return norm[0] * s - ox, norm[1] * s - oy


def match(pred, gt, thr=0.5):
    """Greedy one-to-one matching by IoU; returns (matched pairs, fp, fn) and IoU list."""
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, used_g, ious = set(), set(), []
    for v, i, j in pairs:
        if i in used_p or j in used_g or v < thr:
            continue
        used_p.add(i)
        used_g.add(j)
        ious.append(v)
    return len(used_p), len(pred) - len(used_p), len(gt) - len(used_g), ious


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "bench_coco.jsonl"
    gtp = sys.argv[2] if len(sys.argv) > 2 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gt.json")
    gt = json.load(open(gtp))
    recs = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    by = defaultdict(list)
    for r in recs:
        by[(r["split"], r["task"])].append(r)
    print(f"records={len(recs)} tasks={ {k: len(v) for k, v in sorted(by.items())} }")

    for split, labels in (("person30", "person"), ("vehicle10", None)):
        det = by.get((split, "detection"), [])
        if not det:
            continue
        for mode in ("direct", "square"):
            tp = fp = fn = rej = 0
            ious, per_img_recall = [], []
            for r in det:
                im = gt["images"][str(r["image_id"])]
                w, h = im["width"], im["height"]
                if labels:
                    gl = im["persons"] if labels == "person" else im[labels]
                else:
                    gl = im["bus"] if im["bus"] else im["car"]
                gboxes = [g["box"] for g in gl]
                pboxes = [box_px(o["normalized"], w, h, mode) for o in r["objects"] if o["kind"] == "box"]
                if r["rejected"]:
                    rej += 1
                a, b, c, iv = match(pboxes, gboxes)
                tp += a
                fp += b
                fn += c
                ious += iv
                per_img_recall.append(a / len(gboxes) if gboxes else 1.0)
            p = tp / max(1, tp + fp)
            rc = tp / max(1, tp + fn)
            print(f"\n[{split}] detection mode={mode}: n={len(det)} rejected={rej} "
                  f"TP={tp} FP={fp} FN={fn} P={p:.3f} R={rc:.3f} F1={2*p*rc/max(1e-9,p+rc):.3f} "
                  f"meanIoU={np.mean(ious) if ious else 0:.3f} imgRecall={np.mean(per_img_recall):.3f}")
            if split == "person30":
                # breakdown by GT person count
                byc = defaultdict(lambda: [0, 0, 0, 0])
                for r in det:
                    im = gt["images"][str(r["image_id"])]
                    n = len(im["persons"])
                    pboxes = [box_px(o["normalized"], im["width"], im["height"], mode)
                              for o in r["objects"] if o["kind"] == "box"]
                    a, b, c, _ = match(pboxes, [g["box"] for g in im["persons"]])
                    byc[n][0] += a
                    byc[n][1] += b
                    byc[n][2] += c
                    byc[n][3] += 1
                print("  by count:", {k: dict(tp=v[0], fp=v[1], fn=v[2], imgs=v[3]) for k, v in sorted(byc.items())})

    # count tasks on person30
    if ("person30", "count_box") in by:
        for task in ("count_box", "count_point"):
            rs = by.get(("person30", task), [])
            if not rs:
                continue
            errs, exact, preds, gts = [], 0, 0, 0
            for r in rs:
                im = gt["images"][str(r["image_id"])]
                n = len(im["persons"])
                preds += r["count"]
                gts += n
                errs.append(r["count"] - n)
                exact += int(r["count"] == n)
            vals, cnts = np.unique(errs, return_counts=True)
            print(f"\n[{task}] n={len(rs)} exact={exact}/{len(rs)} MAE={np.mean(np.abs(errs)):.3f} "
                  f"bias={np.mean(errs):+.3f} predSum={preds} gtSum={gts} "
                  f"errDist={dict(zip(vals.tolist(), cnts.tolist()))}")

    if ("person30", "point") in by:
        for mode in ("direct", "square"):
            tot_pts = hit_pts = 0
            gt_hit = gt_n = 0
            for r in by[("person30", "point")]:
                im = gt["images"][str(r["image_id"])]
                w, h = im["width"], im["height"]
                gboxes = [g["box"] for g in im["persons"]]
                pts = [point_px(o["normalized"], w, h, mode) for o in r["objects"] if o["kind"] == "point"]
                if not pts:  # some replies may come back as boxes
                    pts = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                           for b in (box_px(o["normalized"], w, h, mode) for o in r["objects"] if o["kind"] == "box")]
                tot_pts += len(pts)
                inside = [any(g[0] <= x <= g[2] and g[1] <= y <= g[3] for g in gboxes) for x, y in pts]
                hit_pts += sum(inside)
                gt_n += len(gboxes)
                gt_hit += sum(1 for g in gboxes if any(g[0] <= x <= g[2] and g[1] <= y <= g[3] for x, y in pts))
            print(f"\n[point] mode={mode}: pts={tot_pts} in-gt={hit_pts} precision={hit_pts/max(1,tot_pts):.3f} "
                  f"instance recall(>=1pt)={gt_hit/max(1,gt_n):.3f} ({gt_hit}/{gt_n})")

    # latency summary
    for split, task in sorted(by):
        ts = [r["seconds"] for r in by[(split, task)]]
        print(f"lat {split:9s} {task:13s} n={len(ts):3d} mean={np.mean(ts):.2f}s min={min(ts):.2f} max={max(ts):.2f}")
    rejects = [(r["split"], r["image_id"], r["task"], r["warnings"]) for r in recs if r["rejected"] or r["warnings"]]
    if rejects:
        print("\nwarnings/rejected:")
        for x in rejects[:20]:
            print(" ", x)
    else:
        print("\nno rejected replies or parser warnings")


if __name__ == "__main__":
    main()
