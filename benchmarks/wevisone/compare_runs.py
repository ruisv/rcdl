"""Compare two bench_coco.py JSONL runs (for example the w8 baseline and a w4 run) per task.

Usage:
  python compare_runs.py baseline.jsonl candidate.jsonl [gt.json]

The pooled "recall@0.5" over all person tasks mixes detection boxes with point-task
denominators and hides per-task regressions; this prints one line per task metric instead,
plus how many replies and coordinate tokens actually changed.  Run with the same gt.json
and the same vision tower for both runs.
"""
import json
import os
import re
import sys
from collections import defaultdict

import numpy as np


def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    ua = max(0.0, (a[2] - a[0]) * (a[3] - a[1])) + max(0.0, (b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / ua if ua > 0 else 0.0


def match(pred, gt, thr=0.5):
    pairs = sorted(((iou(p, g), i, j) for i, p in enumerate(pred) for j, g in enumerate(gt)), reverse=True)
    used_p, used_g, ious = set(), set(), []
    for v, i, j in pairs:
        if i in used_p or j in used_g or v < thr:
            continue
        used_p.add(i)
        used_g.add(j)
        ious.append(v)
    return len(used_p), len(pred) - len(used_p), len(gt) - len(used_g), ious


def box_px(norm, w, h):
    return [norm[0] * w, norm[1] * h, norm[2] * w, norm[3] * h]


def point_px(norm, w, h):
    return norm[0] * w, norm[1] * h


def metrics(recs, gt):
    """The per-task numbers the README reports (direct original-image mapping, IoU@0.5)."""
    out = {}
    by = defaultdict(list)
    for r in recs:
        by[(r["split"], r["task"])].append(r)
    for split in ("person30", "vehicle10"):
        det = by.get((split, "detection"), [])
        if det:
            tp = fp = fn = 0
            ious = []
            for r in det:
                im = gt["images"][str(r["image_id"])]
                gl = im["persons"] if split == "person30" else (im["bus"] if im["bus"] else im["car"])
                pb = [box_px(o["normalized"], im["width"], im["height"]) for o in r["objects"] if o["kind"] == "box"]
                a, b, c, iv = match(pb, [g["box"] for g in gl])
                tp += a
                fp += b
                fn += c
                ious += iv
            p = tp / max(1, tp + fp)
            rc = tp / max(1, tp + fn)
            out[f"{split} detection F1@0.5"] = 2 * p * rc / max(1e-9, p + rc)
            out[f"{split} detection recall@0.5"] = rc
            out[f"{split} detection meanIoU"] = float(np.mean(ious)) if ious else 0.0
    for task in ("count_box", "count_point"):
        rs = by.get(("person30", task), [])
        if rs:
            errs = [r["count"] - len(gt["images"][str(r["image_id"])]["persons"]) for r in rs]
            out[f"person30 {task} exact (of {len(rs)})"] = sum(1 for e in errs if e == 0)
            out[f"person30 {task} MAE"] = float(np.mean(np.abs(errs)))
    rs = by.get(("person30", "point"), [])
    if rs:
        tot = hit = gtn = gth = 0
        for r in rs:
            im = gt["images"][str(r["image_id"])]
            w, h = im["width"], im["height"]
            gboxes = [g["box"] for g in im["persons"]]
            pts = [point_px(o["normalized"], w, h) for o in r["objects"] if o["kind"] == "point"]
            if not pts:  # some replies come back as boxes
                pts = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
                       for b in (box_px(o["normalized"], w, h) for o in r["objects"] if o["kind"] == "box")]
            tot += len(pts)
            hit += sum(1 for x, y in pts if any(g[0] <= x <= g[2] and g[1] <= y <= g[3] for g in gboxes))
            gtn += len(gboxes)
            gth += sum(1 for g in gboxes if any(g[0] <= x <= g[2] and g[1] <= y <= g[3] for x, y in pts))
        out["person30 point precision"] = hit / max(1, tot)
        out["person30 point instance recall"] = gth / max(1, gtn)
    return out


def agreement(base, cand):
    """How many replies and coordinate tokens are the same between the two runs."""
    same = struct = close = total = empty_new = 0
    worst = 0.0
    for a, b in zip(base, cand):
        ra, rb = a["response"], b["response"]
        if ra == rb:
            same += 1
            continue
        ca = [int(v) for v in re.findall(r"<(\d{1,4})>", ra)]
        cb = [int(v) for v in re.findall(r"<(\d{1,4})>", rb)]
        if not cb and not ca:
            if ra.strip().lower() == rb.strip().lower():
                same += 1
            continue
        if len(ca) == len(cb) and ca:
            for x, y in zip(ca, cb):
                d = abs(x - y) / 1000.0
                worst = max(worst, d)
                total += 1
                close += d <= 0.01
        else:
            struct += 1
        if not cb:
            empty_new += 1
    return {"replies byte-identical": same, "replies with a changed token count": struct,
            "coordinate tokens": total, "coordinate tokens within 1%": close,
            "worst coordinate change (0..1)": round(worst, 3), "new replies with no coordinate token": empty_new}


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    gtp = sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "gt.json")
    gt = json.load(open(gtp, encoding="utf-8"))
    base = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8") if l.strip()]
    cand = [json.loads(l) for l in open(sys.argv[2], encoding="utf-8") if l.strip()]
    if len(base) != len(cand):
        sys.exit(f"different row counts: {len(base)} vs {len(cand)}")
    for i, (a, b) in enumerate(zip(base, cand)):
        key = ("split", "image_id", "task", "query")
        if any(a.get(k) != b.get(k) for k in key):
            sys.exit(f"row {i} differs in {key}: {a.get('task')} vs {b.get('task')}")
    mb, mc = metrics(base, gt), metrics(cand, gt)
    print(f"{'metric':48s} {'baseline':>10s} {'candidate':>10s} {'delta':>10s}")
    for k in mb:
        if k not in mc:
            continue
        d = mc[k] - mb[k]
        print(f"{k:48s} {mb[k]:10.3f} {mc[k]:10.3f} {d:+10.3f}")
    for k, v in agreement(base, cand).items():
        print(f"{k:48s} {v}")
    tb = sum(r.get("seconds", 0) for r in base)
    tc = sum(r.get("seconds", 0) for r in cand)
    print(f"{'total seconds':48s} {tb:10.1f} {tc:10.1f} {tb / max(tc, 0.1):9.2f}x")
    for name, recs in (("baseline", base), ("candidate", cand)):
        w = sum(1 for r in recs if r.get("rejected") or r.get("warnings"))
        print(f"{name}: {w} rejected/warning replies")


if __name__ == "__main__":
    main()
