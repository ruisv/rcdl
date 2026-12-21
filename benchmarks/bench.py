#!/usr/bin/env python3
"""On-board benchmark: every registered model, timed and made to say what it found.

Two columns matter and the second is the point. `infer` is the NPU alone;
`e2e` is the whole task — preprocessing, inference and post-processing — because
that is what a caller waits for, and for several heads here the post-processing
is the larger half. The `result` column is what keeps this a smoke test rather
than a timing table: a model that got 3 ms faster and stopped finding the bus
should not look like an improvement.

    PYTHONPATH=build:python python benchmarks/bench.py            # everything staged
    PYTHONPATH=build:python python benchmarks/bench.py --only det,flow
    PYTHONPATH=build:python python benchmarks/bench.py --json benchmarks/results.json

Every model runs on RCDL's own NPU runtime (`.rnpu`) by default: an `.rknn`
name below loads the `.rnpu` beside it (RCDL_OPEN_NPU=1). `--runtime rknn`
runs the `.rknn` builds on librknnrt instead; the tasks that have only an
`.rnpu` build run on the open runtime either way.

Models come from `models/` (see scripts/fetch_models.sh) and sample images from
`data/images/`; anything missing is reported as skipped, so a partial checkout
still produces a partial table.
"""

import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO = os.path.dirname(_HERE)
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_REPO, "tests"))

import board_models as bm  # noqa: E402  (needs the path above)

import rcdl  # noqa: E402

import figures as fg  # noqa: E402  (benchmarks/ is on the path as this file's dir)

WARMUP, ITERS = 2, 9
# Warm-up lasts at least this long as well: the boards' default governors
# (schedutil for the CPU, rknpu_ondemand for the NPU) follow load, and two
# quick runs leave them at whatever clock the idle board had — a fast task
# then measured 20 ms on one run of this script and 44 ms on the next.
WARMUP_S = 1.0

# Set by main() when --figures is given; a task that can draw one appends it as a
# fifth element of its return tuple, so the picture and the number always come
# from the same run.
DRAW = False


_INFER = {}  # id(engine) -> median of its own run times over timed()'s runs, ms


def timed(fn, iters=ITERS, warmup=WARMUP, engine=None):
    """Median wall-clock ms over `iters` runs, after a warm-up of `warmup`
    runs and at least WARMUP_S seconds. With
    `engine`, npu_ms(engine) then reports the median of the runtime's own
    time over the same runs, so `infer` and `e2e` describe the same runs."""
    t_end, n = time.perf_counter() + WARMUP_S, 0
    while n < warmup or (time.perf_counter() < t_end and n < 200):
        fn()
        n += 1
    ts, runs = [], []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
        if engine is not None:
            us = engine.last_run_micros()
            if us and us > 0:
                runs.append(us / 1e3)
    if runs:
        _INFER[id(engine)] = float(np.median(runs))
    return float(np.median(ts))


def npu_ms(engine):
    """The runtime's own view of the last inference, in ms (NaN if unavailable):
    on the open runtime the model's whole run (its NPU segments and any CPU
    operators between them), on librknnrt RKNN_QUERY_PERF_RUN."""
    if id(engine) in _INFER:
        return _INFER.pop(id(engine))
    us = engine.last_run_micros()
    return us / 1e3 if us and us > 0 else float("nan")


def model_mb(path):
    """Size on disk of the build the Engine loads: the .rnpu beside an .rknn
    when the open runtime is in use."""
    if bm.open_backend(path) and not path.endswith(".rnpu"):
        path = os.path.splitext(path)[0] + ".rnpu"
    return os.path.getsize(path) / (1024 * 1024)


# --------------------------------------------------------------------------- #
# One entry per task. Each returns (infer_ms, e2e_ms, result string).          #
# --------------------------------------------------------------------------- #
def bench_detection(name, model):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        e = rcdl.Engine(path)
        det = e.detector()
        dets = rcdl.detect(det, img)
        e2e = timed(lambda: rcdl.detect(det, img), engine=e)
        infer = npu_ms(e)
        names = {}
        for d in dets:
            n = rcdl.coco_class_name(d.class_id)
            names[n] = names.get(n, 0) + 1
        summary = ", ".join(f"{v} {k}" for k, v in sorted(names.items()))
        fig = None
        if DRAW:
            fig = img.copy()
            for d in dets:
                fg.box(fig, d.x1, d.y1, d.x2, d.y2,
                       f"{rcdl.coco_class_name(d.class_id)} {d.score:.2f}",
                       fg.class_color(d.class_id))
            fg.caption(fig, f"{name}: {summary}",
                       "boxes in SOURCE pixels — the letterbox is undone by the decoder")
        return infer, e2e, model_mb(path), summary, fig
    return name, run


def bench_classification(name, model, softmax=True):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("space_shuttle_224.jpg")
        e = rcdl.Engine(path)
        cls = e.classifier(apply_softmax=softmax)
        top = rcdl.classify(cls, img)
        e2e = timed(lambda: rcdl.classify(cls, img), engine=e)
        summary = ", ".join(f"{c.class_id}:{c.score:.3f}" for c in top[:3])
        fig = None
        if DRAW:
            fig = img.copy()
            if fig.shape[0] < 320:
                import cv2
                s_ = 320 / fig.shape[0]
                fig = cv2.resize(fig, (int(fig.shape[1] * s_), 320))
            fg.bars(fig, [(f"class {c.class_id}", float(c.score), fg.class_color(c.class_id))
                          for c in top[:3]],
                    title=f"{name}: top-3 (softmax {'in the graph' if not softmax else 'on the CPU'})")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_instance_seg(name, model):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        e = rcdl.Engine(path)
        seg = e.instance_segmenter()
        inst = rcdl.segment_instances(seg, img)
        e2e = timed(lambda: rcdl.segment_instances(seg, img), engine=e)
        fig = None
        if DRAW:
            fig = img.copy()
            for m in inst:
                col = fg.class_color(m.class_id)
                arr = np.asarray(m.mask() if callable(getattr(m, "mask", None)) else m.mask)
                full = np.zeros(img.shape[:2], bool)
                y0, x0 = max(0, m.mask_y0), max(0, m.mask_x0)
                sub = arr.astype(bool)[: img.shape[0] - y0, : img.shape[1] - x0]
                full[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]] = sub
                fg.blend_mask(fig, full, col)
                fg.box(fig, m.x1, m.y1, m.x2, m.y2,
                       f"{rcdl.coco_class_name(m.class_id)} {m.score:.2f}", col)
            fg.caption(fig, f"{name}: {len(inst)} instances",
                       "per-instance masks, cropped to their own box — not a semantic map")
        return npu_ms(e), e2e, model_mb(path), f"{len(inst)} instances", fig
    return name, run


def bench_semantic_seg(name, model):
    def run():
        path = bm.require_model(model)
        # A Cityscapes-trained model deserves a street from a car: both semantic
        # models here predict the 19 Cityscapes classes, and this is the frame
        # their cross-model agreement is quoted on in docs/MODELS.md.
        img = bm.load_bgr("cityscapes.png") if os.path.isfile(bm.find_image("cityscapes.png")) \
            else bm.load_bgr("bus.jpg")
        e = rcdl.Engine(path)
        seg = e.segmenter()
        m = rcdl.segment(seg, img)
        e2e = timed(lambda: rcdl.segment(seg, img), engine=e)
        labels = np.asarray(m.labels)
        summary = (f"{labels.shape[1]}x{labels.shape[0]} map, "
                   f"{len(np.unique(labels))} classes present")
        fig = None
        if DRAW:
            import cv2
            colored = np.asarray(rcdl.seg_colorize(np.ascontiguousarray(labels, np.int32)))
            fig = cv2.addWeighted(img, 0.45, colored, 0.55, 0)
            fg.caption(fig, f"{name}: {summary}",
                       "argmax over the channel axis, projected back onto the frame")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_pose(name, model):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        e = rcdl.Engine(path)
        pose = e.pose_estimator()
        poses = rcdl.estimate_pose(pose, img)
        e2e = timed(lambda: rcdl.estimate_pose(pose, img), engine=e)
        vis = sum(1 for p in poses for k in p.keypoints if k.score > 0.5)
        fig = None
        if DRAW:
            fig = img.copy()
            _draw_poses(fig, poses)
            fg.caption(fig, f"{name}: {len(poses)} people, {vis} joints over 0.5",
                       "every confident joint has to fall inside its OWN person's box")
        return npu_ms(e), e2e, model_mb(path), f"{len(poses)} people, {vis} joints over 0.5", fig
    return name, run


def bench_obb(name, model):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("obb.jpg")
        e = rcdl.Engine(path)
        obb = e.obb_detector()
        dets = rcdl.detect_obb(obb, img)
        e2e = timed(lambda: rcdl.detect_obb(obb, img), engine=e)
        fig = None
        if DRAW:
            import cv2
            fig = img.copy()
            for d in dets:
                c = d.rrect.corners
                pts = np.int32(np.asarray(c() if callable(c) else c).reshape(4, 2))
                col = fg.class_color(d.class_id)
                cv2.polylines(fig, [pts], True, col, 2, cv2.LINE_AA)
                fg.put(fig, rcdl.dota_class_name(d.class_id),
                       (int(pts[:, 0].min()), max(14, int(pts[:, 1].min()) - 6)), 0.5, col)
            fg.caption(fig, f"{name}: {len(dets)} rotated boxes",
                       "the angle convention is per-generation — a wrong one still lands on the object")
        return npu_ms(e), e2e, model_mb(path), f"{len(dets)} rotated boxes", fig
    return name, run


def bench_depth(name, model):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        e = rcdl.Engine(path)
        dep = e.depth_estimator()
        m = rcdl.estimate_depth(dep, img)
        e2e = timed(lambda: rcdl.estimate_depth(dep, img), iters=3, engine=e)
        d = np.asarray(m.data)
        summary = f"{m.width}x{m.height} disparity [{d.min():.2f},{d.max():.2f}]"
        fig = None
        if DRAW:
            colored = np.asarray(rcdl.depth_colorize(m))
            fig = fg.side_by_side(img, colored, labels=("frame", "relative inverse depth"))
            fg.caption(fig, f"{name}: {summary}",
                       "int8 keeps the ORDER, not the values — hence the per-frame normalisation")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_ocr(name, det_model, rec_model, dict_name="ppocr_keys_v1_6625.txt",
              det_thresholds=None, logits=False):
    """One OCR generation end to end: detect, then recognise every box.

    `det_thresholds` is (bin, box, unclip) when the detector ships its own DB
    constants — PP-OCRv6 does, and they are not this library's defaults.
    `logits` marks a recogniser whose softmax was taken out of the graph (v5, v6):
    it takes raw 0..255 and the softmax runs on the CPU for the score.
    """
    def run():
        det_path = bm.require_model(det_model)
        rec_path = bm.require_model(rec_model)
        img = bm.load_bgr("ocr.jpg")
        dict_path = os.path.join(os.path.dirname(bm.IMAGES), dict_name)
        de = rcdl.Engine(det_path)
        re_ = rcdl.Engine(rec_path)
        if det_thresholds is None:
            det = de.text_detector()
        else:
            cfg = rcdl.OcrDetConfig()
            cfg.bin_thresh, cfg.box_thresh, cfg.unclip_ratio = det_thresholds
            det = de.text_detector(config=cfg)
        rcfg = rcdl.OcrRecConfig()
        rcfg.apply_softmax = logits
        rec = re_.text_recognizer(dict_path, config=rcfg,
                                  **(dict(input_scale=1.0, input_shift=0.0,
                                          model_input="rgb888") if logits else {}))
        boxes = rcdl.detect_text(det, img, "bgr888")

        def read_all():
            # The recogniser takes an upright crop, and cutting the quadrilateral
            # out is a host image operation rather than part of the decode — the
            # same four-point warp the board tests use.
            import cv2
            out = []
            for b in boxes:
                pts = np.asarray(b.pts, np.float32).reshape(4, 2)
                w = int(round(max(np.linalg.norm(pts[0] - pts[1]),
                                  np.linalg.norm(pts[3] - pts[2]))))
                h = int(round(max(np.linalg.norm(pts[0] - pts[3]),
                                  np.linalg.norm(pts[1] - pts[2]))))
                dst = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
                crop = cv2.warpPerspective(img, cv2.getPerspectiveTransform(pts, dst),
                                           (max(w, 1), max(h, 1)))
                # Taller than wide is a 90-degree line the warp step should have
                # rotated upright; handing it over as-is is a pipeline error and
                # what comes back is junk, so skip it as the board tests do.
                if crop.shape[0] < 4 or crop.shape[1] < 4 or crop.shape[0] > crop.shape[1]:
                    continue
                out.append(rcdl.recognize_text(rec, crop, "bgr888"))
            return out

        lines = read_all()
        e2e = timed(read_all, iters=2, warmup=1)
        good = [l for l in lines if l.text]
        summary = f"{len(boxes)} boxes, {len(good)} lines read"
        fig = None
        if DRAW:
            import cv2
            fig = img.copy()
            for b in boxes:
                cv2.polylines(fig, [np.int32(np.asarray(b.pts).reshape(4, 2))], True,
                              (90, 210, 120), 2, cv2.LINE_AA)
            # The text itself is CJK here, which cv2's Hershey fonts cannot draw —
            # so the figure shows WHERE the lines are and how many were read, and
            # the exact strings stay pinned in the board test where they belong.
            fg.panel(fig, [(f"{summary} — detector + CTC recogniser", (255, 255, 255)),
                           ("scores: " + ", ".join(f"{l.score:.2f}" for l in good[:8]),
                            (190, 220, 255))])
        return npu_ms(de), e2e, model_mb(det_path) + model_mb(rec_path), summary, fig
    return name, run


def bench_face(name, model):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("zidane.jpg")
        e = rcdl.Engine(path)
        fd = e.face_detector()
        faces = rcdl.detect_faces(fd, img)
        e2e = timed(lambda: rcdl.detect_faces(fd, img), engine=e)
        summary = f"{len(faces)} faces, best {max((f.score for f in faces), default=0):.3f}"
        fig = None
        if DRAW:
            import cv2
            fig = img.copy()
            for f in faces:
                fg.box(fig, f.x1, f.y1, f.x2, f.y2, f"{f.score:.3f}", (80, 220, 100))
                for (lx, ly) in np.asarray(f.landmarks, np.float32).reshape(5, 2):
                    cv2.circle(fig, (int(lx), int(ly)), 3, (60, 200, 240), -1, cv2.LINE_AA)
            fg.caption(fig, f"{name}: {summary}",
                       "five landmarks per face — feeding this model RGB instead of BGR loses one")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_reid(name, model):
    def run():
        path = bm.require_model(model)
        det = rcdl.Engine(bm.require_model("yolov8n_rk3588.rknn")).detector()
        img = bm.load_bgr("bus.jpg")
        people = [d for d in rcdl.detect(det, img)
                  if rcdl.coco_class_name(d.class_id) == "person"]
        e = rcdl.Engine(path)
        emb = e.embedder()
        vecs = [rcdl.embed(emb, img, (d.x1, d.y1, d.x2, d.y2)) for d in people]
        e2e = timed(lambda: rcdl.embed(emb, img, (people[0].x1, people[0].y1,
                                                  people[0].x2, people[0].y2)), engine=e)
        sims = [float(np.dot(a, b)) for i, a in enumerate(vecs) for b in vecs[i + 1:]]
        summary = f"{len(vecs)} crops, cross-similarity max {max(sims, default=0):.3f}"
        fig = None
        if DRAW:
            import cv2
            # The crops themselves ARE the figure: these are different people, so
            # every off-diagonal similarity has to stay low. A vector that looked
            # fine and separated nothing would be invisible in a photograph.
            strip = []
            for d in people:
                c = img[max(0, int(d.y1)):int(d.y2), max(0, int(d.x1)):int(d.x2)]
                if c.size:
                    strip.append(cv2.resize(c, (160, 320)))
            if strip:
                fig = np.hstack(strip)
                fg.panel(fig, [(f"{name}: {len(vecs)} person crops, all DIFFERENT people",
                                (255, 255, 255)),
                               ("pairwise cosine: " + ", ".join(f"{v:+.2f}" for v in sims[:8]),
                                (190, 220, 255)),
                               ("crops are SQUASHED to 128x256, not letterboxed", (150, 200, 150))])
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_features(name, model):
    def run():
        path = bm.require_model(model)
        import cv2
        e = rcdl.Engine(path, float_inputs=[0])
        ex = e.feature_extractor()
        img = cv2.resize(bm.load_bgr("bus.jpg"), (ex.input_width, ex.input_height))
        m = cv2.getRotationMatrix2D((img.shape[1] / 2, img.shape[0] / 2), 12, 0.85) \
            if hasattr(cv2, "getRotationMatrix2D") else None
        warped = cv2.warpAffine(img, m, (img.shape[1], img.shape[0]),
                                borderMode=cv2.BORDER_REFLECT) if m is not None else img
        a = rcdl.extract_features(ex, img)
        b = rcdl.extract_features(ex, warped)
        pairs, _ = rcdl.match_features(a, b)
        e2e = timed(lambda: rcdl.extract_features(ex, img), iters=3, engine=e)
        match_ms = timed(lambda: rcdl.match_features(a, b), iters=3)
        summary = (f"{len(a)}+{len(b)} features, {len(pairs)} matches "
                   f"(+{match_ms:.0f} ms to match)")
        fig = None
        if DRAW:
            fig = fg.side_by_side(img, warped, labels=("frame", "known warp: 12 deg, 0.85x"))
            off = img.shape[1] + 8
            xa, xb = np.asarray(a.xy), np.asarray(b.xy)
            # ~25 lines, not 2000: a figure showing every match is a solid block
            # of colour that says nothing about whether the matches are right.
            pr = np.asarray(pairs)
            for k, (i, j) in enumerate(pr[:: max(1, len(pr) // 25)]):
                p0 = (int(xa[i][0]), int(xa[i][1]))
                p1 = (int(xb[j][0]) + off, int(xb[j][1]))
                import cv2
                cv2.line(fig, p0, p1, fg.class_color(k * 5), 1, cv2.LINE_AA)
            fg.caption(fig, f"{name}: {len(pairs)} mutual-nearest matches",
                       "the warp is KNOWN, so every match has an exact right answer to score against")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_superres(name, model):
    def run():
        path = bm.require_model(model)
        import cv2
        img = cv2.resize(bm.load_bgr("bus.jpg"), (128, 128))
        e = rcdl.Engine(path)
        sr = e.upscaler()
        up = rcdl.upscale(sr, img)
        e2e = timed(lambda: rcdl.upscale(sr, img), iters=3, engine=e)
        summary = f"128x128 -> {up.shape[1]}x{up.shape[0]}, {sr.last_tile_count} tile(s)"
        fig = None
        if DRAW:
            # Nearest-neighbour on the left so the comparison is against the SAME
            # pixels enlarged, not against a second interpolation.
            naive = cv2.resize(img, (up.shape[1], up.shape[0]), interpolation=cv2.INTER_NEAREST)
            fig = fg.side_by_side(naive, up, labels=("input, nearest x4", "model x4"))
            fg.caption(fig, f"{name}: {summary}",
                       "PSNR cannot judge this family — it is trained to invent plausible texture")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_flow(name, model):
    def run():
        path = bm.require_model(model)
        import cv2
        e = rcdl.Engine(path)
        est = e.flow_estimator()
        big = cv2.resize(bm.load_bgr("bus.jpg"), (est.input_width + 16, est.input_height + 16))
        a = np.ascontiguousarray(big[0:est.input_height, 0:est.input_width])
        b = np.ascontiguousarray(big[0:est.input_height, 8:8 + est.input_width])
        f = rcdl.estimate_flow(est, a, b)
        e2e = timed(lambda: rcdl.estimate_flow(est, a, b), iters=3, engine=e)
        inner = f[48:-48, 48:-48]
        err = np.hypot(inner[..., 0] + 8.0, inner[..., 1])
        summary = f"{f.shape[1]}x{f.shape[0]} field, EPE {err.mean():.3f} px vs an 8 px shift"
        fig = None
        if DRAW:
            colored = np.asarray(rcdl.flow_colorize(np.ascontiguousarray(f, np.float32)))
            fig = fg.side_by_side(a, colored, labels=("frame A", "flow (hue = direction)"))
            fg.caption(fig, f"{name}: EPE {err.mean():.3f} px vs a known 8 px shift",
                       "a uniform shift is ground truth with no dataset — one colour is the answer")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_promptable(name, enc_model, dec_model):
    def run():
        enc_path = bm.require_model(enc_model)
        dec_path = bm.require_model(dec_model)
        img = bm.load_bgr("bus.jpg")
        enc = rcdl.Engine(enc_path)
        dec = rcdl.Engine(dec_path)
        sam = enc.prompt_segmenter(dec)
        flat = np.ascontiguousarray(img).reshape(-1)
        encode_ms = timed(lambda: sam.set_image(flat, img.shape[1], img.shape[0], "bgr888"),
                          iters=3, engine=enc)
        m = sam.box(36, 230, 799, 771)
        prompt_ms = timed(lambda: sam.box(36, 230, 799, 771), iters=3)
        summary = (f"box -> {100 * m.area:.1f}% of the frame @ {m.score:.3f} "
                   f"(encode {encode_ms:.0f} ms + prompt {prompt_ms:.0f} ms)")
        fig = None
        if DRAW:
            import cv2
            fig = img.copy()
            fg.blend_mask(fig, np.asarray(m.mask), (60, 200, 240), 0.5)
            cv2.rectangle(fig, (36, 230), (799, 771), (255, 255, 255), 2)
            fg.caption(fig, f"{name}: prompt box -> {100 * m.area:.1f}% of the frame",
                       "the mask fills 74% of the PROMPT — segmenting the bus, not returning the box")
        return npu_ms(enc), encode_ms + prompt_ms, model_mb(enc_path) + model_mb(dec_path), \
            summary, fig
    return name, run


def bench_wholebody(name, model):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        det = rcdl.Engine(bm.require_model("yolov8n_rk3588.rknn")).detector()
        people = [d for d in rcdl.detect(det, img)
                  if rcdl.coco_class_name(d.class_id) == "person"]
        if not people:
            raise RuntimeError("no person to pose")
        p = max(people, key=lambda d: (d.x2 - d.x1) * (d.y2 - d.y1))
        e = rcdl.Engine(path)
        wb = e.wholebody_estimator()
        box = (p.x1, p.y1, p.x2, p.y2)
        kp = rcdl.estimate_wholebody(wb, img, box)
        e2e = timed(lambda: rcdl.estimate_wholebody(wb, img, box), engine=e)
        summary = f"{int((kp[:, 2] >= 0.3).sum())}/{len(kp)} keypoints over 0.3, one person"
        fig = None
        if DRAW:
            import cv2
            x1, y1 = max(0, int(p.x1) - 20), max(0, int(p.y1) - 20)
            x2, y2 = min(img.shape[1], int(p.x2) + 20), min(img.shape[0], int(p.y2) + 20)
            fig = np.ascontiguousarray(img[y1:y2, x1:x2])
            part_color = {rcdl.BodyPart.BODY: (80, 220, 100),
                          rcdl.BodyPart.FOOT: (240, 180, 60),
                          rcdl.BodyPart.FACE: (60, 200, 240),
                          rcdl.BodyPart.LEFT_HAND: (240, 120, 200),
                          rcdl.BodyPart.RIGHT_HAND: (200, 120, 240)}
            for i, (kx, ky, ks) in enumerate(kp):
                if ks < 0.3:
                    continue
                cv2.circle(fig, (int(kx) - x1, int(ky) - y1), 2,
                           part_color.get(rcdl.body_part(i), (200, 200, 200)), -1, cv2.LINE_AA)
            fg.caption(fig, f"{name}: 133/133 keypoints, one person",
                       "body / feet / face / hands, by region")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_face_recognition(name, model, note="box-cropping instead of this scores 0.493 against the same face"):
    """Identity embedding. `infer` is the NPU alone; the gap to `e2e` is the
    five-point warp, which is CPU because a similarity transform is not
    something the hardware letterbox can express. The result column reports the
    separation actually achieved, since a broken alignment still returns
    well-formed unit vectors."""
    def run():
        path = bm.require_model(model)
        det = rcdl.Engine(bm.require_model("retinaface_rk3588.rknn")).face_detector()
        e = rcdl.Engine(path)
        rec = e.face_recognizer()
        vecs, one = [], None
        for img_name in ("zidane.jpg", "bus.jpg"):
            img = bm.load_bgr(img_name)
            for f in rcdl.detect_faces(det, img):
                lm = np.array(f.landmarks, np.float32).reshape(5, 2)
                vecs.append(rcdl.embed_face(rec, img, lm))
                if one is None:
                    one = (img, lm)
        if not vecs:
            raise RuntimeError("no faces to embed")
        e2e = timed(lambda: rcdl.embed_face(rec, one[0], one[1]), engine=e)
        m = np.stack(vecs) @ np.stack(vecs).T
        off = max(float(m[i, j]) for i in range(len(vecs)) for j in range(i + 1, len(vecs)))
        summary = f"{len(vecs)} faces, worst cross-identity similarity {off:.3f}"
        fig = None
        if DRAW:
            import cv2
            # The ALIGNED crops are the figure: the canonical pose is the whole
            # contract, and a photograph of a face cannot show whether it held.
            crops = []
            for img_name in ("zidane.jpg", "bus.jpg"):
                im = bm.load_bgr(img_name)
                for f in rcdl.detect_faces(det, im):
                    lm = np.array(f.landmarks, np.float32).reshape(5, 2)
                    mat = np.asarray(rcdl.face_align_transform(lm.reshape(-1), 112, 112), np.float32)
                    crops.append(cv2.warpAffine(im, mat, (112, 112)))
            if crops:
                fig = np.hstack([cv2.resize(c, (224, 224)) for c in crops])
                fig = fg.panel_below(fig, [(f"{name}: {len(crops)} faces on the five-point template",
                                (255, 255, 255)),
                               (f"worst cross-identity cosine {off:+.3f} — all different people",
                                (190, 220, 255)),
                               (note, (150, 200, 150))])
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_open_vocab(name, model):
    """Open-vocabulary detection. The `result` column names what the PROMPTS
    found, which is the only thing that distinguishes this from any other
    detector — the head, the decode and the timing are identical."""
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        e = rcdl.Engine(path)
        labels = e.label_map()
        det = e.detector(num_classes=len(labels))
        dets = rcdl.detect(det, img)
        e2e = timed(lambda: rcdl.detect(det, img), engine=e)
        names = {}
        for d in dets:
            n = labels.name(d.class_id)
            names[n] = names.get(n, 0) + 1
        summary = f"{len(labels)} prompts -> " + (
            ", ".join(f"{v} {k}" for k, v in sorted(names.items())) or "nothing")
        fig = None
        if DRAW:
            fig = img.copy()
            for d in dets:
                fg.box(fig, d.x1, d.y1, d.x2, d.y2,
                       f"{labels.name(d.class_id)} {d.score:.2f}", fg.class_color(d.class_id))
            vocab = ", ".join(list(labels.names)[:6]) + ("..." if len(labels) > 6 else "")
            fg.panel(fig, [(f"{name}: vocabulary chosen at CONVERSION time", (255, 255, 255)),
                           (f"prompts: {vocab}", (190, 220, 255)),
                           (summary, (150, 220, 150))])
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_open_vocab_seg(name, model):
    """Open-vocabulary instance segmentation — the same checkpoint as the
    detector with the mask branch exported, read by the ordinary segmenter."""
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        e = rcdl.Engine(path)
        labels = e.label_map()
        seg = e.instance_segmenter(num_classes=len(labels))
        inst = rcdl.segment_instances(seg, img)
        e2e = timed(lambda: rcdl.segment_instances(seg, img), engine=e)
        names = {}
        for m in inst:
            n = labels.name(m.class_id)
            names[n] = names.get(n, 0) + 1
        fig = None
        if DRAW:
            fig = img.copy()
            for m in inst:
                col = fg.class_color(m.class_id)
                arr = np.asarray(m.mask() if callable(getattr(m, "mask", None)) else m.mask)
                full = np.zeros(img.shape[:2], bool)
                y0, x0 = max(0, m.mask_y0), max(0, m.mask_x0)
                sub = arr.astype(bool)[: img.shape[0] - y0, : img.shape[1] - x0]
                full[y0:y0 + sub.shape[0], x0:x0 + sub.shape[1]] = sub
                fg.blend_mask(fig, full, col)
                fg.box(fig, m.x1, m.y1, m.x2, m.y2, f"{labels.name(m.class_id)} {m.score:.2f}", col)
            fg.caption(fig, f"{name}: {len(inst)} instances from {len(labels)} prompts",
                       "the mask branch of the same YOLOE — 13 outputs, the v8-seg layout")
        return npu_ms(e), e2e, model_mb(path), \
            f"{len(labels)} prompts -> " + ", ".join(f"{v} {k}" for k, v in sorted(names.items())), \
            fig
    return name, run


def bench_panoptic_drive(name, model):
    """Three heads off one inference, so `infer` is that single NPU pass and
    `e2e` covers the anchor decode plus BOTH masks. The result column reports
    all three, because a build that keeps the boxes and loses the lane mask
    would otherwise look unchanged."""
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("cityscapes.png")
        e = rcdl.Engine(path)
        cfg = rcdl.AnchorDetectConfig()
        cfg.num_classes, cfg.conf_thresh = 1, 0.35
        det = e.anchor_detector(cfg, 0)
        drive = e.segmenter(num_classes=2, output_index=3)
        lane = e.segmenter(num_classes=2, output_index=4)

        def once():
            m = rcdl.segment(drive, img)
            return det.postprocess(drive.letterbox), m, lane.postprocess(drive.letterbox)

        dets, drivable, lanes = once()
        e2e = timed(lambda: once(), engine=e)
        da = np.asarray(drivable.labels).astype(bool).mean() * 100
        ll = np.asarray(lanes.labels).astype(bool).mean() * 100
        summary = f"{len(dets)} vehicles, drivable {da:.1f}%, lane {ll:.1f}% of the frame"
        fig = None
        if DRAW:
            fig = img.copy()
            fg.blend_mask(fig, np.asarray(drivable.labels), (60, 200, 90), 0.40)
            fg.blend_mask(fig, np.asarray(lanes.labels), (60, 90, 240), 0.75)
            for d in dets:
                fg.box(fig, d.x1, d.y1, d.x2, d.y2, None, (255, 220, 60), 2)
            fg.caption(fig, f"{name}: {summary}",
                       "ONE inference, three decoders — vehicles, drivable area, lane lines")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


# --------------------------------------------------------------------------- #
# Helpers for the tasks below.                                                 #
# --------------------------------------------------------------------------- #
def _count(names):
    """'1 bus, 4 person' from a sequence of class names."""
    c = {}
    for n in names:
        c[n] = c.get(n, 0) + 1
    return ", ".join(f"{v} {k}" for k, v in sorted(c.items())) or "nothing"


def _lines(path):
    with open(path, encoding="utf-8") as f:
        return [l.strip() for l in f if l.strip()]


def _wav(name):
    """A 16 kHz mono PCM16 clip from data/audio as float32 in [-1, 1]."""
    import wave
    with wave.open(os.path.join(_REPO, "data", "audio", name)) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2), name
        return np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768.0


def _resample(x, sr_in, sr_out):
    """Band-limited resampling of a whole clip through the FFT (the speech
    models here take 16 kHz; Kokoro speaks at 24 kHz)."""
    x = np.asarray(x, np.float64)
    n_out = int(round(len(x) * sr_out / sr_in))
    spec = np.fft.rfft(x)[: n_out // 2 + 1]
    return (np.fft.irfft(spec, n_out) * (n_out / len(x))).astype(np.float32)


_SPOKEN = {"mr": "mister", "mrs": "missus", "dr": "doctor"}


def _words(text):
    """Lower-case words without punctuation, abbreviations read out (the usual
    normalisation before a word error rate)."""
    words = "".join(ch.lower() if ch.isalnum() or ch == "'" else " " for ch in text).split()
    return [_SPOKEN.get(w, w) for w in words]


def _edits(a, b):
    """Levenshtein distance between two sequences (words or characters)."""
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        p, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (a[i - 1] != b[j - 1]))
    return d[len(b)]


def _full_mask(m, h, w):
    """An instance's box-local mask placed in a frame-sized boolean array."""
    full = np.zeros((h, w), bool)
    arr = np.asarray(m.mask() if callable(getattr(m, "mask", None)) else m.mask).astype(bool)
    y0, x0 = m.mask_y0, m.mask_x0
    ys, xs = max(0, -y0), max(0, -x0)
    sub = arr[ys:, xs:][: h - max(0, y0), : w - max(0, x0)]
    full[max(0, y0):max(0, y0) + sub.shape[0], max(0, x0):max(0, x0) + sub.shape[1]] = sub
    return full


def _draw_poses(fig, poses):
    """COCO-17 skeletons and their boxes; returns the joints over 0.5."""
    import cv2
    vis = 0
    for i, p in enumerate(poses):
        col = fg.class_color(i * 3)
        kp = p.keypoints
        for a, b in rcdl.coco_skeleton():
            if a < len(kp) and b < len(kp) and kp[a].score > 0.5 and kp[b].score > 0.5:
                cv2.line(fig, (int(kp[a].x), int(kp[a].y)), (int(kp[b].x), int(kp[b].y)),
                         col, 2, cv2.LINE_AA)
        for k in kp:
            if k.score > 0.5:
                vis += 1
                cv2.circle(fig, (int(k.x), int(k.y)), 3, (255, 255, 255), -1, cv2.LINE_AA)
        fg.box(fig, p.box.x1, p.box.y1, p.box.x2, p.box.y2, None, col)
    return vis


def _people(img):
    det = rcdl.Engine(bm.require_model("yolov8n_rk3588.rknn")).detector()
    return [d for d in rcdl.detect(det, img) if rcdl.coco_class_name(d.class_id) == "person"]


# --------------------------------------------------------------------------- #
# Tasks whose builds exist for the open NPU stack only (.rnpu).               #
# --------------------------------------------------------------------------- #
def bench_detr(name, model, image="bus.jpg", labels=None, coco_ids=True, note=""):
    """A DETR-family detector: a fixed set of queries, no NMS. `labels` names
    a label file in data/ for a head that is not COCO's (document layout)."""
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr(image)
        e = rcdl.Engine(path)
        if labels:
            names = _lines(os.path.join(_REPO, "data", labels))
            det = e.detr_detector(coco_category_ids=False)
            name_of = lambda c: names[c] if 0 <= c < len(names) else str(c)  # noqa: E731
        else:
            det = e.detr_detector(coco_category_ids=coco_ids)
            name_of = rcdl.coco_class_name
        dets = rcdl.detect_detr(det, img)
        e2e = timed(lambda: rcdl.detect_detr(det, img), engine=e)
        summary = _count(name_of(d.class_id) for d in dets)
        fig = None
        if DRAW:
            fig = img.copy()
            for d in dets:
                fg.box(fig, d.x1, d.y1, d.x2, d.y2, f"{name_of(d.class_id)} {d.score:.2f}",
                       fg.class_color(d.class_id))
            fig = (fg.caption_below if labels else fg.caption)(fig, f"{name}: {summary}", note)
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_box_score(name, model, image, labels, note=""):
    """Boxes and class scores out of the graph, per-class NMS on the CPU."""
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr(image)
        names = _lines(os.path.join(_REPO, "data", labels))
        e = rcdl.Engine(path)
        det = e.box_score_detector()
        dets = rcdl.detect_boxes(det, img)
        e2e = timed(lambda: rcdl.detect_boxes(det, img), engine=e)
        name_of = lambda c: names[c] if 0 <= c < len(names) else str(c)  # noqa: E731
        summary = _count(name_of(d.class_id) for d in dets)
        fig = None
        if DRAW:
            fig = img.copy()
            for d in dets:
                fg.box(fig, d.x1, d.y1, d.x2, d.y2, f"{name_of(d.class_id)} {d.score:.2f}",
                       fg.class_color(d.class_id))
            fig = fg.caption_below(fig, f"{name}: {summary}", note)
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_detr_seg(name, model):
    def run():
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        h, w = img.shape[:2]
        e = rcdl.Engine(path)
        seg = e.detr_segmenter()
        inst = rcdl.segment_instances(seg, img)
        e2e = timed(lambda: rcdl.segment_instances(seg, img), engine=e)
        summary = f"{len(inst)} instances: " + _count(rcdl.coco_class_name(m.class_id) for m in inst)
        fig = None
        if DRAW:
            fig = img.copy()
            for m in inst:
                col = fg.class_color(m.class_id)
                fg.blend_mask(fig, _full_mask(m, h, w), col)
                fg.box(fig, m.x1, m.y1, m.x2, m.y2, f"{rcdl.coco_class_name(m.class_id)} {m.score:.2f}",
                       col)
            fg.caption(fig, f"{name}: {summary}",
                       "a mask per query, no NMS — the masks are the model's, not a box fill")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_doc_orientation(name, model):
    """The page turned four ways; the class is the clockwise turn / 90."""
    def run():
        import cv2
        path = bm.require_model(model)
        page = bm.load_bgr("doc_page.jpg")
        e = rcdl.Engine(path)
        cls = e.classifier(apply_softmax=False, top_k=4)
        turns = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
        pages = [page if r is None else np.ascontiguousarray(cv2.rotate(page, r)) for r in turns]
        res = [rcdl.classify(cls, p) for p in pages]
        e2e = timed(lambda: rcdl.classify(cls, pages[1]), engine=e)
        right = sum(1 for k, r in enumerate(res) if r[0].class_id == k)
        summary = (f"{right}/4 turns read right, top scores "
                   + ", ".join(f"{r[0].score:.2f}" for r in res))
        fig = None
        if DRAW:
            side, head = 440, 44
            tiles = []
            for k, (p, r) in enumerate(zip(pages, res)):
                t = np.full((side + head, side, 3), 24, np.uint8)
                sc = min((side - 16) / p.shape[1], (side - 16) / p.shape[0])
                q = cv2.resize(p, (int(p.shape[1] * sc), int(p.shape[0] * sc)), interpolation=cv2.INTER_AREA)
                y0, x0 = head + (side - q.shape[0]) // 2, (side - q.shape[1]) // 2
                t[y0:y0 + q.shape[0], x0:x0 + q.shape[1]] = q
                ok = r[0].class_id == k
                fg.put(t, f"turned {90 * k}: reads {90 * r[0].class_id} @ {r[0].score:.2f}", (12, 30), 0.7,
                       (150, 230, 150) if ok else (90, 90, 255), 2)
                tiles.append(t)
            gap = np.full((side + head, 8, 3), 24, np.uint8)
            rows = [np.hstack([tiles[0], gap, tiles[1]]), np.hstack([tiles[2], gap, tiles[3]])]
            fig = fg.stack(rows)
            fig = fg.caption_below(fig, f"{name}: {right}/4 turns read right",
                                   "one page turned 0 / 90 / 180 / 270 degrees clockwise; class = turn / 90")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_rtmo(name, dense, dcc):
    """One-stage multi-person pose: every person from one pass, then the
    keypoint head per batch of people (the second build)."""
    def run():
        dp, cp = bm.require_model(dense), bm.require_model(dcc)
        img = bm.load_bgr("bus.jpg")
        ed, ec = rcdl.Engine(dp), rcdl.Engine(cp)
        est = rcdl.RtmoPoseEstimator(ed, ec)
        poses = rcdl.estimate_pose(est, img)
        e2e = timed(lambda: rcdl.estimate_pose(est, img), engine=ed)
        vis = sum(1 for p in poses for k in p.keypoints if k.score > 0.5)
        summary = f"{len(poses)} people, {vis} joints over 0.5"
        fig = None
        if DRAW:
            fig = img.copy()
            _draw_poses(fig, poses)
            fg.caption(fig, f"{name}: {summary}",
                       "one stage: no person detector in front, unlike the top-down heads")
        return npu_ms(ed), e2e, model_mb(dp) + model_mb(cp), summary, fig
    return name, run


def bench_zero_shot(name, model, text, labels):
    """Image-text embeddings: each image against a table of COCO-80 prompt
    embeddings made offline by the text tower; the best prompt names it."""
    def run():
        import cv2
        path = bm.require_model(model)
        table = np.load(bm.require_model(text))
        names = _lines(bm.require_model(labels))
        e = rcdl.Engine(path)
        emb = e.embedder()
        shots = ("bus.jpg", "bird.jpg", "space_shuttle_224.jpg")
        imgs = [bm.load_bgr(s) for s in shots]
        tops = []
        for img in imgs:
            s = table @ np.asarray(rcdl.embed(emb, img), np.float32).ravel()
            o = np.argsort(-s)[:3]
            tops.append([(names[i], float(s[i])) for i in o])
        e2e = timed(lambda: rcdl.embed(emb, imgs[0]), engine=e)
        summary = ", ".join(f"{s.split('.')[0].replace('_224', '')} -> {t[0][0]}" for s, t in zip(shots, tops))
        fig = None
        if DRAW:
            tiles = []
            for img, t in zip(imgs, tops):
                tile = cv2.resize(img, (int(round(img.shape[1] * 400 / img.shape[0])), 400))
                if tile.shape[1] < 400:
                    tile = cv2.resize(tile, (400, 400))
                fg.bars(tile, [(n, v, fg.class_color(names.index(n))) for n, v in t])
                tiles.append(tile)
            fig = fg.hstack(tiles, 400)
            fig = fg.caption_below(fig, f"{name}: {summary}",
                       f"cosine to {len(names)} text prompts embedded offline — no detector, no training")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_liveness(name, model_a, model_b):
    def run():
        pa, pb = bm.require_model(model_a), bm.require_model(model_b)
        img = bm.load_bgr("zidane.jpg")
        faces = rcdl.detect_faces(rcdl.Engine(bm.require_model("retinaface_rk3588.rknn")).face_detector(), img)
        if not faces:
            raise RuntimeError("no face to judge")
        ea, eb = rcdl.Engine(pa), rcdl.Engine(pb)
        lv = rcdl.FaceLiveness(ea, eb)
        boxes = [(f.x1, f.y1, f.x2, f.y2) for f in faces]
        scores = [rcdl.liveness_score(lv, img, b) for b in boxes]
        e2e = timed(lambda: rcdl.liveness_score(lv, img, boxes[0]), engine=ea)
        summary = f"{len(faces)} faces, live scores " + ", ".join(f"{s:.2f}" for s in scores)
        # data/face holds the float models' probabilities on two fixed boxes:
        # the same boxes here say whether the builds or the crops moved a score.
        ref_path = os.path.join(_REPO, "data", "face", "minifasnet_ref.npz")
        ref_note = ""
        if os.path.isfile(ref_path):
            z = np.load(ref_path)
            ours = [rcdl.liveness_score(lv, img, b) for b in z["boxes"]]
            flt = (z["probs_a"][:, 1] + z["probs_b"][:, 1]) / 2
            ref_note = ("on the reference boxes: " + ", ".join(f"{a:.2f}" for a in ours)
                        + "; the float models: " + ", ".join(f"{b:.2f}" for b in flt))
            summary += f" ({ref_note})"
        fig = None
        if DRAW:
            import cv2
            fig = img.copy()
            h, w = img.shape[:2]
            for b, s in zip(boxes, scores):
                x0, y0, x1, y1 = rcdl.liveness_crop_box(w, h, *b, 2.7)
                cv2.rectangle(fig, (int(x0), int(y0)), (int(x1), int(y1)), (200, 200, 200), 1)
                fg.box(fig, *b, None, (80, 220, 240))
                fg.put(fig, f"live {s:.2f}", (int(b[0]), max(24, int(b[1]) - 10)), 0.9, (80, 220, 240), 2)
            fig = fg.panel_below(fig, [(f"{name}: P(live) of each RetinaFace box, mean of MiniFASNet V2 + V1SE",
                                        (255, 255, 255)),
                                       ("crops 2.7x (thin box) and 4x the face; " + ref_note,
                                        (190, 220, 255))])
        return npu_ms(ea), e2e, model_mb(pa) + model_mb(pb), summary, fig
    return name, run


def bench_metric_depth(name, model):
    def run():
        import cv2
        path = bm.require_model(model)
        img = bm.load_bgr("bus.jpg")
        e = rcdl.Engine(path)
        est = e.depth_estimator(normalize=False)
        m = rcdl.estimate_depth(est, img)
        e2e = timed(lambda: rcdl.estimate_depth(est, img), iters=3, engine=e)
        d = np.asarray(m.data, np.float32).reshape(m.height, m.width)
        det = rcdl.Engine(bm.require_model("yolov8n_rk3588.rknn")).detector()
        objs = []
        for o in rcdl.detect(det, img):
            x1, y1, x2, y2 = (int(v) for v in (o.x1, o.y1, o.x2, o.y2))
            cx, cy, qw, qh = (x1 + x2) // 2, (y1 + y2) // 2, max(1, (x2 - x1) // 4), max(1, (y2 - y1) // 4)
            objs.append((o, float(np.median(d[cy - qh:cy + qh, cx - qw:cx + qw]))))
        near = {}
        for o, z in objs:
            n = rcdl.coco_class_name(o.class_id)
            near[n] = min(near.get(n, 1e9), z)
        summary = (f"{m.width}x{m.height} metres [{d.min():.1f}, {d.max():.1f}]; nearest "
                   + ", ".join(f"{k} {v:.1f} m" for k, v in sorted(near.items())))
        # The float model's output on the same 518 x 518 input (data/depth):
        # whatever the scale says about the scene, it should be the model's.
        ref_path = os.path.join(_REPO, "data", "depth", "da2_metric_outdoor_ref.npz")
        ref_note = ""
        if os.path.isfile(ref_path) and "outdoor" in model:
            x = cv2.cvtColor(cv2.resize(img, (518, 518), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            raw = np.asarray(e.infer(x[None])[0], np.float32).reshape(518, 518)[::7, ::7]
            ref = np.load(ref_path)["depth_7"]
            ref_note = f"median difference from the float model {100 * np.median(np.abs(raw - ref) / ref):.2f}%"
            summary += f"; {ref_note}"
        fig = None
        if DRAW:
            left = img.copy()
            for o, z in objs:
                fg.box(left, o.x1, o.y1, o.x2, o.y2, None, fg.class_color(o.class_id), 3)
                fg.put(left, f"{z:.1f} m", (int(o.x1) + 6, int(o.y1) + 34), 1.1, fg.class_color(o.class_id), 2)
            inv = 1.0 / np.maximum(d, 0.1)
            inv = np.uint8(255 * (inv - inv.min()) / max(1e-6, float(inv.max() - inv.min())))
            right = cv2.applyColorMap(inv, cv2.COLORMAP_INFERNO)
            fig = fg.side_by_side(left, right, labels=("median metres in each box", "metres (near = bright)"))
            fig = fg.caption_below(fig, f"{name}: depth in METRES, not relative (outdoor model)",
                                   "each label: the median over the box's central half; " + ref_note)
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_stereo(name, model):
    def run():
        import cv2
        path = bm.require_model(model)
        data = os.path.join(_REPO, "data", "stereo")
        left = cv2.imread(os.path.join(data, "stereo_left.jpg"))
        right = cv2.imread(os.path.join(data, "stereo_right.jpg"))
        if left is None or right is None:
            raise RuntimeError("stereo pair missing from data/stereo")
        e = rcdl.Engine(path)
        sm = e.stereo_matcher()
        m = rcdl.match_stereo(sm, left, right)
        e2e = timed(lambda: rcdl.match_stereo(sm, left, right), iters=3, engine=e)
        d = np.asarray(m.data, np.float32).reshape(m.height, m.width)
        lo, hi = np.percentile(d, 1), np.percentile(d, 99)
        summary = f"{m.width}x{m.height} disparity, 1-99% range {lo:.1f}-{hi:.1f} px"
        fig = None
        if DRAW:
            n = np.uint8(255 * np.clip((d - lo) / max(1e-6, hi - lo), 0, 1))
            col = cv2.applyColorMap(n, cv2.COLORMAP_INFERNO)
            fig = fg.stack([fg.side_by_side(left, right, labels=("left", "right")),
                            fg.side_by_side(left, col, labels=("left", "disparity (near = bright)"))])
            fg.caption(fig, f"{name}: {summary}",
                       "a rectified pair in, the left image's disparity out — metres = focal x baseline / it")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_video_tracking(name, files):
    """EdgeTAM: a box on the first frame (the detector's, around one person),
    then a mask per frame from its memory alone. The frames are bus.jpg under a
    slow zoom and pan, so where the person must be in every frame is KNOWN: the
    first mask carried by the same warp. The result reports the mask's IoU with
    that. (A click works too, but on a coat it means the coat.)"""
    def run():
        import cv2
        paths = [bm.require_model(f) for f in files]
        img = bm.load_bgr("bus.jpg")
        H, W = img.shape[:2]
        people = _people(img)
        if not people:
            raise RuntimeError("no person to track")
        p = min(people, key=lambda d: abs((d.x1 + d.x2) / 2 - W / 2))  # the one nearest the middle
        box = (p.x1, p.y1, p.x2, p.y2)

        def warp(i):  # 2% zoom on the centre and 6 px left per frame
            m = cv2.getRotationMatrix2D((W / 2, H / 2), 0, 1.0 + 0.02 * i)
            m[0, 2] -= 6 * i
            return m

        n = 11
        frames = [cv2.warpAffine(img, warp(i), (W, H), flags=cv2.INTER_LINEAR,
                                 borderMode=cv2.BORDER_REFLECT) for i in range(n)]
        t = rcdl.VideoObjectTracker.from_files(*paths)
        masks = [np.asarray(t.start(frames[0], box=box).data, np.uint8)]
        ms = []
        for f in frames[1:]:
            t0 = time.perf_counter()
            masks.append(np.asarray(t.track(f).data, np.uint8))
            ms.append((time.perf_counter() - t0) * 1e3)
        ious = []
        for i in range(1, n):
            want = cv2.warpAffine(masks[0], warp(i), (W, H), flags=cv2.INTER_NEAREST) > 0
            got = masks[i] > 0
            ious.append((want & got).sum() / max(1, (want | got).sum()))
        summary = (f"box on frame 0, {n - 1} frames from memory: IoU with the known motion "
                   f"min {min(ious):.3f}, mean {np.mean(ious):.3f}")
        fig = None
        if DRAW:
            tiles = []
            for i in (0, n // 2, n - 1):
                tile = frames[i].copy()
                fg.blend_mask(tile, masks[i] > 0, (60, 200, 240), 0.55)
                if i == 0:
                    fg.box(tile, *box, None, (255, 255, 255), 3)
                fg.put(tile, f"frame {i}" + (": the prompt box" if i == 0 else f": IoU {ious[i - 1]:.3f}"),
                       (14, 44), 1.3, (255, 255, 255), 3)
                tiles.append(tile)
            fig = fg.hstack(tiles, 560)
            fig = fg.caption_below(fig, f"{name}: one box, then {n - 1} frames from memory, "
                                        f"IoU min {min(ious):.3f}",
                                   "frames: the photo under a known zoom + pan, so the right mask is known")
        return float("nan"), float(np.median(ms)), sum(model_mb(q) for q in paths), summary, fig
    return name, run


# --------------------------------------------------------------------------- #
# Speech and sound. `e2e` is one call on the clip; the result is checked      #
# against a reference text or a known answer, and the figure is the clip's    #
# spectrogram with what came out of it.                                        #
# --------------------------------------------------------------------------- #
_LIBRI = "librispeech_1272-128104-0000.wav"
# LibriSpeech's own transcript of that clip (data/README.md).
_LIBRI_TEXT = "mister quilter is the apostle of the middle classes and we are glad to welcome his gospel"


def _zh_reference(name):
    for line in _lines(os.path.join(_REPO, "data", "audio", "transcripts.tsv")):
        clip, text = line.split("\t")
        if clip == name:
            return text
    raise KeyError(name)


def _speech_figure(pcm, sr, lines):
    fig = fg.spectrogram(pcm, sr, 900, 300)
    pad = np.full((26 * len(lines) + 20, fig.shape[1], 3), 16, np.uint8)
    fig = np.vstack([fig, pad])
    return fg.panel(fig, lines, alpha=1.0, bold_first=True)


def _wrap(text, n=88):
    out, cur = [], ""
    for w in text.split():
        if cur and len(cur) + 1 + len(w) > n:
            out.append(cur)
            cur = w
        else:
            cur = f"{cur} {w}".strip()
    return out + ([cur] if cur else [])


def bench_sensevoice(name, model, tokens, cmvn):
    def run():
        asr = rcdl.SenseVoiceAsr.from_files(bm.require_model(model), bm.require_model(tokens),
                                            bm.require_model(cmvn))
        en, zh = _wav(_LIBRI), _wav("aishell1_test_1.wav")
        r_en, r_zh = asr.transcribe(en), asr.transcribe(zh)
        e2e = timed(lambda: asr.transcribe(en), iters=3, warmup=1)
        wer = _edits(_words(r_en.text), _LIBRI_TEXT.split())
        ref_zh = _zh_reference("aishell1_test_1.wav")
        cer = _edits([c for c in r_zh.text if c.isalnum()], list(ref_zh))
        summary = (f"en [{r_en.language} {r_en.emotion} {r_en.event}] {wer}/{len(_LIBRI_TEXT.split())} "
                   f"words wrong; zh [{r_zh.language}] {cer}/{len(ref_zh)} characters wrong: {r_zh.text}")
        fig = None
        if DRAW:
            lines = [(f"{name}: {len(en) / 16000:.1f} s of English in {e2e:.0f} ms, "
                      f"{wer} of {len(_LIBRI_TEXT.split())} words wrong", (255, 255, 255)),
                     (f"tags: language {r_en.language}, emotion {r_en.emotion}, event {r_en.event}",
                      (190, 220, 255))]
            lines += [(l, (150, 220, 150)) for l in _wrap(r_en.text)]
            lines.append((f"(and the Mandarin clip: {cer} of {len(ref_zh)} characters wrong)",
                          (190, 190, 190)))
            fig = _speech_figure(en, 16000, lines)
        return float("nan"), e2e, model_mb(bm.require_model(model)), summary, fig
    return name, run


def bench_moonshine(name, enc, dec, tokens):
    def run():
        pe, pd = bm.require_model(enc), bm.require_model(dec)
        asr = rcdl.MoonshineAsr.from_files(pe, pd, bm.require_model(tokens))
        en = _wav(_LIBRI)
        text = asr.transcribe(en)
        e2e = timed(lambda: asr.transcribe(en), iters=3, warmup=1)
        wer = _edits(_words(text), _LIBRI_TEXT.split())
        summary = f"{wer}/{len(_LIBRI_TEXT.split())} words wrong: {text}"
        fig = None
        if DRAW:
            lines = [(f"{name}: {len(en) / 16000:.1f} s of English in {e2e:.0f} ms, "
                      f"{wer} of {len(_LIBRI_TEXT.split())} words wrong", (255, 255, 255))]
            lines += [(l, (150, 220, 150)) for l in _wrap(text)]
            lines.append(("scored against LibriSpeech's own transcript", (190, 190, 190)))
            fig = _speech_figure(en, 16000, lines)
        return float("nan"), e2e, model_mb(pe) + model_mb(pd), summary, fig
    return name, run


_KOKORO = dict(text="kokoro_text_l128_fp16.rnpu",
               f0n=("kokoro_f0n_t256_fp16.rnpu", "kokoro_f0n_t512_fp16.rnpu"),
               dec=("kokoro_dec_t256_fp16.rnpu", "kokoro_dec_t512_fp16.rnpu"),
               source="kokoro_source.npy", tokens="kokoro_tokens.json",
               lexicon="kokoro_lexicon_zh.txt", lexicon_en="kokoro_lexicon_en.txt")


def _kokoro(voice):
    k = {key: (tuple(bm.require_model(v) for v in val) if isinstance(val, tuple) else bm.require_model(val))
         for key, val in _KOKORO.items()}
    return rcdl.KokoroTts.from_files(k["text"], list(k["f0n"]), list(k["dec"]), k["source"], k["tokens"],
                                     k["lexicon"], bm.require_model(voice), k["lexicon_en"]), k


def bench_kokoro(name):
    """Speech synthesis, judged by ear on the board: the English output goes
    through Moonshine and the Mandarin through SenseVoice, and the result
    reports how much of the text came back."""
    sentence_en = "The weather is lovely today. Let's meet by the library this afternoon."
    sentence_zh = "今天天气很好，我们去公园散步吧。"

    def run():
        tts, k = _kokoro("kokoro_voice_af_maple.npy")
        r = tts.synthesize(sentence_en)
        pcm = np.asarray(r.pcm, np.float32)
        secs = len(pcm) / r.sample_rate
        e2e = timed(lambda: tts.synthesize(sentence_en), iters=3, warmup=1)
        heard, wer = "", None
        mo = [bm.find_model(f) for f in ("moonshine_s_enc_10s_fp16.rnpu", "moonshine_s_step_l128_fp16.rnpu",
                                         "moonshine_s_tokens.json")]
        if all(mo):
            heard = rcdl.MoonshineAsr.from_files(*mo).transcribe(_resample(pcm, r.sample_rate, 16000))
            wer = _edits(_words(heard), _words(sentence_en))
        zh_note = ""
        sv = [bm.find_model(f) for f in ("sensevoice_small_166_fp16.rnpu", "sensevoice_tokens.txt",
                                         "sensevoice_am.mvn")]
        if all(sv):
            tts.set_voice(bm.require_model("kokoro_voice_zf_001.npy"))
            z = np.asarray(tts.synthesize(sentence_zh).pcm, np.float32)
            got = rcdl.SenseVoiceAsr.from_files(*sv).transcribe(_resample(z, 24000, 16000), language="zh").text
            ref = [c for c in sentence_zh if c.isalnum()]
            zh_note = f"; zh: SenseVoice hears {got} ({_edits([c for c in got if c.isalnum()], ref)}/{len(ref)} wrong)"
        summary = (f"{secs:.1f} s of speech in {e2e:.0f} ms (real-time factor {e2e / 1000 / secs:.2f})"
                   + (f"; Moonshine hears {wer}/{len(_words(sentence_en))} words wrong" if wer is not None else "")
                   + zh_note)
        fig = None
        if DRAW:
            lines = [(f"{name}: {secs:.1f} s of 24 kHz speech in {e2e:.0f} ms, "
                      f"real-time factor {e2e / 1000 / secs:.2f}", (255, 255, 255)),
                     (f"said:  {sentence_en}", (190, 220, 255))]
            if wer is not None:
                lines.append((f"heard: {heard}  (Moonshine on the board, {wer} words wrong)", (150, 220, 150)))
            fig = _speech_figure(pcm, r.sample_rate, lines)
        mb = model_mb(k["text"]) + sum(model_mb(p) for p in k["f0n"] + k["dec"])
        return float("nan"), e2e, mb, summary, fig
    return name, run


def bench_speaker(name, model):
    """Voice embeddings: two synthetic voices (Kokoro's zf_001 and zm_010),
    two sentences each, and two recorded clips. The same voice has to agree
    with itself across sentences and not with the others."""
    sentences = ("今天天气很好，我们去公园散步吧。", "请把这份文件发给我，谢谢。")

    def run():
        path = bm.require_model(model)
        e = rcdl.Engine(path)
        spk = rcdl.SpeakerEmbedder(e)
        tts, _ = _kokoro("kokoro_voice_zf_001.npy")
        clips, labels = [], []
        for voice, tag in (("kokoro_voice_zf_001.npy", "zf"), ("kokoro_voice_zm_010.npy", "zm")):
            tts.set_voice(bm.require_model(voice))
            for i, s in enumerate(sentences):
                clips.append(_resample(np.asarray(tts.synthesize(s).pcm, np.float32), 24000, 16000))
                labels.append(f"{tag} s{i + 1}")
        for k in (1, 3):
            clips.append(_wav(f"aishell1_test_{k}.wav"))
            labels.append(f"clip {k}")
        vecs = np.stack([spk.embed(c) for c in clips])
        e2e = timed(lambda: spk.embed(clips[-1]), engine=e)
        sim = vecs @ vecs.T
        same = min(float(sim[0, 1]), float(sim[2, 3]))
        cross = max(float(sim[i, j]) for i in (0, 1) for j in range(2, len(clips)))
        cross = max(cross, max(float(sim[i, j]) for i in (2, 3) for j in range(4, len(clips))))
        summary = (f"same voice, two sentences: >= {same:.3f}; a Kokoro voice against any other voice: "
                   f"<= {cross:.3f}")
        fig = None
        if DRAW:
            import cv2
            n, cell, x0, y0 = len(clips), 90, 110, 40
            fig = np.full((y0 + n * cell + 80, x0 + n * cell + 20, 3), 24, np.uint8)
            for i in range(n):
                fg.put(fig, labels[i], (10, y0 + i * cell + cell // 2 + 6), 0.5, (220, 220, 220))
                fg.put(fig, labels[i], (x0 + i * cell + 12, y0 - 12), 0.5, (220, 220, 220))
                for j in range(n):
                    v = float(sim[i, j])
                    shade = np.uint8([[int(255 * np.clip((v + 0.2) / 1.2, 0, 1))]])
                    col = tuple(int(c) for c in cv2.applyColorMap(shade, cv2.COLORMAP_VIRIDIS)[0, 0])
                    cv2.rectangle(fig, (x0 + j * cell, y0 + i * cell), (x0 + (j + 1) * cell - 3,
                                  y0 + (i + 1) * cell - 3), col, -1)
                    fg.put(fig, f"{v:+.2f}", (x0 + j * cell + 18, y0 + i * cell + cell // 2 + 6), 0.55)
            fg.caption(fig, f"{name}: cosine between voice embeddings, same voice >= {same:.2f}",
                       "zf, zm: two Kokoro voices, two sentences each; clip 1, 3: AISHELL-1 recordings")
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run


def bench_audio_tag(name, model, labels):
    """Sound events: a recorded sentence, a pure 1 kHz tone and white noise —
    three answers that need no annotator."""
    def run():
        path = bm.require_model(model)
        e = rcdl.Engine(path)
        tagger = rcdl.AudioTagger(e, rcdl.load_audioset_labels(bm.require_model(labels)))
        t = np.arange(3 * 16000) / 16000.0
        clips = [("speech", _wav("aishell1_test_1.wav")),
                 ("1 kHz tone", (0.3 * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)),
                 ("white noise", np.random.default_rng(0).normal(0, 0.1, t.shape).astype(np.float32))]
        tops = [(n, tagger.top(c, 3)) for n, c in clips]
        e2e = timed(lambda: tagger.probabilities(clips[0][1]), engine=e)
        summary = "; ".join(f"{n} -> {top[0][0]} {top[0][1]:.2f}" for n, top in tops)
        fig = None
        if DRAW:
            gap = np.zeros(4000, np.float32)
            pcm = np.concatenate([x for _, c in clips for x in (c, gap)][:-1])
            lines = [(f"{name}: AudioSet's 527 classes, {e2e:.0f} ms a clip", (255, 255, 255))]
            for n, top in tops:
                lines.append((f"{n}: " + ", ".join(f"{k} {v:.2f}" for k, v in top), (150, 220, 150)))
            fig = _speech_figure(pcm, 16000, lines)
        return npu_ms(e), e2e, model_mb(path), summary, fig
    return name, run



# ── language models (rcdl.llm): a model directory, its replies the result ─────────────────
def _llm(model):
    """A converted language model by its directory under models/ (its model.json marks it)."""
    import rcdl.llm
    path = os.path.dirname(bm.require_model(f"{model}/model.json"))
    return rcdl.llm.load(path), path


def _dir_mb(path):
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path)) / 1e6


def _text_figure(lines, width=900):
    """A transcript on a dark panel: (text, colour) lines, the first one bold."""
    img = np.full((22 + 24 * len(lines), width, 3), 16, np.uint8)  # (panel's 24-pixel lines, 8 above them)
    return fg.panel(img, lines, alpha=1.0, bold_first=True)


def bench_vlm(name, model, image="bus.jpg", question="Describe this image in two sentences."):
    """A language model that reads images (Qwen3.5-0.8B, its vision encoder on the NPU too): the
    reply to a question about a photograph, timed from the question to the reply's last token."""
    def run():
        m, path = _llm(model)
        img = bm.load_bgr(image)
        ask = lambda bgr, q, n: m.chat([{"role": "user", "content": [  # noqa: E731
            {"type": "image", "image": np.ascontiguousarray(bgr[:, :, ::-1])}, {"type": "text", "text": q}]}],
            max_new_tokens=n)
        ask(bm.load_bgr("space_shuttle_224.jpg"), "What is this?", 4)  # (loads the encoder)
        t0 = time.perf_counter()
        reply = ask(img, question, 96).strip()
        e2e = (time.perf_counter() - t0) * 1000
        summary = f"{len(m.encode(reply))} tokens in {e2e / 1000:.1f} s: {reply[:48]}..."
        fig = None
        if DRAW:
            lines = [(f"{name}: Qwen3.5-0.8B W8 reads the photo, {e2e / 1000:.1f} s in all", (255, 255, 255)),
                     ("Q: " + question, (190, 220, 255))]
            lines += [(("A: " if i == 0 else "   ") + t, (150, 220, 150)) for i, t in enumerate(_wrap(reply, 74))]
            fig = fg.panel_below(img.copy(), lines)
        return float("nan"), e2e, _dir_mb(path), summary, fig
    return name, run


def bench_doc_parse(name, model, layout, image="doc_page.jpg"):
    """A whole page through rcdl.llm.ocr.DocParser: PP-DocLayout_plus-L's elements, numbered in
    reading order, each read by PaddleOCR-VL, and the Markdown they make."""
    def run():
        from rcdl.llm import ocr
        m, path = _llm(model)
        parser = ocr.DocParser(m, bm.require_model(layout))
        img = bm.load_bgr(image)
        rgb = np.ascontiguousarray(img[:, :, ::-1])
        m.chat([{"role": "user", "content": [{"type": "image", "image": rgb[:56, :280]},
                                             {"type": "text", "text": "OCR:"}]}], max_new_tokens=4)  # (the encoder)
        t0 = time.perf_counter()
        page = parser.parse(rgb)
        e2e = (time.perf_counter() - t0) * 1000
        read = [b for b in page.blocks if b.text]
        summary = (f"{len(page.blocks)} elements, {len(read)} read, {e2e / 1000:.0f} s; "
                   + _count(b.label for b in page.blocks))
        fig = None
        if DRAW:
            left = img.copy()
            for k, b in enumerate(page.blocks):
                c = fg.class_color(ocr.LAYOUT_LABELS.index(b.label))
                fg.box(left, *b.box, f"{k + 1} {b.label}", c, 2)
            md = []
            for line in page.markdown.splitlines():
                md += _wrap(line, 46) if line.strip() else [""]
            h = left.shape[0]
            rows = max(1, (h - 70) // 24)
            lines = [(f"{name}: PaddleOCR-VL-1.8 W8, {e2e / 1000:.0f} s a page", (255, 255, 255)),
                     (f"{len(read)} elements read in reading order, as Markdown:", (190, 220, 255))]
            lines += [(t, (150, 220, 150) if t.startswith(("#", "$$")) else (235, 235, 235)) for t in md[:rows - 2]]
            right = np.full((h, 620, 3), 16, np.uint8)
            right = fg.panel(right, lines, alpha=1.0, bold_first=True)
            fig = fg.side_by_side(left, right)
        return float("nan"), e2e, _dir_mb(path), summary, fig
    return name, run


def bench_llm_tools(name, model):
    """A language model calling a tool (Qwen3.5-2B W8): the call it makes, the result it is given,
    and its answer, timed from the question to the answer's last token."""
    def run():
        m, path = _llm(model)
        tools = [{"type": "function", "function": {
            "name": "get_weather", "description": "The weather forecast for a city on a day",
            "parameters": {"type": "object", "properties": {
                "city": {"type": "string", "description": "The city, e.g. Beijing"},
                "date": {"type": "string", "description": "today, tomorrow, or YYYY-MM-DD"}},
                "required": ["city", "date"]}}}]
        question = "Do I need an umbrella in Hangzhou tomorrow?"
        messages = [{"role": "user", "content": question}]
        t0 = time.perf_counter()
        reply = m.chat_message(messages, tools=tools, max_new_tokens=128)
        calls = reply.get("tool_calls") or []
        if not calls:
            raise RuntimeError(f"no tool call: {reply.get('content', '')[:60]}")
        fn = calls[0]["function"]
        result = {"city": "Hangzhou", "date": "tomorrow", "forecast": "light rain", "rain_mm": 6, "high_c": 9}
        messages += [reply, {"role": "tool", "content": json.dumps(result)}]
        answer = (m.chat_message(messages, tools=tools, max_new_tokens=128).get("content") or "").strip()
        e2e = (time.perf_counter() - t0) * 1000
        summary = f"{fn['name']}({fn['arguments']}), then {len(m.encode(answer))} tokens, {e2e / 1000:.1f} s"
        fig = None
        if DRAW:
            blue, green, grey = (190, 220, 255), (150, 220, 150), (200, 200, 200)
            lines = [(f"{name}: Qwen3.5-2B W8, {e2e / 1000:.1f} s in all", (255, 255, 255)),
                     ("offered: get_weather(city, date)", grey), ("", grey)]
            for who, text, color in (("user", question, blue),
                                     ("assistant calls", f"{fn['name']}({fn['arguments']})", green),
                                     ("tool returns", json.dumps(result), grey),
                                     ("assistant", answer, green)):
                lines.append((who + ":", color))
                lines += [("  " + t, color) for t in _wrap(text, 40)]
            fig = _text_figure(lines, width=560)
        return float("nan"), e2e, _dir_mb(path), summary, fig
    return name, run


TASKS = [
    bench_detection("det", "yolov8n_rk3588.rknn"),
    bench_detection("det_yolo11", "yolo11n_rk3588.rknn"),
    bench_detection("det_yolo26", "yolo26n_rk3588.rknn"),
    bench_detr("det_rfdetr", "rfdetr_nano_384_fp16.rnpu",
               note="DETR: 300 queries, no NMS; RF-DETR's COCO ids mapped to the 80 classes"),
    bench_detr("det_dfine", "dfine_n_640_fp16.rnpu", coco_ids=False,
               note="DETR: 300 queries, no NMS; the image stretched onto the input, as trained"),
    bench_classification("cls", "resnet18_rk3588.rknn"),
    bench_classification("cls_yolo26", "yolo26n-cls_rk3588.rknn", softmax=False),
    bench_instance_seg("instance_seg", "yolov8n-seg_rk3588.rknn"),
    bench_detr_seg("instance_seg_rfdetr", "rfdetr_seg_nano_312_fp16.rnpu"),
    bench_semantic_seg("semantic_seg", "ppseg_rk3588.rknn"),
    bench_semantic_seg("semantic_seg_yolo26", "yolo26n_sem_640_i8_rk3588.rknn"),
    bench_pose("pose", "yolov8n-pose_rk3588.rknn"),
    bench_rtmo("pose_rtmo", "rtmo_s_dense_640_fp16.rnpu", "rtmo_s_dcc_8_fp16.rnpu"),
    bench_obb("obb", "yolov8n-obb_rk3588.rknn"),
    bench_depth("depth", "depth_anything_v2_vits_308_rk3588.rknn"),
    bench_metric_depth("depth_metric", "depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu"),
    bench_stereo("stereo", "las2_s_640x384_fp16.rnpu"),
    bench_ocr("ocr", "ppocrv4_det_rk3588.rknn", "ppocrv4_rec_rk3588.rknn"),
    bench_ocr("ocr_v6", "ppocrv6_medium_det_rk3588.rknn",
              "ppocrv6_medium_rec_logits_rk3588.rknn",
              dict_name="ppocr_keys_v6_18710.txt", det_thresholds=(0.2, 0.45, 1.4),
              logits=True),
    bench_detr("doc_layout", "pp_doclayout_plus_l_800_fp16.rnpu", image="doc_page.jpg",
               labels="pp_doclayout_plus_l_labels.txt",
               note="PP-DocLayout_plus-L: 20 layout classes, DETR, no NMS"),
    bench_box_score("doc_layout_fast", "pp_doclayout_s_480_fp16.rnpu", "doc_page.jpg",
                    "pp_doclayout_s_labels.txt",
                    note="PP-DocLayout-S: 23 layout classes, per-class NMS on the CPU"),
    bench_doc_orientation("doc_orientation", "pp_lcnet_doc_ori_224_fp16.rnpu"),
    bench_face("face", "retinaface_rk3588.rknn"),
    bench_reid("reid", "osnet_x0_25_msmt17_rk3588.rknn"),
    bench_features("features", "xfeat_640x480_i8_rk3588.rknn"),
    bench_superres("superres", "realesr_general_x4v3_128_fp16_rk3588.rknn"),
    bench_flow("flow", "neuflow_v2_512x384_fp16_rk3588.rknn"),
    bench_promptable("promptable_seg", "edge_sam_3x_encoder_fp16_rk3588.rknn",
                     "edge_sam_3x_decoder_fp16_rk3588.rknn"),
    bench_wholebody("wholebody", "rtmw_s_133_256x192_fp16_rk3588.rknn"),
    bench_face_recognition("face_recognition", "arcface_r50_112_fp16_rk3588.rknn"),
    bench_face_recognition("face_recognition_lvface", "lvface_t_112_fp16.rnpu",
                           note="LVFace-T: a ViT face model with MIT weights"),
    bench_liveness("liveness", "minifasnet_v2_80_fp16.rnpu", "minifasnet_v1se_80_fp16.rnpu"),
    bench_zero_shot("zero_shot", "pe_core_s16_384_fp16.rnpu", "pe_core_s16_384_text_coco80.npy",
                    "pe_core_s16_384_labels.txt"),
    bench_video_tracking("video_tracking", [f"edgetam_{n}_fp16.rnpu" for n in
                                            ("enc_1024", "memattn_1024", "dec_p2", "dec_p3", "memenc_1024")]),
    bench_open_vocab("open_vocab", "yoloe_11s_coco80_rk3588.rknn"),
    bench_open_vocab("open_vocab_prompts", "yoloe_11s_streetwear_rk3588.rknn"),
    bench_open_vocab_seg("open_vocab_seg", "yoloe_11s_coco80_seg_rk3588.rknn"),
    bench_panoptic_drive("panoptic_drive", "yolop_cut_640_i8_rk3588.rknn"),
    bench_sensevoice("asr_sensevoice", "sensevoice_small_166_fp16.rnpu", "sensevoice_tokens.txt",
                     "sensevoice_am.mvn"),
    bench_moonshine("asr_moonshine", "moonshine_s_enc_10s_fp16.rnpu", "moonshine_s_step_l128_fp16.rnpu",
                    "moonshine_s_tokens.json"),
    bench_kokoro("tts_kokoro"),
    bench_speaker("speaker", "campplus_zh_en_300_fp16.rnpu"),
    bench_audio_tag("audio_tag", "efficientat_mn10_as_1000_fp16.rnpu", "audioset_labels.csv"),
    bench_vlm("vlm", "qwen3.5-0.8b-w8"),
    bench_llm_tools("llm_tools", "qwen3.5-2b-w8"),
    bench_doc_parse("doc_parse", "paddleocr-vl-1.8-w8", "pp_doclayout_plus_l_800_fp16.rnpu"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="comma-separated task names")
    ap.add_argument("--runtime", choices=("open", "rknn"), default="open",
                    help="open: RCDL's own NPU runtime, the .rnpu beside each .rknn (default); "
                         "rknn: the .rknn builds on librknnrt")
    ap.add_argument("--json", help="write the rows here as JSON")
    ap.add_argument("--markdown", help="write a table here")
    ap.add_argument("--board", metavar="LABEL", help="name this board's columns in --markdown")
    ap.add_argument("--compare", metavar="LABEL=JSON",
                    help="add another board's infer/e2e columns to --markdown, from its --json")
    ap.add_argument("--rows", metavar="JSON",
                    help="take the rows from an earlier --json instead of running (to rebuild --markdown)")
    ap.add_argument("--figures", nargs="?", const=os.path.join(_HERE, "figures"),
                    help="also draw a check figure per task into this directory "
                         "(default benchmarks/figures)")
    args = ap.parse_args()
    wanted = set(args.only.split(",")) if args.only else None
    # Read by rcdl.Engine when it opens a model, so setting it here is enough.
    os.environ["RCDL_OPEN_NPU"] = "1" if args.runtime == "open" else "0"
    print(f"  runtime: {'RCDL open NPU (.rnpu)' if args.runtime == 'open' else 'librknnrt (.rknn)'}")

    global DRAW
    DRAW = args.figures is not None
    if DRAW:
        try:
            import cv2  # noqa: F401
        except ImportError:
            print("  note: OpenCV is missing, so no figures — the table still runs")
            DRAW = False

    rows, skipped = [], []
    if args.rows:
        with open(args.rows, encoding="utf-8") as f:
            saved = json.load(f)
        rows = [r for r in saved["rows"] if not wanted or r["task"] in wanted]
    for name, run in ([] if args.rows else TASKS):
        if wanted and name not in wanted:
            continue
        try:
            out = run()
        except Exception as exc:  # a missing model raises through require_model's skip
            first = str(exc).splitlines()[0][:80]
            # A figure is a nice-to-have; the row is the point. If drawing threw,
            # take the measurement again without it rather than losing the task.
            if DRAW:
                DRAW = False
                try:
                    out = run()
                    print(f"  note: {name} figure failed ({first}), row kept")
                except Exception as exc2:
                    first = str(exc2).splitlines()[0][:80]
                    out = None
                finally:
                    DRAW = True
            else:
                out = None
            if out is None:
                skipped.append((name, first))
                print(f"  skip {name}: {first}")
                continue
        # A task that can draw returns its figure as a fifth element; the ones
        # whose output is not a picture simply do not.
        infer, e2e, mb, result = out[:4]
        fig = out[4] if len(out) > 4 else None
        figure_path = None
        if DRAW and fig is not None:
            try:
                figure_path = os.path.relpath(fg.save(fig, args.figures, name), _REPO)
            except Exception as exc:
                print(f"  note: {name} figure failed: {exc}")
        rows.append(dict(task=name, infer_ms=round(infer, 2) if infer == infer else None,
                         e2e_ms=round(e2e, 2), model_mb=round(mb, 2), result=result,
                         figure=figure_path))
        print(f"  {name:16s} infer {infer:8.2f} ms   e2e {e2e:8.2f} ms   {result}"
              + ("   [fig]" if figure_path else ""))

    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(dict(runtime=args.runtime, rows=rows, skipped=skipped), f, indent=1,
                      ensure_ascii=False)
        print("wrote", args.json)
    if args.markdown:
        other, label = {}, None
        if args.compare:
            label, path = args.compare.split("=", 1)
            with open(path, encoding="utf-8") as f:
                other = {r["task"]: r for r in json.load(f)["rows"]}

        def ms(v, digits):
            return "—" if v is None else f"{v:.{digits}f}"

        def same(a, b):
            # The result strings, less the timings some of them carry.
            import re
            strip = lambda t: re.sub(r"[\d.]+ ?(ms|s)\b|real-time factor [\d.]+", "#", t)  # noqa: E731
            return strip(a) == strip(b)

        mine = f" ({args.board})" if args.board else ""
        head = f"| task | infer ms{mine} | e2e ms{mine} |"
        rule = "|---|---|---|"
        if label:
            head += f" infer ms ({label}) | e2e ms ({label}) |"
            rule += "---|---|"
        table = [head + " model MB | result |", rule + "---|---|"]
        for r in rows:
            line = f"| {r['task']} | {ms(r['infer_ms'], 2)} | {r['e2e_ms']:.1f} |"
            if label:
                o = other.get(r["task"])
                line += (f" {ms(o['infer_ms'], 2)} | {o['e2e_ms']:.1f} |" if o else " — | — |")
                if o and not same(o["result"], r["result"]):
                    print(f"  note: {r['task']} differs on {label}: {o['result']}")
            table.append(line + f" {r['model_mb']:.1f} | {r['result']} |")
        block = "\n".join(table)
        # Replace only the table when the file already has the markers, so the
        # prose around it survives a regeneration — otherwise the documented
        # command would silently delete the explanation of its own numbers.
        begin, end = "<!-- BENCH:BEGIN -->", "<!-- BENCH:END -->"
        old_text = ""
        if os.path.isfile(args.markdown):
            with open(args.markdown, encoding="utf-8") as f:
                old_text = f.read()
        if begin in old_text and end in old_text:
            head = old_text.split(begin)[0]
            tail = old_text.split(end, 1)[1]
            new_text = f"{head}{begin}\n{block}\n{end}{tail}"
        else:
            new_text = f"{begin}\n{block}\n{end}\n"
        with open(args.markdown, "w", encoding="utf-8") as f:
            f.write(new_text)
        print("wrote", args.markdown)
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
