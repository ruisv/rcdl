"""DETR-family decoding without the NPU: decode_detr against a numpy
reference, COCO's category ids against the 80 contiguous indices."""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

_COCO_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31,
             32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58,
             59, 60, 61, 62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]


def test_coco_category_ids():
    assert [rcdl.coco_category_to_index(c) for c in _COCO_IDS] == list(range(80))
    for c in (0, 12, 26, 29, 30, 45, 66, 68, 69, 71, 83, 91, -1):
        assert rcdl.coco_category_to_index(c) == -1
    assert rcdl.coco_class_name(rcdl.coco_category_to_index(6)) == "bus"


def _reference(boxes, logits, w, h, conf, max_dets, coco):
    p = 1 / (1 + np.exp(-logits.astype(np.float64)))
    out = []
    for q, c in zip(*np.nonzero(p >= conf)):
        k = rcdl.coco_category_to_index(int(c)) if coco else int(c)
        if k < 0:
            continue
        cx, cy, bw, bh = boxes[q] * [w, h, w, h]
        x1, y1, x2, y2 = np.clip([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2], 0, [w, h, w, h])
        out.append((p[q, c], k, x1, y1, x2, y2))
    out.sort(key=lambda r: -r[0])
    return out[:max_dets]


@pytest.mark.parametrize("coco", [True, False])
def test_decode_matches_numpy(coco):
    rng = np.random.default_rng(1)
    Q, C, W, H = 300, 91, 640.0, 480.0
    boxes = rng.uniform(0, 1, (1, Q, 4)).astype(np.float32)
    logits = rng.normal(-4, 2, (1, Q, C)).astype(np.float32)
    logits[0, 7, [1, 3]] = 3.0  # one query, two classes
    logits[0, 9, 12] = 5.0  # an unused COCO id
    got = rcdl.decode_detr(boxes, logits, W, H, conf_thresh=0.5, max_dets=50, coco_category_ids=coco)
    want = _reference(boxes[0], logits[0], W, H, 0.5, 50, coco)
    assert len(got) == len(want) > 2
    for d, (s, k, x1, y1, x2, y2) in zip(got, want):
        assert d.class_id == k and d.score == pytest.approx(s, abs=1e-5)
        np.testing.assert_allclose([d.x1, d.y1, d.x2, d.y2], [x1, y1, x2, y2], atol=1e-3)
    assert all(a.score >= b.score for a, b in zip(got, got[1:]))


def test_decode_limits():
    boxes = np.array([[[0.5, 0.5, 2.0, 2.0], [0.2, 0.2, 0.1, 0.1]]], np.float32)  # the first past the image
    logits = np.array([[[0.0, 4.0, 3.0], [0.0, 2.0, -9.0]]], np.float32)
    got = rcdl.decode_detr(boxes, logits, 100, 50, conf_thresh=0.5, max_dets=2, coco_category_ids=False)
    assert [d.class_id for d in got] == [1, 2]  # the two of query 0, highest first, max_dets 2
    assert (got[0].x1, got[0].y1, got[0].x2, got[0].y2) == (0, 0, 100, 50)  # clamped
    probs = rcdl.decode_detr(boxes, logits, 100, 50, conf_thresh=0.5, apply_sigmoid=False, coco_category_ids=False)
    assert [round(d.score, 3) for d in probs] == [4.0, 3.0, 2.0]  # (already probabilities: as given)
    with pytest.raises(ValueError):
        rcdl.decode_detr(boxes[:, :1], logits, 100, 50)


def _bilinear(m, w, h):
    mh, mw = m.shape
    ys = np.clip((np.arange(h) + 0.5) * mh / h - 0.5, 0, mh - 1)
    xs = np.clip((np.arange(w) + 0.5) * mw / w - 0.5, 0, mw - 1)
    y0, x0 = np.floor(ys).astype(int), np.floor(xs).astype(int)
    y1, x1 = np.minimum(y0 + 1, mh - 1), np.minimum(x0 + 1, mw - 1)
    fy, fx = (ys - y0)[:, None], (xs - x0)[None, :]
    return (m[y0][:, x0] * (1 - fx) + m[y0][:, x1] * fx) * (1 - fy) + (m[y1][:, x0] * (1 - fx) + m[y1][:, x1] * fx) * fy


def test_decode_with_masks_matches_numpy():
    rng = np.random.default_rng(4)
    Q, C, W, H = 12, 91, 57, 43
    boxes = np.column_stack([rng.uniform(0.3, 0.7, (Q, 2)), rng.uniform(0.2, 0.6, (Q, 2))]).astype(np.float32)
    logits = rng.normal(-5, 1, (Q, C)).astype(np.float32)
    logits[[2, 5, 9], [1, 6, 3]] = 4.0
    masks = rng.normal(0, 3, (Q, 9, 11)).astype(np.float32)
    got = rcdl.decode_detr_seg(boxes[None], logits[None], masks[None], W, H)
    dets = rcdl.decode_detr(boxes[None], logits[None], W, H)
    assert len(got) == len(dets) == 3
    for g, d in zip(got, dets):
        assert (g.class_id, g.score) == (d.class_id, d.score) and (g.x1, g.y2) == (d.x1, d.y2)
        q = int(np.argmin(np.abs(boxes[:, 0] * W - (d.x1 + d.x2) / 2)))
        full = _bilinear(masks[q].astype(np.float64), W, H) > 0
        x0, y0 = int(np.floor(d.x1)), int(np.floor(d.y1))
        x1, y1 = min(W, int(np.ceil(d.x2))), min(H, int(np.ceil(d.y2)))
        assert (g.mask_x0, g.mask_y0, g.mask_w, g.mask_h) == (x0, y0, x1 - x0, y1 - y0)
        mine = np.array(g.mask, np.uint8).reshape(g.mask_h, g.mask_w)
        assert (mine != full[y0:y1, x0:x1]).sum() <= 1  # (float32 against float64 on a knife edge)
