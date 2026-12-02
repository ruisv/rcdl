"""Decoded boxes and class scores without the NPU: decode_box_scores
against a numpy threshold + per-class greedy NMS."""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u if u > 0 else 0.0


def _reference(boxes, scores, mw, mh, w, h, conf, iou, max_dets):
    sx, sy = w / mw, h / mh
    out = []
    for c in range(scores.shape[0]):
        idx = [i for i in np.argsort(-scores[c], kind="stable") if scores[c, i] >= conf]
        keep = []
        for i in idx:
            b = np.clip(boxes[i] * [sx, sy, sx, sy], 0, [w, h, w, h])
            if all(_iou(b, k[0]) <= iou for k in keep):
                keep.append((b, scores[c, i], c))
        out += keep
    out.sort(key=lambda r: -r[1])
    return out[:max_dets]


def _boxes(rng, n, mw, mh):
    xy = rng.uniform(0, [mw, mh], (n, 2))
    wh = rng.uniform(10, 120, (n, 2))
    b = np.concatenate([xy, xy + wh], 1)
    b[n // 2:] = b[: n - n // 2] + rng.normal(0, 4, (n - n // 2, 4))  # near-duplicates for NMS
    return b.astype(np.float32)


@pytest.mark.parametrize("class_major", [True, False])
def test_decode_matches_numpy(class_major):
    rng = np.random.default_rng(3)
    N, C, MW, MH, W, H = 400, 5, 480.0, 480.0, 800.0, 1100.0
    boxes = _boxes(rng, N, MW, MH)
    scores = rng.uniform(0, 1, (C, N)).astype(np.float32) ** 3
    got = rcdl.decode_box_scores(boxes[None], (scores if class_major else scores.T.copy())[None], MW, MH, W, H,
                                 conf_thresh=0.4, iou_thresh=0.5, max_dets=60, class_major=class_major)
    want = _reference(boxes, scores, MW, MH, W, H, 0.4, 0.5, 60)
    assert len(got) == len(want) > 20
    for d, (b, s, c) in zip(got, want):
        assert d.class_id == c and d.score == pytest.approx(s, abs=1e-6)
        np.testing.assert_allclose([d.x1, d.y1, d.x2, d.y2], b, atol=1e-3)


def test_decode_scales_each_axis_and_rejects_a_mismatch():
    boxes = np.array([[[48, 24, 96, 72]]], np.float32)
    scores = np.array([[[0.9]], [[0.2]]], np.float32)[:, :, 0][None]  # [1, 2, 1]
    (d,) = rcdl.decode_box_scores(boxes, scores, 96, 96, 200, 100)
    assert (d.class_id, d.x1, d.y1, d.x2, d.y2) == (0, 100, 25, 200, 75)
    with pytest.raises(ValueError):
        rcdl.decode_box_scores(boxes, np.zeros((1, 2, 3), np.float32), 96, 96, 200, 100)
