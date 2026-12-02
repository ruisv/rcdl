"""RTMO's CPU steps without the NPU: the anchor grid, and the NMS between
its two builds against numpy."""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")


def test_grid_is_the_exports_constant():
    g = np.array(rcdl.rtmo_grid(640, 640)).reshape(-1, 2)
    assert g.shape == (2000, 2)
    assert g[:3].tolist() == [[7.5, 7.5], [23.5, 7.5], [39.5, 7.5]]  # stride 16
    assert g[1599].tolist() == [631.5, 631.5] and g[1600].tolist() == [15.5, 15.5]  # then stride 32
    assert g[-1].tolist() == [623.5, 623.5]


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u if u > 0 else 0.0


def test_select_matches_numpy():
    rng = np.random.default_rng(5)
    n = 2000
    xy = rng.uniform(0, 600, (n, 2))
    boxes = np.concatenate([xy, xy + rng.uniform(20, 200, (n, 2))], 1).astype(np.float32)
    boxes[n // 2:] = boxes[: n // 2] + rng.normal(0, 6, (n // 2, 4)).astype(np.float32)
    scores = (rng.uniform(0, 1, n) ** 4).astype(np.float32)
    want = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < 0.3 or len(want) == 50:
            break
        if all(_iou(boxes[i], boxes[k]) <= 0.65 for k in want):
            want.append(int(i))
    assert rcdl.rtmo_select(boxes, scores) == want and len(want) > 10
    assert len(rcdl.rtmo_select(boxes, scores, conf_thresh=0.0, max_dets=7)) == 7
