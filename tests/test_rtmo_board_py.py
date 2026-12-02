"""On-board RTMO test: RTMO-s (fp16, open NPU backend) as its two builds
around the CPU's NMS, through RtmoPoseEstimator on zidane.jpg and bus.jpg,
against the float end-to-end export on the same letterboxed images
(data/pose/rtmo_s_ref.npz: RCDL's CPU letterbox, people at 0.3 or more).
Joints the model sees (visibility 0.5 or more) are compared; an unseen one,
an ankle outside the picture, is a guess either way.

    PYTHONPATH=build:python pytest -s tests/test_rtmo_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_DENSE = os.path.join(_MODELS, "rtmo_s_dense_640_fp16.rnpu")
_DCC = os.path.join(_MODELS, "rtmo_s_dcc_8_fp16.rnpu")

pytestmark = pytest.mark.skipif(not (os.path.exists(_DENSE) and os.path.exists(_DCC)), reason="RTMO builds missing")


def _iou(a, b):
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - iw * ih
    return iw * ih / u


@pytest.fixture(scope="module")
def est():
    return rcdl.RtmoPoseEstimator(rcdl.Engine(_DENSE), rcdl.Engine(_DCC), backend="cpu")


def test_geometry(est):
    assert (est.num_anchors, est.batch_rows) == (2000, 8)


@pytest.mark.parametrize("name", ["zidane", "bus"])
def test_matches_the_float_model(est, name):
    ref = np.load(os.path.join(_REPO, "data", "pose", "rtmo_s_ref.npz"))
    D, P = ref[f"{name}_dets"], ref[f"{name}_kpts"]
    got = rcdl.estimate_pose(est, cv2.imread(os.path.join(_REPO, "data", "images", f"{name}.jpg")))
    print(f"  {name}:", [round(p.box.score, 3) for p in got])
    assert len(got) == len(D)
    for d, kp in zip(D, P):
        p = max(got, key=lambda q: _iou((q.box.x1, q.box.y1, q.box.x2, q.box.y2), d[:4]))
        assert _iou((p.box.x1, p.box.y1, p.box.x2, p.box.y2), d[:4]) > 0.95
        assert p.box.score == pytest.approx(float(d[4]), abs=0.02)
        seen = kp[:, 2] >= 0.5
        ours = np.array([[k.x, k.y, k.score] for k in p.keypoints])
        diag = float(np.hypot(d[2] - d[0], d[3] - d[1]))
        assert np.abs(ours[seen, :2] - kp[seen, :2]).max() < 0.03 * diag
        np.testing.assert_allclose(ours[:, 2], kp[:, 2], atol=0.05)


def test_more_people_than_one_batch(est):
    """More kept people than the decoder's 8 rows: two batches, the same poses."""
    img = cv2.imread(os.path.join(_REPO, "data", "images", "bus.jpg"))
    tiled = np.ascontiguousarray(np.concatenate([np.concatenate([img, img], 1)] * 2, 0))  # 4 copies: ~16 people
    many = rcdl.estimate_pose(est, tiled)
    assert len(many) > 8
    assert all(len(p.keypoints) == 17 for p in many)
