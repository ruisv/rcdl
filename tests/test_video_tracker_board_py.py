"""On-board EdgeTAM test (fp16, open NPU backend) through VideoObjectTracker:
a disc moving across a textured frame, clicked (and boxed) on the first
frame and followed for ten more; its mask against the disc.

    PYTHONPATH=build:python pytest -s tests/test_video_tracker_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_NAMES = ("enc_1024", "memattn_1024", "dec_p2", "dec_p3", "memenc_1024")
_FILES = [os.path.join(_MODELS, f"edgetam_{n}_fp16.rnpu") for n in _NAMES]

pytestmark = pytest.mark.skipif(not all(os.path.exists(f) for f in _FILES), reason="EdgeTAM builds missing")
W, H, R = 640, 480, 40


def _frames(n):
    """A blurred noise background, a red disc moving 12 px a frame; (frame, disc mask)."""
    rng = np.random.default_rng(3)
    bg = cv2.GaussianBlur(rng.integers(0, 256, (H, W, 3), dtype=np.uint8), (0, 0), 3)
    bg = cv2.normalize(bg, None, 60, 200, cv2.NORM_MINMAX)
    out = []
    for i in range(n):
        f, m = bg.copy(), np.zeros((H, W), np.uint8)
        c = (150 + 12 * i, 240)
        cv2.circle(f, c, R, (30, 30, 220), -1)
        cv2.circle(m, c, R, 1, -1)
        out.append((f, m, c))
    return out


def _iou(a, b):
    a, b = a.astype(bool), b.astype(bool)
    return (a & b).sum() / max(1, (a | b).sum())


@pytest.mark.parametrize("prompt", ["click", "box"])
def test_follows_a_moving_disc(prompt):
    t = rcdl.VideoObjectTracker.from_files(*_FILES)
    frames = _frames(11)
    ious = []
    for i, (f, m, c) in enumerate(frames):
        if i == 0:
            got = t.start(f, point=c) if prompt == "click" else \
                t.start(f, box=(c[0] - R - 4, c[1] - R - 4, c[0] + R + 4, c[1] + R + 4))
        else:
            got = t.track(f)
        assert (got.width, got.height) == (W, H) and got.present
        ious.append(_iou(got.data, m))
    print(f"   {prompt}: IoU with the disc {np.round(ious, 3).tolist()}")
    assert t.frame_index == 10
    assert min(ious) > 0.9
