"""Face liveness's pure steps: the crop box against Silent-Face-Anti-Spoofing's
own rule, and the crop's resample transform."""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

# --- liveness crop (Silent-Face-Anti-Spoofing's CropImage._get_new_box) ------------------------------

def _get_new_box(src_w, src_h, bbox, scale):  # the original, (x, y, w, h)
    x, y, box_w, box_h = bbox
    scale = min((src_h - 1) / box_h, min((src_w - 1) / box_w, scale))
    new_width, new_height = box_w * scale, box_h * scale
    center_x, center_y = box_w / 2 + x, box_h / 2 + y
    ltx, lty = center_x - new_width / 2, center_y - new_height / 2
    rbx, rby = center_x + new_width / 2, center_y + new_height / 2
    if ltx < 0:
        rbx -= ltx
        ltx = 0
    if lty < 0:
        rby -= lty
        lty = 0
    if rbx > src_w - 1:
        ltx -= rbx - src_w + 1
        rbx = src_w - 1
    if rby > src_h - 1:
        lty -= rby - src_h + 1
        rby = src_h - 1
    return int(ltx), int(lty), int(rbx), int(rby)


@pytest.mark.parametrize("seed", range(5))
def test_liveness_crop_box_matches_the_original(seed):
    rng = np.random.default_rng(seed)
    for _ in range(200):
        W, H = int(rng.integers(64, 1920)), int(rng.integers(64, 1080))
        w, h = float(rng.uniform(8, W / 2)), float(rng.uniform(8, H / 2))
        x, y = float(rng.uniform(0, W - w)), float(rng.uniform(0, H - h))
        for scale in (2.7, 4.0, 1.0):
            got = rcdl.liveness_crop_box(W, H, x, y, x + w, y + h, scale)
            want = _get_new_box(W, H, (x, y, w, h), scale)
            assert all(abs(a - b) <= 1 for a, b in zip(got, want)), (got, want)  # (float32 against float64)


def test_crop_resize_transform_is_cv2s_sampling():
    m = rcdl.crop_resize_transform(10, 20, 89, 59, 80, 80)
    # output pixel centre (u + 0.5) maps back to source (u + 0.5) * w / 80 + x0 - 0.5 + 0.5
    assert m[0] == pytest.approx(1.0) and m[2] == pytest.approx(-10.0)
    assert m[4] == pytest.approx(2.0) and m[5] == pytest.approx(-40.0)
