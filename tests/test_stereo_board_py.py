"""On-board stereo test: Lite Any Stereo V2 S (fp16, open NPU backend)
through StereoMatcher on a rectified pair at the model's input size
(data/stereo), against its float ONNX model's disparity for the same pair
(data/stereo/las2_s_ref.npz, averaged over 4 x 4 blocks).

    PYTHONPATH=build:python pytest -s tests/test_stereo_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.path.join(_MODELS, "las2_s_640x384_fp16.rnpu")
_DATA = os.path.join(_REPO, "data", "stereo")

pytestmark = pytest.mark.skipif(not os.path.exists(_MODEL), reason="Lite Any Stereo build missing")


def _pair():
    return cv2.imread(os.path.join(_DATA, "stereo_left.jpg")), cv2.imread(os.path.join(_DATA, "stereo_right.jpg"))


def test_disparity_matches_the_float_model():
    left, right = _pair()
    m = rcdl.Engine(_MODEL).stereo_matcher()
    assert (m.input_width, m.input_height) == (640, 384)
    d = rcdl.match_stereo(m, left, right)
    assert (d.width, d.height) == (640, 384)
    got = d.data.reshape(96, 4, 160, 4).mean((1, 3))
    ref = np.load(os.path.join(_DATA, "las2_s_ref.npz"))["disparity_pooled4"]
    diff = np.abs(got - ref)
    print(f"   disparity {ref.min():.1f}..{ref.max():.1f} px; |npu - float| mean {diff.mean():.4f}, max {diff.max():.3f}")
    assert diff.mean() < 0.05 and np.percentile(diff, 99) < 0.3


def test_a_larger_pair_comes_back_in_its_pixels():
    """The pair at twice the size: stretched onto the input, the disparity
    comes back at the source size and in its pixels (twice the input's)."""
    left, right = _pair()
    big = [cv2.resize(i, (1280, 768), interpolation=cv2.INTER_LINEAR) for i in (left, right)]
    m = rcdl.Engine(_MODEL).stereo_matcher()
    d = rcdl.match_stereo(m, *big)
    assert (d.width, d.height) == (1280, 768)
    got = d.data.reshape(96, 8, 160, 8).mean((1, 3)) / 2
    ref = np.load(os.path.join(_DATA, "las2_s_ref.npz"))["disparity_pooled4"]
    assert np.abs(got - ref).mean() < 0.15
    z = rcdl.disparity_to_depth(d, 1400.0, 0.12)
    assert z.vmin > 0 and z.vmax > z.vmin
