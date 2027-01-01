"""ALIKED dense-map decode: RCDL's numpy CPU stage against a floor-1 oracle.

The board's ``aliked_backbone_640.rnpu`` returns a dense ``score_map`` and
``feature_map`` at the input resolution; ``python/rcdl/aliked.py`` does the
peak selection (NMS), top-k and descriptor sampling on the CPU. These tests pin
that decode with a synthetic map — no board, no torch, no scipy. The module is
pure numpy, so it is loaded in isolation (the package __init__ needs the
compiled ``rcdl_py`` extension which only exists on a board build).

    PYTHONPATH=build:python pytest -s tests/test_aliked.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_aliked = Path(_HERE).parents[0] / "python" / "rcdl" / "aliked.py"


@pytest.fixture(scope="session")
def a():
    spec = importlib.util.spec_from_file_location("rcdl_aliked", str(_aliked))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rcdl_aliked"] = mod
    spec.loader.exec_module(mod)
    return mod


def _maps(seed=0, H=32, W=32, D=128, peaks=((3, 4, 0.9), (20, 25, 0.8))):
    rng = np.random.default_rng(seed)
    sm = (rng.uniform(0, 0.2, (1, 1, H, W))).astype(np.float32)
    fm = rng.standard_normal((1, D, H, W)).astype(np.float32)
    for (y, x, s) in peaks:
        sm[0, 0, y, x] = s
    return sm, fm


def _oracle_nms(sm, k):
    sm = sm[0, 0]
    r = k // 2
    pad = np.pad(sm, r, mode="edge")
    h, w = sm.shape
    flat = np.maximum.reduce([pad[dy:dy + h, dx:dx + w] for dy in range(k) for dx in range(k)])
    return flat


def test_recovers_an_isolated_peak(a):
    sm, fm = _maps(seed=1, peaks=((7, 9, 0.95),))
    xy, scores, desc = a.decode_aliked(sm, fm, a.AlikedConfig(top_k=16, nms_kernel=3))
    # the injected peak is the highest score and must survive NMS
    assert len(xy) >= 1
    top = int(np.argmax(scores))
    assert top == 0                      # descending order
    np.testing.assert_allclose(xy[top], [9, 7])   # scale (1,1) -> (x, y) == (9, 7)


def test_descriptors_are_l2_normalized(a):
    sm, fm = _maps(seed=2, peaks=((2, 2, 0.9), (30, 5, 0.7)))
    _, _, desc = a.decode_aliked(sm, fm, a.AlikedConfig(top_k=4, nms_kernel=3))
    assert desc.shape[1] == 128
    np.testing.assert_allclose(np.linalg.norm(desc, axis=1), 1.0, atol=1e-5)


def test_top_k_keeps_highest_scores_in_order(a):
    sm, fm = _maps(seed=3)
    rng = np.random.default_rng(3)
    # scatter many distinct peaks and check the top-k are the highest scores
    for i in range(20):
        y, x = int(rng.integers(0, 32)), int(rng.integers(0, 32))
        sm[0, 0, y, x] = 0.5 + i * 0.02
    allk = a.decode_aliked(sm, fm, a.AlikedConfig(top_k=2000, nms_kernel=1))
    top5 = a.decode_aliked(sm, fm, a.AlikedConfig(top_k=5, nms_kernel=1))
    assert len(top5[1]) == 5
    np.testing.assert_allclose(top5[1], np.sort(allk[1])[::-1][:5], rtol=1e-5)


def test_nms_suppresses_a_duplicate_within_the_window(a):
    """Two 1-px-adjacent peaks collapse to one under a 3x3 window."""
    sm, fm = _maps(seed=4)
    sm[0, 0, 10, 10] = 0.9
    sm[0, 0, 10, 11] = 0.85          # adjacent
    got = a.decode_aliked(sm, fm, a.AlikedConfig(top_k=10, nms_kernel=3))
    around = [(x, y) for (x, y) in got[0] if abs(x - 10) <= 1 and abs(y - 10) <= 1]
    assert len(around) == 1


def test_scale_maps_back_to_original_pixels(a):
    sm, fm = _maps(seed=5, peaks=((4, 8, 0.9),))
    a1 = a.decode_aliked(sm, fm, a.AlikedConfig(top_k=2, nms_kernel=3), (1.0, 1.0))
    a2 = a.decode_aliked(sm, fm, a.AlikedConfig(top_k=2, nms_kernel=3), (2.5, 4.0))
    assert a2[0][0][0] == pytest.approx(a1[0][0][0] * 2.5)
    assert a2[0][0][1] == pytest.approx(a1[0][0][1] * 4.0)


def test_local_max_matches_the_oracle(a):
    sm, fm = _maps(seed=6, peaks=((1, 1, 0.9), (25, 25, 0.8)))
    got = a._local_max(sm[0, 0], 3)
    flat = _oracle_nms(sm, 3)
    np.testing.assert_array_equal(got, sm[0, 0] == flat)


def test_empty_map_yields_no_keypoints(a):
    sm = np.zeros((1, 1, 16, 16), np.float32)
    fm = np.zeros((1, 32, 16, 16), np.float32)
    xy, scores, desc = a.decode_aliked(sm, fm, a.AlikedConfig(top_k=10, nms_kernel=3,
                                                              detection_thresh=0.1))
    assert len(xy) == 0 and len(scores) == 0 and len(desc) == 0


def test_preprocess_reports_scale_and_shape(a):
    from PIL import Image
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, (300, 500, 3), dtype=np.uint8).astype(np.uint8)
    x, sx, sy = a.preprocess_aliked(img, 640)
    assert x.shape == (1, 3, 640, 640)
    assert x.dtype == np.float32
    assert float(x.min()) >= 0.0 and float(x.max()) <= 1.0
    assert sx == pytest.approx(500 / 640)
    assert sy == pytest.approx(300 / 640)
