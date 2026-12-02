"""On-board metric depth test: Depth Anything V2 Metric (Outdoor, ViT-S, 518,
fp16, open NPU backend): depth in metres, no per-frame normalisation.

data/depth/da2_metric_outdoor_ref.npz holds the float ONNX model's depth of
data/images/bus.jpg resized to 518 x 518 with cv2.resize (INTER_LINEAR), every
7th pixel: the NPU build on the same input must match it, and DepthEstimator
with normalize=False must give a map in metres in the same range.

    PYTHONPATH=build:python pytest -s tests/test_metric_depth_board_py.py
"""
import os

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

_REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS = os.environ.get("RCDL_MODELS", os.path.join(_REPO, "models"))
_MODEL = os.path.join(_MODELS, "depth_anything_v2_metric_outdoor_vits_518_fp16.rnpu")
_REF = os.path.join(_REPO, "data", "depth", "da2_metric_outdoor_ref.npz")

pytestmark = pytest.mark.skipif(not os.path.exists(_MODEL), reason="metric depth build missing")


def _input():
    img = cv2.imread(os.path.join(_REPO, "data", "images", "bus.jpg"))
    return cv2.cvtColor(cv2.resize(img, (518, 518), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)


def test_the_build_matches_the_float_model():
    e = rcdl.Engine(_MODEL)
    d = e.infer(_input()[None])[0].reshape(518, 518)[::7, ::7]
    ref = np.load(_REF)["depth_7"]
    rel = np.abs(d - ref) / ref
    c = float((d.ravel() @ ref.ravel()) / (np.linalg.norm(d) * np.linalg.norm(ref)))
    print(f"  depth {ref.min():.1f}..{ref.max():.1f} m; cosine {c:.6f}, median relative error {np.median(rel):.4f}")
    assert c > 0.9999
    assert np.median(rel) < 0.01


def test_depth_estimator_in_metres():
    est = rcdl.Engine(_MODEL).depth_estimator(normalize=False)
    img = cv2.imread(os.path.join(_REPO, "data", "images", "bus.jpg"))
    m = rcdl.estimate_depth(est, img)
    d = np.asarray(m.data, np.float32)
    print(f"  {m.width}x{m.height}, {d.min():.1f}..{d.max():.1f} m, median {np.median(d):.1f} m")
    assert 1.0 < float(np.median(d)) < 60.0 and float(d.max()) <= 80.0
