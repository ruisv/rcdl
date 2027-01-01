"""SuperPoint NPU extraction and known-warp registration on the board.

Needs the compiled rcdl_py module, OpenCV and a SuperPoint fp16 ``.rnpu``
model. Skips cleanly when any of those is missing:

    RCDL_SUPERPOINT_MODEL=/path/to/superpoint_backbone_1024_fp16.rnpu \
      PYTHONPATH=build:python pytest -q tests/test_registration_board.py
"""

import os
import pathlib

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")
cv2 = pytest.importorskip("cv2")

MODEL = os.environ.get("RCDL_SUPERPOINT_MODEL", "")
DATA = pathlib.Path(__file__).resolve().parent.parent / "data" / "images" / "bus.jpg"


def _model():
    if not MODEL or not os.path.isfile(MODEL):
        pytest.skip("set RCDL_SUPERPOINT_MODEL to a compiled SuperPoint .rnpu model")
    if not all(hasattr(rcdl, n) for n in
               ("SuperPointConfig", "SuperPointFeatureExtractor", "extract_superpoint_features")):
        pytest.skip("compiled module has no SuperPoint bindings")
    return MODEL


@pytest.fixture(scope="module")
def extractor():
    engine = rcdl.Engine(_model())
    return engine.superpoint_extractor(config=rcdl.SuperPointConfig(top_k=2048))


@pytest.fixture(scope="module")
def bus():
    image = cv2.imread(str(DATA), cv2.IMREAD_COLOR)
    if image is None:
        pytest.skip(f"sample image missing: {DATA}")
    return image


def test_superpoint_features_are_original_pixels_and_reproducible(extractor, bus):
    h, w = bus.shape[:2]
    first = rcdl.extract_superpoint_features(extractor, bus)
    second = rcdl.extract_superpoint_features(extractor, bus)
    assert len(first) == 2048 and first.dim == 256
    xy = first.xy
    assert xy.shape == (2048, 2) and first.scores.shape == (2048,)
    assert first.descriptors.shape == (2048, 256)
    assert np.isfinite(xy).all() and np.isfinite(first.descriptors).all()
    assert xy[:, 0].min() >= 0 and xy[:, 0].max() < w
    assert xy[:, 1].min() >= 0 and xy[:, 1].max() < h
    norms = np.linalg.norm(first.descriptors, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    np.testing.assert_array_equal(first.xy, second.xy)
    np.testing.assert_array_equal(first.scores, second.scores)
    np.testing.assert_array_equal(first.descriptors, second.descriptors)


def test_superpoint_matches_survive_a_known_warp(extractor, bus):
    h, w = bus.shape[:2]
    truth = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), 8.0, 0.9)
    truth[0, 2] += 24.0
    truth[1, 2] += 16.0
    warped = cv2.warpAffine(bus, truth, (w, h), flags=cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_REFLECT)
    fa = rcdl.extract_superpoint_features(extractor, bus)
    fb = rcdl.extract_superpoint_features(extractor, warped)
    pairs, cosines = rcdl.match_features(fa, fb, 0.82)
    assert len(pairs) > 500
    assert float(cosines.min()) >= 0.82

    src = fa.xy[pairs[:, 0]].astype(np.float32)
    dst = fb.xy[pairs[:, 1]].astype(np.float32)
    cv2.setRNGSeed(0)
    estimated, inliers = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=5.0)
    assert estimated is not None and inliers is not None
    mask = inliers.ravel().astype(bool)
    assert mask.sum() > 0 and mask.mean() > 0.95
    np.testing.assert_allclose(estimated, truth, atol=0.05)

    expected = (truth @ np.vstack([src.T, np.ones((1, len(src)))])).T
    got = (estimated @ np.vstack([src.T, np.ones((1, len(src)))])).T
    assert float(np.median(np.linalg.norm(got[mask] - expected[mask], axis=1))) < 1.0
