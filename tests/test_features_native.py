"""Native C++ sparse-feature / matcher tasks against the numpy reference.

The C++ tasks (``src/tasks/features.cc``) are the production path; the pure-numpy
modules ``python/rcdl/aliked.py`` and ``python/rcdl/matching.py`` are the
floor-1 reference (and the host-testable oracle in tests/test_aliked.py /
tests/test_matching.py). This file pins the compiled ``rcdl_py`` bindings to that
reference on synthetic inputs — no board, no model file.

Needs the compiled ``rcdl_py`` extension (a board build):

    PYTHONPATH=build:python pytest -s tests/test_features_native.py
"""

from __future__ import annotations

import importlib

import numpy as np
import pytest

rcdl_py = pytest.importorskip("rcdl_py")
pytest.importorskip("rcdl")

_aliked = importlib.import_module("rcdl.aliked")
_matching = importlib.import_module("rcdl.matching")


def _maps(seed=0, h=32, w=32, d=128, peaks=((3, 4, 0.9), (20, 25, 0.8))):
    rng = np.random.default_rng(seed)
    sm = rng.uniform(0, 0.2, (1, 1, h, w)).astype(np.float32)
    fm = rng.standard_normal((1, d, h, w)).astype(np.float32)
    for (y, x, s) in peaks:
        sm[0, 0, y, x] = s
    return sm, fm


def _aliked_cfg(top_k=16, nms_kernel=3, thresh=0.0):
    c = rcdl_py.AlikedConfig()
    c.top_k = top_k
    c.nms_kernel = nms_kernel
    c.detection_thresh = thresh
    return c


# --------------------------------------------------------------------------- #
# ALIKED                                                                       #
# --------------------------------------------------------------------------- #
def test_cpp_decode_aliked_matches_python_reference():
    sm, fm = _maps(seed=1, peaks=((7, 9, 0.95),))
    py_cfg = _aliked.AlikedConfig(top_k=16, nms_kernel=3)
    pxy, pscores, pdesc = _aliked.decode_aliked(sm, fm, py_cfg)

    got = rcdl_py.decode_aliked(sm, fm, _aliked_cfg(top_k=16, nms_kernel=3))
    assert len(got) == len(pxy)
    np.testing.assert_allclose(got.xy, pxy, atol=1e-5)
    np.testing.assert_allclose(got.scores, pscores, atol=1e-6)
    np.testing.assert_allclose(got.descriptors, pdesc, atol=1e-5)


def test_cpp_decode_aliked_scale_and_empty():
    sm, fm = _maps(seed=2, peaks=((4, 8, 0.9),))
    got = rcdl_py.decode_aliked(sm, fm, _aliked_cfg(top_k=2, nms_kernel=3), 2.5, 4.0)
    assert len(got) >= 1
    assert got.xy[0][0] == pytest.approx(8 * 2.5)

    empty_sm = np.zeros((1, 1, 16, 16), np.float32)
    empty_fm = np.zeros((1, 32, 16, 16), np.float32)
    none = rcdl_py.decode_aliked(empty_sm, empty_fm,
                                 _aliked_cfg(top_k=10, nms_kernel=3, thresh=0.1))
    assert len(none) == 0


def test_cpp_aliked_preprocess_matches_python_reference():
    rng = np.random.default_rng(7)
    img = rng.integers(0, 255, (300, 500, 3), dtype=np.uint8)
    px, psx, psy = _aliked.preprocess_aliked(img, 640)
    cx, csx, csy = rcdl_py.aliked_preprocess(img, 640)
    assert cx.shape == (1, 3, 640, 640) and cx.dtype == np.float32
    assert csx == pytest.approx(psx) and csy == pytest.approx(psy)
    np.testing.assert_allclose(cx, px, atol=2e-2)   # upscaled: bilinear conventions


# --------------------------------------------------------------------------- #
# LightGlue-family post-processing                                             #
# --------------------------------------------------------------------------- #
def _lg_problem(seed=0, n=10, corr=((2, 7), (4, 1), (6, 6))):
    rng = np.random.default_rng(seed)
    sim = (rng.standard_normal((1, n, n)) * 0.05).astype(np.float32)
    for i, j in corr:
        sim[0, i, j] += 8.0
    z0 = np.full((1, n, 1), 3.0, np.float32)
    z1 = np.full((1, n, 1), 3.0, np.float32)
    return np.ascontiguousarray(sim), z0, z1


def test_cpp_sigmoid_log_double_softmax_matches_reference():
    sim, z0, z1 = _lg_problem(seed=2)
    got = rcdl_py.sigmoid_log_double_softmax(sim, z0, z1)
    ref = _matching.sigmoid_log_double_softmax(sim, z0, z1)
    np.testing.assert_allclose(got, ref, atol=1e-5)


def test_cpp_filter_matches_matches_reference():
    sim, z0, z1 = _lg_problem(seed=3)
    scores = _matching.sigmoid_log_double_softmax(sim, z0, z1)
    gm0, gm1, gs0, gs1 = rcdl_py.filter_matches(scores, 0.1)
    rm0, rm1, rs0, rs1 = _matching.filter_matches(scores, 0.1)
    np.testing.assert_array_equal(gm0, rm0)
    np.testing.assert_array_equal(gm1, rm1)
    np.testing.assert_allclose(gs0, rs0, atol=1e-6)
    np.testing.assert_allclose(gs1, rs1, atol=1e-6)


def test_cpp_log_sinkhorn_matches_reference():
    cost = (np.random.default_rng(7).standard_normal((1, 10, 10)) * 0.05).astype(np.float32)
    cost[0, 3, 8] += 2.0
    got = rcdl_py.log_sinkhorn(cost, 4.4124, 50)
    ref = _matching.log_sinkhorn(cost, 4.4124, 50)
    np.testing.assert_allclose(got, ref, atol=1e-4)


def test_cpp_matcher_config_defaults():
    c = rcdl_py.MatcherConfig()
    assert c.N == 2048
    assert c.filter_threshold == pytest.approx(0.1)
    assert c.sinkhorn_iters == 50
    assert c.sinkhorn_thr == pytest.approx(0.2)
    assert c.bin_score == pytest.approx(4.4124)


# --------------------------------------------------------------------------- #
# Python integration: public names resolve to the native bindings              #
# --------------------------------------------------------------------------- #
def test_cpp_config_keyword_constructors():
    m = rcdl_py.MatcherConfig(N=512, filter_threshold=0.05, sinkhorn_iters=30,
                              sinkhorn_thr=0.3, bin_score=3.0)
    assert m.N == 512
    assert m.filter_threshold == pytest.approx(0.05)
    assert m.sinkhorn_iters == 30
    assert m.sinkhorn_thr == pytest.approx(0.3)
    assert m.bin_score == pytest.approx(3.0)

    a = rcdl_py.AlikedConfig(top_k=1000, nms_kernel=7)
    assert a.top_k == 1000 and a.nms_kernel == 7
    assert a.input_size == 640 and a.descriptor_dim == 128

    s = rcdl_py.SuperPointConfig(detection_thresh=0.01, top_k=512)
    assert s.detection_thresh == pytest.approx(0.01)
    assert s.top_k == 512 and s.nms_radius == 4 and s.remove_borders == 4


def test_cpp_matcher_exposes_array_entry():
    assert hasattr(rcdl_py.Matcher, "match_pair")
    assert hasattr(rcdl_py.Matcher, "match")


def test_package_public_names_resolve_to_native_bindings():
    rcdl = importlib.import_module("rcdl")
    # Models/Configs come from the C++ extension, not the numpy oracle modules.
    assert rcdl.MatcherConfig is rcdl_py.MatcherConfig
    assert rcdl.LightGlueMatcher is rcdl_py.LightGlueMatcher
    assert rcdl.SuperGlueMatcher is rcdl_py.SuperGlueMatcher
    assert rcdl.AlikedConfig is rcdl_py.AlikedConfig
    assert rcdl.AlikedFeatureExtractor is rcdl_py.AlikedFeatureExtractor
    assert rcdl.SuperPointConfig is rcdl_py.SuperPointConfig
    assert rcdl.SuperPointFeatureExtractor is rcdl_py.SuperPointFeatureExtractor
    assert rcdl.aliked_preprocess is rcdl_py.aliked_preprocess
    assert rcdl.sigmoid_log_double_softmax is rcdl_py.sigmoid_log_double_softmax
    assert rcdl.filter_matches is rcdl_py.filter_matches
    assert rcdl.log_sinkhorn is rcdl_py.log_sinkhorn
    # The oracle modules stay importable but are not the public classes.
    assert rcdl.matching.LightGlueMatcher is not rcdl_py.LightGlueMatcher
    assert rcdl.aliked.AlikedFeatureExtractor is not rcdl_py.AlikedFeatureExtractor
