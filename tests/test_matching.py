"""Fixed-shape matcher tasks: LightGlue / MINIMA-LightGlue / LoMa / SuperGlue.

These are pure-numpy post-processors (``python/rcdl/matching.py``) that turn a
fixed-shape NPU graph's outputs into correspondences. The post-processing is the
published math (LightGlue's log-assignment head, SuperGlue's log-space Sinkhorn),
so it is testable on the host with a floor-1 numpy oracle. Nothing here needs the
compiled ``rcdl_py`` extension, a board, or a ``.rnpu`` model.

Two post-processing families:
  * LightGlue / MINIMA-LightGlue / LoMa -> ``sigmoid_log_double_softmax`` +
    ``filter_matches``;
  * SuperGlue -> ``log_sinkhorn`` (50 iters) + mutual nearest neighbour.

The engine-facing wrappers ``LightGlueMatcher`` / ``SuperGlueMatcher`` are
exercised with a mock engine, checking the 6-input fixed-shape feed and the
pack -> infer -> postprocess chain.

    PYTHONPATH=build:python pytest -s tests/test_matching.py
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_HERE = Path(__file__).resolve().parent
_matching = Path(_HERE).parents[0] / "python" / "rcdl" / "matching.py"


@pytest.fixture(scope="session")
def m():
    """Load rcdl.matching directly (pure numpy), skipping the package __init__.

    The package ``__init__`` imports the compiled ``rcdl_py`` extension which is
    only present on a board build; the post-processing module itself has no such
    dependency, so we load the file in isolation to keep the tests host-runnable.
    """
    spec = importlib.util.spec_from_file_location("rcdl_matching", str(_matching))
    mod = importlib.util.module_from_spec(spec)
    sys.modules["rcdl_matching"] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- #
# Floor-1 independent oracle (mirrors the published reference math)            #
# --------------------------------------------------------------------------- #
def _o_logsigmoid(x):
    x = np.asarray(x, dtype=np.float32)
    return np.where(x >= 0.0, -np.log1p(np.exp(-x)), x - np.log1p(np.exp(x)))


def _o_log_softmax(x, axis):
    x = np.asarray(x, dtype=np.float32)
    x = x - x.max(axis=axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=axis, keepdims=True))


def _o_slds(sim, z0, z1):
    """Oracle ``sigmoid_log_double_softmax`` — builds [B, M+1, N+1]."""
    sim = np.asarray(sim, np.float32)
    z0 = np.asarray(z0, np.float32).reshape(1, -1)
    z1 = np.asarray(z1, np.float32).reshape(1, -1)
    b, m, n = sim.shape
    cert = _o_logsigmoid(z0)[:, :, None] + _o_logsigmoid(z1)[:, None, :]
    s0 = _o_log_softmax(sim, -1)
    s1 = _o_log_softmax(sim.transpose(0, 2, 1), -1).transpose(0, 2, 1)
    scores = np.zeros((b, m + 1, n + 1), np.float32)
    scores[:, :m, :n] = s0 + s1 + cert
    scores[:, :-1, -1] = _o_logsigmoid(-z0)      # dustbin column
    scores[:, -1, :-1] = _o_logsigmoid(-z1)      # dustbin row
    return scores


def _o_filter(scores, th):
    """Oracle ``filter_matches`` -> (m0, m1, ms0, ms1)."""
    scores = np.asarray(scores, np.float32)
    b = scores.shape[0]
    s = scores[:, :-1, :-1]
    M, N = s.shape[1], s.shape[2]
    max_n = s.max(axis=-1)
    max_m = s.max(axis=-2)
    m0 = s.argmax(axis=-1)
    m1 = s.argmax(axis=-2)
    idx0 = np.arange(M)[None, :]
    idx1 = np.arange(N)[None, :]
    mutual0 = idx0 == np.take_along_axis(m1, m0, axis=1)
    mutual1 = idx1 == np.take_along_axis(m0, m1, axis=1)
    ms0 = np.where(mutual0, np.exp(max_n), np.zeros_like(max_n))
    ms1 = np.where(mutual1, np.take_along_axis(ms0, m1, axis=1), np.zeros_like(max_n))
    valid0 = mutual0 & (ms0 > th)
    valid1 = mutual1 & np.take_along_axis(valid0, m1, axis=1)
    return (np.where(valid0, m0, -1), np.where(valid1, m1, -1), ms0, ms1)


def _o_logsumexp(x, axis):
    x = np.asarray(x, np.float32)
    xm = x.max(axis=axis, keepdims=True)
    return xm + np.log(np.exp(x - xm).sum(axis=axis, keepdims=True))


def _o_sinkhorn(cost, bin_score, iters):
    """Oracle ``log_sinkhorn`` — the reference SuperGlue dustbin assignment."""
    cost = np.asarray(cost, np.float32)
    b, m, n = cost.shape
    alpha = np.full((b, 1, 1), bin_score, np.float32)
    coupl = np.zeros((b, m + 1, n + 1), np.float32)
    coupl[:, :m, :n] = cost
    coupl[:, :m, n:] = alpha
    coupl[:, m:, :n] = alpha
    coupl[:, m:, n:] = alpha
    norm = -np.log(np.float32(m) + np.float32(n))
    log_mu = np.concatenate([
        np.full((1, m), norm, np.float32),
        np.full((1, 1), np.log(np.float32(n)), np.float32) + norm,
    ], axis=-1)
    log_nu = np.concatenate([
        np.full((1, n), norm, np.float32),
        np.full((1, 1), np.log(np.float32(m)), np.float32) + norm,
    ], axis=-1)
    u = np.zeros_like(log_mu)
    v = np.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - _o_logsumexp(coupl + v[:, None, :], axis=-1)[:, :, 0]
        v = log_nu - _o_logsumexp(coupl + u[:, :, None], axis=-2)[:, 0, :]
    return coupl + u[:, :, None] + v[:, None, :] - norm


def _o_mutual_nn(scores, thr):
    b, m, n = scores.shape
    max0 = scores.max(axis=-1)
    max1 = scores.max(axis=-2)
    m0 = scores.argmax(axis=-1)
    m1 = scores.argmax(axis=-2)
    mutual0 = np.arange(m)[None, :] == np.take_along_axis(m1, m0, axis=1)
    mutual1 = np.arange(n)[None, :] == np.take_along_axis(m0, m1, axis=1)
    ms0 = np.where(mutual0, np.exp(max0), 0.0)
    ms1 = np.where(mutual1, np.take_along_axis(ms0, m1, axis=1), 0.0)
    valid0 = mutual0 & (ms0 > thr)
    valid1 = mutual1 & np.take_along_axis(valid0, m1, axis=1)
    return (np.where(valid0, m0, -1), np.where(valid1, m1, -1), ms0, ms1)


# --------------------------------------------------------------------------- #
# normalize_keypoints / pad_to_length                                          #
# --------------------------------------------------------------------------- #
def test_normalize_keypoints_center_and_scale(m):
    # size=(width=640, height=480); shift=(320,240); scale=max/2=320
    k = np.array([[0.0, 0.0], [640.0, 480.0], [320.0, 240.0]], np.float32)
    got = m.normalize_keypoints(k, (640, 480))
    expect = np.array([[-1.0, -0.75], [1.0, 0.75], [0.0, 0.0]], np.float32)
    np.testing.assert_allclose(got, expect, atol=1e-6)
    # max axis drives the scale even when width > height
    got2 = m.normalize_keypoints(np.array([[0.0, 0.0], [800.0, 100.0]], np.float32), (800, 600))
    np.testing.assert_allclose(got2, np.array([[-1.0, -0.75], [1.0, -0.5]], np.float32), atol=1e-6)


def test_pad_to_length_short_pads_with_ones(m):
    x = np.random.default_rng(0).standard_normal((4, 256)).astype(np.float32)
    y, valid = m.pad_to_length(x, 6)
    assert y.shape == (6, 256)
    assert valid.shape == (6, 1)
    np.testing.assert_allclose(y[:4], x)
    np.testing.assert_allclose(y[4:], 1.0)          # padding is ones, not zeros
    np.testing.assert_allclose(valid[:4, 0], 1.0)
    np.testing.assert_allclose(valid[4:, 0], 0.0)


def test_pad_to_length_long_truncates_and_fully_valid(m):
    x = np.random.default_rng(1).standard_normal((10, 64)).astype(np.float32)
    y, valid = m.pad_to_length(x, 6)
    assert y.shape == (6, 64)
    np.testing.assert_allclose(y, x[:6])
    np.testing.assert_allclose(valid, 1.0)


# --------------------------------------------------------------------------- #
# LightGlue family: sigmoid_log_double_softmax + filter_matches               #
# --------------------------------------------------------------------------- #
def _lg_problem(seed=0, n=8, d=256, corr=((1, 3), (5, 2)), shift=0.05,
                boost=8.0, z_val=3.0):
    """Craft sim/z0/z1 so that ``corr`` pairs are the intended correspondences.

    ``z_val`` is a constant positive certainty logit so ``logsigmoid(z)`` ~ 0
    (as in a confident LightGlue forward), and ``boost`` is the score margin
    that makes the intended cell dominate both its row and its column.
    """
    rng = np.random.default_rng(seed)
    sim = (rng.standard_normal((1, n, n)) * shift).astype(np.float32)
    for i, j in corr:
        sim[0, i, j] += boost
    z0 = np.full((1, n, 1), z_val, np.float32)
    z1 = np.full((1, n, 1), z_val, np.float32)
    sim = np.ascontiguousarray(sim)
    return sim, z0, z1


def test_slds_matches_the_oracle(m):
    sim, z0, z1 = _lg_problem(seed=2, n=10, corr=((2, 7), (4, 1), (6, 6)))
    got = m.sigmoid_log_double_softmax(sim, z0, z1)
    ref = _o_slds(sim, z0, z1)
    # The active M x N region must agree exactly; the dustbin corner is a
    # convention detail that filter_matches never reads.
    np.testing.assert_allclose(got[:, :-1, :-1], ref[:, :-1, :-1], atol=1e-5)
    # last column = logsigmoid(-z0), last row = logsigmoid(-z1)
    z0r = np.asarray(z0, np.float32).reshape(1, -1)
    z1r = np.asarray(z1, np.float32).reshape(1, -1)
    np.testing.assert_allclose(got[:, :-1, -1], _o_logsigmoid(-z0r), atol=1e-6)
    np.testing.assert_allclose(got[:, -1, :-1], _o_logsigmoid(-z1r), atol=1e-6)


def test_filter_matches_matches_the_oracle(m):
    sim, z0, z1 = _lg_problem(seed=3, n=12, corr=((0, 0), (3, 9), (8, 5), (9, 2)))
    s = m.sigmoid_log_double_softmax(sim, z0, z1)
    m0, m1, ms0, ms1 = m.filter_matches(s, 0.1)
    rm0, rm1, rms0, rms1 = _o_filter(s, 0.1)
    np.testing.assert_array_equal(m0, rm0)
    np.testing.assert_array_equal(m1, rm1)
    np.testing.assert_allclose(ms0, rms0, atol=1e-6)
    np.testing.assert_allclose(ms1, rms1, atol=1e-6)


def test_crafted_correspondences_are_retrieved(m):
    sim, z0, z1 = _lg_problem(seed=4, n=16, corr=((1, 3), (5, 2), (9, 11)))
    s = m.sigmoid_log_double_softmax(sim, z0, z1)
    m0, m1, ms0, _ = m.filter_matches(s, 0.1)
    pairs = np.stack([np.where(m0[0] > -1)[0], m0[0][m0[0] > -1]], axis=-1)
    got = set(map(tuple, pairs))
    for i, j in ((1, 3), (5, 2), (9, 11)):
        assert (i, j) in got, f"expected correspondence ({i},{j}) missing"


def test_matches_never_point_at_the_dustbin(m):
    """filter_matches returns indices into the M x N active grid only; the
    added dustbin column/row must never be surfaced as a matched index."""
    sim, z0, z1 = _lg_problem(seed=5, n=6, corr=((2, 2),))
    s = m.sigmoid_log_double_softmax(sim, z0, z1)
    m0, m1, _, _ = m.filter_matches(s, 0.1)
    for col in m0[0][m0[0] > -1]:
        assert 0 <= col < sim.shape[2]      # m0 indexes the N columns (descriptors1)
    for row in m1[0][m1[0] > -1]:
        assert 0 <= row < sim.shape[1]      # m1 indexes the M rows (descriptors0)


# --------------------------------------------------------------------------- #
# SuperGlue family: log_sinkhorn + mutual nearest neighbour                    #
# --------------------------------------------------------------------------- #
def test_log_sinkhorn_matches_the_oracle(m):
    cost = (np.random.default_rng(7).standard_normal((1, 10, 10)) * 0.05).astype(np.float32)
    cost[0, 3, 8] += 2.0
    got = m.log_sinkhorn(cost, 4.4124, 50)
    ref = _o_sinkhorn(cost, 4.4124, 50)
    np.testing.assert_allclose(got, ref, atol=1e-4)


def test_sinkhorn_assigns_strongest_cell(m):
    cost = (np.random.default_rng(8).standard_normal((1, 12, 12)) * 0.05).astype(np.float32)
    cost[0, 5, 7] += 3.0
    tot = m.log_sinkhorn(cost, 4.4124, 50)
    s = tot[:, :-1, :-1][0]
    assert np.unravel_index(np.argmax(s), s.shape) == (5, 7)


def test_mutual_nn_matches_the_oracle(m):
    scores = m.log_sinkhorn(
        np.asarray([[[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]], np.float32),
        4.4124, 10)
    out0, out1, ms0, ms1 = m._mutual_nn(scores, 0.2)
    r0, r1, rs0, rs1 = _o_mutual_nn(scores, 0.2)
    np.testing.assert_array_equal(out0, r0)
    np.testing.assert_array_equal(out1, r1)
    np.testing.assert_allclose(ms0, rs0, atol=1e-6)


# --------------------------------------------------------------------------- #
# Engine-bound wrappers with a mock engine                                     #
# --------------------------------------------------------------------------- #
class _MockEngine:
    def __init__(self, outs):
        self._outs = outs
        self.feeds = []

    def infer(self, feed):
        self.feeds.append(feed)
        return self._outs


def _mk(m, kind, n=16, d=256, corr=((1, 3), (5, 2))):
    rng = np.random.default_rng(9)
    desc0 = rng.standard_normal((n, d)).astype(np.float32)
    desc1 = rng.standard_normal((n, d)).astype(np.float32)
    kpts0 = (rng.standard_normal((n, 2)) * 100).astype(np.float32)
    kpts1 = (rng.standard_normal((n, 2)) * 100).astype(np.float32)
    if kind == "lightglue":
        sim = (rng.standard_normal((1, n, n)) * 0.05).astype(np.float32)
        for i, j in corr:
            sim[0, i, j] += 8.0
        z0 = np.full((1, n, 1), 3.0, np.float32)
        z1 = np.full((1, n, 1), 3.0, np.float32)
        outs = [sim, z0, z1]
    else:  # superglue
        cost = (rng.standard_normal((1, n, n)) * 0.05).astype(np.float32)
        for i, j in corr:
            cost[0, i, j] += 8.0
        outs = [cost]
    return desc0, desc1, kpts0, kpts1, outs


def test_lightglue_matcher_feed_is_fixed_shape(m):
    desc0, desc1, kpts0, kpts1, outs = _mk(m, "lightglue")
    eng = _MockEngine(outs)
    matcher = m.LightGlueMatcher(eng, m.MatcherConfig(N=16))
    # kpts extend beyond N? no; keep N=16 equals the count so nothing truncates
    pairs, _ = matcher.match_pair(desc0, kpts0, (640, 480), desc1, kpts1, (800, 600))
    feed = eng.feeds[-1]
    assert len(feed) == 6
    for t in feed:
        assert t.dtype == np.float32
    # [desc0, desc1, kpts0, kpts1, valid0, valid1]
    assert feed[0].shape == (1, 16, 256)
    assert feed[2].shape == (1, 16, 2)
    assert feed[4].shape == (1, 16, 1)
    # keypoints are normalized to [-1, 1]
    assert abs(float(feed[2].max())) <= 1.0 + 1e-3
    assert abs(float(feed[3].max())) <= 1.0 + 1e-3
    # the intended correspondences survive
    got = set(map(tuple, pairs))
    for i, j in ((1, 3), (5, 2)):
        assert (i, j) in got


def test_lightglue_matcher_truncates_oversize(m):
    desc0, desc1, kpts0, kpts1, outs = _mk(m, "lightglue", n=32, d=256)
    eng = _MockEngine(outs)
    matcher = m.LightGlueMatcher(eng, m.MatcherConfig(N=16))
    # 32 keypoints -> truncated to N=16; the packed postprocess should be well-formed
    pairs, scores = matcher.match_pair(desc0, kpts0, (640, 480), desc1, kpts1, (800, 600))
    assert pairs.shape[1] == 2
    assert scores.shape[0] == pairs.shape[0]


def test_superglue_matcher_feed_and_match(m):
    desc0, desc1, kpts0, kpts1, outs = _mk(m, "superglue", n=16)
    eng = _MockEngine(outs)
    matcher = m.SuperGlueMatcher(eng, m.MatcherConfig(N=16, sinkhorn_thr=0.2))
    pairs, _ = matcher.match_pair(desc0, kpts0, (640, 480), desc1, kpts1, (800, 600))
    feed = eng.feeds[-1]
    assert len(feed) == 6
    assert feed[0].shape == (1, 16, 256)
    got = set(map(tuple, pairs))
    for i, j in ((1, 3), (5, 2)):
        assert (i, j) in got


def test_free_function_convenience_paths(m):
    desc0, desc1, kpts0, kpts1, outs = _mk(m, "lightglue")
    eng = _MockEngine(outs)
    p1, _ = m.match_lightglue(eng, desc0, kpts0, (640, 480), desc1, kpts1, (800, 600))
    p2, _ = m.match_lightglue(eng, desc0, kpts0, (640, 480), desc1, kpts1, (800, 600),
                              m.MatcherConfig(N=16))
    assert p1.shape == p2.shape


def test_empty_descriptor_set_yields_no_matches(m):
    desc0 = np.zeros((0, 256), np.float32)
    desc1 = np.zeros((0, 256), np.float32)
    kpts0 = np.zeros((0, 2), np.float32)
    kpts1 = np.zeros((0, 2), np.float32)
    eng = _MockEngine([np.zeros((1, 1, 1), np.float32),
                       np.zeros((1, 1, 1), np.float32),
                       np.zeros((1, 1, 1), np.float32)])
    matcher = m.LightGlueMatcher(eng, m.MatcherConfig(N=1))
    pairs, scores = matcher.match_pair(desc0, kpts0, (640, 480), desc1, kpts1, (800, 600))
    assert len(pairs) == 0 and len(scores) == 0
