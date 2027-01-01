"""Shared matcher tasks: LightGlue / MINIMA-LightGlue / LoMa and SuperGlue.

These run on top of the ``rcdl.Engine`` generic path. They share a 6-input,
fixed-shape protocol (pad every descriptor / keypoint set to N; ``valid`` marks
the real ones) and differ only in the compiled graph's outputs and the CPU
post-processing that turns those outputs into correspondences:

    LightGlue / MINIMA-LightGlue / LoMa
        out: sim [1,N,N], z0 [1,N,1], z1 [1,N,1]
        post: sigmoid_log_double_softmax + filter_matches
        (the same math as kornia/LightGlue's log-assignment head)
    SuperGlue
        out: cost [1,N,N]
        post: log_sinkhorn(50 iterations) + mutual nearest neighbour
        (the "dustbin" sinkhorn assignment of SuperGlue; the learned bin_score
         is a scalar shipped in a companion ``.npy`` beside the model)

Both post-processors are faithful numpy re-implementations of the published
code, so they are testable on the host against the reference outputs (see
tests/test_matching.py). Everything here is pure numpy: no torch.

NOTE: this module is the reference oracle, not the public API. ``rcdl``
re-exports the native C++ matcher tasks (``LightGlueMatcher`` / ``SuperGlueMatcher``
/ ``MatcherConfig`` in ``rcdl_py``); the numpy helpers here are kept
so tests and the board scripts can cross-check the compiled path.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "MatcherConfig",
    "normalize_keypoints",
    "pad_to_length",
    "sigmoid_log_double_softmax",
    "filter_matches",
    "log_sinkhorn",
    "match_lightglue",
    "match_superglue",
    "LightGlueMatcher",
    "SuperGlueMatcher",
]


# --------------------------------------------------------------------------- #
# matcher configuration
# --------------------------------------------------------------------------- #
@dataclass
class MatcherConfig:
    """Knobs shared by every fixed-shape matcher task.

    ``N`` is the fixed padded width of the compiled model (it must be >= the
    number of keypoints actually extracted, or the packing truncates). The
    ``filter_threshold`` is LightGlue's match gate; the ``sinkhorn_iters`` /
    ``sinkhorn_thr`` are SuperGlue's.
    """

    N: int = 2048
    filter_threshold: float = 0.1      # LightGlue / LoMa / MINIMA-LightGlue
    sinkhorn_iters: int = 50           # SuperGlue
    sinkhorn_thr: float = 0.2          # SuperGlue
    bin_score: float = 4.4124          # SuperGlue's learned dustbin score


# --------------------------------------------------------------------------- #
# geometry + packing
# --------------------------------------------------------------------------- #
def normalize_keypoints(kpts: np.ndarray, size: Sequence[float]) -> np.ndarray:
    """Normalize (..., K, 2) keypoints to [-1, 1] like the reference.

    ``size`` is ``(width, height)`` in the SAME pixels the keypoints are in
    (original image pixels). The reference divides by ``size/2`` and scales by
    ``max(size)/2``.
    """
    kpts = np.asarray(kpts, dtype=np.float32)
    size = np.asarray(size, dtype=np.float32)
    shift = size / 2.0                       # (2,)
    scale = size.max(-1) / 2.0               # scalar
    return (kpts - shift) / scale


def pad_to_length(x: np.ndarray, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Pad ``x`` (..., K, D) to (..., length, D) with ones.

    Returns ``(y, valid)`` where ``valid`` is (..., length, 1) float32, 1 for
    real keypoints and 0 for padding. If ``x`` already has >= ``length`` rows it
    is truncated and marked fully valid, matching the "fixed shape" export.
    """
    x = np.asarray(x, dtype=np.float32)
    if length <= x.shape[-2]:
        y = x[..., :length, :]
        valid = np.ones(y.shape[:-1] + (1,), dtype=np.float32)
        return y, valid
    pad = np.ones(x.shape[:-2] + (length - x.shape[-2], x.shape[-1]), dtype=np.float32)
    y = np.concatenate([x, pad], axis=-2)
    valid = np.zeros(y.shape[:-1] + (1,), dtype=np.float32)
    valid[..., : x.shape[-2], :] = 1.0
    return y, valid


# --------------------------------------------------------------------------- #
# numerically-stable primitives
# --------------------------------------------------------------------------- #
def _log_softmax(x: np.ndarray, axis: int) -> np.ndarray:
    x = x - x.max(axis=axis, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=axis, keepdims=True))


def _logsigmoid(x: np.ndarray) -> np.ndarray:
    """log(sigmoid(x)), stable for both large |x|."""
    x = np.asarray(x, dtype=np.float32)
    return np.where(x >= 0.0, -np.log1p(np.exp(-x)), x - np.log1p(np.exp(x)))


def _logsumexp(x: np.ndarray, axis: int) -> np.ndarray:
    return x.max(axis=axis, keepdims=True) + np.log(
        np.exp(x - x.max(axis=axis, keepdims=True)).sum(axis=axis, keepdims=True)
    )


# --------------------------------------------------------------------------- #
# LightGlue / LoMa / MINIMA-LightGlue post-processing
# --------------------------------------------------------------------------- #
def sigmoid_log_double_softmax(sim: np.ndarray, z0: np.ndarray, z1: np.ndarray) -> np.ndarray:
    """Create the log assignment matrix from logits and similarity.

    ``sim`` [1, M, N]; ``z0`` [1, M, 1]; ``z1`` [1, N, 1] -> [1, M+1, N+1].
    """
    z0 = np.asarray(z0, dtype=np.float32).reshape(1, -1)   # [1, M]
    z1 = np.asarray(z1, dtype=np.float32).reshape(1, -1)   # [1, N]
    b, m, n = sim.shape
    certainties = _logsigmoid(z0)[:, :, None] + _logsigmoid(z1)[:, None, :]  # [1, M, N]
    scores0 = _log_softmax(sim, axis=-1)
    scores1 = _log_softmax(sim.transpose(0, 2, 1), axis=-1).transpose(0, 2, 1)
    scores = np.zeros((b, m + 1, n + 1), dtype=np.float32)
    scores[:, :m, :n] = scores0 + scores1 + certainties
    scores[:, :-1, -1] = _logsigmoid(-z0)
    scores[:, -1, :-1] = _logsigmoid(-z1)
    return scores


def filter_matches(scores: np.ndarray, th: float):
    """Obtain matches from a log assignment matrix [B, M+1, N+1].

    Returns ``(m0, m1, mscores0, mscores1)`` where m0 is (B, M) with -1 for an
    unmatched row, m1 (B, N) likewise; mscores0 (B, M) / mscores1 (B, N) hold the
    mutual probability.
    """
    scores = np.asarray(scores, dtype=np.float32)
    b = scores.shape[0]
    s = scores[:, :-1, :-1]                       # [B, M, N]
    M, N = s.shape[1], s.shape[2]
    max_along_n = s.max(axis=-1)                  # [B, M]
    max_along_m = s.max(axis=-2)                  # [B, N]
    m0 = s.argmax(axis=-1)                        # [B, M] best col
    m1 = s.argmax(axis=-2)                        # [B, N] best row
    idx0 = np.arange(M)[None, :]                  # [1, M]
    idx1 = np.arange(N)[None, :]                  # [1, N]
    mutual0 = idx0 == np.take_along_axis(m1, m0, axis=1)      # [B, M]
    mutual1 = idx1 == np.take_along_axis(m0, m1, axis=1)      # [B, N]
    max0_exp = np.exp(max_along_n)                # [B, M]
    zero = np.zeros_like(max0_exp)
    mscores0 = np.where(mutual0, max0_exp, zero)              # [B, M]
    mscores1 = np.where(mutual1, np.take_along_axis(mscores0, m1, axis=1), zero)  # [B, N]
    valid0 = mutual0 & (mscores0 > th)
    valid1 = mutual1 & np.take_along_axis(valid0, m1, axis=1)
    m0 = np.where(valid0, m0, -1)
    m1 = np.where(valid1, m1, -1)
    return m0, m1, mscores0, mscores1


# --------------------------------------------------------------------------- #
# SuperGlue post-processing
# --------------------------------------------------------------------------- #
def log_sinkhorn(cost: np.ndarray, bin_score: float, iters: int = 50) -> np.ndarray:
    """SuperGlue's log-space sinkhorn assignment on a [B, M, N] cost matrix."""
    cost = np.asarray(cost, dtype=np.float32)
    b, m, n = cost.shape
    alpha = np.full((b, 1, 1), bin_score, dtype=np.float32)
    couplings = np.zeros((b, m + 1, n + 1), dtype=np.float32)
    couplings[:, :m, :n] = cost
    couplings[:, :m, n:] = alpha
    couplings[:, m:, :n] = alpha
    couplings[:, m:, n:] = alpha
    norm = -np.log(np.float32(m) + np.float32(n))           # scalar
    log_mu = np.concatenate([
        np.full((1, m), norm, dtype=np.float32),
        np.full((1, 1), np.log(np.float32(n)), dtype=np.float32) + norm,
    ], axis=-1)                                             # [1, M+1]
    log_nu = np.concatenate([
        np.full((1, n), norm, dtype=np.float32),
        np.full((1, 1), np.log(np.float32(m)), dtype=np.float32) + norm,
    ], axis=-1)                                             # [1, N+1]
    u = np.zeros_like(log_mu)
    v = np.zeros_like(log_nu)
    for _ in range(iters):
        u = log_mu - _logsumexp(couplings + v[:, None, :], axis=-1)[:, :, 0]
        v = log_nu - _logsumexp(couplings + u[:, :, None], axis=-2)[:, 0, :]
    return couplings + u[:, :, None] + v[:, None, :] - norm


def _mutual_nn(scores: np.ndarray, thr: float):
    """Mutual nearest-neighbour filtering on a [B, M, N] assignment score matrix."""
    b, m, n = scores.shape
    max0 = scores.max(axis=-1)         # [B, M]
    max1 = scores.max(axis=-2)         # [B, N]
    m0 = scores.argmax(axis=-1)        # [B, M]
    m1 = scores.argmax(axis=-2)        # [B, N]
    mutual0 = np.arange(m)[None, :] == np.take_along_axis(m1, m0, axis=1)
    mutual1 = np.arange(n)[None, :] == np.take_along_axis(m0, m1, axis=1)
    ms0 = np.where(mutual0, np.exp(max0), 0.0)
    ms1 = np.where(mutual1, np.take_along_axis(ms0, m1, axis=1), 0.0)
    valid0 = mutual0 & (ms0 > thr)
    valid1 = mutual1 & np.take_along_axis(valid0, m1, axis=1)
    out0 = np.where(valid0, m0, -1)
    out1 = np.where(valid1, m1, -1)
    return out0, out1, ms0, ms1


# --------------------------------------------------------------------------- #
# Engine-bound matcher tasks
# --------------------------------------------------------------------------- #
class _MatcherBase:
    """Common engine+packing logic for the fixed-shape matcher tasks.

    Subclasses define ``_feed`` (build the 6-input list from descriptor/keypoint
    sets and their sizes) and ``_postprocess`` (turn the engine outputs into
    correspondences).
    """

    def __init__(self, engine, config: Optional[MatcherConfig] = None):
        self.engine = engine
        self.config = config if config is not None else MatcherConfig()

    @staticmethod
    def _pack(desc: np.ndarray, kpts: np.ndarray, size: Sequence[float], N: int):
        """Pack one side into the fixed-shape [1, N, *] protocol.

        ``desc`` / ``kpts`` may be [K, D] / [K, 2] or already batched
        [1, K, D] / [1, K, 2]. The returned tensors always carry the leading
        batch dim: [1, N, D], [1, N, 2], [1, N, 1].
        """
        desc = np.ascontiguousarray(np.asarray(desc, dtype=np.float32))
        kpts = np.ascontiguousarray(np.asarray(kpts, dtype=np.float32))
        d, v = pad_to_length(desc, N)                       # [N, D] / [1, N, D], [N, 1]
        kp, _ = pad_to_length(kpts, N)                      # [N, 2] (padded with ones)
        kp = normalize_keypoints(kp.reshape(N, 2), size)    # [N, 2]
        # normalize cloud: ensure a leading batch dim on every tensor
        d = d[None] if d.ndim == 2 else d
        v = v[None] if v.ndim == 2 else v
        kp = kp[None] if kp.ndim == 2 else kp
        return d, kp, v

    def match_pair(self, desc0, kpts0, size0, desc1, kpts1, size1):
        """Return ((M,2) int32 index pairs, (M,) scores)."""
        if len(desc0) == 0 or len(desc1) == 0:
            return np.zeros((0, 2), np.int32), np.zeros((0,), np.float32)
        feed = self._feed(desc0, kpts0, size0, desc1, kpts1, size1)
        outs = self.engine.infer(feed)
        return self._postprocess(outs, len(desc0), len(desc1))


class LightGlueMatcher(_MatcherBase):
    """LightGlue / MINIMA-LightGlue / LoMa: sim + z0 + z1 -> log-double-softmax matches."""

    def _feed(self, desc0, kpts0, size0, desc1, kpts1, size1):
        N = self.config.N
        d0, k0, v0 = self._pack(desc0, kpts0, size0, N)
        d1, k1, v1 = self._pack(desc1, kpts1, size1, N)
        return [np.ascontiguousarray(a) for a in (d0, d1, k0, k1, v0, v1)]

    def _postprocess(self, outs, n0, n1):
        sim = np.asarray(outs[0], dtype=np.float32)          # [1, N, N]
        z0 = np.asarray(outs[1], dtype=np.float32)           # [1, N, 1]
        z1 = np.asarray(outs[2], dtype=np.float32)           # [1, N, 1]
        m0, m1, ms0, _ = filter_matches(
            sigmoid_log_double_softmax(sim[:, :n0, :n1], z0[:, :n0], z1[:, :n1]),
            self.config.filter_threshold,
        )
        valid = m0[0] > -1
        pairs = np.stack([
            np.where(valid)[0].astype(np.int32),
            m0[0][valid].astype(np.int32),
        ], axis=-1)
        scores = ms0[0][valid].astype(np.float32)
        return pairs, scores


class SuperGlueMatcher(_MatcherBase):
    """SuperGlue: cost -> log_sinkhorn -> mutual nearest neighbour."""

    def _feed(self, desc0, kpts0, size0, desc1, kpts1, size1):
        N = self.config.N
        d0, k0, v0 = self._pack(desc0, kpts0, size0, N)
        d1, k1, v1 = self._pack(desc1, kpts1, size1, N)
        return [np.ascontiguousarray(a) for a in (d0, d1, k0, k1, v0, v1)]

    def _postprocess(self, outs, n0, n1):
        cost = np.asarray(outs[0], dtype=np.float32)         # [1, N, N]
        total = log_sinkhorn(cost[:, :n0, :n1], self.config.bin_score,
                             self.config.sinkhorn_iters)
        scores = total[:, :-1, :-1]
        out0, _, ms0, _ = _mutual_nn(scores, self.config.sinkhorn_thr)
        valid = out0[0] > -1
        pairs = np.stack([
            np.where(valid)[0].astype(np.int32),
            out0[0][valid].astype(np.int32),
        ], axis=-1)
        sc = ms0[0][valid].astype(np.float32)
        return pairs, sc


# --------------------------------------------------------------------------- #
# free-function convenience path
# --------------------------------------------------------------------------- #
def match_lightglue(engine, desc0, kpts0, size0, desc1, kpts1, size1,
                    config: Optional[MatcherConfig] = None):
    """One LightGlue/LoMa/MINIMA pair through an Engine -> (pairs, scores)."""
    return LightGlueMatcher(engine, config).match_pair(
        desc0, kpts0, size0, desc1, kpts1, size1)


def match_superglue(engine, desc0, kpts0, size0, desc1, kpts1, size1,
                    config: Optional[MatcherConfig] = None):
    """One SuperGlue pair through an Engine -> (pairs, scores)."""
    return SuperGlueMatcher(engine, config).match_pair(
        desc0, kpts0, size0, desc1, kpts1, size1)
