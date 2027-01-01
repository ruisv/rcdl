"""RCDL ALIKED task: NPU backbone + CPU peak/descriptor decode.

The ALIKED backbone exported for the board is denormalized to a **dense** map:
after the network it already upsampled to the input resolution, so a single
forward returns

    score_map   [1, 1, H, W]    float32, in [0, 1]
    feature_map [1, D, H, W]    float32, per-pixel 128-d descriptors

(there is no 65-way reject bin and no 8x8 cell scatter — every spatial position
is already a candidate). The NPU only computes those two maps; the peak
selection (NMS), top-k and descriptor sampling stay on the CPU, exactly like the
SuperPoint/XFeat tasks. ``decode_aliked`` is a faithful numpy re-implementation
of that CPU stage, so it is host-testable without a board (see
tests/test_aliked.py).

The module is pure numpy over the raw engine outputs: it needs no torch and no
``rcdl_py`` beyond ``Engine`` for the ``AlikedFeatureExtractor`` wrapper.

NOTE: this module is the reference oracle, not the public API. ``rcdl``
re-exports the native C++ ALIKED task (``aliked_preprocess`` / ``decode_aliked``
/ ``AlikedFeatureExtractor`` in ``rcdl_py``); the numpy code here is kept so
tests and the board scripts can cross-check the compiled path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

__all__ = [
    "AlikedConfig",
    "preprocess_aliked",
    "decode_aliked",
    "AlikedFeatureExtractor",
    "aliked_extractor",
]


@dataclass
class AlikedConfig:
    """Knobs for the ALIKED task.

    ``top_k`` caps the number of keypoints; ``nms_kernel`` is the odd square
    window used for non-max suppression; ``detection_thresh`` is the minimum
    score; ``input_size`` is the square the image is resized to before the
    backbone (the exported model is fixed at 640).
    """

    top_k: int = 2000
    nms_kernel: int = 5
    detection_thresh: float = 0.0
    input_size: int = 640
    descriptor_dim: int = 128


def preprocess_aliked(bgr: np.ndarray, size: int = 640) -> np.ndarray:
    """Turn a BGR uint8 HxWx3 image into the model's [1,3,size,size] float input.

    The exported ALIKED model expects an RGB float tensor scaled to [0, 1] and a
    fixed square spatial size (``size``). Returns ``(tensor, sx, sy)`` where
    ``sx``/``sy`` map model pixels back to original image pixels.
    """
    from PIL import Image

    img = np.asarray(bgr, dtype=np.uint8)
    h, w = img.shape[:2]
    sx, sy = w / size, h / size
    img = np.asarray(Image.fromarray(bgr).resize((size, size), Image.BILINEAR))
    rgb = img[:, :, ::-1].astype(np.float32) / 255.0     # BGR -> RGB, scale [0,1]
    rgb = np.ascontiguousarray(rgb).transpose(2, 0, 1)[None]  # [1,3,size,size]
    return rgb, sx, sy


def _local_max(arr: np.ndarray, k: int) -> np.ndarray:
    """Boolean mask of pixels equal to their ``k``x``k`` window max (pure numpy)."""
    if k <= 1:
        return np.ones_like(arr, dtype=bool)
    r = k // 2
    padded = np.pad(arr, r, mode="edge")
    h, w = arr.shape
    flat_max = np.maximum.reduce([
        padded[dy:dy + h, dx:dx + w]
        for dy in range(k) for dx in range(k)
    ])
    return arr == flat_max


def decode_aliked(score_map: np.ndarray, feature_map: np.ndarray,
                  config: AlikedConfig | None = None,
                  scale: Sequence[float] = (1.0, 1.0)):
    """Decode dense ALIKED maps into keypoints / scores / descriptors.

    ``score_map`` [1,1,H,W] and ``feature_map`` [1,D,H,W]. ``scale`` is
    ``(sx, sy)`` mapping model pixels to original image pixels. Returns
    ``(xy, scores, descriptors)``: ``xy`` [K,2] original pixels, ``scores`` [K,],
    ``descriptors`` [K,D] L2-normalized, in descending score order.
    """
    config = config if config is not None else AlikedConfig()
    sm = np.asarray(score_map, dtype=np.float32)
    fm = np.asarray(feature_map, dtype=np.float32)
    if sm.ndim == 4:
        sm = sm[0, 0]
    if fm.ndim == 4:
        fm = fm[0]
    d, h, w = fm.shape
    sx, sy = float(scale[0]), float(scale[1])

    mask = _local_max(sm, config.nms_kernel) & (sm >= config.detection_thresh)
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return (np.zeros((0, 2), np.float32), np.zeros((0,), np.float32),
                np.zeros((0, d), np.float32))

    scores = sm[ys, xs].astype(np.float32)
    order = np.argsort(-scores)[: config.top_k]
    ys, xs = ys[order], xs[order]
    scores = scores[order]

    desc = fm[:, ys, xs].T.astype(np.float32)          # [K, D]
    norm = np.linalg.norm(desc, axis=1, keepdims=True)
    desc = desc / np.maximum(norm, 1e-6)

    xy = np.stack([xs * sx, ys * sy], axis=1).astype(np.float32)
    return xy, scores, desc


class AlikedFeatureExtractor:
    """ALIKED backbone through an ``rcdl.Engine`` + CPU decode.

    ``extract(bgr)`` resizes/normalizes the BGR image, runs the backbone with
    ``engine.infer``, decodes the dense maps and returns an object with
    ``xy`` / ``scores`` / ``descriptors`` (original image pixels).
    """

    def __init__(self, engine, config: Optional[AlikedConfig] = None):
        self.engine = engine
        self.config = config if config is not None else AlikedConfig()

    def extract(self, bgr: np.ndarray):
        img = np.ascontiguousarray(bgr)
        if img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
            raise ValueError("extract: expected HxWx3 uint8 BGR image")
        x, sx, sy = preprocess_aliked(img, self.config.input_size)
        outs = self.engine.infer([np.ascontiguousarray(x)])
        xy, scores, desc = decode_aliked(outs[0], outs[1], self.config, (sx, sy))
        return _AlikedFeatures(xy, scores, desc)


class _AlikedFeatures:
    """Minimal feature-set result: ``xy``, ``scores``, ``descriptors``."""

    __slots__ = ("xy", "scores", "descriptors")

    def __init__(self, xy, scores, descriptors):
        self.xy = xy
        self.scores = scores
        self.descriptors = descriptors


def aliked_extractor(engine, config: Optional[AlikedConfig] = None) -> AlikedFeatureExtractor:
    """Wrap an ``Engine`` opened on the ALIKED backbone into an extractor."""
    return AlikedFeatureExtractor(engine, config)
