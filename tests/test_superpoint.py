"""SuperPoint decode + matching: RCDL's C++ against a numpy oracle.

SuperPoint's sparse head is a chain of conventions that are easy to get subtly
wrong and still look plausible:

  * softmax is over all 65 bins; the 65th is a reject bin that never becomes a
    keypoint but still takes probability mass
  * cell channel c owns pixel (c//8, c%8) of its 8x8 block
  * simple NMS is a max-pool maximum mask followed by TWO suppression passes
  * border removal happens BEFORE thresholding and top-k
  * descriptors are sampled BILINEARLY with align_corners=True after the dense
    map is L2-normalized, then each sampled descriptor is normalized again
  * keypoints map to the source image with the reference half-pixel convention
    (p + 0.5) * scale - 0.5

Pure numpy plus the compiled module: no board, no ``.onnx`` / ``.rnpu``.

    PYTHONPATH=build:python pytest -s tests/test_superpoint.py
"""

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")

FH, FW = 8, 10            # 64 x 80 full-resolution grid
IN_H, IN_W = FH * 8, FW * 8


def _have():
    if not all(hasattr(rcdl, n) for n in (
        "decode_superpoint", "superpoint_preprocess", "SuperPointConfig",
        "SuperPointFeatureExtractor", "extract_superpoint_features",
    )):
        pytest.skip("SuperPoint bindings not exposed")


def _cfg(thresh=0.0005, nms=4, border=4, top_k=2048):
    c = rcdl.SuperPointConfig()
    c.detection_thresh = thresh
    c.nms_radius = nms
    c.remove_borders = border
    c.top_k = top_k
    return c


# --------------------------------------------------------------------------- #
# Oracle — mirrors the SuperPoint section of src/tasks/features.cc            #
# --------------------------------------------------------------------------- #
def _bilinear(planes, gx, gy):
    """Sample [C,h,w] at source-grid coordinates (gx,gy); zero outside."""
    c, h, w = planes.shape
    x0, y0 = int(np.floor(gx)), int(np.floor(gy))
    fx, fy = gx - x0, gy - y0
    weights = [(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy]
    xs, ys = [x0, x0 + 1, x0, x0 + 1], [y0, y0, y0 + 1, y0 + 1]
    out = np.zeros(c, np.float64)
    for wgt, sx, sy in zip(weights, xs, ys):
        if wgt == 0.0:
            continue
        if 0 <= sx < w and 0 <= sy < h:
            out += wgt * planes[:, sy, sx]
    return out


def _max_pool(x, r):
    from numpy.lib.stride_tricks import sliding_window_view
    p = np.pad(x, r, mode="constant", constant_values=-np.inf)
    return sliding_window_view(p, (2 * r + 1, 2 * r + 1)).max(axis=(-1, -2))


def _simple_nms(scores, radius):
    zeros = np.zeros_like(scores)
    max_mask = scores == _max_pool(scores, radius)
    for _ in range(2):
        supp_mask = _max_pool(max_mask.astype(np.float32), radius) > 0
        supp_scores = np.where(supp_mask, zeros, scores)
        new_max_mask = supp_scores == _max_pool(supp_scores, radius)
        max_mask = max_mask | (new_max_mask & (~supp_mask))
    return np.where(max_mask, scores, zeros)


def oracle_decode(logits, desc, cfg=None, scale=(1.0, 1.0)):
    thresh = 0.0005 if cfg is None else cfg.detection_thresh
    radius = 4 if cfg is None else cfg.nms_radius
    border = 4 if cfg is None else cfg.remove_borders
    top_k = 2048 if cfg is None else cfg.top_k
    _, fh, fw = logits.shape
    in_h, in_w = fh * 8, fw * 8

    # softmax over all 65 bins, keep 64, scatter to full resolution
    e = np.exp(logits - logits.max(axis=0, keepdims=True))
    p = e / e.sum(axis=0, keepdims=True)
    full = np.zeros((in_h, in_w), dtype=np.float64)
    for ch in range(64):
        full[ch // 8::8, ch % 8::8] = p[ch]

    scores = _simple_nms(full, radius)

    if border > 0:
        if border * 2 >= in_h or border * 2 >= in_w:
            scores[:] = -1
        else:
            scores[:border] = -1
            scores[-border:] = -1
            scores[:, :border] = -1
            scores[:, -border:] = -1

    ys, xs = np.where(scores > thresh)
    cands = [(float(scores[y, x]), int(x), int(y)) for y, x in zip(ys, xs)]
    # The reference only calls torch.topk when there are more candidates than
    # max_num_keypoints; otherwise keypoints stay in torch.where() row-major
    # order. top_k_keypoints() returns the arrays untouched in that case.
    if top_k > 0 and len(cands) > top_k:
        cands.sort(key=lambda t: -t[0])
        cands = cands[:top_k]

    nrm = desc / np.maximum(np.linalg.norm(desc, axis=0, keepdims=True), 1e-12)
    xy, ds = [], []
    s_list = []
    for s, px, py in cands:
        gx = (px - 3.5) * (fw - 1) / (in_w - 4.5)
        gy = (py - 3.5) * (fh - 1) / (in_h - 4.5)
        d = _bilinear(nrm, gx, gy)
        d = d / max(np.linalg.norm(d), 1e-12)
        xy.append(((px + 0.5) * scale[0] - 0.5, (py + 0.5) * scale[1] - 0.5))
        s_list.append(s)
        ds.append(d)
    return (np.array(xy, np.float64).reshape(-1, 2), np.array(s_list, np.float64),
            np.array(ds, np.float64).reshape(-1, 256))


def _maps(seed=0, peaks=None):
    rng = np.random.default_rng(seed)
    fh, fw = FH, FW
    logits = (rng.standard_normal((65, fh, fw)) * 0.5).astype(np.float32)
    logits[64] += 3.0                       # reject bin usually wins, as in a real map
    desc = rng.standard_normal((256, fh, fw)).astype(np.float32)
    for ch, gy, gx, val in (peaks or []):
        logits[ch, gy, gx] = val
    return logits, desc


# --------------------------------------------------------------------------- #
# Decode                                                                       #
# --------------------------------------------------------------------------- #
def test_peak_pixel_and_half_pixel_mapping():
    """Channel c of a cell owns pixel (c//8, c%8). Channel (dy=3,dx=5) of cell
    (4,6) is pixel (x=53, y=35); with scale 2.5/4.0 it maps to
    ((53.5)*2.5-0.5, (35.5)*4.0-0.5)."""
    _have()
    logits, desc = _maps(1, [(8 * 3 + 5, 4, 6, 12.0)])
    got = rcdl.decode_superpoint(logits, desc, _cfg(top_k=64), 2.5, 4.0)
    assert len(got) > 0
    best = got.xy[int(np.argmax(got.scores))]
    assert best[0] == pytest.approx(53.5 * 2.5 - 0.5, abs=1e-3)
    assert best[1] == pytest.approx(35.5 * 4.0 - 0.5, abs=1e-3)


def test_matches_the_numpy_oracle():
    _have()
    logits, desc = _maps(2, [(7, 1, 1, 9.0), (20, 3, 4, 8.0), (63, 6, 8, 10.0), (33, 2, 7, 7.0)])
    got = rcdl.decode_superpoint(logits, desc, _cfg(), 1.0, 1.0)
    xy, scores, ds = oracle_decode(logits, desc)
    assert len(got) == len(xy) > 0
    np.testing.assert_allclose(got.xy, xy.astype(np.float32), atol=2e-4)
    np.testing.assert_allclose(got.scores, scores, rtol=1e-5, atol=1e-7)
    # 256-D descriptors; cosine should be 1 for the same point.
    cos = np.sum(got.descriptors.astype(np.float64) * ds, axis=1)
    np.testing.assert_allclose(cos, 1.0, atol=2e-4)


def test_descriptors_are_unit_length_256d_and_accept_batched_maps():
    _have()
    logits, desc = _maps(3, [(0, 2, 2, 12.0), (40, 5, 5, 11.0)])
    got = rcdl.decode_superpoint(logits, desc)
    assert got.descriptors.shape[1] == 256
    np.testing.assert_allclose(np.linalg.norm(got.descriptors, axis=1), 1.0, atol=1e-5)
    # [1,C,H,W] maps are accepted and decode identically.
    got4 = rcdl.decode_superpoint(logits[None], desc[None])
    np.testing.assert_array_equal(got.xy, got4.xy)
    np.testing.assert_allclose(got.descriptors, got4.descriptors, atol=1e-6)


def test_bilinear_not_nearest_sampling():
    """Pin the sampler: when the map is normalized random noise, a nearest
    sample gets a different descriptor than the bilinear oracle."""
    _have()
    logits, desc = _maps(4, [(11, 2, 2, 12.0), (52, 5, 7, 11.0)])
    got = rcdl.decode_superpoint(logits, desc)
    nrm = desc / np.maximum(np.linalg.norm(desc, axis=0, keepdims=True), 1e-12)
    x, y = got.xy[0]
    px, py = x, y                                    # scale 1: x = (px+0.5)-0.5
    gx = (px - 3.5) * (FW - 1) / (IN_W - 4.5)
    gy = (py - 3.5) * (FH - 1) / (IN_H - 4.5)
    bilinear = _bilinear(nrm, gx, gy)
    bilinear /= np.linalg.norm(bilinear)
    nearest = nrm[:, int(round(gy)), int(round(gx))]
    nearest = nearest / np.linalg.norm(nearest)
    cos_bilinear = float(got.descriptors[0].astype(np.float64) @ bilinear)
    cos_nearest = float(got.descriptors[0].astype(np.float64) @ nearest)
    assert cos_bilinear == pytest.approx(1.0, abs=2e-4)
    assert cos_nearest < 0.9999


def test_reject_bin_only_lowers_scores():
    _have()
    logits, desc = _maps(5, [(30, 3, 3, 12.0)])
    low = rcdl.decode_superpoint(logits, desc)
    logits2 = logits.copy()
    logits2[64] += 4.0
    high = rcdl.decode_superpoint(logits2, desc)
    assert len(high) <= len(low)
    if len(high):
        assert high.scores.max() < low.scores.max()


def test_nms_suppresses_adjacent_pixels_within_radius():
    _have()
    logits, desc = _maps(6, [(0, 4, 4, 12.0), (1, 4, 4, 11.5)])   # (32,32) and (33,32)
    cfg = _cfg(thresh=0.05, top_k=4096)
    got = rcdl.decode_superpoint(logits, desc, cfg)
    near = [(x, y) for x, y in got.xy if abs(x - 32) <= 4 and abs(y - 32) <= 4]
    assert len(near) == 1, near

    # 12 pixels apart (same row, adjacent cells, dx=4) -> both survive.
    far_logits, far_desc = _maps(6, [(0, 4, 4, 12.0), (4, 4, 5, 11.5)])  # (32,32) and (44,32)
    got = rcdl.decode_superpoint(far_logits, far_desc, cfg)
    xs = {tuple(np.round(x, 2)) for x in got.xy}
    assert (32.0, 32.0) in xs and (44.0, 32.0) in xs


def test_top_k_keeps_the_highest_scores_in_order():
    _have()
    peaks = [(i * 3, i % FH, i % FW, 12.0 - i * 0.1) for i in range(12)]
    logits, desc = _maps(7, peaks)
    allk = rcdl.decode_superpoint(logits, desc, _cfg(thresh=0.01, top_k=0))
    top5 = rcdl.decode_superpoint(logits, desc, _cfg(thresh=0.01, top_k=5))
    assert len(top5) == 5
    best = np.sort(allk.scores)[::-1][:5]
    np.testing.assert_allclose(top5.scores, best, rtol=1e-6)
    assert np.all(np.diff(top5.scores) <= 1e-7)


def test_border_removal_is_before_threshold_and_top_k():
    _have()
    logits, desc = _maps(8, [(0, 0, 0, 12.0), (0, 1, 0, 11.0), (63, 7, 9, 10.0)])
    got = rcdl.decode_superpoint(logits, desc, _cfg(thresh=0.0001, border=6, top_k=4096))
    assert len(got) > 0
    assert np.all(got.xy[:, 0] >= 6 - 1e-3) and np.all(got.xy[:, 0] <= IN_W - 1 - 6 + 1e-3)
    assert np.all(got.xy[:, 1] >= 6 - 1e-3) and np.all(got.xy[:, 1] <= IN_H - 1 - 6 + 1e-3)
    # border=0 keeps the corner peak (pixel (0,0) -> 0.0, 0.0 in source coords).
    free = rcdl.decode_superpoint(logits, desc, _cfg(thresh=0.05, border=0, top_k=64))
    assert tuple(np.round(free.xy[0], 3)) == (0.0, 0.0)


def test_bad_shapes_and_negative_radius_are_rejected():
    _have()
    logits, desc = _maps(9)
    with pytest.raises(Exception):
        rcdl.decode_superpoint(logits[:64], desc)                       # 64 not 65
    with pytest.raises(Exception):
        rcdl.decode_superpoint(logits, desc[:255])                      # 255 not 256
    with pytest.raises(Exception):
        rcdl.decode_superpoint(logits, desc[:, :FH - 1])                # mismatched grid
    with pytest.raises(Exception):
        rcdl.decode_superpoint(logits, desc, _cfg(nms=-1))


# --------------------------------------------------------------------------- #
# Preprocessing                                                                #
# --------------------------------------------------------------------------- #
def oracle_preprocess(bgr, in_w, in_h):
    h, w = bgr.shape[:2]
    rx, ry = w / in_w, h / in_h
    out = np.zeros((in_h, in_w), np.float64)
    b, g, r = bgr[..., 0].astype(np.float64), bgr[..., 1].astype(np.float64), bgr[..., 2].astype(np.float64)
    luma = 0.114 * b + 0.587 * g + 0.299 * r
    for oy in range(in_h):
        sy = np.clip((oy + 0.5) * ry - 0.5, 0.0, h - 1.0)
        y0 = int(sy)
        y1 = min(y0 + 1, h - 1)
        wy = sy - y0
        for ox in range(in_w):
            sx = np.clip((ox + 0.5) * rx - 0.5, 0.0, w - 1.0)
            x0 = int(sx)
            x1 = min(x0 + 1, w - 1)
            wx = sx - x0
            out[oy, ox] = (1 - wy) * ((1 - wx) * luma[y0, x0] + wx * luma[y0, x1]) + \
                          wy * ((1 - wx) * luma[y1, x0] + wx * luma[y1, x1])
    return out / 255.0, w / in_w, h / in_h


def test_preprocess_matches_oracle_and_maps_scales():
    _have()
    rng = np.random.default_rng(11)
    img = rng.integers(0, 256, (23, 17, 3), dtype=np.uint8)
    inp, sx, sy = rcdl.superpoint_preprocess(img, 32, 24)
    ref, rsx, rsy = oracle_preprocess(img, 32, 24)
    assert inp.shape == (1, 1, 24, 32)
    assert sx == pytest.approx(rsx) and sy == pytest.approx(rsy)
    np.testing.assert_allclose(inp[0, 0], ref, atol=2e-5)


def test_preprocess_uses_luma_not_channel_mean_or_bgr_swap():
    _have()
    blue = np.zeros((16, 16, 3), np.uint8)
    blue[..., 0] = 255                       # BGR pure blue
    red = np.zeros((16, 16, 3), np.uint8)
    red[..., 2] = 255                        # BGR pure red
    ib, _, _ = rcdl.superpoint_preprocess(blue, 16, 16)
    ir, _, _ = rcdl.superpoint_preprocess(red, 16, 16)
    assert ib[0, 0].mean() == pytest.approx(0.114, abs=1e-3)
    assert ir[0, 0].mean() == pytest.approx(0.299, abs=1e-3)


def test_bad_preprocess_input_is_rejected():
    _have()
    with pytest.raises(Exception):
        rcdl.superpoint_preprocess(np.zeros((8, 8, 4), np.uint8), 8, 8)
    with pytest.raises(Exception):
        rcdl.superpoint_preprocess(np.zeros((8, 8, 3), np.float32), 8, 8)
