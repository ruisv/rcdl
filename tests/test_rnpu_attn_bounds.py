# SPDX-License-Identifier: Apache-2.0
"""The NPU attention planner's row geometry (`scripts/rnpu/npu.py::attn_hw`).

The DPU's attention scores are one row of pixels, M queries wide; past the width
register (8191) the compiler refuses to build the fused attention Op and the
softmax stays on the CPU. The two attention-projection map models here
(GroundingDINO tiny / MM-Grounding-DINO) use M = 13294, which is why the review
broke out the fusion as un-implemented: `attn_hw` returns None for them.

These tests pin the boundary so a later "query column-band split" (which would
make M > 8191 legal) has a precise contract to extend. They only call the pure
helper; no board or model is loaded."""
import pytest

pytest.importorskip("onnx")
from rnpu import npu  # noqa: E402


@pytest.mark.parametrize("m, expect", [
    (2, (1, 2)),
    (256, (1, 256)),
    (8191, (1, 8191)),
    (8192, None),
    (13294, None),      # GroundingDINO tiny / MM-Grounding-DINO image tokens
    (1, None),
    (0, None),
])
def test_attn_hw_boundary(m, expect):
    assert npu.attn_hw(m) == expect


# The query column-band split (attn_bands) makes M > 8191 legal while keeping
# every band a valid attn_hw row (2..8191). Nothing may change for M <= 8191.
@pytest.mark.parametrize("m, expect", [
    (13294, [(0, 6647), (6647, 6647)]),          # GroundingDINO tiny / MM image tokens
    (8192, [(0, 4096), (4096, 4096)]),
    (16383, [(0, 5461), (5461, 5461), (10922, 5461)]),
    (8191, [(0, 8191)]),
    (400, [(0, 400)]),
    (2, [(0, 2)]),
    (1, None),
    (0, None),
])
def test_attn_bands_boundary(m, expect):
    assert npu.attn_bands(m) == expect


@pytest.mark.parametrize("m", [2, 400, 8191, 8192, 13294, 16383])
def test_attn_bands_every_band_is_legal(m):
    """Each band is a legal attn_hw row (attn_hw(bw) is not None) and the bands
    cover [0, M) exactly and without overlap."""
    bands = npu.attn_bands(m)
    assert bands is not None
    start = 0
    for s0, bw in bands:
        assert s0 == start
        assert 2 <= bw <= 8191
        assert npu.attn_hw(bw) is not None
        start += bw
    assert start == m
