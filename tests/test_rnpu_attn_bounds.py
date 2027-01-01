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
