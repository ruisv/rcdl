"""EdgeTAM's bookkeeping with numpy: which frames a tracked frame attends to,
and which of the decoder's masks it keeps (no board, no model).

    PYTHONPATH=build:python pytest tests/test_video_tracker.py
"""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")


def test_memory_slots():
    """Slot 0 the prompted frame; slot k the frame 7 - k back, from frame 1."""
    assert rcdl.tracker_memory_frames(1) == [0, -1, -1, -1, -1, -1, -1]
    assert rcdl.tracker_memory_frames(3) == [0, -1, -1, -1, -1, 1, 2]
    assert rcdl.tracker_memory_frames(20) == [0, 14, 15, 16, 17, 18, 19]


def test_pointer_frames():
    """The prompted frame's pointer, then the fifteen latest frames'."""
    assert rcdl.tracker_pointer_frames(1) == [0]
    assert rcdl.tracker_pointer_frames(4) == [0, 3, 2, 1]
    assert rcdl.tracker_pointer_frames(40) == [0] + list(range(39, 24, -1))


def test_mask_choice():
    rng = np.random.default_rng(0)
    masks = rng.standard_normal((4, 16, 16)).astype(np.float32)
    iou = np.array([0.9, 0.2, 0.7, 0.4], np.float32)
    assert rcdl.tracker_choose_mask(masks, iou, True) == 2  # (a click: the best of 1..3)
    stable = masks.copy()
    stable[0] = np.where(masks[0] > 0, 5.0, -5.0)  # (no logit near 0: stable)
    assert rcdl.tracker_choose_mask(stable, iou, False) == 0
    shaky = masks.copy()
    shaky[0] = 0.01  # (all within the band: unstable)
    shaky[0, :8] = 1.0
    assert rcdl.tracker_choose_mask(shaky, iou, False) == 2
