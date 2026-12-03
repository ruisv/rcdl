"""Stereo decoding with numpy: a model's disparity in source pixels, and
depth from disparity (no board, no model).

    PYTHONPATH=build:python pytest tests/test_stereo.py
"""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")


def test_disparity_in_source_pixels():
    """A pair stretched from 1280 x 768 onto a 640 x 384 input: a disparity
    of 3 input pixels is 6 source pixels, the map at the source size."""
    d = np.full((1, 1, 384, 640), 3.0, np.float32)
    m = rcdl.decode_disparity(d, 640, 1280, 768)
    assert (m.width, m.height) == (1280, 768)
    assert np.allclose(m.data, 6.0)
    assert (m.vmin, m.vmax) == pytest.approx((6.0, 6.0))


def test_disparity_at_the_input_size_is_the_map():
    d = (np.arange(4 * 6, dtype=np.float32).reshape(4, 6)) / 4
    m = rcdl.decode_disparity(d, 6, 6, 4)
    assert np.array_equal(m.data, d)
    assert (m.vmin, m.vmax) == pytest.approx((0.0, 23 / 4))


def test_depth_from_disparity():
    """f B / d, in the baseline's units; no depth where the disparity is under
    the minimum."""
    d = rcdl.decode_disparity(np.array([[0.0, 0.4, 2.0, 4.0]], np.float32), 4, 4, 1)
    z = rcdl.disparity_to_depth(d, 100.0, 0.12)
    assert np.allclose(z.data, [[0.0, 0.0, 6.0, 3.0]])
    assert (z.vmin, z.vmax) == pytest.approx((3.0, 6.0))
    z = rcdl.disparity_to_depth(d, 100.0, 0.12, min_disparity=0.25)
    assert np.allclose(z.data, [[0.0, 30.0, 6.0, 3.0]])
