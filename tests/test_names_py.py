"""Names of pixel formats and codecs are taken in any case. Needs the module, no board.

    PYTHONPATH=build:python pytest tests/test_names_py.py
"""

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl", reason="rcdl module not importable (build it first)")

IMG = np.random.default_rng(3).integers(0, 256, (48, 64, 3), dtype=np.uint8)


def test_format_names_in_any_case():
    want, lb, _ = rcdl.letterbox(IMG, 32, 32, src_fmt="bgr888", dst_fmt="rgb888", backend="cpu")
    got, lb2, _ = rcdl.letterbox(IMG, 32, 32, src_fmt="BGR888", dst_fmt="Rgb888", backend="cpu")
    assert got.shape == want.shape == (32, 32, 3) and np.array_equal(got, want) and lb == lb2
    nv12, _ = rcdl.cvt_color(IMG, "BGR888", "NV12", backend="cpu")
    assert nv12.shape == (72, 64)
    gray, _ = rcdl.cvt_color(IMG, "bgr888", "GRAY8", backend="cpu")
    assert gray.shape == (48, 64)


def test_an_unknown_name_is_reported_as_it_was_written():
    with pytest.raises(ValueError, match="Bgr999"):
        rcdl.letterbox(IMG, 32, 32, src_fmt="bgr888", dst_fmt="Bgr999", backend="cpu")
    with pytest.raises(ValueError, match="H.264"):
        rcdl.VideoDecoder(codec="H.264")
    with pytest.raises(ValueError, match="Fastest"):
        rcdl.VideoEncoder(256, 256, rc="Fastest")


@pytest.mark.parametrize("make", [lambda: rcdl.VideoDecoder(codec="H264", format="NV12"),
                                  lambda: rcdl.VideoEncoder(256, 256, codec="H265", format="NV12", rc="CBR"),
                                  lambda: rcdl.JpegDecoder(format="NV12")])
def test_codec_names_in_any_case(make):
    """MediaReader.info["codec"] says "H264". (Without a VPU the constructor fails, but not over a name.)"""
    try:
        make()
    except ValueError as e:
        pytest.fail(str(e))
    except RuntimeError:
        pass


def test_a_frame_has_reset_like_in_cpp():
    assert "release()" in rcdl.VideoFrame.reset.__doc__
