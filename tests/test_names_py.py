"""Names of pixel formats, codecs and YUV ranges as Python takes them. Needs the module, no board.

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


def test_studio_range_takes_what_a_frame_says():
    yuv = np.random.default_rng(5).integers(0, 256, (72, 64), dtype=np.uint8)

    def rgb(**kw):
        return rcdl.cvt_color(yuv, "nv12", "rgb888", backend="cpu", **kw)[0]

    for matrix in ("auto", "bt601", "bt709"):
        assert np.array_equal(rgb(studio_range="studio", matrix=matrix), rgb(studio_range=True, matrix=matrix))
        assert np.array_equal(rgb(studio_range="full", matrix=matrix), rgb(studio_range=False, matrix=matrix))
        assert np.array_equal(rgb(studio_range="auto", matrix=matrix), rgb(studio_range=None, matrix=matrix))
    assert not np.array_equal(rgb(studio_range="full"), rgb(studio_range="studio"))
    with pytest.raises(ValueError, match="limited"):
        rgb(studio_range="limited")
    with pytest.raises(TypeError):
        rgb(studio_range=1.5)
