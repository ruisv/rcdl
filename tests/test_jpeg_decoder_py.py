"""The JPEG decoder's pictures against libjpeg's, on the board: grey files, YUV420P output, MJPEG streams.

Before each picture a red and blue one of the same size is decoded and given back, so that the buffer the
next one lands in is not clean: what the VPU does not write shows.

    PYTHONPATH=build:python pytest tests/test_jpeg_decoder_py.py
"""
import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl", reason="build the module on the board first")
cv2 = pytest.importorskip("cv2", reason="OpenCV makes the JPEGs and is what they are compared with")
from test_jpeg_formats import no_vpu_here  # noqa: E402

if not hasattr(rcdl, "JpegDecoder"):
    pytest.skip("built without MPP", allow_module_level=True)
if no_vpu_here():
    pytest.skip("needs the VPU", allow_module_level=True)

SIZES = [(640, 480), (634, 474), (1920, 1080)]  # (the second is smaller than its strides)
SAMPLING = {"4:2:0": 0x221111, "4:2:2": 0x211111, "4:4:4": 0x111111, "4:4:0": 0x121111, "4:1:1": 0x411111}


def jpeg(image, sampling="4:2:0"):
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 92, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, SAMPLING[sampling]])
    assert ok
    return data.tobytes()


def colours(w, h):
    x, y = np.meshgrid(np.linspace(0, 1, w), np.linspace(0, 1, h))
    return np.stack([255 * x, 255 * y, 255 * (1 - x)], -1).astype(np.uint8)


def grey(w, h):
    return colours(w, h)[..., 1]


def red_and_blue(w, h):
    a = np.zeros((h, w, 3), np.uint8)
    a[:, : w // 2], a[:, w // 2:] = (0, 0, 255), (255, 0, 0)
    return jpeg(a)


def planes(frame):
    """Y, U and V of a frame."""
    a, w, h = frame.to_numpy(), frame.width, frame.height
    c = a[h:]
    if frame.format == "yuv420p":
        c = c.reshape(2, h // 2, w // 2)
        return a[:h], c[0], c[1]
    c = c.reshape(h // 2, w // 2, 2)
    first = 0 if frame.format == "nv12" else 1
    return a[:h], c[..., first], c[..., 1 - first]


def decode(decoder, data, dirty=None):
    if dirty is not None:
        decoder.decode(dirty).release()
    frame = decoder.decode(data)
    assert frame is not None
    return frame


def is_grey(frame, image_data):
    want = cv2.imdecode(np.frombuffer(image_data, np.uint8), cv2.IMREAD_GRAYSCALE)
    y, u, v = planes(frame)
    assert np.abs(y.astype(int) - want).max() <= 2
    assert (u == 128).all() and (v == 128).all(), f"chroma {min(u.min(), v.min())}..{max(u.max(), v.max())}"


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("fmt", ["nv12", "nv21", "yuv420p"])
def test_a_grey_jpeg_is_grey(fmt, size):
    decoder, data = rcdl.JpegDecoder(fmt), jpeg(grey(*size))
    frame = decode(decoder, data, red_and_blue(*size))
    assert frame.format == fmt
    is_grey(frame, data)


@pytest.mark.parametrize("backend", ["rga", "cpu"])
def test_the_hardware_sees_the_grey_too(backend):
    """What the CPU wrote has to be in the memory, not only in its cache: RGA reads the memory."""
    if backend == "rga" and not rcdl.rga_available():
        pytest.skip("no RGA")
    decoder, dirty, data = rcdl.JpegDecoder(), red_and_blue(1920, 1080), jpeg(grey(1920, 1080))
    for _ in range(10):
        out = decode(decoder, data, dirty).letterbox(640, 640, backend=backend)
        out = (out[0] if isinstance(out, tuple) else out).astype(int)
        assert (out.max(-1) - out.min(-1)).max() <= 2


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("sampling", list(SAMPLING))
def test_yuv420p_is_planar(sampling, size):
    data, dirty = jpeg(colours(*size), sampling), red_and_blue(*size)
    want = planes(decode(rcdl.JpegDecoder("nv12"), data, dirty))
    frame = decode(rcdl.JpegDecoder("yuv420p"), data, dirty)
    assert frame.format == "yuv420p"
    for got, plane in zip(planes(frame), want):
        assert np.array_equal(got, plane)
    # ... and the NV12 it was compared with is the picture: libjpeg's, as full-range BT.601
    b, g, r = [c.astype(float) for c in np.moveaxis(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), -1, 0)]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    for plane, full in ((want[1], (b - y) / 1.772 + 128), (want[2], (r - y) / 1.402 + 128)):
        h, w = plane.shape
        assert np.abs(plane - full[: 2 * h, : 2 * w].reshape(h, 2, w, 2).mean((1, 3))).mean() < 1


@pytest.mark.parametrize("fmt", ["nv12", "yuv420p"])
@pytest.mark.parametrize("sampling", list(SAMPLING))
@pytest.mark.parametrize("width", [320, 321, 333, 336, 337, 352, 641, 1000, 1009])
def test_every_width(width, sampling, fmt):
    """The blocks of 4:1:1 are 32 pixels wide and the lines a multiple of 16: the first pixels were the end of the
    line before when the width is 1 to 16 more than a multiple of 32."""
    data = jpeg(colours(width, 240), sampling)
    frame = decode(rcdl.JpegDecoder(fmt), data, red_and_blue(width, 240))
    assert (frame.width, frame.height) == (width, 240)
    b, g, r = [c.astype(float) for c in np.moveaxis(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), -1, 0)]
    wide = width // 2 * 2
    y, u, v = planes(frame) if width == wide else (frame.to_numpy()[:240], None, None)
    want = 0.299 * r + 0.587 * g + 0.114 * b
    assert np.abs(y[:, :width] - want).max() <= 6
    if u is not None:
        for plane, full in ((u, (b - want) / 1.772 + 128), (v, (r - want) / 1.402 + 128)):
            assert np.abs(plane - full.reshape(120, 2, width // 2, 2).mean((1, 3))).max() <= 12


def test_a_tiny_file_is_never_refused():
    """The RK3576 refused about one in a thousand of these."""
    decoder = rcdl.JpegDecoder()
    options = [cv2.IMWRITE_JPEG_QUALITY, 60, cv2.IMWRITE_JPEG_OPTIMIZE, 1, cv2.IMWRITE_JPEG_RST_INTERVAL, 3]
    data = cv2.imencode(".jpg", grey(96, 16), options)[1].tobytes()
    assert len(data) < 400
    dirty, first = red_and_blue(96, 16), None
    for _ in range(6000):
        decoder.decode(dirty).release()
        frame = decoder.decode(data)
        assert frame is not None, "refused"
        first = frame.to_numpy().copy() if first is None else first
        assert np.array_equal(frame.to_numpy(), first)
        frame.release()


@pytest.mark.parametrize("fmt", ["nv12", "yuv420p"])
@pytest.mark.parametrize("how", ["VideoDecoder", "MediaReader"])
def test_a_stream_may_change_between_grey_and_colour(how, fmt, tmp_path):
    w, h = 640, 480
    images = [red_and_blue(w, h), jpeg(grey(w, h)), jpeg(colours(w, h)), jpeg(grey(w, h)), red_and_blue(w, h)] * 3
    if how == "MediaReader":
        if not getattr(rcdl, "media_io_available", lambda: False)():
            pytest.skip("built without FFmpeg")
        path = tmp_path / "a.mjpeg"
        path.write_bytes(b"".join(images))
        frames = iter(rcdl.MediaReader(str(path), format=fmt))
    else:
        def fed():
            decoder = rcdl.VideoDecoder("mjpeg", format=fmt)
            for data in images:
                assert decoder.feed(data)
                yield decoder.receive(500)
        frames = fed()
    single, n = rcdl.JpegDecoder("nv12"), 0
    for data, frame in zip(images, frames):
        assert frame.format == fmt
        if n % 5 in (1, 3):
            is_grey(frame, data)
        else:
            assert all(np.array_equal(a, b) for a, b in zip(planes(frame), planes(decode(single, data))))
        frame.release()
        n += 1
    assert n == len(images)


@pytest.mark.parametrize("size", [(321, 240), (333, 235)])
@pytest.mark.parametrize("colour", [True, False])
def test_an_odd_width_keeps_both_planes_and_the_rest_is_grey(size, colour):
    w, h = size
    frame = rcdl.JpegDecoder("yuv420p").decode(jpeg((colours if colour else grey)(w, h)))
    assert frame is not None
    tight = frame.to_numpy()
    full = frame.to_numpy(keep_stride=True)
    ws, hs = frame.width_stride, frame.height_stride
    assert tight.shape == (h + h // 2, w)
    assert np.array_equal(tight[:h], full[:h, :w])
    uv = full[hs:].reshape(2, hs // 2, ws // 2)
    used = uv[:, :h // 2, :w // 2].ravel()
    chroma = tight[h:].ravel()
    assert np.array_equal(chroma[:used.size], used)
    assert chroma.size - used.size == h // 2
    assert (chroma[used.size:] == 128).all()
    frame.release()
