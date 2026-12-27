"""JPEG from each of the eight pixel formats: the picture in the file is the one that was given.

MPP can accept an unsupported input as YUV420P or time out on direct grayscale input, so a file that
exists, or has a plausible size, says nothing. Without a VPU a stand-in for MPP shows what the unit would be given, by
the rules of both chips; on a board the file is decoded in software."""
import io
import os
import platform
import shutil
import subprocess
import sys

import numpy as np
import pytest

rcdl = pytest.importorskip("rcdl")


def no_vpu_here():
    return not os.path.exists("/dev/mpp_service")


HERE = os.path.dirname(os.path.abspath(__file__))
FORMATS = ["nv12", "nv21", "yuv420p", "gray8", "rgb888", "bgr888", "rgba8888", "bgra8888"]


def picture(w, h):
    """Blocks of 16 x 16 in strong colours, RGB. No two channels alike, so an exchange of any two shows."""
    c = np.array([[230, 20, 40], [15, 200, 60], [30, 50, 220], [240, 240, 10], [0, 0, 0], [255, 255, 255], [250, 120, 0],
                  [90, 10, 160]], np.uint8)
    y, x = np.mgrid[0:h, 0:w] // 16
    return c[(x + 3 * y) % len(c)]


def yuv(rgb):
    """Full-range BT.601, as a JPEG file has it: Y, and U and V of every second pixel."""
    r, g, b = (rgb[..., i].astype(float) for i in range(3))
    u, v = 128 - 0.168736 * r - 0.331264 * g + 0.5 * b, 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
    return [np.clip(np.rint(p), 0, 255).astype(np.uint8) for p in (0.299 * r + 0.587 * g + 0.114 * b, u[::2, ::2], v[::2, ::2])]


def packed(rgb, fmt):
    """The picture as bytes of that format."""
    if fmt[:3] in ("rgb", "bgr"):
        p = rgb if fmt.startswith("rgb") else rgb[..., ::-1]
        return np.ascontiguousarray(p if "a" not in fmt else np.dstack([p, np.full(p.shape[:2], 255, np.uint8)]))
    y, u, v = yuv(rgb)
    if fmt == "gray8":
        return y
    chroma = {"nv12": np.dstack([u, v]), "nv21": np.dstack([v, u])}.get(fmt)
    return np.concatenate([y.ravel(), chroma.ravel()] if chroma is not None else [y.ravel(), u.ravel(), v.ravel()])


SIZES = [(192, 128), (200, 120), (71, 53)]
CASES = [(f, w, h) for f in FORMATS for w, h in SIZES if w % 2 == 0 or f[:3] in ("rgb", "bgr", "gra")]

ENCODE = """
import sys, numpy as np, rcdl
fmt, w, h, src, out, how = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), np.load(sys.argv[4]), sys.argv[5], sys.argv[6]
if how == "jpeg":
    data = [rcdl.JpegEncoder(w, h, format=fmt).encode(src, fmt=fmt) for _ in range(2)][1]
else:
    e = rcdl.VideoEncoder(w, h, codec="mjpeg", format=fmt)
    assert e.feed(src, w, h, fmt=fmt)
    data = e.receive(1000)
open(out, "wb").write(data)
"""


@pytest.fixture(scope="module")
def stand_in(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc")
    inc = [p for p in (os.path.join(sys.prefix, "include"), "/usr/include") if os.path.exists(p + "/rockchip/rk_mpi.h")]
    if cc is None or not inc or platform.machine() != "aarch64" or not sys.platform.startswith("linux"):
        pytest.skip("needs aarch64 Linux, a C compiler and MPP's headers")
    so = tmp_path_factory.mktemp("jpeg") / "unit.so"
    subprocess.run([cc, "-O1", "-w", "-shared", "-fPIC", "-I", inc[0], "-o", so, os.path.join(HERE, "native", "jpeg_unit_stand_in.c")],
                   check=True)

    def run(code, *args, chip="rk3588", **env):
        return subprocess.run([sys.executable, "-c", code, *map(str, args)], capture_output=True, text=True, timeout=120,
                              env=dict(os.environ, LD_PRELOAD=f"{so} {os.environ.get('LD_PRELOAD', '')}",
                                       STAND_IN_CHIP=chip, **env))
    return run


@pytest.mark.parametrize("how", ["jpeg", "video"])
@pytest.mark.parametrize("chip", ["rk3588", "rk3576"])
@pytest.mark.parametrize("fmt,w,h", CASES)
def test_the_unit_is_given_the_picture(stand_in, tmp_path, fmt, w, h, chip, how):
    rgb = picture(w, h)
    np.save(tmp_path / "src.npy", packed(rgb, fmt))
    r = stand_in(ENCODE, fmt, w, h, tmp_path / "src.npy", tmp_path / "out", how, chip=chip)
    assert r.returncode == 0, r.stderr[-2000:]
    head, _, body = (tmp_path / "out").read_bytes().partition(b"\n")
    assert head.split() == [str(w).encode(), str(h).encode()]
    want = yuv(rgb)
    if fmt == "gray8":
        want[1:] = [np.full_like(c, 128) for c in want[1:]]
    at = 0
    for name, c in zip("YUV", want):
        got = np.frombuffer(body, np.uint8, c.size, at).reshape(c.shape)
        at += c.size
        off = np.abs(got.astype(int) - c)
        assert off.max() <= 2, f"{name}: {off.max()} off at {np.unravel_index(off.argmax(), off.shape)}"
    assert at == len(body)


@pytest.mark.skipif(no_vpu_here(), reason="no VPU here")
@pytest.mark.parametrize("how", ["jpeg", "video"])
@pytest.mark.parametrize("fmt,w,h", CASES)
def test_the_file_shows_the_picture(tmp_path, fmt, w, h, how):
    try:
        from PIL import Image
        load = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))  # noqa: E731
    except ImportError:
        cv2 = pytest.importorskip("cv2", reason="needs Pillow or OpenCV to decode in software")
        load = lambda b: cv2.imdecode(np.frombuffer(b, np.uint8), cv2.IMREAD_COLOR)[..., ::-1]  # noqa: E731
    rgb = picture(w, h)
    np.save(tmp_path / "src.npy", packed(rgb, fmt))
    r = subprocess.run([sys.executable, "-c", ENCODE, fmt, str(w), str(h), str(tmp_path / "src.npy"), str(tmp_path / "out"), how],
                       capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr[-2000:]
    got = load((tmp_path / "out").read_bytes()).astype(int)
    assert got.shape == (h, w, 3)
    want = np.repeat(yuv(rgb)[0][..., None], 3, axis=2) if fmt == "gray8" else rgb
    # Each block's middle, away from what the code and the chroma do to its edges.
    for y in range(0, h - 15, 16):
        for x in range(0, w - 15, 16):
            a, b = (p[y + 5:y + 11, x + 5:x + 11].reshape(-1, 3).mean(0) for p in (got, want))
            assert np.abs(a - b).max() <= 12, f"block {x // 16}, {y // 16}: {a.round()} for {b}"


@pytest.mark.skipif(no_vpu_here(), reason="no VPU here")
@pytest.mark.parametrize("fmt", ["nv12", "nv21", "yuv420p", "gray8"])
def test_a_decoded_picture_is_encoded_from_its_buffer(fmt):
    """The same from a dma-buf, as the decoder leaves it."""
    w, h = 192, 128
    rgb = picture(w, h)
    first = rcdl.JpegEncoder(w, h, format="nv12", quality=95).encode(packed(rgb, "nv12"))
    frame = rcdl.JpegDecoder(fmt).decode(bytes(first))
    assert frame is not None and frame.format == fmt
    again = rcdl.JpegDecoder("nv12").decode(bytes(rcdl.JpegEncoder(w, h, format=fmt, quality=95).encode_frame(frame)))
    got = np.frombuffer(np.ascontiguousarray(again.to_numpy()).tobytes(), np.uint8)
    y, u, v = yuv(rgb)
    s, vs = again.width_stride, again.height_stride
    c = got[s * vs:].reshape(-1, s)[:h // 2, :w].reshape(h // 2, w // 2, 2)
    grey = np.full_like(u, 128)
    planes = [(got[:s * vs].reshape(vs, s)[:h, :w], y), (c[..., 0], grey if fmt == "gray8" else u), (c[..., 1], grey if fmt == "gray8" else v)]
    for name, (a, b) in zip("YUV", planes):
        n = 16 if name == "Y" else 8
        mid = lambda p: p.reshape(p.shape[0] // n, n, -1, n)[:, n // 2, :, n // 2].astype(int)  # noqa: E731,B023
        assert np.abs(mid(a) - mid(b)).max() <= 10, name


@pytest.mark.parametrize("how", ["jpeg", "mjpeg", "h264"])
@pytest.mark.parametrize("w,h", [(16, 16), (16, 18), (16, 32), (32, 16), (16, 34), (34, 16), (32, 32)])
def test_jpeg_packet_buffer_size(stand_in, how, w, h):
    """Only the stand-in sees these sizes. The smallest JPEG can overrun MPP's packet buffer."""
    code = ("import rcdl; rcdl.JpegEncoder" if how == "jpeg" else "import rcdl; rcdl.VideoEncoder")
    codec = "" if how == "jpeg" else f", codec='{how}'"
    r = stand_in(f"{code}({w}, {h}{codec})")
    if how != "h264" and max(w, h) <= 32 and min(w, h) == 16:
        assert r.returncode != 0 and "three 16x16 blocks" in r.stderr
    else:
        assert r.returncode == 0, r.stderr[-2000:]


def test_input_layout_before_conversion(stand_in, tmp_path):
    """Exercise C++ ImageView layouts that a contiguous numpy array cannot describe."""
    cc = shutil.which("c++")
    if not cc or not rcdl.mpp_available():
        pytest.skip("needs C++ and MPP support")
    with open("/proc/self/maps") as maps:
        lib = next((l.split()[-1] for l in maps if "/librcdl.so" in l), None)
    if not lib:
        pytest.skip("needs the shared library")
    # Importing cv2 during collection can prepend another installation to
    # LD_LIBRARY_PATH. Match the library loaded in this process even then.
    exe = tmp_path / "encoder_views"
    subprocess.run([cc, "-std=c++17", "-I", os.path.join(HERE, "../include"), "-I", os.path.join(HERE, "../src"),
                    os.path.join(HERE, "native", "encoder_views.cc"), lib,
                    "-Wl,--disable-new-dtags,-rpath," + os.path.dirname(lib), "-o", str(exe)], check=True)
    r = stand_in("import sys, os; os.execv(sys.argv[1], sys.argv[1:])", exe)
    assert r.returncode == 0, r.stderr[-2000:]
