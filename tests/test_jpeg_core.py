"""What the JPEG decoder gives the VPU's core and what it makes of its answer, without a VPU: a library in front of
MPP stands in for the core (native/jpeg_core_stand_in.c). The core itself is test_jpeg_decoder_py.py's subject.

    PYTHONPATH=build:python pytest tests/test_jpeg_core.py
"""

import os
import platform
import shutil
import subprocess
import sys

import pytest

rcdl = pytest.importorskip("rcdl", reason="rcdl module not importable (build it first)")
if not getattr(rcdl, "mpp_available", lambda: False)():
    pytest.skip("built without MPP", allow_module_level=True)

HERE = os.path.dirname(os.path.abspath(__file__))

HEAD = """
import sys
import numpy as np, rcdl
def segment(m, body): return bytes([0xFF, m]) + (len(body) + 2).to_bytes(2, "big") + body
def file(w, h, sampling=0x22, end=b"\\xff\\xd9", scan=bytes(range(1, 60))):
    # (the core that stands in reads no tables and no coefficients)
    size = h.to_bytes(2, "big") + w.to_bytes(2, "big")
    return (b"\\xff\\xd8" + segment(0xC0, b"\\x08" + size + bytes([3, 1, sampling, 0, 2, 0x11, 1, 3, 0x11, 1])) +
            segment(0xDA, bytes([3, 1, 0, 2, 0x11, 3, 0x11, 0, 63, 0])) + scan + end)
"""


@pytest.fixture(scope="module")
def core(tmp_path_factory):
    cc = shutil.which("cc") or shutil.which("gcc")
    inc = [p for p in (os.path.join(sys.prefix, "include"), "/usr/include") if os.path.exists(p + "/rockchip/rk_mpi.h")]
    if cc is None or not inc or platform.machine() != "aarch64" or not sys.platform.startswith("linux"):
        pytest.skip("needs aarch64 Linux, a C compiler and MPP's headers")
    if not os.access("/dev/dma_heap/system", os.R_OK):
        pytest.skip("needs /dev/dma_heap, where MPP takes its buffers from")
    so = tmp_path_factory.mktemp("core") / "core.so"
    subprocess.run([cc, "-O1", "-w", "-shared", "-fPIC", "-I", inc[0], "-o", so, os.path.join(HERE, "native", "jpeg_core_stand_in.c"),
                    "-ldl"], check=True)

    def run(code, *args, chip="rk3588", **env):
        r = subprocess.run([sys.executable, "-c", HEAD + code, *map(str, args)], capture_output=True, text=True, timeout=120,
                           env=dict(os.environ, LD_PRELOAD=f"{so} {os.environ.get('LD_PRELOAD', '')}",
                                    STAND_IN_CHIP=chip, **env))
        assert r.returncode == 0, r.stdout[-500:] + r.stderr[-2000:]
        return r.stdout
    return run


@pytest.mark.parametrize("sampling", [0x41, 0x22, 0x21, 0x11], ids=["4:1:1", "4:2:0", "4:2:2", "4:4:4"])
def test_every_width(core, sampling):
    """The blocks of 4:1:1 are 32 pixels wide, the core's lines a multiple of 16."""
    core("""
for w in (320, 321, 333, 336, 337, 352, 641, 1009):
    f = rcdl.JpegDecoder().decode(file(w, 48, int(sys.argv[1])))
    y, x = np.mgrid[0:48, 0:w]
    assert (f.width, f.height) == (w, 48), (w, f)
    wrong = f.to_numpy()[:48] != 16 + (3 * x + 5 * y) % 200
    assert not wrong.any(), f"{w}: {wrong.sum()} pixels wrong, the first at {np.argwhere(wrong)[0]}"
""", sampling)


@pytest.mark.parametrize("chip", ["rk3588", "rk3576"])
def test_a_whole_file_is_not_refused_for_its_end(core, chip):
    """The RK3576's core reads on behind a file. One that is cut off is still refused."""
    core("""
d = rcdl.JpegDecoder()
for n in (1, 40, 3000, 4096 - len(file(96, 16, scan=b"")), 9000):  # (the fourth fills a page)
    assert d.decode(file(96, 16, scan=b"\\x11" * n)) is not None, n
for cut in (b"", b"\\xff"):
    assert d.decode(file(96, 16, end=cut)) is None, "a file without its end was taken"
assert d.decode(file(96, 16)) is not None
""", chip=chip)


@pytest.mark.parametrize("w, h", [(320, 240), (321, 240), (333, 235)])
def test_nothing_of_a_planar_array_is_left_unset(core, w, h):
    """Two chroma planes of half an odd width leave one byte per row at the end of the array."""
    core("""
w, h = map(int, sys.argv[1:])
d = rcdl.JpegDecoder("yuv420p")
for _ in range(4):
    dirt = [np.full((h + h // 2) * w, 1, np.uint8) for _ in range(4)]
    del dirt
    a = d.decode(file(w, h)).to_numpy()
    y, x = np.mgrid[0:h, 0:w]
    assert a.shape == (h + h // 2, w) and (a[:h] == 16 + (3 * x + 5 * y) % 200).all()
    assert (a[h:] == 128).all(), f"{(a[h:] != 128).sum()} bytes of the chroma"
""", w, h)


def test_an_mjpeg_picture_has_the_time_of_its_first_byte(core):
    """Not that of bytes before it that belong to no picture."""
    core("""
data = file(160, 120)
d = rcdl.VideoDecoder("mjpeg")
for junk in (b"x", b"junk", b"junk\\xff", b"junk\\xffX"):
    assert d.feed(junk, pts_us=10) and d.feed(data, pts_us=20)
    assert d.receive(0).pts_us == 20, junk
assert d.feed(b"junk" + data[:1], pts_us=30)
assert d.feed(data[1:] + b"x", pts_us=40)
assert d.feed(data, pts_us=50)
assert d.feed(data[:50], pts_us=60) and d.feed(data[50:] + data[:9], pts_us=70) and d.feed(data[9:], pts_us=80)
assert [d.receive(0).pts_us for _ in range(4)] == [30, 50, 60, 70]
""")
