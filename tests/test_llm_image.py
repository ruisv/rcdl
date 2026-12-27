"""The C++ image helpers (src/llm/image.cc) against Python: base64 / data-URI decoding
(the /v1/systemone images rule), PNG and PPM decoding (PIL's RGB pixels), and the PIL-like
bicubic resize. Compiles ``tests/native/image_driver.cc`` with the real implementation.
Pure logic: runs anywhere with a C++17 compiler and zlib."""
from __future__ import annotations

import base64
import platform
import re
import resource
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pytest
from _cxx import build

ROOT = Path(__file__).resolve().parents[1]
PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

_DATA_URI = re.compile(r"^data:(image/[\w.+-]+)?(;[\w=.+-]+)*;base64,", re.I)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    return build(tmp_path_factory.mktemp("bin") / "image_driver",
                 ["src/llm/image.cc", "tests/native/image_driver.cc", "src/core/status.cc"], "-DRCDL_HAVE_ZLIB=1", "-lz")


def run(driver, *args):
    return subprocess.run([str(driver), *map(str, args)], capture_output=True)


def ref_b64(value: str) -> bytes:
    m = _DATA_URI.match(value)
    payload = value[m.end():] if m else value
    return base64.b64decode(re.sub(r"\s+", "", payload), validate=True)


def test_base64_matches_the_reference_rule(driver, tmp_path):
    payload = bytes(range(256)) + b"hello"
    raw = base64.b64encode(payload).decode()
    cases = [raw, raw.rstrip("="), "data:image/jpeg;base64," + raw,
             "data:image/png;charset=utf-8;base64," + raw, "DATA:IMAGE/JPEG;BASE64," + raw,
             raw[:10] + "\n  " + raw[10:], ""]
    for i, text in enumerate(cases):
        p = tmp_path / f"b{i}.txt"
        p.write_text(text)
        r = run(driver, "b64", p)
        assert r.stdout.startswith(b"OK "), r.stdout
        got = bytes.fromhex(r.stdout[3:].decode().strip()) if len(r.stdout.strip()) > 2 else b""
        assert got == ref_b64(text), text[:60]


@pytest.mark.parametrize("text", ["not base64 !!", "abc", "ab=c", "data:image/png;base64",
                                  "data:text/plain;base64,AAAA", "====", "AA=A"])
def test_base64_refuses_invalid(driver, tmp_path, text):
    p = tmp_path / "bad.txt"
    p.write_text(text)
    r = run(driver, "b64", p)
    assert r.stdout.startswith(b"ERR "), r.stdout
    with pytest.raises(Exception):
        ref_b64(text)


def decode_png(driver, tmp_path, img: Image.Image, name: str):
    path = tmp_path / name
    img.save(path, "PNG")
    r = run(driver, "decode", path)
    assert r.stdout.startswith(b"OK "), r.stdout
    header, pixels = r.stdout.split(b"\n", 1)
    w, h = map(int, header.split()[1:3])
    assert (w, h) == img.size
    assert pixels == img.convert("RGB").tobytes()


def test_png_pixels_match_pil(driver, tmp_path):
    rng = np.random.default_rng(7)
    rgb = rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)
    img = Image.fromarray(rgb)
    decode_png(driver, tmp_path, img, "rgb.png")
    decode_png(driver, tmp_path, img.convert("RGBA"), "rgba.png")
    decode_png(driver, tmp_path, img.convert("L"), "gray.png")
    decode_png(driver, tmp_path, img.convert("LA"), "graya.png")
    decode_png(driver, tmp_path, img.quantize(colors=16), "pal4.png")
    decode_png(driver, tmp_path, img.quantize(colors=200), "pal8.png")
    decode_png(driver, tmp_path, img.convert("1"), "onebit.png")
    decode_png(driver, tmp_path, img.resize((1, 1)), "one.png")
    # a gradient (compresses with long runs and varied filters)
    grad = np.zeros((33, 47, 3), np.uint8)
    grad[..., 0] = np.arange(47)[None, :] * 5
    grad[..., 1] = np.arange(33)[:, None] * 7
    grad[..., 2] = (np.arange(47)[None, :] + np.arange(33)[:, None]) * 3
    decode_png(driver, tmp_path, Image.fromarray(grad), "grad.png")


def test_png_truncated_is_refused(driver, tmp_path):
    img = Image.fromarray(np.zeros((16, 16, 3), np.uint8))
    path = tmp_path / "t.png"
    img.save(path, "PNG")
    data = path.read_bytes()
    bad = tmp_path / "bad.png"
    bad.write_bytes(data[: len(data) // 2])
    r = run(driver, "decode", bad)
    assert r.stdout.startswith(b"ERR "), r.stdout


def _png(w, h, idat, bits=8, color=2):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, bits, color, 0, 0, 0))
            + chunk(b"IDAT", idat) + chunk(b"IEND", b""))


@pytest.mark.parametrize("data", [
    _png(30000, 30000, zlib.compress(bytes(1000))), _png(8000, 8000, zlib.compress(bytes(1000))),
    _png(2**31, 2**31, b""), _png(0, 5, b""), _png(100000, 1, zlib.compress(bytes(300001))),
    b"P6 4294967297 1 255\n" + bytes(3), b"P6 1431655766 1 255\n" + bytes(99), b"P6 -1 -1 255\n" + bytes(9),
    b"P6 2 2 65535\n" + bytes(24), b"P6 2 2", b"P6", b"", b"\x89PNG\r\n\x1a\n"], ids=range(13))
def test_sizes_that_do_not_hold_take_no_memory(driver, tmp_path, data):
    path = tmp_path / "x"
    path.write_bytes(data)
    r = subprocess.run([str(driver), "decode", str(path)], capture_output=True,
                       preexec_fn=lambda: resource.setrlimit(resource.RLIMIT_AS, (1 << 28,) * 2)
                       if platform.system() == "Linux" else None)
    assert r.stdout.startswith(b"ERR "), (r.returncode, r.stdout[:80])


def test_ppm_p6(driver, tmp_path):
    rng = np.random.default_rng(11)
    rgb = rng.integers(0, 256, (7, 9, 3), dtype=np.uint8)
    path = tmp_path / "a.ppm"
    path.write_bytes(b"P6\n# a comment\n9 7\n255\n" + rgb.tobytes())
    r = run(driver, "decode", path)
    assert r.stdout.startswith(b"OK 9 7\n")
    assert r.stdout.split(b"\n", 1)[1] == rgb.tobytes()


def test_resize_matches_pil_bicubic(driver, tmp_path):
    rng = np.random.default_rng(3)
    rgb = rng.integers(0, 256, (80, 120, 3), dtype=np.uint8)
    src = tmp_path / "src.raw"
    src.write_bytes(rgb.tobytes())
    for oh, ow in ((48, 64), (97, 131), (80, 120), (17, 23), (1, 1), (300, 7), (81, 119), (33, 1000)):
        out = tmp_path / f"out_{oh}_{ow}.raw"
        r = run(driver, "resize", src, out, 80, 120, oh, ow)
        assert r.stdout.startswith(b"OK "), r.stdout
        # (the width first, as Pillow did in every case before 13)
        want = np.asarray(Image.fromarray(rgb).resize((ow, 80), Image.BICUBIC).resize((ow, oh), Image.BICUBIC))
        got = np.frombuffer(out.read_bytes(), np.uint8).reshape(oh, ow, 3)
        np.testing.assert_array_equal(got, want)
