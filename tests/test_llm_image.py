"""The C++ image helpers (src/llm/image.cc) against Python: base64 / data-URI decoding
(the /v1/systemone images rule), PNG and PPM decoding (PIL's RGB pixels), and the PIL-like
bicubic resize. Compiles ``tests/native/image_driver.cc`` with the real implementation.
Pure logic: runs anywhere with a C++17 compiler and zlib."""
from __future__ import annotations

import base64
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PIL = pytest.importorskip("PIL")
from PIL import Image  # noqa: E402

_DATA_URI = re.compile(r"^data:(image/[\w.+-]+)?(;[\w=.+-]+)*;base64,", re.I)


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / "image_driver"
    try:
        subprocess.run(["c++", "-std=c++17", "-O2", "-I", str(ROOT / "include"), "-I", str(ROOT / "src" / "llm"),
                        str(ROOT / "src" / "llm" / "image.cc"), str(ROOT / "tests" / "native" / "image_driver.cc"),
                        "-lz", "-o", str(out)], check=True, capture_output=True)
    except (OSError, subprocess.CalledProcessError) as e:
        pytest.skip(f"no usable c++ compiler or zlib: {e}")
    return out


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
    for oh, ow in ((48, 64), (97, 131), (80, 120), (17, 23)):
        out = tmp_path / f"out_{oh}_{ow}.raw"
        r = run(driver, "resize", src, out, 80, 120, oh, ow)
        assert r.stdout.startswith(b"OK "), r.stdout
        want = np.asarray(Image.fromarray(rgb).resize((ow, oh), Image.BICUBIC))
        got = np.frombuffer(out.read_bytes(), np.uint8).reshape(oh, ow, 3)
        np.testing.assert_array_equal(got, want)
