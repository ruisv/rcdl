"""Python-repr parity for json_text::pyFloat(), including gcc10's fallback.

pySciFallback() is the code path selected on gcc10 boards by the feature macro,
so it is kept callable on newer compilers and tested here directly. The numbers
below are chosen to cover the old bug (starting precision at 16 significant
digits), exponent transitions, signed zero and normal/subnormal rounding.
"""
from __future__ import annotations

import math
import random
import struct
import subprocess

import pytest
from _cxx import build


@pytest.fixture(scope="module")
def driver(tmp_path_factory):
    out = tmp_path_factory.mktemp("bin") / "json_float_driver"
    return build(out, ["tests/native/json_float_driver.cc"])


def _run(driver, mode, values):
    text = "".join(f"{mode} {repr(float(v))}\n" for v in values)
    proc = subprocess.run([str(driver)], input=text, capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr
    return proc.stdout.splitlines()


def _sample_values():
    values = [
        0.009, 0.071, 952.78064, 9.3572104131, 9.79e-6, 7.456078907032e19,
        0.1, 0.3, 1.0 / 3.0, 2.5, 0.0, -0.0, 1e-4, 1e-5, 1e15, 1e16,
        5e-324, 2.2250738585072014e-308, 1.7976931348623157e308,
    ]
    rng = random.Random(20270101)
    for _ in range(4000):
        bits = rng.getrandbits(64)
        value = struct.unpack("<d", struct.pack("<Q", bits))[0]
        if math.isfinite(value):
            values.append(value)
    return values


@pytest.mark.parametrize("mode", ["normal", "fallback"])
def test_py_float_matches_python_repr(driver, mode):
    values = _sample_values()
    got = _run(driver, mode, values)
    assert got == [repr(float(v)) for v in values]


def test_gcc10_fallback_is_shortest_not_just_round_tripping(driver):
    values = [0.009, 0.071, 952.78064, 0.008999999999999999]
    got = _run(driver, "fallback", values)
    assert got[0] == "0.009" and got[1] == "0.071" and got[2] == "952.78064"
    assert all(float(s) == float(v) for s, v in zip(got, values))


@pytest.mark.parametrize("value, text", [(float("inf"), "Infinity"), (float("-inf"), "-Infinity"),
                                         (float("nan"), "NaN")])
def test_non_finite_words(driver, value, text):
    got = subprocess.run([str(driver)], input=f"fallback {value!r}\n", capture_output=True, text=True)
    assert got.stdout.strip() == text
