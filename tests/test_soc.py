"""Which chip the library thinks it is on, and what follows from it.

The first ones run anywhere (the C++ one with a compiler): src/core/soc.h against made-up device-tree
and sysfs files, and the ROS launch files' own reading of the same. The board tests check that a pool of
three contexts loads whatever the number of NPU cores, and that a chip RCDL's NPU stack does not
support is named instead of timing out.
"""
from __future__ import annotations

import ast
import glob
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

import board_models as bm

ROOT = Path(__file__).resolve().parents[1]


def test_native_soc_unit(tmp_path):
    exe = tmp_path / "soc_test"
    try:
        subprocess.run(["c++", "-std=c++17", "-Wall", "-Wextra", "-I", str(ROOT / "src" / "core"),
                        str(ROOT / "tests" / "native" / "soc_test.cc"), "-o", str(exe)],
                       check=True, capture_output=True, text=True)
    except OSError as e:
        pytest.skip(f"no usable c++ compiler: {e}")
    res = subprocess.run([str(exe), str(tmp_path / "made_up")], capture_output=True, text=True)
    assert res.returncode == 0, res.stdout + res.stderr


@pytest.mark.parametrize("compatible,npu,cores", [
    (b"friendlyelec,nanopc-t6\0rockchip,rk3588\0", None, 3), (b"friendlyelec,nanopi-r76s\0rockchip,rk3576\0", None, 2),
    (b"vendor,board\0rockchip,rk3568\0", None, 1), (b"raspberrypi,5-model-b\0brcm,bcm2712\0", None, 3), (None, None, 3),
    (None, b"rockchip,rk3588-rknpu", 3), (None, b"rockchip,rk3576-rknpu", 2), (b"", b"rockchip,rk3568-rknpu", 1),
    (b"vendor,board\0rockchip,rk3576\0", b"rockchip,rk3588-rknpu", 2), (None, b"rockchip,rknpu", 3),
    (None, b"rockchip,rk3576-rknn-core\nOF_COMPATIBLE_1=rockchip,rk3588-rknn-core", 2), (None, b"vendor,rk3576", 3)])
def test_the_launch_files_count_the_same_cores(tmp_path, compatible, npu, cores):
    # (the function alone: its module imports launch_ros)
    tree = ast.parse((ROOT / "ros" / "rcdl_ros" / "rcdl_ros" / "launching.py").read_text())
    tree.body = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "npu_cores"]
    space = {"glob": glob, "os": os}
    exec(compile(tree, "launching.py", "exec"), space)
    path = tmp_path / "compatible"
    if compatible is not None:
        path.write_bytes(compatible)
    if npu is not None:
        (tmp_path / "devices" / "27700000.npu").mkdir(parents=True)
        (tmp_path / "devices" / "10000000.npu").mkdir()
        (tmp_path / "devices" / "10000000.npu" / "uevent").write_bytes(b"OF_COMPATIBLE_0=rockchip,rk3568-other\n")
        (tmp_path / "devices" / "27700000.npu" / "uevent").write_bytes(
            b"DRIVER=RKNPU\nOF_NAME=npu\nOF_COMPATIBLE_0=" + npu + b"\nOF_COMPATIBLE_N=1\n")
    assert space["npu_cores"](str(path), str(tmp_path / "devices"), str(tmp_path / "none")) == cores
    # an RK3583: an RK3588 whose NPU node names a cell "cores" has two
    cells = tmp_path / "cells"
    cells.write_bytes(b"specification_serial_number\0cores\0")
    known = b"rk3588" in (compatible or b"") + (npu or b"")
    assert space["npu_cores"](str(path), str(tmp_path / "devices"), str(cells)) == (2 if known else cores)


def _chip():
    """The chip from the device tree, read here on its own: "rk3588", "rk3576", ... or ""."""
    try:
        names = Path("/proc/device-tree/compatible").read_bytes().split(b"\0")
    except OSError:
        return ""
    return next((n[9:15].decode() for n in names if n.startswith(b"rockchip,rk3")), "")


def test_core_count_is_the_chips(rcdl_mod):
    want = {"rk3588": 3, "rk3576": 2, "rk3568": 1, "rk3566": 1, "rk3562": 1}.get(_chip())
    if want is None:
        pytest.skip("not a chip this test knows")
    assert rcdl_mod.npu_core_count() == want


def test_a_pool_of_three_loads_on_every_chip(rcdl_mod):
    """The pipelines' default is three contexts, but one a core for an .rnpu on a chip with several,
    and an explicit pool of three loads on every chip, sharing cores when the chip has fewer."""
    model = bm.require_model("yolov8n_rk3588.rknn")
    pipe = rcdl_mod.Engine(model).video_detector("h264")
    cores = rcdl_mod.npu_core_count()
    assert pipe.workers == (cores if cores > 1 and model.endswith(".rnpu") else 3)
    pipe3 = rcdl_mod.Engine(model).video_detector("h264", workers=3)
    assert pipe3.workers == 3


def test_a_core_the_chip_lacks_is_named(rcdl_mod, model_path):
    if rcdl_mod.npu_core_count() != 2:
        pytest.skip("needs a chip with two NPU cores")
    with pytest.raises(RuntimeError, match="2 cores"):
        rcdl_mod.Engine(model_path, core=rcdl_mod.NpuCore.CORE_2)
    # ... and ALL is whatever the chip has
    e = rcdl_mod.Engine(model_path, core=rcdl_mod.NpuCore.ALL)
    assert e.num_outputs > 0


def test_the_open_backend_names_a_chip_it_does_not_support(rcdl_mod, tmp_path):
    chip = _chip()
    if chip in ("", "rk3588", "rk3576"):
        pytest.skip("needs a Rockchip chip other than the RK3588 and the RK3576")
    path = tmp_path / "model.rnpu"  # (refused before the file is read)
    path.write_bytes(b"\0" * 64)
    with pytest.raises(RuntimeError, match=f"(?i){chip[:5]}"):
        rcdl_mod.Engine(str(path))


def test_rga_takes_ordinary_memory_on_an_rk3576(rcdl_mod):
    """Its RGA2 cores have an IOMMU, so a scale beyond 8x runs from ordinary buffers however much
    memory the board has."""
    if _chip() != "rk3576" or not rcdl_mod.rga_available():
        pytest.skip("needs an RK3576 with RGA")
    small = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    out, _, used = rcdl_mod.letterbox(small, 768, 768, backend="rga")
    assert used == "rga" and out.shape == (768, 768, 3)
    # GRAY8 in and out: the levels untouched
    grey = np.tile(np.arange(256, dtype=np.uint8).repeat(5), (960, 1))
    out, _, used = rcdl_mod.letterbox(grey, 1280, 960, src_fmt="gray8", dst_fmt="gray8", backend="rga")
    assert used == "rga" and np.array_equal(out, grey)
