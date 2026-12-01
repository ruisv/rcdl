# SPDX-License-Identifier: Apache-2.0
"""Operators as models have them, on the NPU in fp16, against onnxruntime:
what the planner takes must compute what the operator is, and what the NPU
cannot do must stay on the CPU and be right there.

Needs the compile env (onnx, onnxruntime), build/npu_run and the NPU."""
import contextlib
import io
import os
import pathlib
import platform
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")
RUN = ROOT / "build" / "npu_run"
if not RUN.exists() or platform.machine() != "aarch64" or sys.platform != "linux":
    pytest.skip("no build/npu_run on the board", allow_module_level=True)
from onnx import TensorProto as T, helper as h, numpy_helper as nh, save  # noqa: E402

import rnpu.__main__ as compiler  # noqa: E402


def _compile(model, d, x):
    f, r, s = d / "m.onnx", d / "m.rnpu", d / "s.npz"
    save(model, str(f))
    np.savez(s, in0=x)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        compiler.main([str(f), str(r), "--precision", "fp16", "--plain-input", "--input-type", "f32", "--sample", str(s)])
    return r, out.getvalue()


def _check(nodes, inits, shape, out_shape, tmp_path, rtol=1e-2, opset=13, x=None):
    """Compiles and runs the graph; (npu output, onnxruntime's, the compiler's text)."""
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, shape)],
                                  [h.make_tensor_value_info("y", T.FLOAT, out_shape)], inits),
                     opset_imports=[h.make_opsetid("", opset)])
    m.ir_version = 8
    x = np.random.default_rng(1).standard_normal(shape).astype(np.float32) if x is None else x
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    r, text = _compile(m, tmp_path, x)
    np.save(tmp_path / "x.npy", np.ascontiguousarray(x, np.float32))
    p = subprocess.run([str(RUN), str(r), "--core", "0", "--out", str(tmp_path / "o"), str(tmp_path / "x.npy")],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-300:]
    got = np.load(tmp_path / "o0.npy").reshape(want.shape)
    err = float(np.abs(got.astype(np.float64) - want).max())
    assert err <= rtol * max(float(np.abs(want).max()), 1e-6), f"max error {err} of {np.abs(want).max()}\n{text[-200:]}"
    return text


@pytest.mark.parametrize("k", [2, 3, 4, 5, 6, 7, 8])
@pytest.mark.parametrize("axes", ["both", "row", "column"])
def test_a_deconvolution_of_kernel_equal_to_stride(k, axes, tmp_path):
    """At strides the NPU does not take (3, 5, 6, 7) it computed another
    result, without an error: those belong on the CPU."""
    kh, kw = {"both": (k, k), "row": (1, k), "column": (k, 1)}[axes]
    w = (np.random.default_rng(k).standard_normal((32, 32, kh, kw)) / 8).astype(np.float32)
    text = _check([h.make_node("ConvTranspose", ["x", "w"], ["y"], kernel_shape=[kh, kw], strides=[kh, kw])],
                  [nh.from_array(w, "w")], [1, 32, 8, 8], [1, 32, 8 * kh, 8 * kw], tmp_path)
    assert ("NpuConv" in text) == (k in (2, 4, 8)), text[-200:]


@pytest.mark.parametrize("b", [2, 3, 4])
def test_depth_to_space(b, tmp_path):
    """A pixel shuffle by 3 (x3 super-resolution) ran on the NPU, and wrong."""
    c = 4 * b * b
    _check([h.make_node("DepthToSpace", ["x"], ["y"], blocksize=b, mode="CRD")], [], [1, c, 8, 8], [1, 4, 8 * b, 8 * b],
           tmp_path)
