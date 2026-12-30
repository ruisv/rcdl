# SPDX-License-Identifier: Apache-2.0
"""fp16: a sum the NPU makes of a convolution's or linear layer's output runs in that convolution's EW stage
(npu.plan, fuse_sums), a wide layer's groups and a large kernel's slices included. Which sums, the numbers against
onnxruntime, and what has to stay apart.

Needs the compile env (onnx, onnxruntime); the numbers build/npu_run and the NPU as well."""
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
from onnx import TensorProto as T, helper as h, numpy_helper as nh, save  # noqa: E402

import rnpu.__main__ as compiler  # noqa: E402
from rnpu import mpack  # noqa: E402

RUN = pathlib.Path(os.environ.get("RCDL_NPU_RUN", ROOT / "build" / "npu_run"))
ON_BOARD = RUN.exists() and platform.machine() == "aarch64" and sys.platform == "linux"
board = pytest.mark.skipif(not ON_BOARD, reason="no build/npu_run on the board")
R = np.random.default_rng


class Net:
    """A graph of one float input x, written node by node."""

    def __init__(self, shape):
        self.shape, self.nodes, self.inits, self.r = list(shape), [], [], R(3)

    def op(self, kind, ins, outs, **kw):
        self.nodes.append(h.make_node(kind, ins, outs if isinstance(outs, list) else [outs], **kw))

    def const(self, name, v):
        v = np.asarray(v)
        self.inits.append(nh.from_array(v.astype(np.float32) if v.dtype.kind == "f" else v, name))
        return name

    def conv(self, x, y, c, k, n=3, **kw):
        g = kw.get("group", 1)
        w = self.r.standard_normal((k, c // g, n, n)) / np.sqrt(c // g * n * n)
        pad = kw.pop("pad", (n // 2) * kw.get("dilations", [1])[0])
        self.op("Conv", [x, self.const(y + "w", w), self.const(y + "b", self.r.standard_normal(k) / 4)], y,
                kernel_shape=[n, n], pads=[pad] * 4, **kw)

    def linear(self, x, y, k, n, bias=True):
        self.op("MatMul", [x, self.const(y + "w", self.r.standard_normal((k, n)) / np.sqrt(k))],
                y + "_" if bias else y)
        if bias:
            self.op("Add", [y + "_", self.const(y + "b", self.r.standard_normal(n) / 4)], y)

    def save(self, path, *outs):
        m = h.make_model(h.make_graph(self.nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, self.shape)],
                                      [h.make_tensor_value_info(o, T.FLOAT, None) for o in outs], self.inits),
                         opset_imports=[h.make_opsetid("", 13)])
        m.ir_version = 8
        save(m, str(path))
        return m


def _compile(net, d, outs, *args):
    """(the nodes the file has, what onnxruntime gives, the input's file)"""
    m = net.save(d / "m.onnx", *outs)
    x = R(5).standard_normal(net.shape).astype(np.float32)
    np.savez(d / "s.npz", in0=x)
    np.save(d / "x.npy", x)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        compiler.main([str(d / "m.onnx"), str(d / "m.rnpu"), "--precision", "fp16", "--plain-inputs", "--input-type", "f32",
                       "--sample", str(d / "s.npz"), *args])
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return mpack.loads((d / "m.rnpu").read_bytes())["nodes"], s.run(None, {"x": x})


def _run(d, core):
    p = subprocess.run([str(RUN), str(d / "m.rnpu"), "--core", core, "--out", str(d / "o"), str(d / "x.npy")],
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-300:]
    return [np.load(d / f"o{k}.npy") for k in range(len(list(d.glob("o*.npy"))))]


def _count(nodes, kind="NpuAdd"):
    return sum(n["op"] == kind for n in nodes)


def _sums(nodes):
    return sum(n["op"] == "NpuConv" and bool(n.get("add")) for n in nodes)


def _close(got, want, rel=3e-3):
    assert len(got) == len(want)
    for a, b in zip(got, want):
        b = np.asarray(b, np.float64)
        assert np.abs(a.reshape(b.shape) - b).max() <= rel * np.abs(b).max()


def _residual(n=3, relu=False, first=False, c=32, hw=(40, 36), **kw):
    s = Net([1, c, *hw])
    s.conv("x", "a", c, c, 3)
    s.op("Relu", ["a"], "ar")
    s.conv("ar", "b", c, c, n, **kw)
    s.op("Add", ["b", "ar"] if first else ["ar", "b"], "s")
    if relu:
        s.op("Relu", ["s"], "y")
    return s, "y" if relu else "s"


def _two(c=48, hw=(24, 20)):
    s = Net([1, 32, *hw])
    s.conv("x", "a", 32, c, 3)
    s.conv("x", "b", 32, c, 1)
    s.op("Add", ["a", "b"], "s")
    s.conv("s", "y", c, 16, 1)
    return s, "y"


def _tokens(k=256, n=256, m=196):
    s = Net([1, m, k])
    s.linear("x", "a", k, n)
    s.op("Relu", ["a"], "ar")
    s.linear("ar", "b", n, n)
    s.op("Add", ["ar", "b"], "s")
    s.linear("s", "y", n, 64)
    return s, "y"


FUSED = {"3x3": lambda: _residual(3), "1x1": lambda: _residual(1), "5x5, the convolution first": lambda: _residual(5, first=True),
         "a ReLU after": lambda: _residual(3, relu=True), "odd channels": lambda: _residual(3, c=43),
         "a map in column bands": lambda: _residual(3, c=64, hw=(6, 2000)), "two convolutions": _two, "tokens": _tokens}


@pytest.mark.parametrize("form", FUSED)
def test_the_sum_goes_into_the_convolution(tmp_path, form):
    net, y = FUSED[form]()
    nodes, _ = _compile(net, tmp_path, [y])
    assert (_count(nodes), _sums(nodes)) == (0, 1)


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("form", FUSED)
def test_the_numbers_of_a_sum_in_the_convolution(tmp_path, form, core):
    net, y = FUSED[form]()
    _, want = _compile(net, tmp_path, [y])
    _close(_run(tmp_path, core), want)


def _in_steps(hw=(20, 20)):
    """YOLO11's attention block: half of a SiLU's output, which the lookup table gives in multiples of its step, plus a
    convolution."""
    s = Net([1, 32, *hw])
    s.conv("x", "a", 32, 64, 1)
    s.op("Sigmoid", ["a"], "g")
    s.op("Mul", ["a", "g"], "silu")
    s.op("Split", ["silu", s.const("sz", np.array([32, 32], np.int64))], ["p", "q"], axis=1)
    s.conv("q", "c", 32, 32, 3)
    s.op("Add", ["q", "c"], "s")
    s.op("Concat", ["p", "s"], "j", axis=1)
    s.conv("j", "y", 64, 16, 1)
    return s, "y"


def test_an_operand_in_a_tables_steps_is_added_apart(tmp_path):
    net, y = _in_steps()
    nodes, _ = _compile(net, tmp_path, [y])  # (fused, the EW stage would add the table's integers as values)
    assert (_count(nodes), _sums(nodes)) == (1, 0)


@board
@pytest.mark.parametrize("core", ["0", "3"])
def test_the_numbers_of_an_operand_in_steps(tmp_path, core):
    net, y = _in_steps()
    _, want = _compile(net, tmp_path, [y])
    _close(_run(tmp_path, core), want, 1e-2)


def _shared():
    s, _ = _residual(3)
    s.conv("b", "z", 32, 16, 1)
    return s, ["s", "z"]


APART = {"depthwise": lambda: (_residual(3, group=32)[0], ["s"]), "dilated": lambda: (_residual(3, dilations=[2, 2])[0], ["s"]),
         "read by another": _shared, "an output of its own": lambda: (_residual(3)[0], ["s", "b"])}


@pytest.mark.parametrize("form", APART)
def test_sums_that_stay_apart(tmp_path, form):
    net, outs = APART[form]()
    nodes, _ = _compile(net, tmp_path, outs)
    assert _sums(nodes) == 0


@board
@pytest.mark.parametrize("form", APART)
def test_the_numbers_of_sums_that_stay_apart(tmp_path, form):
    net, outs = APART[form]()
    _, want = _compile(net, tmp_path, outs)
    _close(_run(tmp_path, "0"), want)


# ---------------------------------------------------------------- a layer in groups or slices


def _wide(k, n, m):
    s = Net([1, m, k])
    s.linear("x", "y", k, n)
    return s


@pytest.mark.parametrize("k,args,widths", [
    (2048, [], [512] * 4), (4304, [], [864] * 4 + [848]), (2816, [], [960] * 2 + [896]), (4096, [], [512] * 8),
    (4304, ["--ksplit-linear", "0"], [4304]), (4304, ["--ksplit-linear", "4096"], [1440] * 2 + [1424])])
def test_the_groups_of_a_wide_layer(tmp_path, k, args, widths):
    nodes, _ = _compile(_wide(k, 128, 96), tmp_path, ["y"], *args)
    convs = [n for n in nodes if n["op"] == "NpuConv"]
    assert sorted((n["in_c"] for n in convs), reverse=True) == widths
    assert (_count(nodes), _sums(nodes)) == (0, len(widths) - 1)


@pytest.mark.parametrize("tokens,parts", [(63, 1), (64, 5)])
def test_a_wide_layer_over_few_tokens_stays_whole(tmp_path, tokens, parts):
    nodes, _ = _compile(_wide(4304, 128, tokens), tmp_path, ["y"])
    assert sum(n["op"] == "NpuConv" for n in nodes) == parts


def test_two_wide_layers_without_names(tmp_path):
    """The parts of both were called the same, which onnxruntime refuses."""
    s = Net([1, 96, 2048])
    s.linear("x", "a", 2048, 2048)
    s.linear("a", "y", 2048, 64)
    assert not any(n.name for n in s.nodes)
    nodes, _ = _compile(s, tmp_path, ["y"])
    assert [n["in_c"] for n in nodes if n["op"] == "NpuConv"] == [512] * 8


def _gemm(k, n, m):
    """A vision encoder's rows are a matrix, and its linear layers export as Gemm."""
    s = Net([m, k])
    s.op("Gemm", ["x", s.const("w", s.r.standard_normal((n, k)) / np.sqrt(k)), s.const("b", s.r.standard_normal(n) / 4)],
         "y", transB=1)
    return s


@pytest.mark.parametrize("args,widths", [([], [1024] * 3), (["--ksplit-linear", "0"], [3072])])
def test_a_wide_gemm_over_rows(tmp_path, args, widths):
    nodes, _ = _compile(_gemm(3072, 128, 96), tmp_path, ["y"], *args)
    assert [n["in_c"] for n in nodes if n["op"] == "NpuConv"] == widths


@board
@pytest.mark.parametrize("core", ["0", "3"])
def test_the_numbers_of_a_wide_gemm(tmp_path, core):
    _, want = _compile(_gemm(3072, 128, 96), tmp_path, ["y"])
    _close(_run(tmp_path, core), want)


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("k", [2048, 4304, 2816])
def test_the_numbers_of_a_wide_layer(tmp_path, k, core):
    _, want = _compile(_wide(k, 128, 96), tmp_path, ["y"])
    _close(_run(tmp_path, core), want)


def _large(kh=7, kw=7, c=512, hw=16, stride=1):
    s = Net([1, 16, hw, hw])
    s.conv("x", "a", 16, c, 1)
    s.op("Conv", ["a", s.const("w", s.r.standard_normal((64, c, kh, kw)) / np.sqrt(c * kh * kw)),
                  s.const("b", s.r.standard_normal(64) / 4)], "b_", kernel_shape=[kh, kw], strides=[stride] * 2,
         pads=[kh // 2, kw // 2] * 2)
    s.conv("b_", "y", 64, 16, 1)
    return s


# (kernel, input channels, the slices: 16 kernels of one take three 64 KiB banks at most)
LARGE = [((7, 7), 512, [96] * 5 + [32]), ((5, 5), 512, [192] * 2 + [128]), ((9, 9), 256, [64] * 4),
         ((11, 11), 128, [32] * 4), ((3, 13), 512, [128] * 4), ((5, 11), 512, [96] * 5 + [32]), ((3, 15), 512, [128] * 4),
         ((16, 16), 64, [16] * 4)]


@pytest.mark.parametrize("kernel,c,widths", LARGE)
def test_the_slices_of_a_large_kernel(tmp_path, kernel, c, widths):
    nodes, _ = _compile(_large(*kernel, c), tmp_path, ["y"])
    assert [n["in_c"] for n in nodes if n["op"] == "NpuConv" and (n["kh"], n["kw"]) == kernel] == widths


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("kernel,c,stride", [((7, 7), 512, 1), ((7, 7), 256, 2), ((5, 5), 512, 1), ((11, 11), 128, 1),
                                             ((3, 13), 512, 1)])
def test_the_numbers_of_a_large_kernel(tmp_path, kernel, c, stride, core):
    _, want = _compile(_large(*kernel, c, stride=stride), tmp_path, ["y"])
    _close(_run(tmp_path, core), want)
