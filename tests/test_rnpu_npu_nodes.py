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

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import rnpu.__main__ as compiler  # noqa: E402
from rnpu import mpack  # noqa: E402
from rnpu_cases import CASES  # noqa: E402

# Conversions and layouts, not work.
FREE = {"CpuToNpu", "NpuToCpu", "Preprocess", "Cast", "Reshape", "Identity", "Transpose"}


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


@pytest.mark.parametrize("rows", [1019, 1020, 1021, 1022, 1023, 1500, 2000])
@pytest.mark.parametrize("k", [1, 3])
def test_a_tall_narrow_convolution(rows, k, tmp_path):
    """All its rows fit the convolution buffer, but one task may not read
    them all: the buffer's row count is a register of 10 bits."""
    w = (np.random.default_rng(k).standard_normal((32, 16, k, k)) / 8).astype(np.float32)
    text = _check([h.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[k, k], pads=[k // 2] * 4)],
                  [nh.from_array(w, "w")], [1, 16, rows, 4], [1, 32, rows, 4], tmp_path)
    assert "NpuConv" in text, text[-200:]


@pytest.mark.parametrize("b", [2, 3, 4])
def test_depth_to_space(b, tmp_path):
    """A pixel shuffle by 3 (x3 super-resolution) ran on the NPU, and wrong."""
    c = 4 * b * b
    _check([h.make_node("DepthToSpace", ["x"], ["y"], blocksize=b, mode="CRD")], [], [1, c, 8, 8], [1, 4, 8 * b, 8 * b],
           tmp_path)


@pytest.mark.parametrize("case", CASES, ids=[t.name for t in CASES])
def test_an_operator_between_convolutions(case, tmp_path, monkeypatch):
    """Right, and (but for `npu=False`) without a step on the CPU: with every
    form the NPU can run, the slower ones too."""
    monkeypatch.setenv("RNPU_LEGAL", "all")
    m, x = case.model()
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    del m.graph.output[:]
    m.graph.output.append(h.make_tensor_value_info("z", T.FLOAT, want.shape))
    r, text = _compile(m, tmp_path, x)
    np.save(tmp_path / "x.npy", np.ascontiguousarray(x, np.float32))
    p = subprocess.run([str(RUN), str(r), "--core", "0", "--out", str(tmp_path / "o"), str(tmp_path / "x.npy")],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-300:]
    got = np.load(tmp_path / "o0.npy").reshape(want.shape).astype(np.float64)
    amp = max(float(np.abs(want).max()), 1e-6)
    bad = np.abs(got - want) > 1e-2 * np.abs(want) + 2e-3 * amp
    assert not bad.any(), f"{bad.sum()} of {bad.size} off, the worst by {np.abs(got - want).max()} of {amp}"
    left = {w.split(":")[0] for w in text.split("tensors;")[-1].split()} - FREE
    left = {o for o in left if not o.startswith("Npu")}
    assert not left or not case.npu, f"on the CPU: {left}"


@pytest.mark.parametrize("name", ["b_Max", "c_Conv_d2", "c_Conv_g4", "c_ConvTranspose_k4s2", "c_AveragePool_excl",
                                  "n_LRN", "s_Pad_edge", "s_SpaceToDepth", "f_Exp"])
def test_the_default_keeps_the_faster_forms(name, tmp_path, monkeypatch):
    monkeypatch.delenv("RNPU_LEGAL", raising=False)
    case = next(t for t in CASES if t.name == name)
    m, x = case.model()
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    del m.graph.output[:]
    m.graph.output.append(h.make_tensor_value_info("z", T.FLOAT, want.shape))
    _, text = _compile(m, tmp_path, x)
    left = {w.split(":")[0] for w in text.split("tensors;")[-1].split()} - FREE
    assert all(o.startswith("Npu") for o in left), left


def test_the_default_leaves_the_slower_forms_to_the_cpu(tmp_path, monkeypatch):
    monkeypatch.delenv("RNPU_LEGAL", raising=False)
    case = next(t for t in CASES if t.name == "d_Round")
    m, x = case.model()
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    del m.graph.output[:]
    m.graph.output.append(h.make_tensor_value_info("z", T.FLOAT, want.shape))
    _, text = _compile(m, tmp_path, x)
    assert "Round" in text.split("tensors;")[-1]


@pytest.mark.parametrize("name", ["b_Max", "c_ConvTranspose_k4s2", "n_LRN", "f_Exp"])
def test_keeping_the_interrupt_cpu_awake_changes_no_bit(name, tmp_path, monkeypatch):
    case = next(t for t in CASES if t.name == name)
    m, x = case.model()
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    del m.graph.output[:]
    m.graph.output.append(h.make_tensor_value_info("z", T.FLOAT, want.shape))
    r, _ = _compile(m, tmp_path, x)
    np.save(tmp_path / "x.npy", np.ascontiguousarray(x, np.float32))
    out = {}
    for v in ("0", "1"):
        env = dict(os.environ, RCDL_NPU_KEEP_AWAKE=v)
        p = subprocess.run([str(RUN), str(r), "--core", "0", "--repeat", "5", "--out", str(tmp_path / f"o{v}"),
                            str(tmp_path / "x.npy")], capture_output=True, text=True, timeout=60, env=env)
        assert p.returncode == 0, p.stderr[-300:]
        out[v] = np.load(tmp_path / f"o{v}0.npy")
    assert np.array_equal(out["0"], out["1"])


def _int8_head(tmp_path):
    """An int8 build of an image model ending as PP-OCR's detector does: a
    deconvolution, its bias in an Add, a BatchNormalization and a ReLU on the
    CPU between two NPU tensors, then another with a bias and a sigmoid."""
    rng = np.random.default_rng(4)
    c = lambda nm, a: nh.from_array(np.asarray(a, np.float32), nm)
    n = h.make_node
    init = [c("w0", rng.standard_normal((16, 3, 3, 3)) * 0.3), c("w1", rng.standard_normal((16, 16, 2, 2)) * 0.3),
            c("b1", rng.standard_normal((1, 16, 1, 1))), c("sc", rng.random(16) + 0.5), c("bb", rng.standard_normal(16)),
            c("mu", rng.standard_normal(16) * 0.2), c("var", rng.random(16) + 0.5), c("w2", rng.standard_normal((16, 1, 2, 2)) * 0.3),
            c("b2", rng.standard_normal((1, 1, 1, 1)))]
    nodes = [n("Conv", ["x", "w0"], ["a"], pads=[1] * 4), n("Relu", ["a"], ["r"]),
             n("ConvTranspose", ["r", "w1"], ["d"], kernel_shape=[2, 2], strides=[2, 2]), n("Add", ["d", "b1"], ["e"]),
             n("BatchNormalization", ["e", "sc", "bb", "mu", "var"], ["f"]), n("Relu", ["f"], ["g"]),
             n("ConvTranspose", ["g", "w2"], ["k"], kernel_shape=[2, 2], strides=[2, 2]), n("Add", ["k", "b2"], ["l"]),
             n("Sigmoid", ["l"], ["y"])]
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 32, 32])],
                                  [h.make_tensor_value_info("y", T.FLOAT, [1, 1, 128, 128])], init),
                     opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    save(m, str(tmp_path / "m.onnx"))
    cal = []
    for k in range(8):
        p = tmp_path / f"c{k}.npy"
        np.save(p, rng.integers(0, 256, (1, 3, 32, 32)).astype(np.uint8))
        cal.append(str(p))
    (tmp_path / "cal.txt").write_text("\n".join(cal))
    x = rng.integers(0, 256, (1, 32, 32, 3)).astype(np.uint8)
    np.save(tmp_path / "x.npy", x)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "int8", "--mean", "127.5,127.5,127.5",
                       "--std", "64,64,64", "--calib", str(tmp_path / "cal.txt")])
    return tmp_path / "m.rnpu"


def test_int8_operators_between_npu_tensors_become_a_table_that_changes_no_bit(tmp_path):
    r = _int8_head(tmp_path)
    out, text = {}, {}
    for k, env in (("table", {}), ("none", {"RCDL_NPU_NO_TABLE": "1"})):
        p = subprocess.run([str(RUN), str(r), "--core", "0", "--repeat", "3", "--profile", "--out", str(tmp_path / k),
                            str(tmp_path / "x.npy")], capture_output=True, text=True, timeout=60, env=dict(os.environ, **env))
        assert p.returncode == 0, p.stderr[-300:]
        out[k], text[k] = np.load(tmp_path / f"{k}0.npy"), p.stdout
    assert "table per channel" in text["table"], text["table"][-600:]
    assert "(in the table)" in text["table"] or "table per channel" in text["table"]
    assert np.array_equal(out["table"], out["none"])


def test_an_int8_output_activation_stays_on_the_cpu(tmp_path):
    """A sigmoid by itself (its convolution has an activation already) at the
    end of an int8 model: looked up on the CPU
    as the integers come over, not an NPU convolution of its own (YOLOP's two
    heads: 13.9 ms each over 640 x 640 x 2)."""
    rng = np.random.default_rng(6)
    c = lambda nm, a: nh.from_array(np.asarray(a, np.float32), nm)
    n = h.make_node
    m = h.make_model(h.make_graph(
        [n("Conv", ["x", "w0"], ["a"], pads=[1] * 4), n("Relu", ["a"], ["r"]), n("Conv", ["r", "w1"], ["b"], pads=[1] * 4),
         n("HardSwish", ["b"], ["s"]), n("Sigmoid", ["s"], ["y"])], "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 64, 64])],
        [h.make_tensor_value_info("y", T.FLOAT, [1, 2, 64, 64])],
        [c("w0", rng.standard_normal((16, 3, 3, 3)) * 0.3), c("w1", rng.standard_normal((2, 16, 3, 3)) * 0.3)]),
        opset_imports=[h.make_opsetid("", 14)])
    m.ir_version = 8
    save(m, str(tmp_path / "m.onnx"))
    cal = []
    for k in range(6):
        cal.append(str(tmp_path / f"c{k}.npy"))
        np.save(cal[-1], rng.integers(0, 256, (1, 3, 64, 64)).astype(np.uint8))
    (tmp_path / "cal.txt").write_text("\n".join(cal))
    np.save(tmp_path / "x.npy", rng.integers(0, 256, (1, 64, 64, 3)).astype(np.uint8))
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "int8", "--mean", "127.5,127.5,127.5",
                       "--std", "64,64,64", "--calib", str(tmp_path / "cal.txt")])
    assert "Sigmoid:1" in out.getvalue(), out.getvalue()[-300:]
    got = {}
    for k, env in (("table", {}), ("none", {"RCDL_NPU_NO_TABLE": "1"})):
        p = subprocess.run([str(RUN), str(tmp_path / "m.rnpu"), "--core", "0", "--profile", "--out", str(tmp_path / k),
                            str(tmp_path / "x.npy")], capture_output=True, text=True, timeout=60, env=dict(os.environ, **env))
        assert p.returncode == 0, p.stderr[-300:]
        got[k] = np.load(tmp_path / f"{k}0.npy")
        if k == "table":
            assert "looked up" in p.stdout, p.stdout[-500:]
    assert np.array_equal(got["table"], got["none"])


def _int8_se(tmp_path, gates):
    """An int8 build of a squeeze-and-excitation block as PP-OCR's RSE layers
    are: x + x * hardsigmoid(conv(relu(conv(mean(x))))), then a convolution."""
    rng = np.random.default_rng(9)
    c = lambda nm, a: nh.from_array(np.asarray(a, np.float32), nm)
    n = h.make_node
    init = [c("w0", rng.standard_normal((32, 3, 3, 3)) * 0.3), c("w1", rng.standard_normal((8, 32, 1, 1)) * 0.3),
            c("w2", rng.standard_normal((32, 8, 1, 1)) * 0.3), c("w3", rng.standard_normal((16, 32, 3, 3)) * 0.1)]
    nodes = [n("Conv", ["x", "w0"], ["a"], pads=[1] * 4), n("Relu", ["a"], ["r"]), n("GlobalAveragePool", ["r"], ["m"]),
             n("Conv", ["m", "w1"], ["s1"]), n("Relu", ["s1"], ["s2"]), n("Conv", ["s2", "w2"], ["s3"]),
             n("HardSigmoid", ["s3"], ["g"], alpha=0.2, beta=0.5), n("Mul", ["r", "g"], ["p"]), n("Add", ["r", "p"], ["q"]),
             n("Conv", ["q", "w3"], ["y"], pads=[1] * 4)]
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 64, 64])],
                                  [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 64, 64])], init),
                     opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    save(m, str(tmp_path / "m.onnx"))
    cal = []
    for k in range(8):
        p = tmp_path / f"c{k}.npy"
        np.save(p, rng.integers(0, 256, (1, 3, 64, 64)).astype(np.uint8))
        cal.append(str(p))
    (tmp_path / "cal.txt").write_text("\n".join(cal))
    x = rng.integers(0, 256, (1, 64, 64, 3)).astype(np.uint8)
    np.save(tmp_path / "x.npy", x)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "int8", "--mean", "127.5,127.5,127.5",
                       "--std", "64,64,64", "--calib", str(tmp_path / "cal.txt")] + (["--int8-gates"] if gates else []))
    p = subprocess.run([str(RUN), str(tmp_path / "m.rnpu"), "--core", "0", "--out", str(tmp_path / "o"), str(tmp_path / "x.npy")],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-300:]
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"x": ((x.transpose(0, 3, 1, 2).astype(np.float32) - 127.5) / 64.0)})[0]
    return np.load(tmp_path / "o0.npy").reshape(want.shape).astype(np.float64), want.astype(np.float64), p.stdout


@pytest.mark.parametrize("gates", [False, True])
def test_an_int8_squeeze_and_excitation_gate_on_the_npu_with_int8_gates(tmp_path, gates):
    """--int8-gates puts x * gate on the NPU (through fp16 and back); without
    it the product stays on the CPU. Either way the block computes the same,
    within int8's error."""
    got, want, text = _int8_se(tmp_path, gates)
    cpu = text.split("cpu:")[1].split(")")[0]
    assert ("Mul" not in cpu) == gates, cpu
    cos = float((got * want).sum() / (np.linalg.norm(got) * np.linalg.norm(want)))
    assert cos > 0.995, cos


@pytest.mark.parametrize("once", [False, True])
def test_fp16_lut_once_takes_the_gate_out_of_the_table(tmp_path, once):
    """--lut-once: a squeeze-and-excitation's hard sigmoid as the EW stage's
    minimum with ones (clip(x, 0, 1), no table) and the hard swishes with one
    table step; the block computes the same within fp16's error."""
    rng = np.random.default_rng(12)
    c = lambda nm, a: nh.from_array(np.asarray(a, np.float32), nm)
    n = h.make_node
    init = [c("w0", rng.standard_normal((32, 16, 3, 3)) * 0.2), c("w1", rng.standard_normal((8, 32, 1, 1)) * 0.3),
            c("w2", rng.standard_normal((32, 8, 1, 1)) * 0.3), c("b2", rng.standard_normal(32)),
            c("w3", rng.standard_normal((16, 32, 1, 1)) * 0.2)]
    nodes = [n("Conv", ["x", "w0"], ["a"], pads=[1] * 4), n("HardSwish", ["a"], ["s"]), n("GlobalAveragePool", ["s"], ["m"]),
             n("Conv", ["m", "w1"], ["e1"]), n("Relu", ["e1"], ["e2"]), n("Conv", ["e2", "w2", "b2"], ["e3"]),
             n("HardSigmoid", ["e3"], ["gt"], alpha=0.2, beta=0.5), n("Mul", ["s", "gt"], ["p"]),
             n("Conv", ["p", "w3"], ["q"]), n("HardSwish", ["q"], ["y"])]
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 16, 24, 40])],
                                  [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 24, 40])], init),
                     opset_imports=[h.make_opsetid("", 14)])
    m.ir_version = 8
    x = rng.standard_normal((1, 16, 24, 40)).astype(np.float32)
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    f, r, s = tmp_path / "m.onnx", tmp_path / "m.rnpu", tmp_path / "s.npz"
    save(m, str(f))
    np.savez(s, in0=x)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        compiler.main([str(f), str(r), "--precision", "fp16", "--plain-input", "--input-type", "f32", "--sample", str(s)] +
                      (["--lut-once"] if once else []))
    np.save(tmp_path / "x.npy", x)
    p = subprocess.run([str(RUN), str(r), "--core", "0", "--out", str(tmp_path / "o"), str(tmp_path / "x.npy")],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-300:]
    got = np.load(tmp_path / "o0.npy").reshape(want.shape).astype(np.float64)
    amp = float(np.abs(want).max())
    assert np.abs(got - want).max() <= 1e-2 * amp, (np.abs(got - want).max(), amp)
    nodes_ = mpack.loads(r.read_bytes())["nodes"]
    mins = [q for q in nodes_ if q.get("add_min")]
    assert (len(mins) == 1) == once, [q.get("act") for q in nodes_ if q["op"] == "NpuConv"]
    steps = {q.get("lut_step") for q in nodes_ if q["op"] == "NpuConv" and q.get("act") == 4}
    assert len(steps) == 1 or not once, steps


def test_npu_until_keeps_the_rest_on_the_cpu(tmp_path):
    """--npu-until TENSOR: the NPU takes the nodes up to the one making
    TENSOR, the CPU every node after it; the result the same."""
    rng = np.random.default_rng(13)
    c = lambda nm, a: nh.from_array(np.asarray(a, np.float32), nm)
    n = h.make_node
    init = [c("w0", rng.standard_normal((16, 8, 3, 3)) * 0.2), c("w1", rng.standard_normal((16, 16, 1, 1)) * 0.2)]
    nodes = [n("Conv", ["x", "w0"], ["a"], pads=[1] * 4), n("Relu", ["a"], ["r"]), n("Conv", ["r", "w1"], ["b"]),
             n("Sigmoid", ["b"], ["y"])]
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 8, 16, 20])],
                                  [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 16, 20])], init),
                     opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    x = rng.standard_normal((1, 8, 16, 20)).astype(np.float32)
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    f, r, s = tmp_path / "m.onnx", tmp_path / "m.rnpu", tmp_path / "s.npz"
    save(m, str(f))
    np.savez(s, in0=x)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        compiler.main([str(f), str(r), "--precision", "fp16", "--plain-input", "--input-type", "f32", "--sample", str(s),
                       "--npu-until", "r"])
    np.save(tmp_path / "x.npy", x)
    p = subprocess.run([str(RUN), str(r), "--core", "0", "--out", str(tmp_path / "o"), str(tmp_path / "x.npy")],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-300:]
    got = np.load(tmp_path / "o0.npy").reshape(want.shape).astype(np.float64)
    assert np.abs(got - want).max() <= 1e-2 * float(np.abs(want).max())
    cpu = p.stdout.split("cpu:")[1].split(")")[0]
    assert "Conv" in cpu and "Sigmoid" in cpu, cpu
    assert "npu: 1 ops" in p.stdout, p.stdout.split("\n")[0]


@pytest.mark.parametrize("se16", [False, True])
def test_an_int8_squeeze_and_excitation_in_fp16_with_int8_se16(tmp_path, se16):
    """--int8-se16: the block (mean over the map, two 1x1 convolutions, hard
    sigmoid, x * gate) as one fp16 op on the NPU, quantized once; without it
    the mean and the product stay on the CPU. The same within int8's error."""
    rng = np.random.default_rng(14)
    c = lambda nm, a: nh.from_array(np.asarray(a, np.float32), nm)
    n = h.make_node
    init = [c("w0", rng.standard_normal((32, 3, 3, 3)) * 0.3), c("w1", rng.standard_normal((8, 32, 1, 1)) * 0.3),
            c("b1", rng.standard_normal(8) * 0.1), c("w2", rng.standard_normal((32, 8, 1, 1)) * 0.3),
            c("b2", rng.standard_normal(32) * 0.1), c("w3", rng.standard_normal((16, 32, 3, 3)) * 0.1),
            nh.from_array(np.array([2, 3], np.int64), "ax")]
    nodes = [n("Conv", ["x", "w0"], ["a"], pads=[1] * 4), n("Relu", ["a"], ["r"]), n("ReduceMean", ["r", "ax"], ["m"]),
             n("Conv", ["m", "w1", "b1"], ["s1"]), n("Relu", ["s1"], ["s2"]), n("Conv", ["s2", "w2", "b2"], ["s3"]),
             n("HardSigmoid", ["s3"], ["gt"], alpha=0.2, beta=0.5), n("Mul", ["r", "gt"], ["p"]),
             n("Conv", ["p", "w3"], ["y"], pads=[1] * 4)]
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 48, 64])],
                                  [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 48, 64])], init),
                     opset_imports=[h.make_opsetid("", 18)])
    m.ir_version = 8
    save(m, str(tmp_path / "m.onnx"))
    cal = []
    for k in range(8):
        p = tmp_path / f"c{k}.npy"
        np.save(p, rng.integers(0, 256, (1, 3, 48, 64)).astype(np.uint8))
        cal.append(str(p))
    (tmp_path / "cal.txt").write_text("\n".join(cal))
    x = rng.integers(0, 256, (1, 48, 64, 3)).astype(np.uint8)
    np.save(tmp_path / "x.npy", x)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "int8", "--mean", "127.5,127.5,127.5",
                       "--std", "64,64,64", "--calib", str(tmp_path / "cal.txt")] + (["--int8-se16"] if se16 else []))
    p = subprocess.run([str(RUN), str(tmp_path / "m.rnpu"), "--core", "0", "--out", str(tmp_path / "o"), str(tmp_path / "x.npy")],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-300:]
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"x": ((x.transpose(0, 3, 1, 2).astype(np.float32) - 127.5) / 64.0)})[0].astype(np.float64)
    got = np.load(tmp_path / "o0.npy").reshape(want.shape).astype(np.float64)
    cos = float((got * want).sum() / (np.linalg.norm(got) * np.linalg.norm(want)))
    assert cos > 0.995, cos
    cpu = p.stdout.split("cpu:")[1].split(")")[0]
    assert ("Mul" not in cpu and "ReduceMean" not in cpu) == se16, cpu


def test_int8_mixed_precision_fp16_ops(tmp_path):
    """--fp16-ops N: the N convolutions --sensitivity ranks first computed in
    fp16 between their int8 input and output (an int8 -> fp16 conversion, the
    fp16 convolution, a conversion back); the model as close to float."""
    rng = np.random.default_rng(15)
    c = lambda nm, a: nh.from_array(np.asarray(a, np.float32), nm)
    n = h.make_node
    init = [c("w0", rng.standard_normal((16, 3, 3, 3)) * 0.3), c("w1", rng.standard_normal((16, 16, 3, 3)) * 0.15),
            c("b1", rng.standard_normal(16) * 0.1), c("w2", rng.standard_normal((16, 16, 1, 1)) * 0.3),
            c("w3", rng.standard_normal((8, 16, 3, 3)) * 0.15)]
    nodes = [n("Conv", ["x", "w0"], ["a"], pads=[1] * 4), n("Relu", ["a"], ["r0"]),
             n("Conv", ["r0", "w1", "b1"], ["b"], pads=[1] * 4), n("Relu", ["b"], ["r1"]),
             n("Conv", ["r1", "w2"], ["d"]), n("Relu", ["d"], ["r2"]), n("Conv", ["r2", "w3"], ["y"], pads=[1] * 4)]
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 32, 40])],
                                  [h.make_tensor_value_info("y", T.FLOAT, [1, 8, 32, 40])], init),
                     opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    save(m, str(tmp_path / "m.onnx"))
    cal = []
    for k in range(8):
        p = tmp_path / f"c{k}.npy"
        np.save(p, rng.integers(0, 256, (1, 3, 32, 40)).astype(np.uint8))
        cal.append(str(p))
    (tmp_path / "cal.txt").write_text("\n".join(cal))
    x = rng.integers(0, 256, (1, 32, 40, 3)).astype(np.uint8)
    np.save(tmp_path / "x.npy", x)
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "int8", "--mean", "127.5,127.5,127.5",
                       "--std", "64,64,64", "--calib", str(tmp_path / "cal.txt"), "--fp16-ops", "2"])
    assert out.getvalue().count("rnpu: fp16: ") == 2, out.getvalue()[-500:]
    p = subprocess.run([str(RUN), str(tmp_path / "m.rnpu"), "--core", "0", "--out", str(tmp_path / "o"), str(tmp_path / "x.npy")],
                       capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, p.stderr[-300:]
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(
        None, {"x": ((x.transpose(0, 3, 1, 2).astype(np.float32) - 127.5) / 64.0)})[0].astype(np.float64)
    got = np.load(tmp_path / "o0.npy").reshape(want.shape).astype(np.float64)
    assert float((got * want).sum() / (np.linalg.norm(got) * np.linalg.norm(want))) > 0.995
    assert sum(1 for q in mpack.loads((tmp_path / "m.rnpu").read_bytes())["nodes"] if q["op"] == "NpuDpu") == 4


@pytest.mark.parametrize("width", [304, 300, 70])
def test_a_second_input_buffer_is_read_at_any_width(tmp_path, width):
    """Model::swapInput() with the picture in either buffer, the other one empty: the same result. (The RK3576
    reads an image whose width is no multiple of 16 from a copy, which has to be made from the right one.)"""
    rng = np.random.default_rng(3)
    n = h.make_node
    init = [nh.from_array((rng.standard_normal(s) * 0.3).astype(np.float32), k) for k, s in (("w0", (16, 3, 3, 3)), ("w1", (8, 16, 1, 1)))]
    m = h.make_model(h.make_graph([n("Conv", ["x", "w0"], ["a"], strides=[2, 2]), n("Relu", ["a"], ["r"]), n("Conv", ["r", "w1"], ["y"])],
                                  "g", [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 48, width])],
                                  [h.make_tensor_value_info("y", T.FLOAT, None)], init), opset_imports=[h.make_opsetid("", 13)])
    m.ir_version = 8
    save(m, str(tmp_path / "m.onnx"))
    cal = []
    for k in range(4):
        cal.append(str(tmp_path / f"c{k}.npy"))
        np.save(cal[-1], rng.integers(0, 256, (1, 3, 48, width)).astype(np.uint8))
    (tmp_path / "cal.txt").write_text("\n".join(cal))
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--precision", "int8", "--mean", "127.5,127.5,127.5",
                       "--std", "64,64,64", "--calib", str(tmp_path / "cal.txt")])
    np.save(tmp_path / "x.npy", rng.integers(0, 256, (1, 48, width, 3)).astype(np.uint8))
    out = {}
    for swaps in (0, 1, 2, 3):
        p = subprocess.run([str(RUN), str(tmp_path / "m.rnpu"), "--core", "0", "--swap", str(swaps), "--out", str(tmp_path / f"s{swaps}_"),
                            str(tmp_path / "x.npy")], capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, p.stderr[-300:]
        out[swaps] = np.load(tmp_path / f"s{swaps}_0.npy")
    assert len(np.unique(out[0])) > 20
    for swaps in (1, 2, 3):
        assert np.array_equal(out[swaps], out[0]), swaps
