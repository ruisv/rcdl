# SPDX-License-Identifier: Apache-2.0
"""Graph forms that broke the compiler or the runtime on published models
(speech encoders, CLIP's text tower, a TensorFlow DeepLab, a licence-plate
reader, YOLO heads with TopK): each against onnxruntime.

Needs the compile env (onnx, onnxruntime), build/npu_run and the NPU; the
IR-level ones only the compile env."""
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
from rnpu import ir, mpack, npu  # noqa: E402

RUN = pathlib.Path(os.environ.get("RCDL_NPU_RUN", ROOT / "build" / "npu_run"))
ON_BOARD = RUN.exists() and platform.machine() == "aarch64" and sys.platform == "linux"
board = pytest.mark.skipif(not ON_BOARD, reason="no build/npu_run on the board")


def _model(nodes, inputs, outputs, inits=(), opset=13):
    m = h.make_model(h.make_graph(nodes, "g", inputs, outputs, list(inits)), opset_imports=[h.make_opsetid("", opset)])
    m.ir_version = 8
    return m


def _compile_run(m, tmp_path, feeds, args, raws=None, core="0"):
    """Compiles m with args, runs it on core 0 ("3": on all) with raws (default: feeds); (outputs, compiler text)."""
    save(m, str(tmp_path / "m.onnx"))
    raws = feeds if raws is None else raws
    np.savez(tmp_path / "s.npz", **{f"in{k}": np.ascontiguousarray(r) for k, r in enumerate(raws)})
    out = io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + args)
    ins = []
    for k, r in enumerate(raws):
        p = tmp_path / f"in{k}.npy"
        a = np.asarray(r)
        np.save(p, np.ascontiguousarray(a if a.dtype == np.uint8 else a.astype(np.float32)))  # (images stay bytes)
        ins.append(str(p))
    p = subprocess.run([str(RUN), str(tmp_path / "m.rnpu"), "--core", core, "--out", str(tmp_path / "o")] + ins,
                       capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-300:]
    k, got = 0, []
    while (tmp_path / f"o{k}.npy").exists():
        got.append(np.load(tmp_path / f"o{k}.npy"))
        k += 1
    return got, out.getvalue()


def _ort(m, feeds):
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return s.run(None, dict(zip([i.name for i in s.get_inputs()], feeds)))


def _cos(a, b):
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


@board
@pytest.mark.parametrize("ci,co,L,k,s,p", [(16, 16, 20000, 3, 1, 1), (24, 24, 40000, 3, 2, 1), (1, 32, 60000, 10, 5, 0)])
def test_a_1d_convolution_over_a_long_sequence(ci, co, L, k, s, p, tmp_path):
    """Output rows past the 13-bit notch and input bands past the 11-bit
    width (wav2vec2's 64000 columns): it failed to build its registers."""
    rng = np.random.default_rng(L)
    w = (rng.standard_normal((co, ci, k)) / np.sqrt(ci * k)).astype(np.float32)
    Lo = (L + 2 * p - k) // s + 1
    m = _model([h.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[k], strides=[s], pads=[p, p])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, ci, L])], [h.make_tensor_value_info("y", T.FLOAT, [1, co, Lo])],
               [nh.from_array(w, "w")])
    x = rng.standard_normal((1, ci, L)).astype(np.float32)
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert "NpuConv" in text, text[-300:]
    assert _cos(got[0], _ort(m, [x])[0]) > 0.9999


@board
def test_a_pool_whose_windows_leave_the_last_rows(tmp_path):
    """LPRNet's 4 x 10 average pool of stride 4 over 18 rows: the last two
    rows belong to no window, and the task holding them counted 2^30 rows."""
    m = _model([h.make_node("AveragePool", ["x"], ["y"], kernel_shape=[4, 10], strides=[4, 2])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 256, 18, 44])], [h.make_tensor_value_info("y", T.FLOAT, [1, 256, 4, 18])])
    x = np.random.default_rng(3).standard_normal((1, 256, 18, 44)).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert _cos(got[0], _ort(m, [x])[0]) > 0.9999


@board
def test_token_ids_stay_integers(tmp_path):
    """CLIP's input_ids through a Reshape to the embedding table: held on the
    NPU in fp16, 49406 became 49408, past the table."""
    table = np.random.default_rng(4).standard_normal((49408, 8)).astype(np.float32)
    m = _model([h.make_node("Reshape", ["ids", "shp"], ["r"]), h.make_node("Gather", ["tab", "r"], ["e"], axis=0),
                h.make_node("Relu", ["e"], ["y"])],
               [h.make_tensor_value_info("ids", T.INT64, [1, 20])], [h.make_tensor_value_info("y", T.FLOAT, [1, 20, 8])],
               [nh.from_array(table, "tab"), nh.from_array(np.array([1, 20], np.int64), "shp")])
    ids = np.array([[49406, 320, 1125, 539, 49407, 40001, 2049, 2051] + [0] * 12], np.int64)
    got, _ = _compile_run(m, tmp_path, [ids], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"],
                          raws=[ids.astype(np.float32)])
    np.testing.assert_allclose(got[0].reshape(1, 20, 8), _ort(m, [ids])[0], atol=2e-2, rtol=2e-2)


@board
def test_a_wide_linear_layer_at_opset_12(tmp_path):
    """A linear layer split along K (two halves) wrote Split's sizes as an
    input, which opset 12 does not have (Whisper's and wav2vec2's MLPs)."""
    rng = np.random.default_rng(5)
    w = (rng.standard_normal((3072, 64)) / 55).astype(np.float32)
    m = _model([h.make_node("MatMul", ["x", "w"], ["y"])], [h.make_tensor_value_info("x", T.FLOAT, [1, 16, 3072])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 64])], [nh.from_array(w, "w")], opset=12)
    x = rng.standard_normal((1, 16, 3072)).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert _cos(got[0], _ort(m, [x])[0]) > 0.9999


@board
def test_a_layernorm_of_a_gelu(tmp_path):
    """wav2vec2's projection: a LayerNorm whose input is a table's output
    (integers times the table's step), its deviation's addend as it is."""
    rng = np.random.default_rng(6)
    C = 64
    nodes = [h.make_node("Div", ["x", "r2"], ["a"]), h.make_node("Erf", ["a"], ["e"]), h.make_node("Add", ["e", "one"], ["e1"]),
             h.make_node("Mul", ["x", "e1"], ["g0"]), h.make_node("Mul", ["g0", "half"], ["g"]),
             h.make_node("LayerNormalization", ["g", "gam", "bet"], ["y"], axis=-1, epsilon=1e-5)]
    c = lambda nm, v: nh.from_array(np.asarray(v, np.float32), nm)
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, 128, C])], [h.make_tensor_value_info("y", T.FLOAT, [1, 128, C])],
               [c("r2", np.sqrt(2.0)), c("one", 1.0), c("half", 0.5), c("gam", 1 + 0.1 * rng.standard_normal(C)),
                c("bet", 0.1 * rng.standard_normal(C))], opset=17)
    x = (2 * rng.standard_normal((1, 128, C))).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert _cos(got[0], _ort(m, [x])[0]) > 0.999


@board
def test_a_4d_state_input_as_declared(tmp_path):
    """A decoder's cached keys [1, 4, 15, 64] beside its token: with
    --plain-inputs every input is fed as the model declares it."""
    rng = np.random.default_rng(7)
    m = _model([h.make_node("ReduceMean", ["k"], ["km"], axes=[2], keepdims=1), h.make_node("Add", ["km", "t"], ["y"])],
               [h.make_tensor_value_info("t", T.FLOAT, [1, 1, 1, 64]), h.make_tensor_value_info("k", T.FLOAT, [1, 4, 15, 64])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 4, 1, 64])])
    t, k = rng.standard_normal((1, 1, 1, 64)).astype(np.float32), rng.standard_normal((1, 4, 15, 64)).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [t, k], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    np.testing.assert_allclose(got[0].reshape(1, 4, 1, 64), _ort(m, [t, k])[0], atol=1e-2)


@board
def test_an_image_whose_rows_are_not_16_byte_cells(tmp_path):
    """DeepLab's 513 RGB pixels, a 3 x 3 stride-2 convolution padded by 1:
    the NPU's tasks start on rows 16 apart and no output row starts on one;
    the CPU converts the image instead of the NPU reading its pixels."""
    rng = np.random.default_rng(8)
    w = (rng.standard_normal((16, 3, 3, 3)) / 5).astype(np.float32)
    m = _model([h.make_node("Conv", ["x", "w"], ["c"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
                h.make_node("Relu", ["c"], ["y"])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 513, 513])], [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 257, 257])],
               [nh.from_array(w, "w")])
    img = rng.integers(0, 256, (1, 513, 513, 3)).astype(np.uint8)
    cal = tmp_path / "cal.txt"
    paths = []
    for i in range(4):
        p = tmp_path / f"c{i}.npy"
        np.save(p, rng.integers(0, 256, (1, 513, 513, 3)).astype(np.uint8))
        paths.append(str(p))
    cal.write_text("\n".join(paths))
    got, _ = _compile_run(m, tmp_path, [img], ["--precision", "int8", "--mean", "127.5,127.5,127.5", "--std", "127.5,127.5,127.5",
                                               "--calib", str(cal)])
    x = (img.astype(np.float32) - 127.5) / 127.5
    assert _cos(got[0], _ort(m, [x.transpose(0, 3, 1, 2)])[0]) > 0.99


@board
@pytest.mark.parametrize("B", [2, 3, 4])
def test_an_unrolled_batch_keeps_wide_attention_scores_off_the_npu(tmp_path, B):
    """The tensors unrolled per element ("s#b0:0") did not inherit the
    pre-unroll big set: a batch=2 vision transformer fused its first
    attention layer (scores near 65000) into the NPU, and cosine fell to
    0.32 while batch=1 was accurate."""
    rng = np.random.default_rng(7)
    nodes = [h.make_node("Transpose", ["k"], ["kt"], perm=[0, 1, 3, 2]),
             h.make_node("MatMul", ["q", "kt"], ["s"]),
             h.make_node("Softmax", ["s"], ["p"], axis=-1),
             h.make_node("MatMul", ["p", "v"], ["y"])]
    shapes = [[B, 2, 4, 8]] * 3
    m = _model(nodes, [h.make_tensor_value_info(n, T.FLOAT, sh) for n, sh in zip(("q", "k", "v"), shapes)],
               [h.make_tensor_value_info("y", T.FLOAT, shapes[0])])
    feeds = [rng.standard_normal(sh).astype(np.float32) * s for sh, s in zip(shapes, (500.0, 500.0, 1.0))]
    got, _ = _compile_run(m, tmp_path, feeds, ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert _cos(got[0], _ort(m, feeds)[0]) > 0.999


@board
@pytest.mark.parametrize("B", [1, 2, 3, 4])
def test_a_batch_of_tokens_with_a_constant_token_each(tmp_path, B):
    """A class token per element (a constant [B, 1, K]) before the tokens, a
    scale of fewer axes, a LayerNorm over values of a small variance and a
    linear layer: each element as it is in a batch of 1."""
    rng = np.random.default_rng(11)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    nodes = [h.make_node("Concat", ["cls", "x"], ["t"], axis=1), h.make_node("Mul", ["t", "scale"], ["m"]),
             h.make_node("LayerNormalization", ["m", "g", "b"], ["l"], axis=-1, epsilon=1e-6),
             h.make_node("MatMul", ["l", "w"], ["y"])]
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [B, 15, 64]), h.make_tensor_value_info("scale", T.FLOAT, [16, 64])],
               [h.make_tensor_value_info("y", T.FLOAT, [B, 16, 32])],
               [nh.from_array(f32(B, 1, 64), "cls"), nh.from_array(np.ones(64, np.float32), "g"),
                nh.from_array(np.zeros(64, np.float32), "b"), nh.from_array(f32(64, 32) / 8, "w")], opset=17)
    feeds = [f32(B, 15, 64), np.abs(f32(16, 64)) * 0.02 + 0.01]
    got, _ = _compile_run(m, tmp_path, feeds, ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    want = _ort(m, feeds)[0]
    for b in range(B):
        assert _cos(got[0][b], want[b]) > 0.999


POOL_FORMS = ["conv", "depthwise", "hard swish", "depthwise hard swish", "addition", "addition hard swish",
              "transposed", "average pool", "wide window", "to an average pool", "to a global pool"]


@board
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("form", POOL_FORMS)
@pytest.mark.parametrize("c", [8, 16, 32, 48, 64, 80, 96, 128])
def test_a_pool_right_after_a_convolution(tmp_path, c, form, precision):
    """The runtime runs an int8 max pool in the task of the convolution
    before it, on one core. That gave wrong values after a depthwise
    convolution, and on an RK3588 after an addition with a table activation;
    an RK3576 hung with an odd number of 16-channel groups."""
    rng = np.random.default_rng(c)
    dw = form.startswith("depthwise") or form == "average pool"
    k = c if dw or form.startswith("addition") else 16
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    inits = [nh.from_array(f32(k, 3, 1, 1) / 2, "f")]
    nodes = [h.make_node("Conv", ["x", "f"], ["i"], kernel_shape=[1, 1])]
    size = 16
    if form == "average pool":  # (a depthwise convolution on the NPU)
        nodes.append(h.make_node("AveragePool", ["i"], ["b"], kernel_shape=[2, 2], strides=[2, 2]))
        size = 8
    elif form == "transposed":
        inits.append(nh.from_array(f32(k, c, 2, 2) / 2, "w"))
        nodes.append(h.make_node("ConvTranspose", ["i", "w"], ["b"], kernel_shape=[2, 2], strides=[2, 2]))
        size = 32
    else:
        inits.append(nh.from_array(f32(c, 1 if dw else k, 3, 3) / 4, "w"))
        nodes.append(h.make_node("Conv", ["i", "w"], ["a"], kernel_shape=[3, 3], pads=[1] * 4, group=c if dw else 1))
        nodes += {"addition": [h.make_node("Add", ["a", "i"], ["s"]), h.make_node("Relu", ["s"], ["b"])],
                  "addition hard swish": [h.make_node("Add", ["a", "i"], ["s"]), h.make_node("HardSwish", ["s"], ["b"])],
                  "hard swish": [h.make_node("HardSwish", ["a"], ["b"])],
                  "depthwise hard swish": [h.make_node("HardSwish", ["a"], ["b"])]}.get(form, [h.make_node("Relu", ["a"], ["b"])])
    if form == "to a global pool":
        nodes.append(h.make_node("GlobalAveragePool", ["b"], ["y"]))
        size = 1
    elif form == "wide window":
        nodes.append(h.make_node("MaxPool", ["b"], ["y"], kernel_shape=[3, 3], strides=[1, 1], pads=[1] * 4))
    else:
        nodes.append(h.make_node("AveragePool" if form == "to an average pool" else "MaxPool", ["b"], ["y"],
                                 kernel_shape=[2, 2], strides=[2, 2]))
        size //= 2
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 16, 16])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, c, size, size])], inits, opset=14)
    x = rng.integers(0, 256, (1, 16, 16, 3), dtype=np.uint8)
    np.save(tmp_path / "cal.npy", x)
    (tmp_path / "cal.txt").write_text(str(tmp_path / "cal.npy") + "\n")
    planar = ((x.astype(np.float32) - 128) / 64).transpose(0, 3, 1, 2)
    if precision == "int8":
        got, text = _compile_run(m, tmp_path, [x], ["--precision", "int8", "--mean", "128,128,128", "--std", "64,64,64",
                                                    "--calib", str(tmp_path / "cal.txt")])
    else:
        got, text = _compile_run(m, tmp_path, [planar], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert "NpuConv" in text, text[-200:]
    want = _ort(m, [planar])[0]
    limit = 3e-2 if precision == "int8" else 5e-3
    assert np.sqrt(np.mean((got[0].reshape(want.shape) - want) ** 2)) < limit * np.abs(want).max()
    p = subprocess.run([str(RUN), str(tmp_path / "m.rnpu"), "--core", "0", "--no-fuse", "--out", str(tmp_path / "n"),
                        str(tmp_path / "in0.npy")], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-300:]
    assert np.array_equal(np.load(tmp_path / "n0.npy"), got[0])


@board
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("c", [1, 3, 15, 17, 33, 55])
@pytest.mark.parametrize("k", [16, 24, 40, 48, 56, 72, 75, 88])
def test_an_odd_number_of_channels_out_of_part_of_a_group(tmp_path, k, c, precision):
    """The kernel that makes the count even is as wide as the others, also in
    the last group of input channels when that is not a whole one of 32: a
    wider one moved every kernel position after the first."""
    rng = np.random.default_rng(100 * k + c)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    m = _model([h.make_node("Conv", ["x", "f"], ["i"]),
                h.make_node("Conv", ["i", "w"], ["y"], kernel_shape=[3, 3], pads=[1] * 4)],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 14, 18])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, c, 14, 18])],
               [nh.from_array(f32(k, 3, 1, 1) / 2, "f"), nh.from_array(f32(c, k, 3, 3) / 9, "w")])
    x = rng.integers(0, 256, (1, 14, 18, 3), dtype=np.uint8)
    planar = ((x.astype(np.float32) - 128) / 64).transpose(0, 3, 1, 2)
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(str(tmp_path / "cal.npy") + "\n")
        got, _ = _compile_run(m, tmp_path, [x], ["--precision", "int8", "--mean", "128,128,128", "--std", "64,64,64",
                                                 "--calib", str(tmp_path / "cal.txt")])
    else:
        got, _ = _compile_run(m, tmp_path, [planar], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    want = _ort(m, [planar])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < (4e-2 if precision == "int8" else 5e-3) * np.abs(want).max()


@board
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("k,c,size", [(480, 208, (3, 3)), (512, 208, (3, 3)), (528, 208, (3, 3)), (640, 64, (3, 3)), (192, 208, (5, 5)),
                                      (240, 40, (5, 5)), (112, 64, (7, 7)), (4864, 96, (1, 1)), (5376, 64, (1, 1))])
def test_a_convolution_with_large_groups_of_kernels(tmp_path, k, c, size, precision):
    """More than 128 KB for the kernels the engine takes at once (32 in int8,
    16 in fp16): an RK3576 hung with most of these sizes."""
    rng = np.random.default_rng(k + c)
    f32 = lambda *s: rng.standard_normal(s).astype(np.float32)  # noqa: E731
    w = (f32(c, k, *size) / np.sqrt(k * size[0] * size[1])).astype(np.float32)
    pads = [(size[0] - 1) // 2, (size[1] - 1) // 2] * 2
    m = _model([h.make_node("Conv", ["x", "f"], ["i"]), h.make_node("Conv", ["i", "w"], ["y"], kernel_shape=list(size), pads=pads)],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 14, 12])], [h.make_tensor_value_info("y", T.FLOAT, [1, c, 14, 12])],
               [nh.from_array(f32(k, 3, 1, 1) / 2, "f"), nh.from_array(w, "w")])
    x = rng.integers(0, 256, (1, 14, 12, 3), dtype=np.uint8)
    planar = ((x.astype(np.float32) - 128) / 64).transpose(0, 3, 1, 2)
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(str(tmp_path / "cal.npy") + "\n")
        got, _ = _compile_run(m, tmp_path, [x], ["--precision", "int8", "--mean", "128,128,128", "--std", "64,64,64",
                                                 "--calib", str(tmp_path / "cal.txt")])
    else:
        got, _ = _compile_run(m, tmp_path, [planar], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    want = _ort(m, [planar])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < (6e-2 if precision == "int8" else 1e-2) * np.abs(want).max()


def _rk3588_target():
    """A host using an external npu_run may have a different device tree than the target."""
    tree = pathlib.Path("/proc/device-tree/compatible")
    compatible = tree.read_bytes() if tree.exists() else b""
    if b"rk3588" in compatible or b"rk3576" in compatible:
        return b"rk3588" in compatible
    chip = os.environ.get("RCDL_NPU_TEST_CHIP")
    if chip is None:
        return False
    assert os.environ.get("RCDL_NPU_RUN") and chip in ("rk3588", "rk3576")
    return chip == "rk3588"


@board
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("k,c,s", [(1152, 64, 2), (1216, 208, 2), (1344, 64, 2), (1472, 33, 2), (1536, 64, 2), (1664, 64, 2), (304, 64, 4),
                                   (88, 64, 8)])
def test_a_transposed_convolution_with_large_groups_of_kernels(tmp_path, k, c, s, precision):
    """The same limit in a transposed convolution whose kernel is its stride."""
    rng = np.random.default_rng(k + c)
    f32 = lambda *z: rng.standard_normal(z).astype(np.float32)  # noqa: E731
    w = (f32(k, c, s, s) / np.sqrt(k)).astype(np.float32)
    m = _model([h.make_node("Conv", ["x", "f"], ["i"]), h.make_node("ConvTranspose", ["i", "w"], ["y"], kernel_shape=[s, s], strides=[s, s])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 11, 10])], [h.make_tensor_value_info("y", T.FLOAT, [1, c, 11 * s, 10 * s])],
               [nh.from_array(f32(k, 3, 1, 1) / 2, "f"), nh.from_array(w, "w")])
    x = rng.integers(0, 256, (1, 11, 10, 3), dtype=np.uint8)
    planar = ((x.astype(np.float32) - 128) / 64).transpose(0, 3, 1, 2)
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(str(tmp_path / "cal.npy") + "\n")
        got, _ = _compile_run(m, tmp_path, [x], ["--precision", "int8", "--mean", "128,128,128", "--std", "64,64,64",
                                                 "--calib", str(tmp_path / "cal.txt")])
    elif k == 1664 and _rk3588_target():
        # One row of 10 x 1664 fp16 values is more than the bank these weights leave there: refused, never wrong.
        with pytest.raises(AssertionError, match="a single input row does not fit the convolution buffer"):
            _compile_run(m, tmp_path, [planar], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
        return
    else:
        got, _ = _compile_run(m, tmp_path, [planar], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    want = _ort(m, [planar])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < (6e-2 if precision == "int8" else 1e-2) * np.abs(want).max()


def _two_convs(tmp_path, k, c, size, hw, precision, w, core="0", pads=None, slopes=None, off=4e-2):
    """A 1x1 to k channels, then w (c, k, *size) and maybe a PReLU, against onnxruntime."""
    rng = np.random.default_rng(k + c)
    f = (rng.standard_normal((k, 3, 1, 1)) / 2).astype(np.float32)
    pads = [(size[0] - 1) // 2, (size[1] - 1) // 2] * 2 if pads is None else pads
    H, W = hw[0] + pads[0] + pads[2] - size[0] + 1, hw[1] + pads[1] + pads[3] - size[1] + 1
    nodes = [h.make_node("Conv", ["x", "f"], ["i"]),
             h.make_node("Conv", ["i", "w"], ["y" if slopes is None else "a"], kernel_shape=list(size), pads=pads)]
    inits = [nh.from_array(f, "f"), nh.from_array(w.astype(np.float32), "w")]
    if slopes is not None:
        nodes.append(h.make_node("PRelu", ["a", "s"], ["y"]))
        inits.append(nh.from_array(slopes.astype(np.float32).reshape(-1, 1, 1), "s"))
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, 3, *hw])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, c, H, W])], inits)
    x = rng.integers(0, 256, (1, *hw, 3), dtype=np.uint8)
    planar = ((x.astype(np.float32) - 128) / 64).transpose(0, 3, 1, 2)
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(str(tmp_path / "cal.npy") + "\n")
        got, _ = _compile_run(m, tmp_path, [x], ["--precision", "int8", "--mean", "128,128,128", "--std", "64,64,64",
                                                 "--calib", str(tmp_path / "cal.txt")], core=core)
    else:
        got, _ = _compile_run(m, tmp_path, [planar], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"], core=core)
    want = _ort(m, [planar])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < (off if precision == "int8" else 5e-3) * np.abs(want).max()


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision,k,c,size,hw", [
    ("fp16", 104, 63, (3, 5), (28, 18)), ("fp16", 100, 63, (3, 5), (60, 18)), ("fp16", 104, 62, (3, 5), (28, 18)),
    ("fp16", 40, 273, (3, 3), (47, 40)), ("fp16", 40, 98, (5, 5), (33, 40)), ("fp16", 80, 25, (7, 7), (32, 40)),
    ("fp16", 208, 35, (3, 3), (43, 40)), ("int8", 16, 489, (5, 5), (39, 40)), ("int8", 208, 63, (3, 5), (28, 18)),
    ("int8", 768, 256, (1, 1), (20, 20)), ("fp16", 96, 64, (4, 4), (32, 24)), ("fp16", 104, 210, (3, 3), (52, 15)),
    ("fp16", 640, 80, (3, 3), (12, 12)), ("int8", 640, 160, (3, 3), (12, 12)), ("fp16", 48, 325, (5, 5), (90, 11)),
    ("fp16", 48, 165, (5, 5), (90, 11)), ("fp16", 272, 205, (7, 1), (90, 8)), ("fp16", 192, 109, (3, 5), (80, 13))])
def test_weights_that_nearly_fill_the_buffer(tmp_path, precision, k, c, size, hw, core):
    """An RK3576's weights pass through its buffer a bank of 64 KB at a time. The
    last group of kernels takes more room there than its size when it is not a
    whole one, and past the end of a bank it overwrote the group in use: wrong
    values, differently each run. A group in more banks than there are hung.
    An RK3588 stores an even number of kernels: with all cores and an odd
    share, those kept for the next rows took a bank more than counted."""
    w = np.random.default_rng(k * c).standard_normal((c, k, *size)) / np.sqrt(k * size[0] * size[1])
    _two_convs(tmp_path, k, c, size, hw, precision, w, core=core)


@board
@pytest.mark.parametrize("core", ["0", "3"])
def test_groups_of_kernels_that_touch_a_bank_too_many_on_an_rk3588(tmp_path, core):
    """11 banks of 32 KB, two groups of 340 KB: each fits, the second not where it lies."""
    if pytest.importorskip("rcdl").npu_core_count() != 3:
        pytest.skip("the RK3588's buffer")
    w = np.random.default_rng(1552).standard_normal((66, 1552, 7, 1)) / np.sqrt(1552 * 7)
    _two_convs(tmp_path, 1552, 66, (7, 1), (8, 8), "int8", w, core=core)


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("k,s,p", [(1, 2, 0), (1, 7, 0), (2, 3, 0), (2, 3, 1), (2, 5, 0), (2, 8, 1), (3, 4, 1), (3, 7, 0), (4, 6, 0), (4, 7, 2), (5, 8, 2), (7, 8, 3), (1, 11, 0), (3, 13, 1), (3, 17, 1),
                                   (16, 8, 8), (17, 4, 2), (20, 20, 0)])
def test_a_max_pool_the_pooling_unit_does_not_do(tmp_path, k, s, p, precision, core):
    """The pooling unit hung with a stride larger than the kernel, or gave
    wrong values and left the next pool wrong too; windows past 16 and a
    padding past 7 do not fit its registers. These run on the CPU."""
    rng = np.random.default_rng(10 * k + s)
    f = (rng.standard_normal((40, 3, 1, 1)) / 2).astype(np.float32)
    H, W = (41 + 2 * p - k) // s + 1, (50 + 2 * p - k) // s + 1
    m = _model([h.make_node("Conv", ["x", "f"], ["i"]), h.make_node("MaxPool", ["i"], ["y"], kernel_shape=[k, k], strides=[s, s], pads=[p] * 4)],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 41, 50])], [h.make_tensor_value_info("y", T.FLOAT, [1, 40, H, W])],
               [nh.from_array(f, "f")])
    x = rng.integers(0, 256, (1, 41, 50, 3), dtype=np.uint8)
    planar = ((x.astype(np.float32) - 128) / 64).transpose(0, 3, 1, 2)
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(str(tmp_path / "cal.npy") + "\n")
        got, text = _compile_run(m, tmp_path, [x], ["--precision", "int8", "--mean", "128,128,128", "--std", "64,64,64",
                                                    "--calib", str(tmp_path / "cal.txt")], core=core)
    else:
        got, text = _compile_run(m, tmp_path, [planar], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"], core=core)
    assert "NpuPool" in text, text[-200:]
    want = _ort(m, [planar])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < (3e-2 if precision == "int8" else 3e-3) * np.abs(want).max()


def _run_in_turn(m, tmp_path, precision, core, hw, swap=False, node="NpuPool"):
    """Four images in turn, 12 runs of one Engine, every output against onnxruntime's for that
    image; with swap, swap_input() before each run. How often it moved to the other buffer."""
    rcdl = pytest.importorskip("rcdl")
    rng = np.random.default_rng(1)
    x = [rng.integers(0, 256, (1, *hw, 3), dtype=np.uint8) for _ in range(4)]
    want = [_ort(m, [((a.astype(np.float32) - 128) / 64).transpose(0, 3, 1, 2)])[0] for a in x]
    for k, a in enumerate(x):
        np.save(tmp_path / f"cal{k}.npy", a)
    (tmp_path / "cal.txt").write_text("".join(f"{tmp_path}/cal{k}.npy\n" for k in range(4)))
    calib = ["--calib", str(tmp_path / "cal.txt")] if precision == "int8" else []
    _, text = _compile_run(m, tmp_path, [x[0]], ["--precision", precision, "--mean", "128,128,128", "--std", "64,64,64"] + calib, core=core)
    assert node in text, text[-200:]
    e = rcdl.Engine(str(tmp_path / "m.rnpu"), core=rcdl.NpuCore.ALL if core == "3" else rcdl.NpuCore.CORE_0)
    swaps, top = 0, max(np.abs(w).max() for w in want)
    for t in range(12):
        k = (3 * t + t // 4) % 4
        swaps += bool(swap and e.swap_input(0))
        got = e.infer([x[k]])[0].reshape(want[k].shape)
        assert np.abs(got - want[k]).max() < (5e-2 if precision == "int8" else 2e-2) * top, f"run {t}, image {k}"
    return swaps


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("pool_first", [False, True])
@pytest.mark.parametrize("hw,c", [((13, 13), 16), ((13, 13), 48), ((7, 5), 16), ((7, 5), 48)])
def test_a_pool_on_the_cpu_beside_a_convolution_in_a_concat(tmp_path, hw, c, pool_first, precision, core):
    """The two parts of the Concat are one NPU buffer, and with an odd size they
    share a cache line. The pool wrote it back with the convolution's values of
    the run before; only a changing input shows it."""
    rng = np.random.default_rng(c)
    f = (rng.standard_normal((c, 3, 1, 1)) / 2).astype(np.float32)
    w = (rng.standard_normal((c, c, 2, 2)) / np.sqrt(4 * c)).astype(np.float32)
    size = (3 * hw[0] - 1, 3 * hw[1] - 1)
    m = _model([h.make_node("Conv", ["x", "f"], ["i"]), h.make_node("Conv", ["i", "w"], ["a"], strides=[3, 3]),
                h.make_node("MaxPool", ["i"], ["b"], kernel_shape=[2, 2], strides=[3, 3]),
                h.make_node("Concat", ["b", "a"] if pool_first else ["a", "b"], ["t"], axis=1), h.make_node("Relu", ["t"], ["y"])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, *size])], [h.make_tensor_value_info("y", T.FLOAT, [1, 2 * c, *hw])],
               [nh.from_array(f, "f"), nh.from_array(w, "w")])
    _run_in_turn(m, tmp_path, precision, core, size)


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("beside", [False, True])
def test_a_pool_on_the_cpu_reads_the_input_of_this_run(tmp_path, beside, precision, core):
    """swap_input() moves the convolutions that read the image to another buffer;
    a pool on the CPU has to read the new one too, or the swap be refused."""
    w = (np.random.default_rng(3).standard_normal((16, 3, 2, 2)) / 4).astype(np.float32)
    pool = h.make_node("MaxPool", ["x"], ["b"], kernel_shape=[2, 2], strides=[3, 3])
    nodes = [pool, h.make_node("Conv", ["x", "w"], ["a"], strides=[3, 3]), h.make_node("Concat", ["a", "b"], ["y"], axis=1)] if beside else \
        [pool, h.make_node("Relu", ["b"], ["y"])]
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 38, 38])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 19 if beside else 3, 13, 13])], [nh.from_array(w, "w")] if beside else [])
    _run_in_turn(m, tmp_path, precision, core, (38, 38), swap=True)


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("hw", [(21, 23), (13, 13), (7, 5)])
def test_a_tensor_from_the_cpu_beside_one_of_the_npu_in_a_concat(tmp_path, hw, precision, core):
    """As above, with a part the CPU brings over: it wrote back the neighbour's
    values of the run before, where the two share a cache line."""
    rng = np.random.default_rng(hw[0])
    f = (rng.standard_normal((16, 3, 1, 1)) / 2).astype(np.float32)
    w = (rng.standard_normal((16, 16, 3, 3)) / 12).astype(np.float32)
    m = _model([h.make_node("Conv", ["x", "f"], ["i"]), h.make_node("Softplus", ["i"], ["c"]),
                h.make_node("Conv", ["i", "w"], ["a"], pads=[1] * 4), h.make_node("Conv", ["i", "w"], ["b"], pads=[1] * 4),
                h.make_node("Concat", ["a", "c", "b"], ["t"], axis=1), h.make_node("Conv", ["t", "v"], ["y"])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, *hw])], [h.make_tensor_value_info("y", T.FLOAT, [1, 48, *hw])],
               [nh.from_array(f, "f"), nh.from_array(w, "w"), nh.from_array(np.eye(48, dtype=np.float32)[:, :, None, None], "v")])
    _run_in_turn(m, tmp_path, precision, core, hw, node="CpuToNpu")


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision,k,c", [("int8", 688, 31), ("int8", 688, 17), ("fp16", 688, 15), ("fp16", 688, 9), ("int8", 640, 31), ("fp16", 912, 11)])
def test_few_kernels_over_a_wide_map_on_all_cores(tmp_path, precision, k, c, core):
    """With too few kernels for each core, the cores take columns of the map:
    an RK3576 hung when these tasks held more than half a group of kernels
    larger than 192 KB."""
    w = np.random.default_rng(k * c).standard_normal((c, k, 9, 1)) / 80
    _two_convs(tmp_path, k, c, (9, 1), (28, 40), precision, w, core=core, pads=[0] * 4)


@board
@pytest.mark.parametrize("signs", ["mixed", "one"])
@pytest.mark.parametrize("k,c,size", [(512, 48, (3, 3)), (2048, 31, (1, 3)), (176, 49, (4, 4)), (64, 32, (3, 3))])
def test_an_int8_prelu_after_large_sums(tmp_path, k, c, size, signs):
    """An RK3576's PReLU stage holds the sum times 2^12 in 32 bits: a large
    kernel over many channels passed that, single values off by up to 35%."""
    rng = np.random.default_rng(k)
    w = rng.standard_normal((c, k, *size)) / np.sqrt(k * size[0] * size[1])
    if signs == "one":  # (the largest sums there are)
        w = np.abs(w) * np.where(np.arange(c) % 2, 1, -1).reshape(-1, 1, 1, 1) * 0.2
    _two_convs(tmp_path, k, c, size, (14, 12), "int8", w, pads=[0] * 4, slopes=rng.uniform(0.05, 0.6, c))


def test_splitting_a_batch_takes_each_element_of_a_constant():
    """Zipformer's frame counter [1..6] of shape [6, 1] added per element of
    a batch of 6: every element got the counter's first value."""
    c = np.arange(1, 7, dtype=np.float32).reshape(6, 1, 1)
    m = _model([h.make_node("Add", ["x", "c"], ["a"]), h.make_node("Relu", ["a"], ["y"])],
               [h.make_tensor_value_info("x", T.FLOAT, [6, 1, 4])], [h.make_tensor_value_info("y", T.FLOAT, [6, 1, 4])],
               [nh.from_array(c, "c")])
    path = pathlib.Path(__import__("tempfile").mkdtemp()) / "m.onnx"
    save(m, str(path))
    g = ir.load(str(path))
    x = np.random.default_rng(9).standard_normal((6, 1, 4)).astype(np.float32)
    ir.probe(g, {"x": x})  # (every tensor's shape, as the compiler has them)
    want = ir.run(g, {"x": x})["y"]
    ir.unroll_batch(g)
    g.prune()
    g.toposort()
    assert any("#b" in n.name for n in g.nodes)
    np.testing.assert_allclose(ir.run(g, {"x": x})["y"], want, rtol=1e-6)


def test_a_batch_born_inside_the_graph_is_not_unrolled():
    """A Reshape bringing out a head axis (4 here) is not a batch the model
    was given: unrolling the CPU operators after it splits every tensor per
    head and copies it whole (GroundingDINO's 13294 x 256 attention scores:
    hundreds of MB a layer) for operators that stay on the CPU either way."""
    m = _model([h.make_node("Reshape", ["x", "shape"], ["q"]),
                h.make_node("Softmax", ["q"], ["s"], axis=-1),
                h.make_node("Mul", ["s", "scale"], ["y"])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 4, 8, 8]),
                h.make_tensor_value_info("scale", T.FLOAT, [1, 1, 1])],
               [h.make_tensor_value_info("y", T.FLOAT, [4, 8, 8])],
               [nh.from_array(np.array([4, 8, 8], np.int64), "shape"),
                nh.from_array(np.full((1, 1, 1), 2.0, np.float32), "scale")])
    path = pathlib.Path(__import__("tempfile").mkdtemp()) / "m.onnx"
    save(m, str(path))
    g = ir.load(str(path))
    x = np.random.default_rng(5).standard_normal((1, 4, 8, 8)).astype(np.float32)
    ir.probe(g, {"x": x})
    want = ir.run(g, {"x": x})["y"]
    ir.unroll_batch(g)
    g.prune()
    g.toposort()
    assert not any("#b" in n.name for n in g.nodes)
    np.testing.assert_allclose(ir.run(g, {"x": x})["y"], want, rtol=1e-6)


def test_cutting_a_graph_between_tensors():
    """--inputs / --outputs (rknn-toolkit's load_onnx inputs= / outputs=): a
    computed tensor becomes an input, what only fed the cut part goes."""
    m = _model([h.make_node("RandomNormalLike", ["x"], ["n"]), h.make_node("Add", ["x", "n"], ["a"]),
                h.make_node("Relu", ["a"], ["b"]), h.make_node("Neg", ["b"], ["y"])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 8])], [h.make_tensor_value_info("y", T.FLOAT, [1, 8])])
    path = pathlib.Path(__import__("tempfile").mkdtemp()) / "m.onnx"
    save(m, str(path))
    g = ir.load(str(path))
    ir.cut(g, ["x", "n"], ["b"], [[1, 8], [1, 8]])
    assert [n.op for n in g.nodes] == ["Add", "Relu"] and g.inputs == ["x", "n"] and g.outputs == ["b"]
    x, n = np.ones((1, 8), np.float32), np.full((1, 8), -2, np.float32)
    np.testing.assert_allclose(ir.run(g, {"x": x, "n": n})["b"], np.zeros((1, 8)))


def test_a_mask_of_minus_infinity_does_not_break_planning():
    """Whisper's decoder adds a causal mask of -inf: the check for slower
    forms read every node's second input as axes and converted -inf to int."""
    from rnpu import legal
    mask = np.triu(np.full((12, 12), -np.inf, np.float32), 1)
    m = _model([h.make_node("Add", ["x", "mask"], ["a"]), h.make_node("Softmax", ["a"], ["y"], axis=-1)],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 12, 12])], [h.make_tensor_value_info("y", T.FLOAT, [1, 12, 12])],
               [nh.from_array(mask, "mask")])
    path = pathlib.Path(__import__("tempfile").mkdtemp()) / "m.onnx"
    save(m, str(path))
    g = ir.load(str(path))
    assert all(isinstance(legal.slower(g, n), bool) for n in g.nodes)


@board
def test_a_length_input_held_at_the_padded_size(tmp_path):
    """SenseVoice's x_length makes its mask through Range(0, length): with
    --fix-input the length is a constant, the Range folds, the mask's shape
    is the padded one."""
    nodes = [h.make_node("Range", ["zero", "n", "one"], ["r"]), h.make_node("Less", ["r", "n"], ["lt"]),
             h.make_node("Cast", ["lt"], ["m"], to=T.FLOAT), h.make_node("Reshape", ["m", "shp"], ["m3"]),
             h.make_node("Mul", ["x", "m3"], ["y"])]
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, 8, 4]), h.make_tensor_value_info("n", T.INT64, [])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 8, 4])],
               [nh.from_array(np.array(0, np.int64), "zero"), nh.from_array(np.array(1, np.int64), "one"),
                nh.from_array(np.array([1, 8, 1], np.int64), "shp")])
    x = np.random.default_rng(10).standard_normal((1, 8, 4)).astype(np.float32)
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32", "--fix-input", "n=8"])
    assert "Range" not in text.split("nodes,")[-1].split("\n")[0], text[-300:]
    np.testing.assert_allclose(got[0].reshape(1, 8, 4), _ort(m, [x, np.array(8, np.int64)])[0], atol=1e-2)


def _w(rng, *s):
    return (rng.standard_normal(s) / np.sqrt(np.prod(s[1:]))).astype(np.float32)


def _ln_silu(x, y, C, tag, inits):
    """LayerNorm over the channels of a map (as RF-DETR exports its LayerNorm2d:
    transposes around a last-axis LayerNorm), then SiLU."""
    inits += [nh.from_array(np.ones(C, np.float32), f"{tag}g"), nh.from_array(np.zeros(C, np.float32), f"{tag}b")]
    return [h.make_node("Transpose", [x], [f"{tag}t"], perm=[0, 2, 3, 1]),
            h.make_node("LayerNormalization", [f"{tag}t", f"{tag}g", f"{tag}b"], [f"{tag}n"], axis=-1, epsilon=1e-6),
            h.make_node("Transpose", [f"{tag}n"], [f"{tag}u"], perm=[0, 3, 1, 2]),
            h.make_node("Sigmoid", [f"{tag}u"], [f"{tag}s"]), h.make_node("Mul", [f"{tag}u", f"{tag}s"], [y])]


@board
def test_a_split_of_a_tables_product(tmp_path):
    """RF-DETR's C2f blocks: x sigmoid(x) after a LayerNorm, split in two,
    a convolution on one half. The product is in the sigmoid table's step
    (2^-12), given after the split was planned: the split's halves stayed in
    real units and the convolution read the integers as values (4096 times
    too large, past fp16 in one channel)."""
    rng = np.random.default_rng(12)
    inits = [nh.from_array(_w(rng, 64, 96, 1, 1), "w1"), nh.from_array(_w(rng, 32, 32, 3, 3), "w3"),
             nh.from_array(np.array([32, 32], np.int64), "sp")]
    nodes = [h.make_node("Conv", ["x", "w1"], ["a"], kernel_shape=[1, 1])] + _ln_silu("a", "act", 64, "p", inits) + [
        h.make_node("Split", ["act", "sp"], ["s0", "s1"], axis=1),
        h.make_node("Conv", ["s1", "w3"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])] + \
        _ln_silu("c", "m", 32, "q", inits) + [h.make_node("Concat", ["s0", "s1", "m"], ["y"], axis=1)]
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, 96, 16, 16])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 96, 16, 16])], inits, opset=17)
    x = (3 * rng.standard_normal((1, 96, 16, 16))).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    want = _ort(m, [x])[0]
    assert np.isfinite(got[0]).all()
    assert _cos(got[0], want) > 0.9999


@board
def test_a_batch_through_a_linear_with_its_bias_first(tmp_path):
    """RF-DETR's windowed attention: a batch of 4 windows through Linear
    layers exported as Add(bias, x W), the constant first. The unrolling
    looked for the batch in the first input only: the sum, and all after it,
    ran on the CPU for the whole batch."""
    rng = np.random.default_rng(13)
    inits = [nh.from_array(_w(rng, 128, 64).T.copy(), "w"), nh.from_array(rng.standard_normal(128).astype(np.float32), "b")]
    nodes = [h.make_node("MatMul", ["x", "w"], ["xw"]), h.make_node("Add", ["b", "xw"], ["z"]),
             h.make_node("Relu", ["z"], ["y"])]
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [4, 40, 64])],
               [h.make_tensor_value_info("y", T.FLOAT, [4, 40, 128])], inits)
    path = tmp_path / "u.onnx"
    save(m, str(path))
    x = rng.standard_normal((4, 40, 64)).astype(np.float32)
    g = ir.load(str(path))
    ir.probe(g, {"x": x})
    ir.lower_forms(g, unroll=True)
    assert [g.shape[n.outputs[0]][0] for n in g.nodes if n.op == "Add"] == [1] * 4
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    np.testing.assert_allclose(got[0].reshape(4, 40, 128), _ort(m, [x])[0], atol=2e-2)


@board
def test_a_patch_embedding_past_the_npus_stride(tmp_path):
    """A ViT's 16 x 16 patch embedding (kernel == stride 16, past the NPU's
    7): the image cut into patches, a 1 x 1 convolution over 3 x 16 x 16
    channels on the NPU, not a convolution on the CPU."""
    rng = np.random.default_rng(14)
    m = _model([h.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[16, 16], strides=[16, 16])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 64, 96])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 48, 4, 6])],
               [nh.from_array(_w(rng, 48, 3, 16, 16), "w"), nh.from_array(rng.standard_normal(48).astype(np.float32), "b")])
    x = rng.standard_normal((1, 3, 64, 96)).astype(np.float32)
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    ops = text.split("nodes,")[-1].split("\n")[0]
    assert " Conv:" not in ops and "NpuConv" in ops, ops
    np.testing.assert_allclose(got[0].reshape(1, 48, 4, 6), _ort(m, [x])[0], atol=2e-2)


@board
def test_a_ceil_mode_pool_at_stride_one(tmp_path):
    """HGNetv2's stem (D-FINE): a zero pad of one row and column, then a 2 x 2
    max pool at stride 1 in ceil mode, which changes no output size at
    stride 1. It was left to the CPU (17 ms at 320 x 320 x 16)."""
    rng = np.random.default_rng(15)
    m = _model([h.make_node("Conv", ["x", "w"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
                h.make_node("Relu", ["a"], ["r"]),
                h.make_node("Pad", ["r", "p"], ["q"], mode="constant"),
                h.make_node("MaxPool", ["q"], ["y"], kernel_shape=[2, 2], strides=[1, 1], ceil_mode=1)],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 16, 40, 40])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 16, 40, 40])],
               [nh.from_array(_w(rng, 16, 16, 3, 3), "w"), nh.from_array(np.array([0, 0, 0, 0, 0, 0, 1, 1], np.int64), "p")])
    x = rng.standard_normal((1, 16, 40, 40)).astype(np.float32)
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    ops = text.split("nodes,")[-1].split("\n")[0]
    assert " MaxPool:" not in ops and "NpuPool" in ops, ops
    np.testing.assert_allclose(got[0].reshape(1, 16, 40, 40), _ort(m, [x])[0], atol=1e-2)


@board
def test_a_sum_of_two_units(tmp_path):
    """YOLOX's residual sums (RTMO): a SiLU whose values the sigmoid table
    reaches is kept in the table's step, one past its reach in real units
    (x times a gate). Their sum went to the CPU, and the concat after it; the
    finer operand is now converted to the coarser unit on the NPU."""
    rng = np.random.default_rng(16)
    m = _model([h.make_node("Conv", ["x", "wa"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
                h.make_node("Sigmoid", ["a"], ["sa"]), h.make_node("Mul", ["a", "sa"], ["ya"]),
                h.make_node("Conv", ["x", "wb"], ["b"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
                h.make_node("Sigmoid", ["b"], ["sb"]), h.make_node("Mul", ["b", "sb"], ["yb"]),
                h.make_node("Add", ["ya", "yb"], ["s"]),
                h.make_node("Concat", ["s", "ya"], ["c"], axis=1),
                h.make_node("Conv", ["c", "wc"], ["y"], kernel_shape=[1, 1])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 32, 24, 24])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 32, 24, 24])],
               [nh.from_array(_w(rng, 32, 32, 3, 3), "wa"), nh.from_array(_w(rng, 32, 32, 3, 3) * 60, "wb"),
                nh.from_array(_w(rng, 32, 64, 1, 1), "wc")])
    x = rng.standard_normal((1, 32, 24, 24)).astype(np.float32)
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    ops = text.split("nodes,")[-1].split("\n")[0]
    assert " Add:" not in ops and " Concat:" not in ops, ops
    want = _ort(m, [x])[0]
    assert _cos(got[0], want) > 0.9999


@board
def test_a_patch_embedding_that_leaves_a_margin(tmp_path):
    """LVFace's 9 x 9 patches over 112: the convolution reads 12 x 12 whole
    patches and never the last 4 rows and columns; they are cut off before
    the image is cut into patches, and the 1 x 1 convolution runs on the NPU."""
    rng = np.random.default_rng(17)
    m = _model([h.make_node("Conv", ["x", "w", "b"], ["y"], kernel_shape=[9, 9], strides=[9, 9])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 3, 112, 112])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, 32, 12, 12])],
               [nh.from_array(_w(rng, 32, 3, 9, 9), "w"), nh.from_array(rng.standard_normal(32).astype(np.float32), "b")])
    x = rng.standard_normal((1, 3, 112, 112)).astype(np.float32)
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    ops = text.split("nodes,")[-1].split("\n")[0]
    assert " Conv:" not in ops and "NpuConv" in ops, ops
    np.testing.assert_allclose(got[0].reshape(1, 32, 12, 12), _ort(m, [x])[0], atol=2e-2)


def test_a_cast_to_the_type_it_has_after_a_gather_is_dropped(tmp_path):
    """LVFace casts each of Q, K and V float to float after the fused
    projection's Gather; the Cast hid the Gather from the attention planner.
    Elsewhere such a cast stays (MMS-TTS's kept a LayerNorm in float32)."""
    m = _model([h.make_node("Gather", ["x", "i"], ["q"], axis=0), h.make_node("Cast", ["q"], ["c"], to=T.FLOAT),
                h.make_node("Relu", ["c"], ["r"]), h.make_node("Cast", ["r"], ["y"], to=T.FLOAT)],
               [h.make_tensor_value_info("x", T.FLOAT, [3, 8])], [h.make_tensor_value_info("y", T.FLOAT, [8])],
               [nh.from_array(np.array(1, np.int64), "i")])
    path = tmp_path / "c.onnx"
    save(m, str(path))
    g = ir.load(str(path))
    ir.probe(g, {"x": np.ones((3, 8), np.float32)})
    ir.simplify(g)
    assert [n.op for n in g.nodes] == ["Gather", "Relu", "Cast"]


@board
def test_one_row_against_large_weights_reads_them_in_fp16(tmp_path):
    """A decoder's one token through Linear layers (Moonshine's step): a
    MatMul by constant weights of 256K values or more against a few rows is
    marked, and on the CPU its weights are read in fp16, half the traffic."""
    rng = np.random.default_rng(18)
    w1, w2 = _w(rng, 1024, 512).T.copy(), _w(rng, 2048, 1024).T.copy()  # [512, 1024], [1024, 2048]
    m = _model([h.make_node("MatMul", ["x", "w1"], ["a"]), h.make_node("Relu", ["a"], ["r"]),
                h.make_node("MatMul", ["r", "w2"], ["y"])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 1, 512])], [h.make_tensor_value_info("y", T.FLOAT, [1, 1, 2048])],
               [nh.from_array(w1, "w1"), nh.from_array(w2, "w2")])
    x = rng.standard_normal((1, 1, 512)).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    nodes = mpack.loads((tmp_path / "m.rnpu").read_bytes())["nodes"]
    marked = [n for n in nodes if n["op"] == "MatMul" and n.get("w16") == 1]
    assert marked or not any(n["op"] == "MatMul" for n in nodes)  # (on the CPU: marked)
    assert _cos(got[0], _ort(m, [x])[0]) > 0.9999


def _cpu_ops(tmp_path):
    return [n["op"] for n in mpack.loads((tmp_path / "m.rnpu").read_bytes())["nodes"]
            if not n["op"].startswith("Npu") and n["op"] not in ("CpuToNpu", "NpuToCpu", "Preprocess")]


@board
def test_upsampling_deconvolution_with_batchnorm_on_the_npu(tmp_path):
    """A feature pyramid's 2x up-step (Lite Any Stereo's): ConvTranspose,
    kernel 4, stride 2, padding 1, then BatchNorm and LeakyReLU. The
    BatchNorm folded into it made weights the legaliser saw no shape of,
    and the step stayed on the CPU."""
    rng = np.random.default_rng(19)
    C, O = 64, 32
    inits = [nh.from_array(_w(rng, C, 8, 3, 3), "w0"), nh.from_array(_w(rng, C, O, 4, 4), "w1"),
             nh.from_array((1 + 0.1 * rng.standard_normal(O)).astype(np.float32), "g"),
             nh.from_array((0.1 * rng.standard_normal(O)).astype(np.float32), "b"),
             nh.from_array((0.1 * rng.standard_normal(O)).astype(np.float32), "mu"),
             nh.from_array((1 + 0.2 * rng.random(O)).astype(np.float32), "var")]
    m = _model([h.make_node("Conv", ["x", "w0"], ["a"], pads=[1, 1, 1, 1]),
                h.make_node("ConvTranspose", ["a", "w1"], ["t"], kernel_shape=[4, 4], strides=[2, 2], pads=[1, 1, 1, 1]),
                h.make_node("BatchNormalization", ["t", "g", "b", "mu", "var"], ["n"]),
                h.make_node("LeakyRelu", ["n"], ["y"], alpha=0.01)],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 8, 24, 40])], [h.make_tensor_value_info("y", T.FLOAT, [1, O, 48, 80])],
               inits)
    x = rng.standard_normal((1, 8, 24, 40)).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    assert _cpu_ops(tmp_path) == []
    assert _cos(got[0], _ort(m, [x])[0]) > 0.9999


@board
def test_depthwise_strips_past_16_taps_on_the_npu(tmp_path):
    """SegNeXt's attention strips (Lite Any Stereo's cost aggregation):
    depthwise 1 x 21 then 21 x 1, padding 10. A kernel axis past 16 taps is
    two convolutions added: the taps to the padding's end, the rest."""
    rng = np.random.default_rng(20)
    C = 48
    inits = [nh.from_array(_w(rng, C, 8, 1, 1), "w0"), nh.from_array(_w(rng, C, 1, 1, 21), "wr"),
             nh.from_array(_w(rng, C, 1, 21, 1), "wc"), nh.from_array((0.1 * rng.standard_normal(C)).astype(np.float32), "bc")]
    m = _model([h.make_node("Conv", ["x", "w0"], ["a"]),
                h.make_node("Conv", ["a", "wr"], ["r"], group=C, kernel_shape=[1, 21], pads=[0, 10, 0, 10]),
                h.make_node("Conv", ["r", "wc", "bc"], ["y"], group=C, kernel_shape=[21, 1], pads=[10, 0, 10, 0])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, 8, 48, 80])], [h.make_tensor_value_info("y", T.FLOAT, [1, C, 48, 80])],
               inits)
    x = rng.standard_normal((1, 8, 48, 80)).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs"])
    assert _cpu_ops(tmp_path) == []
    assert _cos(got[0], _ort(m, [x])[0]) > 0.9999


@board
@pytest.mark.parametrize("N", [4096, 2500])
def test_attention_over_more_than_2047_queries_on_the_npu(tmp_path, N):
    """A memory attention's queries (EdgeTAM: 64 x 64 of them): the softmax
    of each query's scores runs on the NPU, the maxima's read-back in column
    bands (a row of more than 2047 pixels)."""
    rng = np.random.default_rng(21)
    C, K = 64, 576
    inits = [nh.from_array(_w(rng, C, C), "wq"), nh.from_array(_w(rng, C, C), "wk"), nh.from_array(_w(rng, C, C), "wv"),
             nh.from_array(_w(rng, C, C), "wo"), nh.from_array(np.array([0, 2, 1], np.int64), "perm"),
             nh.from_array(np.float32(C ** -0.5), "sc")]
    m = _model([h.make_node("MatMul", ["x", "wq"], ["q"]), h.make_node("MatMul", ["mem", "wk"], ["k"]),
                h.make_node("MatMul", ["mem", "wv"], ["v"]), h.make_node("Transpose", ["k"], ["kt"], perm=[0, 2, 1]),
                h.make_node("MatMul", ["q", "kt"], ["s"]), h.make_node("Mul", ["s", "sc"], ["ss"]),
                h.make_node("Softmax", ["ss"], ["p"], axis=-1), h.make_node("MatMul", ["p", "v"], ["a"]),
                h.make_node("MatMul", ["a", "wo"], ["y"])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, N, C]), h.make_tensor_value_info("mem", T.FLOAT, [1, K, C])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, N, C])], [i for i in inits if i.name != "perm"])
    x = rng.standard_normal((1, N, C)).astype(np.float32)
    mem = rng.standard_normal((1, K, C)).astype(np.float32)
    got, _ = _compile_run(m, tmp_path, [x, mem], ["--precision", "fp16", "--plain-inputs"])
    assert "Softmax" not in _cpu_ops(tmp_path)
    assert _cos(got[0], _ort(m, [x, mem])[0]) > 0.9999


@board
@pytest.mark.parametrize("op,direction,lbr", [("LSTM", "bidirectional", 0), ("LSTM", "reverse", 0),
                                              ("GRU", "bidirectional", 0), ("GRU", "bidirectional", 1),
                                              ("RNN", "bidirectional", 0)])
def test_recurrent_layers_over_padded_sequences(op, direction, lbr, tmp_path):
    """sequence_lens given at run time (a padded batch, as torch exports a
    packed sequence: Kokoro's text encoders): each sequence's own steps, the
    reverse direction from its last one, zeros past it. It was refused."""
    rng = np.random.default_rng(len(op) + lbr)
    Tn, Bn, I, Hs = 12, 2, 24, 40
    G, D = {"LSTM": 4, "GRU": 3, "RNN": 1}[op], 2 if direction == "bidirectional" else 1
    W = (rng.standard_normal((D, G * Hs, I)) * 0.2).astype(np.float32)
    R = (rng.standard_normal((D, G * Hs, Hs)) * 0.2).astype(np.float32)
    B = (rng.standard_normal((D, 2 * G * Hs)) * 0.1).astype(np.float32)
    extra = {"linear_before_reset": lbr} if op == "GRU" else {}
    m = _model([h.make_node(op, ["x", "W", "R", "B", "lens"], ["y", "yh"], hidden_size=Hs, direction=direction, **extra)],
               [h.make_tensor_value_info("x", T.FLOAT, [Tn, Bn, I]), h.make_tensor_value_info("lens", T.INT32, [Bn])],
               [h.make_tensor_value_info("y", T.FLOAT, [Tn, D, Bn, Hs]), h.make_tensor_value_info("yh", T.FLOAT, [D, Bn, Hs])],
               [nh.from_array(W, "W"), nh.from_array(R, "R"), nh.from_array(B, "B")], opset=14)
    x = rng.standard_normal((Tn, Bn, I)).astype(np.float32)
    lens = np.array([5, Tn], np.int32)
    want = _ort(m, [x, lens])
    got, _ = _compile_run(m, tmp_path, [x, lens], ["--precision", "cpu", "--plain-inputs", "--input-type", "f32"])
    for g, w in zip(got, want):
        assert g.shape == w.shape
        np.testing.assert_allclose(g, w, rtol=1e-4, atol=1e-5)
    assert not got[0][5:, :, 0].any()  # (past the short sequence's end)


@board
@pytest.mark.parametrize("C,L,k,d", [(16, 300, 3, 2), (64, 1000, 7, 3), (128, 3000, 11, 3), (128, 5000, 7, 5),
                                     (32, 70000, 3, 5), (16, 64, 3, 1), (128, 4000, 11, 5)])
def test_dilated_1d_convolutions_on_the_npu(C, L, k, d, tmp_path):
    """Atrous convolutions (CONV_CON3's dilation fields: Kokoro's generator,
    7 and 11 taps 3 and 5 apart over 61441 positions) on the NPU, padded to
    the same length (11 taps 5 apart: 25 a side, past the NPU's 15, the
    excess by a depthwise convolution first); they ran on the CPU."""
    rng = np.random.default_rng(C * k + d)
    w = (rng.standard_normal((C, C, k)) / np.sqrt(C * k)).astype(np.float32)
    w0 = (rng.standard_normal((C, C, 1)) / np.sqrt(C)).astype(np.float32)
    p = d * (k - 1) // 2
    # (after a convolution: what the NPU makes is what the compiler rewrites for it)
    m = _model([h.make_node("Conv", ["x", "w0"], ["x0"], kernel_shape=[1]),
                h.make_node("Conv", ["x0", "w"], ["y"], kernel_shape=[k], dilations=[d], pads=[p, p])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, C, L])], [h.make_tensor_value_info("y", T.FLOAT, [1, C, L])],
               [nh.from_array(w, "w"), nh.from_array(w0, "w0")])
    x = rng.standard_normal((1, C, L)).astype(np.float32)
    want = _ort(m, [x])[0]
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert " Conv:" not in text, text  # (on the NPU)
    assert _cos(got[0], want) > 0.9999
    np.testing.assert_allclose(got[0], want, atol=0.02 * float(np.abs(want).max()))


@board
@pytest.mark.parametrize("k,d,s", [(3, 2, 1), (3, 4, 1), (5, 2, 2)])
def test_dilated_2d_convolutions_on_the_npu(k, d, s, tmp_path):
    """The same over a map, both axes (DeepLab's atrous convolutions)."""
    rng = np.random.default_rng(k * d + s)
    C, H, W = 32, 40, 56
    w = (rng.standard_normal((C, C, k, k)) / np.sqrt(C * k * k)).astype(np.float32)
    p = d * (k - 1) // 2
    Ho, Wo = (H + 2 * p - d * (k - 1) - 1) // s + 1, (W + 2 * p - d * (k - 1) - 1) // s + 1
    m = _model([h.make_node("Conv", ["x", "w"], ["y"], kernel_shape=[k, k], dilations=[d, d], strides=[s, s],
                            pads=[p, p, p, p])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, C, H, W])], [h.make_tensor_value_info("y", T.FLOAT, [1, C, Ho, Wo])],
               [nh.from_array(w, "w")])
    x = rng.standard_normal((1, C, H, W)).astype(np.float32)
    want = _ort(m, [x])[0]
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert " Conv:" not in text, text
    assert _cos(got[0], want) > 0.9999


@pytest.mark.parametrize("Ci,Co,L,k,s,p,op,grp", [(64, 32, 50, 20, 10, 5, 0, 1), (32, 16, 70, 12, 6, 3, 0, 1),
                                                  (32, 32, 40, 3, 2, 1, 1, 32), (16, 16, 33, 7, 3, 2, 0, 1)])
def test_a_1d_transposed_convolution_by_its_phases(Ci, Co, L, k, s, p, op, grp):
    """legal._deconv1d (strides the NPU's deconvolution does not take,
    depthwise: Kokoro's generator) computes the ConvTranspose's values."""
    from onnx.reference import ReferenceEvaluator
    from rnpu import legal
    rng = np.random.default_rng(k * s + grp)
    w = rng.standard_normal((Ci, Co // grp, k)).astype(np.float32)
    b = rng.standard_normal(Co).astype(np.float32)
    Lo = (L - 1) * s - 2 * p + k + op
    m = _model([h.make_node("ConvTranspose", ["x", "w", "b"], ["y"], kernel_shape=[k], strides=[s], pads=[p, p],
                            output_padding=[op], group=grp)],
               [h.make_tensor_value_info("x", T.FLOAT, [1, Ci, L])], [h.make_tensor_value_info("y", T.FLOAT, [1, Co, Lo])],
               [nh.from_array(w, "w"), nh.from_array(b, "b")])
    x = rng.standard_normal((1, Ci, L)).astype(np.float32)
    want = _ort(m, [x])[0]
    g = ir.load_model(m) if hasattr(ir, "load_model") else None
    if g is None:
        import tempfile, os
        f = os.path.join(tempfile.mkdtemp(), "m.onnx")
        save(m, f)
        g = ir.load(f, None)
    ir.probe(g, {"x": x})
    f = legal.forms(g, g.nodes[0])
    assert f is not None
    nodes, consts, shapes = f
    g2 = legal._copy(g)
    legal.apply(g2, g2.nodes[0], f)
    g2.toposort()
    got = ReferenceEvaluator(g2.to_onnx()).run(None, {"x": x})[0]
    np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4 * float(np.abs(want).max()))


def _masked_group_norm(x, m, cnt, C, L, a=None, b=None, pre=""):
    """Nodes of a group normalisation of one channel a group over the positions m marks (Kokoro's AdaIN, as
    kokoro_export writes it), then times a and plus b (per channel) if given: (nodes, output)."""
    p = pre
    nodes = [h.make_node("Reshape", [x, p + "s4"], [p + "r"]),
             h.make_node("Reshape", [m, p + "m4s"], [p + "m4"]),
             h.make_node("Mul", [p + "r", p + "m4"], [p + "rm"]),
             h.make_node("ReduceSum", [p + "rm", p + "ax"], [p + "sm"], keepdims=1),
             h.make_node("Div", [p + "sm", cnt], [p + "mean"]),
             h.make_node("Sub", [p + "r", p + "mean"], [p + "d"]),
             h.make_node("Mul", [p + "d", p + "m4"], [p + "dm"]),
             h.make_node("Pow", [p + "dm", p + "two"], [p + "sq"]),
             h.make_node("ReduceSum", [p + "sq", p + "ax"], [p + "ss"], keepdims=1),
             h.make_node("Div", [p + "ss", cnt], [p + "var"]),
             h.make_node("Add", [p + "var", p + "eps"], [p + "ve"]),
             h.make_node("Sqrt", [p + "ve"], [p + "sd"]),
             h.make_node("Div", [p + "d", p + "sd"], [p + "y4"]),
             h.make_node("Reshape", [p + "y4", p + "s3"], [p + "y3"])]
    out = p + "y3"
    if a is not None:
        nodes += [h.make_node("Mul", [out, a], [p + "ya"]), h.make_node("Add", [p + "ya", b], [p + "yb"])]
        out = p + "yb"
    inits = [nh.from_array(np.array([1, C, 1, L], np.int64), p + "s4"), nh.from_array(np.array([1, 1, 1, L], np.int64), p + "m4s"),
             nh.from_array(np.array([2, 3], np.int64), p + "ax"), nh.from_array(np.array(2.0, np.float32), p + "two"),
             nh.from_array(np.array(1e-5, np.float32), p + "eps"), nh.from_array(np.array([1, C, L], np.int64), p + "s3")]
    return nodes, out, inits


@board
def test_a_masked_group_norm_with_a_run_time_scale_and_shift_on_the_npu(tmp_path):
    """Kokoro's AdaIN: the statistics over the real frames, then a scale and
    shift per channel made at run time from the style (GroupNormCoef takes
    them: the normalisation stays one NPU convolution)."""
    rng = np.random.default_rng(3)
    C, Tn, S = 64, 300, 16
    w0 = (rng.standard_normal((C, C, 1)) / np.sqrt(C)).astype(np.float32)
    fc = (rng.standard_normal((S, 2 * C)) * 0.3).astype(np.float32)
    w1 = (rng.standard_normal((C, C, 3)) / np.sqrt(3 * C)).astype(np.float32)
    gn, out, inits = _masked_group_norm("x0", "m", "cnt", C, Tn, "ga", "be")
    nodes = [h.make_node("Conv", ["x", "w0"], ["x0"], kernel_shape=[1]),
             h.make_node("MatMul", ["st", "fc"], ["h"]),
             h.make_node("Split", ["h", "sp"], ["g0", "b0"], axis=1),
             h.make_node("Unsqueeze", ["g0", "ax2"], ["ga"]), h.make_node("Unsqueeze", ["b0", "ax2"], ["be"])] + gn + \
        [h.make_node("Conv", [out, "w1"], ["y"], kernel_shape=[3], pads=[1, 1])]
    inits += [nh.from_array(w0, "w0"), nh.from_array(fc, "fc"), nh.from_array(w1, "w1"),
              nh.from_array(np.array([C, C], np.int64), "sp"), nh.from_array(np.array([2], np.int64), "ax2")]
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, C, Tn]), h.make_tensor_value_info("st", T.FLOAT, [1, S]),
                       h.make_tensor_value_info("m", T.FLOAT, [1, 1, Tn]), h.make_tensor_value_info("cnt", T.FLOAT, [1])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, C, Tn])], inits)
    n = 220
    feeds = [rng.standard_normal((1, C, Tn)).astype(np.float32), rng.standard_normal((1, S)).astype(np.float32),
             (np.arange(Tn) < n).astype(np.float32)[None, None], np.float32([n])]
    feeds[0][..., n:] = 0
    want = _ort(m, feeds)[0]
    got, text = _compile_run(m, tmp_path, feeds, ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert "GroupNormCoef" in text and " Mul:" not in text and " Add:" not in text, text  # (no CPU scale, shift)
    assert _cos(got[0][..., :n], want[..., :n]) > 0.9999


@board
def test_a_square_sequence_transposed_into_a_group_norm(tmp_path):
    """[1, Tn, C] made on the CPU, transposed to [1, C, Tn] for a group
    normalisation (Kokoro: after its LSTM, T = C = 512): the transpose is
    no free alias there (it was, the channels read as the frames)."""
    rng = np.random.default_rng(4)
    C = Tn = 64
    w1 = (rng.standard_normal((C, C, 3)) / np.sqrt(3 * C)).astype(np.float32)
    gn, out, inits = _masked_group_norm("xt", "m", "cnt", C, Tn)
    nodes = [h.make_node("Cos", ["x"], ["xc"]), h.make_node("Transpose", ["xc"], ["xt"], perm=[0, 2, 1])] + gn + \
        [h.make_node("Conv", [out, "w1"], ["y"], kernel_shape=[3], pads=[1, 1])]
    inits.append(nh.from_array(w1, "w1"))
    m = _model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, Tn, C]), h.make_tensor_value_info("m", T.FLOAT, [1, 1, Tn]),
                       h.make_tensor_value_info("cnt", T.FLOAT, [1])], [h.make_tensor_value_info("y", T.FLOAT, [1, C, Tn])], inits)
    feeds = [rng.standard_normal((1, Tn, C)).astype(np.float32), np.ones((1, 1, Tn), np.float32), np.float32([Tn])]
    want = _ort(m, feeds)[0]
    got, _ = _compile_run(m, tmp_path, feeds, ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert _cos(got[0], want) > 0.9999


@board
@pytest.mark.parametrize("C,L", [(32, 61441), (128, 12000)])
def test_a_frame_mask_over_a_long_row(C, L, tmp_path):
    """x * m with m [1, 1, L] (a 1 -> C convolution of the mask, times x in
    its EW stage) in column bands past the 13-bit line notch: the operand's
    third surface on was read from the wrong columns."""
    rng = np.random.default_rng(C + L)
    w0 = (rng.standard_normal((C, C, 1)) / np.sqrt(C)).astype(np.float32)
    m = _model([h.make_node("Conv", ["x", "w0"], ["x0"], kernel_shape=[1]), h.make_node("Mul", ["x0", "m"], ["y0"]),
                h.make_node("Conv", ["y0", "w1"], ["y"], kernel_shape=[1])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, C, L]), h.make_tensor_value_info("m", T.FLOAT, [1, 1, L])],
               [h.make_tensor_value_info("y", T.FLOAT, [1, C, L])], [nh.from_array(w0, "w0"), nh.from_array(w0, "w1")])
    feeds = [rng.standard_normal((1, C, L)).astype(np.float32), (np.arange(L) < L * 3 // 4).astype(np.float32)[None, None]]
    want = _ort(m, feeds)[0]
    got, text = _compile_run(m, tmp_path, feeds, ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert " Mul:" not in text, text
    assert _cos(got[0], want) > 0.9999


@board
@pytest.mark.parametrize("apart", [True, False])
def test_a_sum_of_two_long_rows_on_the_npu(tmp_path, apart):
    """a + b of two [1, C, 61441] maps the NPU makes, in column bands of the
    one row: the DPU alone (its cube width 13 bits) where both have an
    activation, else in the convolution's EW stage."""
    rng = np.random.default_rng(5)
    C, L = 64, 61441
    ws = [(rng.standard_normal((C, C, 1)) / np.sqrt(C)).astype(np.float32) for _ in range(3)]
    act = [h.make_node("Sigmoid", ["a_"], ["a"]), h.make_node("Sigmoid", ["b_"], ["b"])] if apart else []
    s = "_" if apart else ""
    m = _model([h.make_node("Conv", ["x", "w0"], ["a" + s], kernel_shape=[1]), h.make_node("Conv", ["x", "w1"], ["b" + s], kernel_shape=[1])] +
               act + [h.make_node("Add", ["a", "b"], ["s"]), h.make_node("Conv", ["s", "w2"], ["y"], kernel_shape=[1])],
               [h.make_tensor_value_info("x", T.FLOAT, [1, C, L])], [h.make_tensor_value_info("y", T.FLOAT, [1, C, L])],
               [nh.from_array(w, f"w{k}") for k, w in enumerate(ws)])
    x = rng.standard_normal((1, C, L)).astype(np.float32)
    want = _ort(m, [x])[0]
    got, text = _compile_run(m, tmp_path, [x], ["--precision", "fp16", "--plain-inputs", "--input-type", "f32"])
    assert ("NpuAdd" in text) == apart and " Add:" not in text, text
    assert _cos(got[0], want) > 0.9999


def _info(name, shape):
    return h.make_tensor_value_info(name, T.FLOAT, shape)


def _pool_without_its_padding(act):
    """An average pool that leaves out its padding has factors per row and column; int8, beside no activation but ReLU."""
    r = np.random.default_rng(5)
    w = nh.from_array((r.standard_normal((24, 3, 3, 3)) / 5).astype(np.float32), "w")
    n = [h.make_node("Conv", ["x", "w"], ["y"], pads=[1] * 4),
         h.make_node("AveragePool", ["y"], ["p"], kernel_shape=[3, 3], pads=[1] * 4), h.make_node(act, ["p"], ["z"])]
    return _model(n, [_info("x", [1, 3, 20, 20])], [_info("z", [1, 24, 20, 20])], [w], opset=17), \
        r.uniform(-1, 1, (1, 3, 20, 20)).astype(np.float32)


def _past_the_table():
    """A SiLU with values above a thousand, as in a MobileViTv2: more than a table's integers reach."""
    r = np.random.default_rng(6)
    w = nh.from_array((40 * r.standard_normal((16, 8, 3, 3))).astype(np.float32), "w")
    n = [h.make_node("Conv", ["x", "w"], ["y"], pads=[1] * 4), h.make_node("Sigmoid", ["y"], ["s"]), h.make_node("Mul", ["y", "s"], ["z"])]
    return _model(n, [_info("x", [1, 8, 12, 14])], [_info("z", [1, 16, 12, 14])], [w], opset=17), \
        (4 * r.standard_normal((1, 8, 12, 14))).astype(np.float32)


def _small_beside_large():
    """A convolution of hundredths added to values of thousands: more than the int8 addend's 16 bits span."""
    r = np.random.default_rng(8)
    ks = [nh.from_array((v * r.standard_normal((16, c, 1, 1))).astype(np.float32), k) for k, v, c in (("w", 900, 8), ("u", 0.01, 8), ("v", 0.01, 16))]
    n = [h.make_node("Conv", ["x", "w"], ["big"]), h.make_node("Conv", ["x", "u"], ["s"]), h.make_node("Conv", ["s", "v"], ["t"]),
         h.make_node("Add", ["big", "t"], ["z"])]
    return _model(n, [_info("x", [1, 8, 12, 14])], [_info("z", [1, 16, 12, 14])], ks, opset=17), \
        r.uniform(-1, 1, (1, 8, 12, 14)).astype(np.float32)


def _part_of_rows(op, C):
    """A LayerNorm over the last axis, then its rows cut or added up, as in a Swin."""
    r = np.random.default_rng(7)
    ks = [nh.from_array(np.ones(C, np.float32), "k")] + \
        [nh.from_array(np.array(v, np.int64), k) for k, v in (("a", [3]), ("e", [16]), ("c", [1]), ("sp", [4, 12]))]
    n = [h.make_node("LayerNormalization", ["x", "k"], ["y"], axis=-1)]
    if op == "Conv":
        n, H = n + [h.make_node("Conv", ["y", "w"], ["z"], pads=[1] * 4)], 24
        ks.append(nh.from_array((r.standard_normal((24, 16, 3, 3)) / 12).astype(np.float32), "w"))
    elif op == "MaxPool":
        n, H = n + [h.make_node("MaxPool", ["y"], ["z"], kernel_shape=[3, 3], pads=[1] * 4)], 16
    elif op == "Slice":
        n, H = n + [h.make_node("Slice", ["y", "a", "e", "c"], ["z"])], 13
    elif op == "Split":
        n, H = n + [h.make_node("Split", ["y", "sp"], ["u", "z"], axis=1)], 12
    else:
        n, H = n + [h.make_node("ReduceSum", ["y", "c"], ["z"], keepdims=1)], 1
    return _model(n, [_info("x", [1, 16, 16, C])], [_info("z", [1, H, 16, C])], ks, opset=17), \
        r.standard_normal((1, 16, 16, C)).astype(np.float32)


REFUSED = {f"pool, {a}": (lambda a=a: _pool_without_its_padding(a), "int8") for a in ("Sigmoid", "LeakyRelu", "HardSwish", "Relu")}
REFUSED["past the table"] = (_past_the_table, "fp16")
REFUSED["small beside large"] = (_small_beside_large, "int8")
REFUSED.update({f"rows, {op} {C}": (lambda op=op, C=C: _part_of_rows(op, C), "fp16") for op in ("Slice", "Split", "ReduceSum", "Conv", "MaxPool") for C in (16, 24)})


def _args_of(x, tmp_path, precision):
    args = ["--precision", precision, "--plain-inputs", "--input-type", "f32"]
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(f"{tmp_path}/cal.npy\n")
        args += ["--calib", str(tmp_path / "cal.txt")]
    return args


@pytest.mark.parametrize("form", REFUSED)
def test_the_compiler_writes_nothing_the_runtime_refuses(tmp_path, form):
    """It looks at its own file before it writes it: these forms gave files that did not load, or other numbers."""
    make, precision = REFUSED[form]
    m, x = make()
    save(m, str(tmp_path / "m.onnx"))
    np.savez(tmp_path / "s.npz", in0=x)
    with contextlib.redirect_stdout(io.StringIO()):
        compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args_of(x, tmp_path, precision))
    assert not npu.refused(mpack.loads((tmp_path / "m.rnpu").read_bytes()))


@board
@pytest.mark.parametrize("form", REFUSED)
def test_forms_the_runtime_refused(tmp_path, form):
    make, precision = REFUSED[form]
    m, x = make()
    got, _ = _compile_run(m, tmp_path, [x], _args_of(x, tmp_path, precision))
    want = _ort(m, [x])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < (0.05 if precision == "int8" else 0.01) * np.abs(want).max()


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("channels", [1, 16, 24])
@pytest.mark.parametrize("width", [2047, 2048, 2100, 8400])
def test_maps_wider_than_the_width_registers(tmp_path, width, channels, precision, core):
    """The end of a detector with the box decoding in it: a softmax over 16 bins and a 1x1 convolution, 4 rows of as
    many columns as there are positions (2100 at 320 x 320, 8400 at 640 x 640)."""
    r = np.random.default_rng(width + channels)
    w = np.arange(16) if channels == 1 else r.uniform(-1, 1, (channels, 16))
    inits = [nh.from_array(np.array([1, 4, 16, width], np.int64), "s1"), nh.from_array(np.array([1, 4 * channels, width], np.int64), "s2"),
             nh.from_array(w.astype(np.float32).reshape(channels, 16, 1, 1), "w")]
    n = [h.make_node("Reshape", ["x", "s1"], ["a"]), h.make_node("Transpose", ["a"], ["b"], perm=[0, 2, 1, 3]),
         h.make_node("Softmax", ["b"], ["c"], axis=1), h.make_node("Conv", ["c", "w"], ["d"]), h.make_node("Reshape", ["d", "s2"], ["y"])]
    m = _model(n, [h.make_tensor_value_info("x", T.FLOAT, [1, 64, width])], [h.make_tensor_value_info("y", T.FLOAT, [1, 4 * channels, width])], inits)
    x = (3 * r.standard_normal((1, 64, width))).astype(np.float32)
    args = ["--precision", precision, "--plain-inputs", "--input-type", "f32"]
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(f"{tmp_path}/cal.npy\n")
        args += ["--calib", str(tmp_path / "cal.txt")]
    got, _ = _compile_run(m, tmp_path, [x], args, core=core)
    want = _ort(m, [x])[0]
    wide = [k["in_w"] for k in mpack.loads((tmp_path / "m.rnpu").read_bytes())["nodes"] if k["op"] == "NpuConv"]
    assert wide == [width]
    assert np.abs(got[0].reshape(want.shape) - want).max() < (0.02 if precision == "int8" else 0.002) * np.abs(want).max()


def _depthwise(channels, k, size, stride=1, pad=0, act="", tail=True):
    """A depthwise convolution (with `act` behind it) and, if asked, a 1x1 one after it."""
    r = np.random.default_rng(channels * k + stride)
    w = r.uniform(-1, 1, (channels, 1, k, k)).astype(np.float32) * 2 / k
    b = r.uniform(-1, 1, channels).astype(np.float32)
    inits = [nh.from_array(w, "w"), nh.from_array(b, "b")]
    n = [h.make_node("Conv", ["x", "w", "b"], ["d"], group=channels, strides=[stride] * 2, pads=[pad] * 4)]
    if act == "PRelu":
        inits.append(nh.from_array(r.uniform(0.1, 0.4, (channels, 1, 1)).astype(np.float32), "s"))
        n.append(h.make_node("PRelu", ["d", "s"], ["e"]))
    elif act == "SiLU":
        n += [h.make_node("Sigmoid", ["d"], ["g"]), h.make_node("Mul", ["d", "g"], ["e"])]
    elif act:
        n.append(h.make_node(act, ["d"], ["e"]))
    out, oc, last = (n[-1].output[0], channels, (size + 2 * pad - k) // stride + 1)
    if tail:
        inits.append(nh.from_array((r.standard_normal((28, channels, 1, 1)) / channels ** 0.5).astype(np.float32), "p"))
        n.append(h.make_node("Conv", [out, "p"], ["y"]))
        out, oc = "y", 28
    m = _model(n, [h.make_tensor_value_info("x", T.FLOAT, [1, channels, size, size])],
               [h.make_tensor_value_info(out, T.FLOAT, [1, oc, last, last])], inits)
    return m, r.uniform(-1, 1, (1, channels, size, size)).astype(np.float32)


@board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("shape", [  # channels, kernel, size, stride, padding, activation, a 1x1 behind it
    (496, 14, 14, 1, 0, "", False), (512, 14, 14, 1, 0, "", False), (672, 14, 14, 1, 0, "", True), (960, 14, 14, 1, 0, "", True),
    (650, 14, 14, 1, 0, "Relu", False), (999, 13, 13, 1, 0, "PRelu", False), (400, 16, 16, 1, 0, "SiLU", True),
    (1200, 9, 9, 1, 0, "", False), (2000, 7, 7, 1, 0, "", False), (2016, 7, 7, 1, 0, "", True), (1001, 11, 11, 1, 5, "Relu", False),
    (821, 13, 14, 2, 6, "PRelu", False), (1100, 11, 12, 2, 5, "LeakyRelu", True), (513, 15, 15, 1, 7, "", False)], ids=str)
def test_large_depthwise(tmp_path, shape, precision, core):
    """Around 96 K weights in one depthwise convolution (the global average of a squeeze-and-excite stage over 672
    channels of 14 x 14): past them an int8 one never ended on an RK3576, which holds two bytes for each, and just
    below them it was wrong if the channels were no multiple of 64."""
    m, x = _depthwise(*shape)
    args = ["--precision", precision, "--plain-inputs", "--input-type", "f32"]
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(f"{tmp_path}/cal.npy\n")
        args += ["--calib", str(tmp_path / "cal.txt")]
    got, _ = _compile_run(m, tmp_path, [x], args, core=core)
    want = _ort(m, [x])[0]
    assert np.abs(got[0].reshape(want.shape) - want).max() < (0.05 if precision == "int8" else 0.005) * np.abs(want).max()
