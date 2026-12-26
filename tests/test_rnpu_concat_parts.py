# SPDX-License-Identifier: Apache-2.0
"""Concats whose parts share one NPU buffer. The NPU writes a tensor in whole
groups of channels, so an operator can write into the part behind its own: of
any two that write into one buffer, the later has to own all it writes.

Random graphs of every kind of part. The compiler's plans run anywhere with the
compile env (onnx, onnxruntime); the values need build/npu_run and the NPU: of
files the compiler makes now, and of files as it made them up to 0.13.0, which
the runtime has to make right."""
import contextlib
import io

import numpy as np
import pytest

pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
from onnx import TensorProto as T, helper as h, numpy_helper as nh, save  # noqa: E402

import test_rnpu_graph_forms as forms  # noqa: E402
from rnpu import __main__ as compiler, mpack, npu  # noqa: E402

CHANNELS = [8, 16, 24, 40, 48, 56, 9, 19, 32, 33, 64]


def _graph(seed):
    """conv(x) and an activation, then a Concat of 2 to 4 parts made from it and from each other."""
    r = np.random.default_rng(seed)
    nodes, inits = [], []

    def op(kind, *ins, **attrs):
        nodes.append(h.make_node(kind, list(ins), [f"t{len(nodes)}"], **attrs))
        return nodes[-1].output[0]

    def conv(x, ci, co, k, depthwise=False):
        w = r.standard_normal((co, 1 if depthwise else ci, k, k)) / np.sqrt((1 if depthwise else ci) * k * k)
        inits.append(nh.from_array(w.astype(np.float32), f"w{len(inits)}"))
        return op("Conv", x, inits[-1].name, pads=[k // 2] * 4, group=ci if depthwise else 1)

    def activation(x, kind):
        return x if kind == "none" else op(kind, x)
    c, (H, W) = int(r.choice(CHANNELS)), [int(v) for v in r.integers(2, 22, 2)]
    made = [(activation(conv("x", c, c, 3), str(r.choice(["none", "Relu", "Sigmoid", "HardSwish", "Tanh", "LeakyRelu"]))), c)]
    parts = [made[0]] if r.random() < 0.6 else []
    count = int(r.integers(2, 5))
    while len(parts) < count:
        x, cx = made[int(r.integers(len(made)))]
        co = int(r.choice(CHANNELS))
        kind = str(r.choice(["conv", "table", "depthwise", "conv, pool", "pool", "cpu", "add"]))
        if kind == "conv":
            y = (conv(x, cx, co, 3), co)
        elif kind == "table":
            y = (activation(conv(x, cx, co, 1), str(r.choice(["Sigmoid", "HardSwish", "LeakyRelu"]))), co)
        elif kind == "depthwise":
            y = (conv(x, cx, cx, 3, True), cx)
        elif kind == "conv, pool":
            y = (op("MaxPool", conv(x, cx, co, 3), kernel_shape=[3, 3], pads=[1] * 4), co)
        elif kind == "pool":
            y = (op("MaxPool", x, kernel_shape=[3, 3], pads=[1] * 4), cx)
        elif kind == "cpu":
            y = (op("Softplus", x), cx)
        else:
            y = (op("Add", x, conv(x, cx, cx, 1)), cx)
        made.append(y)
        parts.append(y)
    parts = [parts[int(i)] for i in r.permutation(len(parts))]
    y = op("Concat", *[p for p, _ in parts], axis=1)
    if r.random() < 0.6:
        conv(y, sum(n for _, n in parts), 16, 1)
    y = nodes[-1].output[0]
    m = forms._model(nodes, [h.make_tensor_value_info("x", T.FLOAT, [1, c, H, W])],
                     [h.make_tensor_value_info(y, T.FLOAT, [1, None, H, W])], inits, opset=14)
    return m, (np.round(r.uniform(-1, 1, (1, c, H, W)) * 128) / 128).astype(np.float32)


def _args(x, tmp_path, precision):
    args = ["--precision", precision, "--plain-inputs", "--input-type", "f32"]
    if precision == "int8":
        np.save(tmp_path / "cal.npy", x)
        (tmp_path / "cal.txt").write_text(f"{tmp_path}/cal.npy\n")
        args += ["--calib", str(tmp_path / "cal.txt")]
    return args


def _as_before(monkeypatch):
    """The compiler up to 0.13.0 did not see what a copy or a depthwise convolution writes past its tensor."""
    monkeypatch.setattr(npu, "_written_over", lambda *a: None)
    monkeypatch.setattr(npu, "clashes", lambda m: [])


@pytest.mark.parametrize("precision", ["int8", "fp16"])
def test_no_operator_writes_over_another_part(tmp_path, monkeypatch, precision):
    before = 0
    for seed in range(60):
        m, x = _graph(seed)
        save(m, str(tmp_path / "m.onnx"))
        np.savez(tmp_path / "s.npz", in0=x)
        for old in (False, True):
            with monkeypatch.context() as p, contextlib.redirect_stdout(io.StringIO()):
                check = npu.clashes
                if old:
                    _as_before(p)
                compiler.main([str(tmp_path / "m.onnx"), str(tmp_path / "m.rnpu"), "--sample", str(tmp_path / "s.npz")] + _args(x, tmp_path, precision))
            found = check(mpack.loads((tmp_path / "m.rnpu").read_bytes()))
            before += old and bool(found)
            assert old or not found, (seed, found)
    assert before > 0  # (the graphs do contain the fault)


@forms.board
@pytest.mark.parametrize("core", ["0", "3"])
@pytest.mark.parametrize("precision", ["int8", "fp16"])
@pytest.mark.parametrize("old", [False, True])
@pytest.mark.parametrize("seeds", [range(k, k + 10) for k in range(0, 60, 10)], ids=lambda r: str(r.start))
def test_the_parts_have_their_own_values(tmp_path, monkeypatch, seeds, old, precision, core):
    if old:
        _as_before(monkeypatch)
    for seed in seeds:
        m, x = _graph(seed)
        got, _ = forms._compile_run(m, tmp_path, [x], _args(x, tmp_path, precision), core=core)
        want = forms._ort(m, [x])[0]
        off = np.abs(got[0].reshape(want.shape) - want).max() / np.abs(want).max()
        assert off < (0.15 if precision == "int8" else 0.01), (seed, off)
