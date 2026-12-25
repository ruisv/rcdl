# SPDX-License-Identifier: Apache-2.0
"""ONNX's own node tests through the open compiler and runtime, on the CPU kernels: every one of an
operator in FULL computes what the standard's test says, and nothing else is run and wrong. An
operator (or an attribute of one) that is not supported must be refused, never computed without it.

Needs onnx and onnxruntime (the compile env) and build/npu_run on the board."""
import contextlib
import io
import os
import subprocess
import sys

import numpy as np
import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
onnx = pytest.importorskip("onnx")
pytest.importorskip("onnxruntime")
RUN = os.environ.get("RCDL_NPU_RUN", os.path.join(ROOT, "build", "npu_run"))
if not os.path.exists(RUN):
    pytest.skip("no build/npu_run", allow_module_level=True)
from onnx import TensorProto as T, helper as h, numpy_helper as nh  # noqa: E402

import rnpu.__main__ as compiler  # noqa: E402

FULL = set("""
    Abs Acos Acosh Add And ArgMax ArgMin Asin Asinh Atan Atanh AveragePool Cast Ceil Celu CenterCropPad Clip
    Concat Conv ConvInteger Cos Cosh CumProd CumSum DepthToSpace DequantizeLinear Det Div
    DynamicQuantizeLinear Elu Equal Erf Exp Expand Flatten Floor Gather GatherElements GatherND Gelu Gemm
    GlobalAveragePool GlobalMaxPool Greater GreaterOrEqual GroupNormalization HardSigmoid HardSwish Hardmax
    Identity InstanceNormalization IsInf IsNaN LRN LayerNormalization LeakyRelu Less LessOrEqual Log
    LogSoftmax LpNormalization LpPool MatMul MatMulInteger Max Mean MeanVarianceNormalization Min Mish Mul Neg
    NegativeLogLikelihoodLoss Not OneHot Or PRelu Pad Pow QLinearConv QuantizeLinear RMSNormalization
    Reciprocal ReduceL1 ReduceL2 ReduceLogSum ReduceLogSumExp ReduceMax ReduceMean ReduceMin ReduceProd
    ReduceSum ReduceSumSquare Relu Reshape ReverseSequence RotaryEmbedding Round ScatterElements ScatterND
    Selu Shape Sigmoid Sign Sin Sinh Size Slice Softmax SoftmaxCrossEntropyLoss Softplus Softsign SpaceToDepth
    Split Sqrt Squeeze Sub Sum SwiGLU Swish Tan Tanh ThresholdedRelu Tile TopK Transpose Trilu Unsqueeze Where
    Xor
""".split())
# Run, and not as the standard's test has it: both as onnxruntime computes them.
KNOWN = {"test_resize_downsample_scales_linear_align_corners", "test_resize_downsample_scales_cubic_align_corners"}
# No static shape or plain tensor to compile.
SKIP = {"If", "Loop", "Scan", "Optional", "OptionalGetElement", "OptionalHasElement", "RandomNormal", "RandomNormalLike",
        "RandomUniform", "RandomUniformLike", "Bernoulli", "Multinomial", "Adam", "Adagrad", "Momentum", "Gradient",
        "StringNormalizer", "StringConcat", "StringSplit", "RegexFullMatch", "TfIdfVectorizer", "ImageDecoder", "Dropout"}
# Their inputs past the first are parameters, constants in a model.
PARAM = {"Clip", "Resize", "Upsample", "Pad", "OneHot", "Range", "QuantizeLinear", "DequantizeLinear", "QLinearConv",
         "QLinearMatMul", "MelWeightMatrix", "ConstantOfShape", "CenterCropPad", "AffineGrid", "Conv", "ConvTranspose",
         "ConvInteger", "DeformConv", "MatMulInteger", "BatchNormalization", "InstanceNormalization",
         "GroupNormalization", "LayerNormalization", "RMSNormalization", "LSTM", "GRU", "RNN", "PRelu", "Gemm"}
TYPES = {T.FLOAT, T.DOUBLE, T.FLOAT16, T.INT8, T.INT16, T.INT32, T.INT64, T.UINT8, T.UINT16, T.UINT32, T.UINT64, T.BOOL}


def _cases():
    from onnx.backend.test.case.node import collect_testcases
    try:
        cases = collect_testcases(None)
    except TypeError:
        cases = collect_testcases()
    by = {}
    for t in cases:
        g = t.model.graph
        if len(g.node) != 1 or g.node[0].domain not in ("", "ai.onnx") or g.node[0].op_type in SKIP or \
                "Sequence" in g.node[0].op_type and g.node[0].op_type != "ReverseSequence":
            continue
        if not all(v.type.HasField("tensor_type") and v.type.tensor_type.elem_type in TYPES
                   for v in list(g.input) + list(g.output)):
            continue
        arr = [[None if a is None else nh.to_array(a) if isinstance(a, onnx.TensorProto) else np.asarray(a) for a in s]
               for s in t.data_sets[0]]
        if any(a is None or a.size == 0 or a.dtype.kind not in "fiub" for s in arr for a in s):
            continue
        by.setdefault(g.node[0].op_type, []).append((t.name, t.model, *arr))
    return by


CASES = _cases()


def _run(name, model, ins, outs, d):
    """None where the compiler or the runtime refuses the case, else whether it is right."""
    m = onnx.ModelProto()
    m.CopyFrom(model)
    op, feeds, vis, pre, init = m.graph.node[0].op_type, [], [], [], []
    for k, (v, a) in enumerate(zip(list(m.graph.input), ins)):
        if not (k == 0 or (a.dtype.kind == "f" and a.size > 1 and op not in PARAM)):
            init.append(nh.from_array(a, v.name))
        elif v.type.tensor_type.elem_type == T.FLOAT:
            vis.append(h.make_tensor_value_info(v.name, T.FLOAT, a.shape))
            feeds.append(a.astype(np.float32))
        else:
            vis.append(h.make_tensor_value_info(v.name + "__f32", T.FLOAT, a.shape))
            pre.append(h.make_node("Cast", [v.name + "__f32"], [v.name], to=v.type.tensor_type.elem_type))
            feeds.append(a.astype(np.float32))
    nodes = list(m.graph.node)
    del m.graph.input[:], m.graph.node[:]
    m.graph.input.extend(vis)
    m.graph.initializer.extend(init)
    m.graph.node.extend(pre + nodes)
    m.ir_version = 10
    opset = next(o for o in m.opset_import if o.domain in ("", "ai.onnx"))
    if pre and opset.version < 13:  # (the Cast added, in a form of its own there)
        opset.version = 13
    raws = [np.ascontiguousarray(a.transpose(0, 2, 3, 1)) if a.ndim == 4 and k else a for k, a in enumerate(feeds)]
    f, r = os.path.join(d, "m.onnx"), os.path.join(d, "m.rnpu")
    onnx.save(m, f)
    np.savez(os.path.join(d, "s.npz"), **{f"in{k}": a for k, a in enumerate(raws)})
    if os.path.exists(r):
        os.unlink(r)
    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            compiler.main([f, r, "--precision", "cpu", "--plain-input", "--input-type", "f32", "--sample",
                           os.path.join(d, "s.npz")])
    except (Exception, SystemExit):
        pass
    if not os.path.exists(r):
        return None
    args = []
    for k, a in enumerate(raws):
        args.append(os.path.join(d, f"i{k}.npy"))
        np.save(args[-1], np.ascontiguousarray(a, np.float32))
    p = subprocess.run([RUN, r, "--core", "0", "--out", os.path.join(d, "o")] + args, capture_output=True, text=True, timeout=60)
    assert p.returncode in (0, 1, 2), f"{name}: the runtime died ({p.returncode}) {p.stderr[-200:]}"
    if p.returncode:
        return None
    for k, w in enumerate(outs):
        g, kind = np.load(os.path.join(d, f"o{k}.npy")).astype(np.float64).ravel(), w.dtype.kind
        w = w.astype(np.float64).ravel()
        if g.size != w.size:
            return False
        fin = np.isfinite(w)
        amp = float(np.abs(w[fin]).max()) if fin.any() else 0.0
        if kind in "iub":
            ok = np.array_equal(g, w)
        else:
            ok = np.allclose(g[fin], w[fin], rtol=1e-3, atol=1e-4 * max(amp, 1e-6)) and \
                np.array_equal(np.isnan(g), np.isnan(w)) and np.array_equal(g[np.isinf(w)], w[np.isinf(w)])
        if not ok:
            return False
    return True


@pytest.mark.parametrize("op", sorted(CASES))
def test_operator(op, tmp_path):
    res = {c[0]: _run(*c, str(tmp_path)) for c in CASES[op]}
    wrong = [n for n, v in res.items() if v is False and n not in KNOWN]
    assert not wrong, f"{op}: computed and wrong: {wrong}"
    if op in FULL:
        assert all(res.values()), f"{op}: not supported any more: {[n for n, v in res.items() if not v]}"


@pytest.mark.parametrize("mode", ["constant", "edge", "reflect", "wrap"])
@pytest.mark.parametrize("pads", [(2, 1), (-1, 2), (2, -1), (-1, -2), (1, -1, 0, 2), (-1, 2, 2, -2)])
def test_pad_that_also_cuts(mode, pads, tmp_path):
    """A negative pad cuts, and the other end is filled from what is left (onnxruntime's results)."""
    import onnxruntime as ort
    x = np.arange(6 if len(pads) == 2 else 24, dtype=np.float32).reshape((6,) if len(pads) == 2 else (4, 6)) + 1
    n = x.ndim
    out = [s + pads[k] + pads[k + n] for k, s in enumerate(x.shape)]
    p = np.array(pads, np.int64)
    m = h.make_model(h.make_graph([h.make_node("Pad", ["x", "p"], ["y"], mode=mode)], "pad", [
        h.make_tensor_value_info("x", T.FLOAT, x.shape), h.make_tensor_value_info("p", T.INT64, p.shape)],
        [h.make_tensor_value_info("y", T.FLOAT, out)]), opset_imports=[h.make_opsetid("", 19)])
    m.ir_version = 10
    want = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x, "p": p})
    assert _run("pad", m, [x, p], want, str(tmp_path)) is True
