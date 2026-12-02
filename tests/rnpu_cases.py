# SPDX-License-Identifier: Apache-2.0
"""Models of one operator as networks have it: [1, C, H, W] maps (or [1, N, C] tokens) between two
1x1 convolutions, with weights and parameters as initializers. Built here, judged by the tests."""
import numpy as np
from onnx import TensorProto as T, helper as h, numpy_helper as nh

F = np.float32


class Case:
    def __init__(self, name, op, build, shape, opset, grid, two, tokens, post, pos, npu):
        self.name, self.op, self.build, self.shape, self.opset = name, op, build, shape, opset
        self.grid, self.two, self.tokens, self.post, self.pos, self.npu = grid, two, tokens, post, pos, npu

    def model(self):
        """(the model, an input) of the case."""
        import onnxruntime as ort
        rng = np.random.default_rng(sum(map(ord, self.name)))
        nodes, init, n = [], [], [0]

        def k(a):
            n[0] += 1
            init.append(nh.from_array(np.asarray(a), f"c{n[0]}"))
            return f"c{n[0]}"

        def add(op, ins, outs=1, **a):
            n[0] += 1
            names = [f"t{n[0]}_{j}" for j in range(outs)]
            nodes.append(h.make_node(op, ins, names, **a))
            return names[0] if outs == 1 else names

        C = self.shape[-1] if self.tokens else self.shape[1]

        def mix(x, ci, co):
            if self.grid:  # (the channels permuted: exact)
                return add("Conv", [x, k(np.eye(ci)[rng.permutation(ci)].astype(F).reshape(co, ci, 1, 1))], kernel_shape=[1, 1])
            w = (rng.standard_normal((ci, co)) / np.sqrt(ci)).astype(F)
            if self.tokens:
                return add("MatMul", [x, k(w)])
            return add("Conv", [x, k(w.T.reshape(co, ci, 1, 1)), k((rng.standard_normal(co) * 0.1).astype(F))],
                       kernel_shape=[1, 1])

        a = mix("x", C, C)
        if self.pos:
            a = add("Add", [add("Relu", [a]), k(np.array(0.1, F))])
        b = mix("x", C, C) if self.two else None
        y = self.build(a, b, add, k) if self.two else self.build(a, add, k)
        m = h.make_model(h.make_graph(nodes + [h.make_node("Identity", [y], ["z"])], "g",
                                      [h.make_tensor_value_info("x", T.FLOAT, self.shape)],
                                      [h.make_tensor_value_info("z", T.FLOAT, None)], init),
                         opset_imports=[h.make_opsetid("", self.opset)])
        m.ir_version = 8
        x = rng.standard_normal(self.shape).astype(F)
        if self.grid:
            x = np.clip(np.round(x * 8) / 8, -8, 8).astype(F)
        o = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        if self.post and o.dtype == F and o.shape[0] == 1 and (o.ndim == 3 if self.tokens else o.ndim == 4):
            ci = o.shape[-1] if self.tokens else o.shape[1]
            z = mix(y, ci, ci)
            m.graph.node.pop()
            m.graph.node.extend([n_ for n_ in nodes[len(m.graph.node):]] + [h.make_node("Identity", [z], ["z"])])
            del m.graph.initializer[:]
            m.graph.initializer.extend(init)
        del m.graph.output[:]
        m.graph.output.append(h.make_tensor_value_info("z", T.FLOAT, None))
        return m, x


CASES = []


def case(name, op, build, shape=(1, 32, 24, 24), opset=17, grid=False, two=False, tokens=False, post=True, pos=False,
         npu=True):
    CASES.append(Case(name, op, build, list(shape), opset, grid, two, tokens, post, pos, npu))


def U(op, **a):
    return lambda x, add, k: add(op, [x], **a)


def c(v, t=F):
    return np.asarray(v, t)


TOK = dict(shape=(1, 64, 96), tokens=True)

# Elementwise functions: their values in the NPU's table, or the steps it makes them of.
for op, pos in [("Abs", 0), ("Exp", 0), ("Log", 1), ("Sqrt", 1), ("Reciprocal", 1), ("Neg", 0), ("Sin", 0), ("Cos", 0),
                ("Erf", 0), ("Elu", 0), ("Celu", 0), ("Selu", 0), ("Softplus", 0), ("Softsign", 0), ("Atan", 0),
                ("Asinh", 0), ("Sinh", 0), ("Cosh", 0), ("HardSwish", 0), ("Tanh", 0), ("Sigmoid", 0)]:
    case("f_" + op, op, U(op), pos=bool(pos))
# A table's output read by a convolution of many channels (fp16 weights times its step)
case("f_Softsign_c128", "Softsign", U("Softsign"), shape=(1, 128, 13, 13))
case("f_Pow3", "Pow", lambda x, add, k: add("Pow", [x, k(c(3))]))
case("f_PowHalf", "Pow", lambda x, add, k: add("Pow", [x, k(c(0.5))]), pos=True)
case("f_Clip", "Clip", lambda x, add, k: add("Clip", [x, k(c(-0.5)), k(c(0.8))]))
# Two tensors, and a tensor and a constant (a number, one per channel, a map, everything).
for op in ("Add", "Sub", "Mul", "Max", "Min"):
    case("b_" + op, op, lambda a, b, add, k, op=op: add(op, [a, b]), two=True)
    for kind, sh in [("number", ()), ("channels", (1, 32, 1, 1)), ("map", (1, 1, 24, 24)), ("all", (1, 32, 24, 24))]:
        case(f"b_{op}_{kind}", op, lambda x, add, k, op=op, sh=sh: add(
            op, [x, k((np.random.default_rng(3).random(sh) + 0.5).astype(F) if sh else c(0.7))]))
case("b_Div", "Div", lambda a, b, add, k: add("Div", [a, add("Add", [add("Relu", [b]), k(c(1))])]), two=True)
case("b_Sum3", "Sum", lambda a, b, add, k: add("Sum", [a, b, a]), two=True)
case("b_Mean2", "Mean", lambda a, b, add, k: add("Mean", [a, b]), two=True)
# Jumps: exact on a grid of eighths, which fp16 holds, so that only the operator is judged.
for op in ("Floor", "Ceil", "Round", "Sign"):
    case("d_" + op, op, U(op), grid=True)
case("d_ThresholdedRelu", "ThresholdedRelu", U("ThresholdedRelu", alpha=0.5), grid=True)
case("d_Mod", "Mod", lambda x, add, k: add("Mod", [x, k(c(0.5))], fmod=1), grid=True)
for op in ("Equal", "Greater", "Less", "GreaterOrEqual", "LessOrEqual"):
    case("d_" + op, op, lambda a, b, add, k, op=op: add("Cast", [add(op, [a, b])], to=T.FLOAT), two=True, grid=True)
# (ties on the grid: the first of them)
case("d_Hardmax", "Hardmax", U("Hardmax", axis=1), grid=True)
for op in ("ArgMax", "ArgMin"):
    case("d_" + op, op, lambda x, add, k, op=op: add("Cast", [add(op, [x], axis=1, keepdims=1)], to=T.FLOAT), grid=True,
         post=False)
case("d_Where", "Where", lambda a, b, add, k: add("Where", [add("Greater", [a, k(c(0))]), a, b]), two=True, grid=True)
# Convolutions the NPU has no form for, resizes, pools.
for name, a in dict(d2=dict(dilations=[2, 2], pads=[2] * 4), g4=dict(group=4, pads=[1] * 4)).items():
    case("c_Conv_" + name, "Conv", lambda x, add, k, a=a: add("Conv", [x, k((np.random.default_rng(1).standard_normal(
        (32, 32 // a.get("group", 1), 3, 3)) * 0.15).astype(F))], kernel_shape=[3, 3], **a))
for name, a in dict(k4s2=dict(kernel_shape=[4, 4], strides=[2, 2], pads=[1] * 4),
                    k3s1=dict(kernel_shape=[3, 3], pads=[1] * 4),
                    k3s2op=dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4, output_padding=[1, 1])).items():
    case("c_ConvTranspose_" + name, "ConvTranspose", lambda x, add, k, a=a: add("ConvTranspose", [x, k(
        (np.random.default_rng(2).standard_normal((32, 32) + tuple(a["kernel_shape"])) * 0.15).astype(F))], **a))
for name, f, a in [("linear2", 2, dict(mode="linear", coordinate_transformation_mode="half_pixel")),
                   ("linear4_asym", 4, dict(mode="linear", coordinate_transformation_mode="asymmetric")),
                   ("linear4", 4, dict(mode="linear", coordinate_transformation_mode="half_pixel")),
                   ("linear8", 8, dict(mode="linear", coordinate_transformation_mode="half_pixel")),
                   ("halving", 0.5, dict(mode="linear", coordinate_transformation_mode="half_pixel"))]:
    case("c_Resize_" + name, "Resize", lambda x, add, k, f=f, a=a: add("Resize", [x, "", k(c([1, 1, f, f]))], **a))
case("c_AveragePool_excl", "AveragePool", U("AveragePool", kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4))
case("c_LpPool", "LpPool", U("LpPool", kernel_shape=[2, 2], strides=[2, 2], p=2))
case("c_GlobalMaxPool", "GlobalMaxPool", U("GlobalMaxPool"), shape=(1, 32, 8, 8))
# Pools by 2: past 32 output columns (5x5 hung at 33), then one whose last
# window leaves a row unread, then the pool that hung after it (in this order).
case("c_MaxPool_k5s2_wide", "MaxPool", U("MaxPool", kernel_shape=[5, 5], strides=[2, 2]), shape=(1, 16, 21, 80))
case("c_MaxPool_k5s2_row_left", "MaxPool", U("MaxPool", kernel_shape=[5, 5], strides=[2, 2]), shape=(1, 16, 80, 60))
case("c_MaxPool_k3s2p1_next", "MaxPool", U("MaxPool", kernel_shape=[3, 3], strides=[2, 2], pads=[1] * 4),
     shape=(1, 24, 40, 40))
# Reductions.
for op in ("ReduceMean", "ReduceSum", "ReduceMax", "ReduceMin", "ReduceL1", "ReduceL2", "ReduceSumSquare",
           "ReduceLogSumExp"):
    for name, ax in dict(hw=[2, 3], c=[1], w=[3]).items():
        case(f"r_{op}_{name}", op, (lambda x, add, k, op=op, ax=ax: add(op, [x, k(c(ax, np.int64))], keepdims=1))
             if op == "ReduceSum" else U(op, axes=ax, keepdims=1), shape=(1, 32, 8, 8),
             npu=not (op == "ReduceLogSumExp" and name != "w"))  # (their logarithm is not taken by the planner)
# Where the values go.
for name, ax, b, e, s in [("c5", 1, 5, 21, 1), ("h", 2, 4, 20, 1), ("w2", 3, 1, 24, 2)]:
    case("s_Slice_" + name, "Slice", lambda x, add, k, v=(ax, b, e, s): add(
        "Slice", [x, k(c([v[1]], np.int64)), k(c([v[2]], np.int64)), k(c([v[0]], np.int64)), k(c([v[3]], np.int64))]))
case("s_Split_h", "Split", lambda x, add, k: add("Add", add("Split", [x, k(c([12, 12], np.int64))], outs=2, axis=2)))
case("s_Concat_h", "Concat", lambda a, b, add, k: add("Concat", [a, b], axis=2), two=True)
case("s_Pad_edge", "Pad", lambda x, add, k: add("Pad", [x, k(c([0, 0, 1, 1, 0, 0, 1, 1], np.int64))], mode="edge"))
case("s_Pad_reflect", "Pad", lambda x, add, k: add("Pad", [x, k(c([0, 0, 2, 2, 0, 0, 2, 2], np.int64))], mode="reflect"))
case("s_Gather_c", "Gather", lambda x, add, k: add("Gather", [x, k(c(np.random.default_rng(0).permutation(32), np.int64))],
                                                   axis=1))
case("s_ReverseSequence", "ReverseSequence", lambda x, add, k: add("ReverseSequence", [x, k(c([32], np.int64))],
                                                                   batch_axis=0, time_axis=1))
case("s_SpaceToDepth", "SpaceToDepth", U("SpaceToDepth", blocksize=2))
case("s_Expand", "Expand", lambda x, add, k: add("Expand", [add("GlobalAveragePool", [x]), k(c([1, 32, 24, 24], np.int64))]))
case("s_Tile", "Tile", lambda x, add, k: add("Tile", [x, k(c([1, 1, 2, 2], np.int64))]))
case("s_Trilu", "Trilu", U("Trilu"), shape=(1, 16, 24, 24))
for ax, n in ((3, 24), (2, 24), (1, 32)):  # (RNPU_LEGAL=all)
    case(f"s_GatherElements_{ax}", "GatherElements", lambda x, add, k, ax=ax, n=n: add("GatherElements", [x, k(
        np.random.default_rng(ax).integers(0, n, (1, 32, 24, 24)).astype(np.int64))], axis=ax))
case("s_CumSum", "CumSum", lambda x, add, k: add("CumSum", [x, k(c(3, np.int64))]), shape=(1, 32, 8, 8))
# Normalizations and softmaxes. (64 x 64 pixels do not fit one row: it compiled, and the run refused it.)
case("n_Softmax_large", "Softmax", U("Softmax", axis=1), shape=(1, 32, 64, 64), npu=False)
for ax in (1, 2, 3):
    case(f"n_Softmax_{ax}", "Softmax", U("Softmax", axis=ax))
case("n_LogSoftmax_3", "LogSoftmax", U("LogSoftmax", axis=3))
case("n_InstanceNormalization", "InstanceNormalization", lambda x, add, k: add("InstanceNormalization", [x, k(
    (np.random.default_rng(4).random(32) + 0.5).astype(F)), k(np.random.default_rng(5).standard_normal(32).astype(F))]))
case("n_GroupNorm", "InstanceNormalization", lambda x, add, k: add("Reshape", [add("InstanceNormalization", [add(
    "Reshape", [x, k(c([1, 8, -1], np.int64))]), k(np.ones(8, F)), k(np.zeros(8, F))]), k(c([1, 32, 24, 24], np.int64))]))
case("n_LRN", "LRN", U("LRN", size=5, alpha=1e-2, beta=0.75, bias=1.0))
case("n_LpNormalization", "LpNormalization", U("LpNormalization", axis=1, p=2))
# Token sequences.
case("t_Softmax", "Softmax", U("Softmax", axis=-1), **TOK)
case("t_Slice", "Slice", lambda x, add, k: add("Slice", [x, k(c([1], np.int64)), k(c([60], np.int64)), k(c([1], np.int64))]),
     **TOK)
# Recurrent networks, step by step (RNPU_LEGAL=all).
for op, gates in (("LSTM", 4), ("GRU", 3)):
    for lbr in ((0, 1) if op == "GRU" else (0,)):
        case(f"t_{op}{'_lbr' if lbr else ''}", op, lambda x, add, k, op=op, gates=gates, lbr=lbr: add("Squeeze", [add(
            op, [add("Transpose", [x], perm=[1, 0, 2]),
                 k((np.random.default_rng(7).standard_normal((1, gates * 32, 64)) * 0.15).astype(F)),
                 k((np.random.default_rng(8).standard_normal((1, gates * 32, 32)) * 0.15).astype(F)),
                 k((np.random.default_rng(9).standard_normal((1, 2 * gates * 32)) * 0.1).astype(F))],
            hidden_size=32, **({"linear_before_reset": 1} if lbr else {})), k(c([1], np.int64))]),
            shape=(1, 12, 64), tokens=True, post=False)
case("t_ReduceMean", "ReduceMean", U("ReduceMean", axes=[1], keepdims=1), npu=False, **TOK)
