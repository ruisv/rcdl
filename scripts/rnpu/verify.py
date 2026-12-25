# SPDX-License-Identifier: Apache-2.0
"""The last look at a model before it is written: what the planner and the emission took for granted of each
other, read off the finished nodes and tensors alone. Whatever fails here is a fault of the compiler; the file
would load, or be refused on the board, and give other numbers."""
import numpy as np

from .ir import die
from .npu import ACT_LEAKY, ACT_NONE, ACT_RELU, fits_cbuf

F16, I8 = "f16", "i8"
REAL = (ACT_NONE, ACT_RELU, ACT_LEAKY)  # activations without a table: their output is in real values


def verify(model):
    T, N = model["tensors"], model["nodes"]
    raw = {i["tensor"] for i in model["inputs"]}
    npu = lambda t: t >= 0 and T[t]["where"] == "npu"  # noqa: E731

    def bad(n, t, what):
        die(f"{n['op']} -> {T[n['out'][0]]['name']}: {T[t]['name']} {what} (a fault of the compiler)")

    for t in T:
        if t["where"] == "npu" and t["root"] >= 0:
            r = T[t["root"]]
            if r["where"] != "npu" or r["root"] >= 0:
                die(f"{t['name']}: a slice of a tensor that is a slice itself (a fault of the compiler)")
            if t["off"] < 0 or t["off"] + t["c"] > r["c"] or t["h"] * t["w"] != r["h"] * r["w"] or t["fmt"] != r["fmt"]:
                die(f"{t['name']}: not a slice of {r['name']} (a fault of the compiler)")
            if [float(v) for v in t["q"]] != [float(v) for v in r["q"]]:
                die(f"{t['name']}: a slice of {r['name']} in another unit or quantization (a fault of the compiler)")
            if t["off"] % (8 if t["fmt"] == F16 else 16):
                die(f"{t['name']}: a slice that starts inside a group of channels (a fault of the compiler)")

    # Each channel of each NPU buffer is written once, before it is read, and no operator that writes whole
    # groups of channels runs over what another one wrote.
    held = {}  # root -> per channel (the tensor written there, what may write it again), or None

    def place(t):
        r = T[t]["root"] if T[t]["root"] >= 0 else t
        o = T[t]["off"] if T[t]["root"] >= 0 else 0
        return held.setdefault(r, [None] * T[r]["c"]), o, o + T[t]["c"]

    def read(n, t):
        if T[t].get("npu_raw") or t in raw:
            return
        ch, a, b = place(t)
        if any(c is None for c in ch[a:b]):
            bad(n, t, "is read before it is written")

    def write(n, t, group):
        ch, a, b = place(t)
        # (written again: a work tensor of Newton's steps, or the same rows of a factor of two products)
        same = {"NpuDpu": t, "CpuToNpu": (t, n["in"][0], n.get("at", -1))}.get(n["op"], None)
        if any(c is not None and (same is None or c[1] != same) for c in ch[a:b]):
            bad(n, t, "is written where another tensor already is")
        end = min(len(ch), a + -(-T[t]["c"] // group) * group)
        for k in range(b, end):
            if ch[k] is not None:
                bad(n, t, f"runs over channels of {T[ch[k][0]]['name']}")
        ch[a:b] = [(t, same)] * (b - a)

    for n in N:
        ins, outs = [t for t in n["in"] if npu(t)], [t for t in n["out"] if npu(t)]
        for t in ins:
            read(n, t)
        op = n["op"]
        if op == "NpuConv":
            x, y = n["in"][0], n["out"][0]
            fmt = F16 if n.get("fp16") else I8
            for t in ins + outs:
                if T[t]["fmt"] != fmt:
                    bad(n, t, f"is {T[t]['fmt']}, the convolution {fmt}")
            if npu(x) and (n["in_c"], n["in_h"], n["in_w"]) != (T[x]["c"], T[x]["h"], T[x]["w"]):
                bad(n, x, "has another shape than the convolution reads")
            if fmt == F16 and not n.get("bf16"):
                # (a constant past fp16's end; infinite ones the model has itself are cut off before)
                if n["weights"] and not np.isfinite(np.frombuffer(n["weights"], "<f2")).all():
                    bad(n, x, "is multiplied by weights past fp16's range")
            if fmt == F16 and n.get("act", 0) not in REAL and n["out_q"][0] == 1.0:
                bad(n, y, "comes from a table and has no step")
            if n["out_c"] != T[y]["c"]:
                bad(n, y, "has other channels than the convolution writes")
            if n["add"] and [T[ins[-1]][k] for k in "chw"] != [T[y][k] for k in "chw"]:
                bad(n, ins[-1], "has another shape than the output it is added to")
            if fmt == F16 and n["add"]:
                if T[ins[-1]]["q"][0] != 1.0 and not n.get("add_mul") or T[y]["q"][0] != 1.0:
                    bad(n, ins[-1], "is not in real values, as the addition takes it")
            # (the emission's converter between two units says 1: its weights are the ratio)
            if fmt == F16 and n["out_q"][0] != 1.0 and T[y]["q"][0] != n["out_q"][0]:
                bad(n, y, "has another unit than the convolution writes")
        elif op in ("NpuPool", "NpuUpsample", "NpuAdd"):
            y = outs[0]
            for t in ins:
                if T[t]["fmt"] != T[y]["fmt"]:
                    bad(n, t, f"is {T[t]['fmt']}, the output {T[y]['fmt']}")
                if T[t]["c"] != T[y]["c"] or op == "NpuAdd" and (T[t]["h"], T[t]["w"]) != (T[y]["h"], T[y]["w"]):
                    bad(n, t, "has another shape than the output")
            u = [float(T[t]["q"][0]) for t in ins]
            if T[y]["fmt"] == F16:
                want = u[0] * u[1] if n.get("mul") else u[0]
                if (not n.get("mul") and len(set(u)) > 1) or abs(T[y]["q"][0] / want - 1) > 1e-6:
                    bad(n, y, "has another unit than its inputs give")
            elif op != "NpuAdd" and [float(v) for v in T[ins[0]]["q"]] != [float(v) for v in T[y]["q"]]:
                bad(n, y, "has another quantization than its input")
        for t in outs:
            # (what each writes: a convolution whole groups of its kernels, a depthwise one twice as many
            # channels, the others whole groups of channels)
            group = 8 if T[t]["fmt"] == F16 else 16
            write(n, t, group * (4 if n.get("depthwise") else 2) if op == "NpuConv" else group)


def limits(model):
    """What the NPU has no registers or no room for, as the runtime judges it when it loads the file: one line for each
    such convolution."""
    out = []
    for n in model["nodes"]:
        if n["op"] != "NpuConv":
            continue
        T, h, w, dil = model["tensors"], n["kh"], n["kw"], n.get("dil", [1, 1])
        why = [m for c, m in (
            (not (1 <= h <= 16 and 1 <= w <= 16), f"a kernel of {h} x {w}, at most 16 x 16"),
            (not (1 <= n["sh"] <= 7 and 1 <= n["sw"] <= 7), f"strides of {n['sh']} and {n['sw']}, at most 7"),
            (not all(1 <= d <= 31 for d in dil), f"dilations of {dil[0]} and {dil[1]}, at most 31"),
            (n["depthwise"] and n["in_c"] > 8191, f"a depthwise convolution of {n['in_c']} channels, at most 8191"),
            (h <= 16 and w <= 16 and not n.get("deconv") and "pixels" not in n and not n.get("packed_input") and
             not fits_cbuf(n["in_c"], n["in_w"], h, w, n["sh"], n["out_c"], bool(n.get("fp16")), bool(n["depthwise"]),
                           H=n["in_h"], ekh=(h - 1) * dil[0] + 1, ekw=(w - 1) * dil[1] + 1),
             f"{n['in_c']} channels {n['in_w']} wide under a kernel of {h} x {w} do not fit the convolution buffer")) if c]
        if why:
            out.append(f"{T[n['out'][0]]['name']}: " + "; ".join(why))
    return out
