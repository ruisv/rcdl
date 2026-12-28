# SPDX-License-Identifier: Apache-2.0
"""Hugging Face checkpoint -> rcdl language-model directory.

    python -m rcdl.llm.convert SRC_DIR DST_DIR [--precision fp16|w8] [--no-rotate] [--source NAME]

SRC_DIR holds the checkpoint as published (config.json, *.safetensors,
tokenizer.json, tokenizer_config.json). DST_DIR gets:

    model.json           architecture, sizes, precision, the files and their SHA-256
    weights.safetensors  the weights in the engine's layout (below)
    tokenizer.json, tokenizer_config.json   as published

and, from one of Liquid AI's checkpoints, its chat template, LICENSE (d1: its
calibration.json) and a NOTICE.md of what the conversion changed.

The engine's layout: every linear layer [out][in] row-major, the projections
that read the same input merged into one (a Gated DeltaNet layer's q|k|v, z, a
and b; an attention layer's queries, gates, keys and values; an MLP's gate and
up), so that one NPU pass reads them all. Norm weights are stored as the
factor they multiply by (Qwen3.5's 1 + w, or w for the gated norm). Only
numpy is needed: the checkpoint is read with a small safetensors reader.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import textwrap
import time

import numpy as np

FORMAT_VERSION = 1
FORMAT_VERSION_NEW_LAYERS = 2  # model.json with "loops" or "mlp_act": engines that read 1 only would ignore them


def format_version(config):
    """The model.json version a config needs: engines of RCDL 0.13 and before refuse a 2 instead of
    leaving out what they do not know (and folders without these keys stay readable by them)."""
    return FORMAT_VERSION_NEW_LAYERS if "loops" in config or "mlp_act" in config else FORMAT_VERSION


# --------------------------------------------------------------------------- safetensors

class SafeTensors:
    """Read-only, memory-mapped safetensors files (one or a sharded set)."""

    def __init__(self, paths):
        self.index = {}
        for p in paths:
            with open(p, "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                head = json.loads(f.read(n))
            mm = np.memmap(p, dtype=np.uint8, mode="r")
            for k, v in head.items():
                if k != "__metadata__":
                    self.index[k] = (mm, 8 + n, v)

    def __contains__(self, k):
        return k in self.index

    def get(self, k) -> np.ndarray:
        """The tensor as float32."""
        mm, base, meta = self.index[k]
        a, b = meta["data_offsets"]
        raw = mm[base + a: base + b]
        dt = meta["dtype"]
        if dt == "BF16":
            x = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        elif dt == "F16":
            x = raw.view(np.float16).astype(np.float32)
        elif dt == "F32":
            x = raw.view(np.float32).copy()
        else:
            raise ValueError(f"{k}: dtype {dt} not handled")
        return x.reshape(meta["shape"])


def write_safetensors(path, tensors, metadata=None):
    """tensors: list of (name, ndarray) in file order (the engine's load order)."""
    head, off = {}, 0
    for name, a in tensors:
        dt = {np.dtype(np.float16): "F16", np.dtype(np.float32): "F32", np.dtype(np.int8): "I8"}[a.dtype]
        head[name] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + a.nbytes]}
        off += a.nbytes
        off += (-off) % 64  # every tensor 64-byte aligned in the file
    if metadata:
        head["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hj = json.dumps(head, separators=(",", ":")).encode()
    hj += b" " * ((-(8 + len(hj))) % 64)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hj)))
        f.write(hj)
        pos = 0
        for name, a in tensors:
            start = head[name]["data_offsets"][0]
            if start > pos:
                f.write(b"\0" * (start - pos))
            f.write(np.ascontiguousarray(a).tobytes())
            pos = start + a.nbytes


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def hf_revision(src_dir):
    """The commit a checkpoint was downloaded at (`hf download --local-dir` notes it in
    .cache/huggingface/download/config.json.metadata), or None."""
    try:
        with open(os.path.join(src_dir, ".cache", "huggingface", "download", "config.json.metadata")) as f:
            line = f.readline().strip()
    except OSError:
        return None
    return line if len(line) == 40 and all(c in "0123456789abcdef" for c in line) else None


def liquid_notice(m, kind=None):
    """NOTICE.md for a model made from one of Liquid AI's checkpoints (model.json's dict m). Their
    LFM Open License v1.0 asks that changed files carry a notice that they were changed
    (section 4 (b)): this one says which files RCDL changed, and how. `kind` is "d1", "LFM3-VL"
    or "LFM3"; when omitted it is inferred from the manifest (an attached LFM3 vision tower makes
    it LFM3-VL). The tokenizer alone cannot tell LFM3 from LFM3-VL: LFM3-1.7B carries <|image|> too."""
    src = m.get("source", {})
    if kind is None:
        kind = "d1" if "d1" in m else "LFM3-VL" if (m.get("vision") or {}).get("kind") == "lfm3" else "LFM3"
    name = src.get("name") or ("a d1 checkpoint" if kind == "d1" else f"an {kind} checkpoint")
    rev = f" (revision {src['revision']})" if src.get("revision") else ""
    q = m.get("config", {}).get("quant", {})
    how = {"fp16": "in float16",
           "w8": "in int8 with a scale per output channel" + (", after Hadamard rotations of the residual stream "
                                                              "and of some layers' inputs" if q.get("rotation") else ""),
           "w4": "in int4 and int8 with scales per group and per output channel"}.get(m.get("precision"), "")
    how = " " + how if how else ""
    paras = [f"This directory holds a conversion of {name}{rev}, a model by Liquid AI, made by RCDL "
             "(https://github.com/ruisv/rcdl). It is a Derivative Work of Liquid AI's model and stays under the "
             "LFM Open License v1.0 in `LICENSE`. Liquid AI did not make or review this conversion.", "Changed:"]
    items = [f"`weights.safetensors`: the language model's weights{how}, in the layout of RCDL's engine (the "
             "projections that read the same input merged, norm weights stored as the factors they multiply by).",
             "`model.json`: written by RCDL: the architecture, sizes, quantization, chat format and each file's "
             "SHA-256."]
    v = m.get("vision") or {}
    if v.get("kind") == "lfm3":
        p = v["pieces"]
        items.append(f"`{p[0]}` to `{p[-1]}` and `{v['tables']}`: the model's vision tower and projector, compiled "
                     f"for the NPU in float16 by RCDL's compiler, in {len(p)} pieces; the 3 x 3 convolutions between "
                     f"the pieces run on the CPU, their weights in `{v['tables']}`.")
    same = [f for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "calibration.json", "LICENSE")
            if f in m.get("files", {})]
    tail = "Copied unchanged from the checkpoint: " + ", ".join(f"`{f}`" for f in same) + "."
    wrap = lambda t, **kw: textwrap.fill(t, 100, break_long_words=False, break_on_hyphens=False, **kw)  # noqa: E731
    return "\n\n".join(["# What RCDL changed"] + [wrap(t) for t in paras] +
                       ["\n".join(wrap(t, initial_indent="- ", subsequent_indent="  ") for t in items),
                        wrap(tail)]) + "\n"


def change_notice(m):
    """NOTICE.md for the other model families whose license asks that changes be stated (Apache-2.0
    section 4 (b), CC BY-NC 4.0 section 3 (a)(1)(B)): what was converted, from where, and which files
    are the publisher's own. m is model.json's dict."""
    src = m.get("source", {})
    name = src.get("name") or "a published checkpoint"
    rev = f" (revision {src['revision']})" if src.get("revision") else ""
    rotated = m.get("config", {}).get("quant", {}).get("rotation")
    how = {"fp16": "in float16",
           "w8": "in int8 with a scale per output channel" +
                 (", after Hadamard rotations of the residual stream and of some layers' inputs" if rotated else "")}
    how = how.get(m.get("precision"), "in int4 and int8")
    v = m.get("vision") or {}
    made = [f for f in (v.get("file"), v.get("tables")) if f]  # (an encoder attached later: made here, not copied)
    same = [f for f in m.get("files", {}) if f not in ("weights.safetensors", "LICENSE", *made)]
    encoder = (f" `{made[0]}` is the model's vision encoder, compiled for the NPU in float16 by RCDL's compiler, and "
               f"`{made[1]}` holds the tables it needs, computed from the model's weights." if len(made) == 2 else "")
    paras = [f"This directory holds a conversion of {name}{rev}, made by RCDL (https://github.com/ruisv/rcdl). It "
             "stays under the original model's license, in `LICENSE`. The model's publisher did not make or review "
             "this conversion.",
             "Changed: `weights.safetensors` holds the model's weights " + how + ", in the layout of RCDL's engine; "
             "`model.json` was written by RCDL." + encoder,
             "Copied unchanged from the checkpoint: " + ", ".join(f"`{f}`" for f in same) + "."]
    return "# What RCDL changed\n\n" + "\n\n".join(
        textwrap.fill(t, 100, break_long_words=False, break_on_hyphens=False) for t in paras) + "\n"


# --------------------------------------------------------------------------- rotations

def fwht(x, axis=-1):
    """The unnormalised Walsh-Hadamard transform along `axis` (Sylvester order, length a power of 2),
    float64: x H with H = [[H, H], [H, -H]]. The engine's online transform is the same butterfly."""
    x = np.moveaxis(np.asarray(x, dtype=np.float64), axis, -1)
    shape = x.shape
    n = shape[-1]
    if n & (n - 1):
        raise ValueError(f"fwht: {n} is not a power of 2")
    x = x.reshape(-1, n).copy()
    h = 1
    while h < n:
        y = x.reshape(x.shape[0], n // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        y[:, :, 0, :] += y[:, :, 1, :]
        y[:, :, 1, :] = a - y[:, :, 1, :]
        h *= 2
    return np.moveaxis(x.reshape(shape), -1, axis)


def kron_rotate(X, axis, O, s):
    """X -> X kron(O, diag(s) H_b / sqrt(b)) along `axis` (length m * b for an m x m O): each block
    of b through the signs and the transform, then the blocks mixed by O, (X R)_j = sum_i O[i, j] V_i."""
    X = np.moveaxis(np.asarray(X, dtype=np.float64), axis, -1)
    m, b = O.shape[0], s.size
    shape = X.shape
    V = fwht(X.reshape(-1, m, b) * s, -1) / np.sqrt(b)
    return np.moveaxis(np.einsum("nib,ij->njb", V, O).reshape(shape), -1, axis)


class Rotation:
    """An orthogonal change of basis of the residual stream, Q = diag(s0) H_n / sqrt(n) (a width n
    that is not a power of 2, r x b: Q = kron(O_r, diag(s0) H_b / sqrt(b)), O_r random orthogonal), and the
    online ones on three linear layers' inputs (x -> x R, W -> W R; exact in real arithmetic):
    the Gated DeltaNet's output projection and attention's o_proj, R = diag(s) H_2048 / sqrt(2048),
    and the MLP's down projection, R = kron(O_m, diag(s) H_b / sqrt(b)) for an intermediate size
    m * b (3584 = 7 x 512) with O_m a random orthogonal matrix. The signs and O_m go to the
    weights file; the engine applies the online transforms with the same butterfly."""

    def __init__(self, hidden, value_dim, attn_dim, intermediate, seed=0):
        rng = np.random.default_rng(seed)
        sign = lambda n: rng.integers(0, 2, n).astype(np.float64) * 2 - 1  # noqa: E731
        b0 = hidden & -hidden
        self.r0 = hidden // b0
        self.s0 = sign(hidden if self.r0 == 1 else b0)
        self.s_out = sign(value_dim)
        self.s_o = sign(attn_dim)
        b = intermediate & -intermediate  # the largest power of 2 dividing it
        self.block = b
        self.m = intermediate // b
        self.s_down = sign(b)
        self.o_down, _ = np.linalg.qr(rng.standard_normal((self.m, self.m)))
        self.o0 = np.linalg.qr(rng.standard_normal((self.r0, self.r0)))[0] if self.r0 > 1 else None

    def residual(self, X, axis):
        """X -> X Q along axis."""
        if self.r0 == 1:
            return fwht(X * np.expand_dims(self.s0, 1 - axis), axis) / np.sqrt(self.s0.size)
        return kron_rotate(X, axis, self.o0, self.s0)

    def reader(self, W, g):
        """y = x' W'^T with x' = x Q: W' = W diag(g) Q (the norm's factor g folded in)."""
        return self.residual(W * g[None, :], 1)

    def writer(self, W):
        """The layer's output added to the rotated stream: W' = Q^T W."""
        return self.residual(W, 0)

    @staticmethod
    def online(W, s):
        n = W.shape[1]
        b = n & -n  # the largest power of 2 dividing n (the whole width for a power of 2)
        if b == n:
            return fwht(W * s[None, :], 1) / np.sqrt(n)
        # block-diagonal Hadamard: each `b`-wide chunk transformed on its own (engine: rotate())
        m = n // b
        V = (W * s[None, :]).reshape(W.shape[0], m, b)
        V = fwht(V, axis=-1)
        return (V / np.sqrt(b)).reshape(W.shape)

    def online_down(self, W):
        b, m = self.block, self.m
        V = [self.online(W[:, i * b:(i + 1) * b], self.s_down) for i in range(m)]
        return np.concatenate([sum(self.o_down[i, j] * V[i] for i in range(m)) for j in range(m)], axis=1)

    def tensors(self):
        return [("rot.s0", self.s0), ("rot.s_out", self.s_out), ("rot.s_o", self.s_o), ("rot.s_down", self.s_down),
                ("rot.o_down", self.o_down)] + ([("rot.o0", self.o0)] if self.r0 > 1 else [])


# --------------------------------------------------------------------------- Qwen3.5

def to_f16(name, x, stats):
    """float32 -> float16, refusing values fp16 cannot hold and counting the ones it rounds to 0."""
    m = float(np.abs(x).max()) if x.size else 0.0
    if m > 65504:
        raise ValueError(f"{name}: |w| up to {m}, past float16's range")
    h = x.astype(np.float16)
    stats["zeroed"] += int(np.count_nonzero((h == 0) & (x != 0)))
    stats["subnormal"] += int(np.count_nonzero((np.abs(h) < 6.104e-5) & (h != 0)))
    return h


def to_w8(W):
    """Symmetric int8 per output channel (row): scale = max|w| / 127, round half to even."""
    W = np.asarray(W, dtype=np.float64)
    s = np.abs(W).max(axis=1) / 127.0
    s[s == 0] = 1.0
    q = np.clip(np.rint(W / s[:, None]), -127, 127).astype(np.int8)
    return q, s.astype(np.float32)


def qwen35(src: SafeTensors, cfg: dict, precision: str, rotate: bool = True, seed: int = 0, w4: str = ""):
    t = cfg["text_config"]
    # Qwen3.5 (hybrid: Gated DeltaNet and gated attention, norms scaled by 1 + w) or a dense model
    # (attention only, no output gate, norms scaled by w): Qwen3, or PaddleOCR-VL's ERNIE-4.5
    # decoder (no query / key norms, a vocabulary head of its own, contiguous multimodal RoPE
    # sections); the same engine runs them all.
    hybrid = "layer_types" in t and "linear_num_value_heads" in t
    pre = "model.language_model." if any(k.startswith("model.language_model.") for k in src.index) else "model."
    H, L, I = t["hidden_size"], t["num_hidden_layers"], t["intermediate_size"]
    loops = len(t["loop_loss_weights"]) + 1 if t.get("loop_loss_weights") else int(t.get("num_loops", 1))
    if loops < 1 or loops > 4:
        raise ValueError(f"num_loops {loops}: 1 to 4 passes over the layers so far")
    if loops > 1 and t.get("skip_loop_final_norm", False):
        raise ValueError("skip_loop_final_norm: not handled yet")
    types = t["layer_types"] if "layer_types" in t else ["full_attention"] * L
    if len(types) != L:
        raise ValueError(f"layer_types has {len(types)} entries for {L} layers")
    nh, kvh = t["num_attention_heads"], t["num_key_value_heads"]
    hd = t.get("head_dim") or H // nh
    gh, gd = (t["linear_num_value_heads"], t["linear_value_head_dim"]) if hybrid else (0, 0)
    gated = bool(t.get("attn_output_gate", True)) if hybrid else False
    off = 1.0 if hybrid else 0.0  # the norms' factor is off + w
    qk_norm = f"{pre}layers.{[i for i, x in enumerate(types) if x != 'linear_attention'][0]}.self_attn.q_norm.weight" \
        in src.index
    tied = bool(t.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True)))
    stats = {"zeroed": 0, "subnormal": 0, "max_w8_scale": 0.0}
    out = []
    if precision == "w4" and (not rotate or seed != 0 or not w4):
        raise ValueError("w4 weights come from a GPTQ export, rotated with the default seed (w4_export)")
    if precision == "w4" and any(k <= 0 or k % 32 for k in (H, I, nh * hd, gh * gd if hybrid else H)):
        raise ValueError("w4: linear input widths must be positive multiples of 32")
    w4src = SafeTensors([w4]) if precision == "w4" else None
    w8 = precision in ("w8", "w4")  # (w4: its embedding, head, GDN a/b gates and MTP layer are w8)
    rot = Rotation(H, gh * gd, nh * hd, I, seed) if (w8 and rotate) else None
    fold = rot is not None  # the norms' factors go into the weights only for the rotation
    ones = lambda n: np.ones(n, dtype=np.float32)  # noqa: E731

    def f32(name, x):
        out.append((name, np.ascontiguousarray(x, dtype=np.float32)))

    def quantized(name, keys, reorder=None):
        """w4: rows already rotated and quantized (GPTQ, with the same rotation), merged."""
        qs, ss = [], []
        for k in keys:
            mm, base, meta = w4src.index[k]
            a, b = meta["data_offsets"]
            if meta["dtype"] != "I8" or len(meta["shape"]) != 2:
                raise ValueError(f"{k}: w4 expects a two-dimensional int8 tensor")
            weights = np.frombuffer(mm[base + a: base + b], dtype=np.int8).reshape(meta["shape"])
            scales = w4src.get(k + ".scale")
            if scales.shape != (weights.shape[0],) or not np.isfinite(scales).all() or np.any(scales <= 0):
                raise ValueError(f"{k}: expected a positive finite scale per row")
            if not name.endswith("_ab") and (weights.min() < -8 or weights.max() > 7):
                raise ValueError(f"{k}: weight outside the signed int4 range")
            qs.append(weights)
            ss.append(scales)
        q, sc = np.concatenate(qs), np.concatenate(ss).astype(np.float32)
        if reorder is not None:
            q, sc = q[reorder], sc[reorder]
        out.append((name, np.ascontiguousarray(q)))
        out.append((name + ".scale", sc))

    def from_w4(name, expected_shape):
        """The w4 export's rows for an engine linear layer (False: not one of the body's)."""
        if not w4src or not name.startswith("l"):
            return False
        i, kind = name[1:].split(".")
        if kind == "in_proj":  # q|k|v|z in int4; the a and b gates int8, a layer of their own
            quantized(name, [f"L{i}.in_proj_qkv", f"L{i}.in_proj_z"])
            quantized(name + "_ab", [f"L{i}.in_proj_a", f"L{i}.in_proj_b"])
        elif kind == "qkv":
            if gated:  # q_proj's rows per head [query | gate] -> all queries | all gates
                per = np.arange(nh * 2 * hd).reshape(nh, 2, hd)
                order = np.concatenate([per[:, 0].ravel(), per[:, 1].ravel(), nh * 2 * hd + np.arange(2 * kvh * hd)])
                quantized(name, [f"L{i}.q_proj", f"L{i}.k_proj", f"L{i}.v_proj"], order)
            else:
                quantized(name, [f"L{i}.q_proj", f"L{i}.k_proj", f"L{i}.v_proj"])
        elif kind == "gate_up":
            quantized(name, [f"L{i}.gate_proj", f"L{i}.up_proj"])
        else:
            quantized(name, [f"L{i}." + {"out_proj": "out_proj", "o_proj": "o_proj", "down": "down_proj"}[kind]])
        if kind != "in_proj" and out[-2][1].shape != expected_shape:
            raise ValueError(f"{name}: w4 shape {out[-2][1].shape} does not match {expected_shape}")
        return True

    def lin(name, x):
        if from_w4(name, x.shape):
            return
        if w8:
            q, sc = to_w8(x)
            out.append((name, q))
            out.append((name + ".scale", sc))
            stats["max_w8_scale"] = max(stats["max_w8_scale"], float(sc.max()))
        else:
            out.append((name, to_f16(name, x, stats)))

    def reader(W, g):  # a linear layer reading the (normed) residual stream
        return rot.reader(W, g) if rot else W * g[None, :]

    def writer(W):  # one adding to it
        return rot.writer(W) if rot else W

    embed_key = pre + "embed_tokens.weight"
    if embed_key not in src.index and pre + "embedding.weight" in src.index:
        embed_key = pre + "embedding.weight"  # (Spark)
    E = src.get(embed_key)
    if w8:  # (in blocks of rows: the table is 254 M values)
        qs, ss = [], []
        for r0 in range(0, E.shape[0], 16384):
            blk = E[r0:r0 + 16384].astype(np.float64)
            q, sc = to_w8(rot.reader(blk, np.ones(H)) if rot else blk)
            qs.append(q)
            ss.append(sc)
        out.append(("embed", np.concatenate(qs)))
        out.append(("embed.scale", np.concatenate(ss)))
    else:
        lin("embed", E)
    del E
    if not tied:  # a head of its own: its rows rotated as the embedding's (the final norm stays apart)
        Wh = src.get("lm_head.weight")
        if w8:
            qs, ss = [], []
            for r0 in range(0, Wh.shape[0], 16384):
                blk = Wh[r0:r0 + 16384].astype(np.float64)
                q, sc = to_w8(rot.reader(blk, np.ones(H)) if rot else blk)
                qs.append(q)
                ss.append(sc)
            out.append(("head", np.concatenate(qs)))
            out.append(("head.scale", np.concatenate(ss)))
        else:
            lin("head", Wh)
        del Wh
    head_gate_model = False
    for i in range(L):
        p = f"{pre}layers.{i}."
        g1 = off + src.get(p + "input_layernorm.weight").astype(np.float64)
        g2 = off + src.get(p + "post_attention_layernorm.weight").astype(np.float64)
        # The rotation folds the norms' factors into the linear layers after them (it needs norms
        # without a factor); otherwise they stay apart, as the checkpoint has them.
        f32(f"l{i}.in_norm", ones(H) if fold else g1)
        if types[i] == "linear_attention":
            a = p + "linear_attn."
            W = np.concatenate([src.get(a + "in_proj_qkv.weight"), src.get(a + "in_proj_z.weight"),
                                src.get(a + "in_proj_a.weight"), src.get(a + "in_proj_b.weight")]).astype(np.float64)
            lin(f"l{i}.in_proj", reader(W, g1) if fold else W)
            f32(f"l{i}.conv", src.get(a + "conv1d.weight")[:, 0, :])  # [6144][4]
            # (in float64: numpy's float32 exp rounds differently on different CPUs)
            f32(f"l{i}.neg_a", -np.exp(src.get(a + "A_log").astype(np.float64)))
            f32(f"l{i}.dt_bias", src.get(a + "dt_bias"))
            gn = src.get(a + "norm.weight").astype(np.float64)
            f32(f"l{i}.gnorm", ones(gd) if fold else gn)
            W = src.get(a + "out_proj.weight").astype(np.float64)
            if fold:
                W = writer(rot.online(W * np.tile(gn, gh)[None, :], rot.s_out))
            lin(f"l{i}.out_proj", W)
        else:
            a = p + "self_attn."
            if a + "q_k_v_proj.weight" in src.index:  # Spark: fused q | k | v and a per-head scalar gate
                if gated:
                    raise ValueError("fused q_k_v_proj with a per-channel output gate: not handled")
                if t.get("gate_attn_act_mode", "sigmoid") != "sigmoid":
                    raise ValueError(f"gate_attn_act_mode {t.get('gate_attn_act_mode')!r}: only sigmoid is handled")
                qkv = src.get(a + "q_k_v_proj.weight")
                qkv_rows = (nh + 2 * kvh) * hd
                if qkv.shape != (qkv_rows, H):
                    raise ValueError(f"layer {i}: fused q_k_v_proj shape {qkv.shape}, expected ({qkv_rows}, {H})")
                if a + "g_proj.weight" in src.index:
                    gate = src.get(a + "g_proj.weight")
                    gate_rows = (nh + 31) // 32 * 32
                    if gate.shape != (nh, H):
                        raise ValueError(f"layer {i}: head gate shape {gate.shape}, expected ({nh}, {H})")
                    W = np.concatenate([qkv, gate, np.zeros((gate_rows - nh, H), dtype=qkv.dtype)])
                    head_gate_model = True
                else:
                    W = qkv
                W = W.astype(np.float64)
            else:
                if gated:
                    q = src.get(a + "q_proj.weight").reshape(nh, 2, hd, H)  # per head [query | gate]
                    qs = [q[:, 0].reshape(nh * hd, H), q[:, 1].reshape(nh * hd, H)]
                else:
                    qs = [src.get(a + "q_proj.weight")]
                if any(a + x + "_proj.bias" in src.index for x in "qkv"):
                    raise ValueError("attention with biases (Qwen2.5): not handled yet")
                W = np.concatenate(qs + [src.get(a + "k_proj.weight"), src.get(a + "v_proj.weight")]).astype(np.float64)
            lin(f"l{i}.qkv", reader(W, g1) if fold else W)
            if qk_norm:
                f32(f"l{i}.q_norm", off + src.get(a + "q_norm.weight"))
                f32(f"l{i}.k_norm", off + src.get(a + "k_norm.weight"))
            elif a + "q_norm.weight" in src.index:
                raise ValueError(f"layer {i}: query / key norms where the first attention layer has none")
            W = src.get(a + ("out_proj.weight" if a + "out_proj.weight" in src.index else "o_proj.weight"))
            W = W.astype(np.float64)
            if fold:
                W = writer(rot.online(W, rot.s_o))
            lin(f"l{i}.o_proj", W)
        f32(f"l{i}.post_norm", ones(H) if fold else g2)
        m = p + "mlp."
        W = np.concatenate([src.get(m + "gate_proj.weight"), src.get(m + "up_proj.weight")]).astype(np.float64)
        lin(f"l{i}.gate_up", reader(W, g2) if fold else W)
        W = src.get(m + "down_proj.weight").astype(np.float64)
        if fold:
            W = writer(rot.online_down(W))
        lin(f"l{i}.down", W)
        print(f"\r  layer {i + 1}/{L}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    # The final norm: its factor stays separate (the head is the embedding table, tied); rotated,
    # the engine applies it as x -> x Q^T diag(g) Q (two transforms around the factor).
    f32("final_norm", off + src.get(pre + "norm.weight"))
    # The multi-token-prediction layer (a draft for speculative decoding): its input is the token
    # after a position and the main model's hidden state there after the final norm, each normed
    # and concatenated, through fc into a residual stream of its own; then one gated attention
    # layer, its own final norm and the shared head. Folded and rotated like the main model.
    mtp = "mtp.fc.weight" in src
    if mtp:
        g_e = 1.0 + src.get("mtp.pre_fc_norm_embedding.weight").astype(np.float64)
        g_h = 1.0 + src.get("mtp.pre_fc_norm_hidden.weight").astype(np.float64)
        W = src.get("mtp.fc.weight").astype(np.float64)  # [H][2H]: embedding | hidden
        f32("mtp.norm_e", ones(H) if fold else g_e)
        f32("mtp.norm_h", ones(H) if fold else g_h)
        if fold:
            W = writer(np.concatenate([reader(W[:, :H], g_e), reader(W[:, H:], g_h)], axis=1))
        lin("mtp.fc", W)
        p = "mtp.layers.0."
        g1 = 1.0 + src.get(p + "input_layernorm.weight").astype(np.float64)
        g2 = 1.0 + src.get(p + "post_attention_layernorm.weight").astype(np.float64)
        f32("mtp.in_norm", ones(H) if fold else g1)
        a = p + "self_attn."
        q = src.get(a + "q_proj.weight").reshape(nh, 2, hd, H)
        W = np.concatenate([q[:, 0].reshape(nh * hd, H), q[:, 1].reshape(nh * hd, H),
                            src.get(a + "k_proj.weight"), src.get(a + "v_proj.weight")]).astype(np.float64)
        lin("mtp.qkv", reader(W, g1) if fold else W)
        f32("mtp.q_norm", 1.0 + src.get(a + "q_norm.weight"))
        f32("mtp.k_norm", 1.0 + src.get(a + "k_norm.weight"))
        W = src.get(a + "o_proj.weight").astype(np.float64)
        lin("mtp.o_proj", writer(rot.online(W, rot.s_o)) if fold else W)
        f32("mtp.post_norm", ones(H) if fold else g2)
        m = p + "mlp."
        W = np.concatenate([src.get(m + "gate_proj.weight"), src.get(m + "up_proj.weight")]).astype(np.float64)
        lin("mtp.gate_up", reader(W, g2) if fold else W)
        W = src.get(m + "down_proj.weight").astype(np.float64)
        lin("mtp.down", writer(rot.online_down(W)) if fold else W)
        f32("mtp.final_norm", 1.0 + src.get("mtp.norm.weight"))
    if rot:
        for name, v in rot.tensors():
            if v.size:  # (a dense model has no Gated DeltaNet output projection)
                f32(name, v)

    rope = t.get("rope_parameters") or t.get("rope_scaling") or {}
    if rope.get("rope_type", "default") not in ("default", "mrope") and rope.get("type") not in (None, "default", "mrope"):
        raise ValueError(f"RoPE scaling {rope!r}: not handled yet")
    rope_by_kind = {}
    if isinstance(rope.get("full_attention"), dict) or isinstance(rope.get("sliding_attention"), dict):
        # per layer type (Spark): full_attention / sliding_attention tables
        for kind, key in (("full_attention", "attention"), ("sliding_attention", "sliding_attention")):
            r = rope.get(kind)
            if not isinstance(r, dict):
                continue
            if r.get("rope_type", "default") != "default":
                raise ValueError(f"RoPE scaling {kind}: {r!r} is not handled")
            rd = int(hd * float(r.get("partial_rotary_factor", 1.0)))
            rope_by_kind[key] = {"theta": float(r.get("rope_theta", t.get("rope_theta", 1e7))),
                                 "rotary_dim": rd, "freqs": rd // 2}
    theta = float(rope.get("rope_theta", t.get("rope_theta", 1e7)))
    engine_types = []
    for x in types:
        if x == "linear_attention":
            engine_types.append("gdn")
        elif x == "sliding_attention":
            engine_types.append("sliding_attention")
        elif x in ("full_attention", "attention"):
            engine_types.append("attention")
        else:
            raise ValueError(f"layer type {x!r}: not handled")
    config = {
        "hidden": H,
        "intermediate": I,
        "vocab": t["vocab_size"],
        "layers": L,
        "layer_types": engine_types,
        "rms_eps": t["rms_norm_eps"],
        "tie_embeddings": tied,
        "attention": {"heads": nh, "kv_heads": kvh, "head_dim": hd, "output_gate": gated,
                      "rope_theta": theta,
                      "rotary_dim": int(hd * rope.get("partial_rotary_factor",
                                                      t.get("partial_rotary_factor", 0.25 if hybrid else 1.0)))},
        "max_position_embeddings": t["max_position_embeddings"],
    }
    if head_gate_model:
        config["attention"]["head_gate"] = True
    if rope_by_kind:
        config["attention"]["rope"] = rope_by_kind
    if any(x == "sliding_attention" for x in types):
        sw = int(t.get("sliding_window") or 0)
        if sw < 1:
            raise ValueError("sliding_attention layers without sliding_window")
        config["attention"]["sliding_window"] = sw
    act = t.get("hidden_act")
    if act == "gelu":
        config["mlp_act"] = "gelu"
    elif act not in (None, "silu"):
        raise ValueError(f"hidden_act {act!r}: not handled yet")
    if not qk_norm:  # (written only when off: the other models' manifests stay as they were)
        config["attention"]["qk_norm"] = False
    if rope.get("mrope_section"):  # (text turns by one position; an image's rows by three)
        if not hybrid and not t.get("use_3d_rope", True):
            raise ValueError("multimodal RoPE sections without use_3d_rope")
        config["attention"]["mrope_section"] = list(rope["mrope_section"])
        config["attention"]["mrope_interleaved"] = bool(rope.get("mrope_interleaved", False))
    if hybrid:
        config["gdn"] = {"k_heads": t["linear_num_key_heads"], "v_heads": gh, "k_dim": t["linear_key_head_dim"],
                         "v_dim": gd, "conv_kernel": t["linear_conv_kernel_dim"]}
    if loops > 1:
        config["loops"] = loops
    if mtp:
        config["mtp"] = {"layers": 1, "hidden_input": "after the final norm", "layer_type": "attention"}
    if w8:
        w4_desc = ("int4 symmetric per output channel (GPTQ); embedding, head, GDN a/b and MTP int8"
                   if hybrid else "int4 symmetric per output channel (GPTQ); embedding and head int8")
        config["quant"] = {"weights": "int8 symmetric per output channel" if not w4src else w4_desc,
                           "activations": "int8 symmetric per token",
                           "rotation": bool(rot), "seed": seed,
                           "online": (["gdn.out_proj"] if hybrid else []) + ["attention.o_proj", "mlp.down"]
                           if rot else [],
                           "down_blocks": [rot.m, rot.block] if rot else None,
                           "residual_blocks": [rot.r0, rot.s0.size] if rot else None,
                           "norms_folded": fold}
    if not tied and (hybrid or mtp):
        raise ValueError("a vocabulary head of its own: dense models without a draft layer only")
    if hybrid and (gh % config["gdn"]["k_heads"] or config["gdn"]["k_dim"] != gd):
        raise ValueError("Gated DeltaNet: value heads a multiple of key heads, of the same size")
    return out, config, stats


# --------------------------------------------------------------------------- LFM3

def lfm3(src: SafeTensors, cfg: dict, precision: str, rotate: bool = True, seed: int = 0, quantize: bool = True,
         w4: str = ""):
    """LiquidAI's LFM3 text model: short gated convolution layers, global and sliding-window attention
    layers (grouped queries, query / key norms, a sigmoid output gate per head), a SwiGLU MLP, and a
    sandwich norm on both blocks (each block's output normed again before it joins the residual
    stream). Every norm multiplies by w. The engine's layout: a convolution layer's in_proj as
    published (its rows B | C | x), its taps [channel][tap]; an attention layer's q | k | v | per-head
    gate rows merged; the MLP's w1 | w3 (gate | up) merged.

    w8 with the rotations works as Qwen3.5's (the residual stream in the basis Q, the pre-norms'
    factors folded into the layers that read it, the inputs of the convolution's and attention's
    output projections and of the MLP's down projection turned online), except that the three
    layers writing to the stream keep their outputs in the original basis: the sandwich norm needs
    them there, and the engine turns its output into the stream's basis (one transform). The
    embedding table, rotated, is the head too. quantize=False keeps a w8 layout's linear layers as
    float64 (tests: the rotated layout is an exact change of basis).

    w4: the body's linear layers come from `w4`, an export of GPTQ int4 weights made in this
    rotation's basis (the default seed), merged as above; the per-head gates (int8 there) become a
    layer of their own beside qkv; the embedding / head is w8 as above."""
    t = cfg["text_config"]
    if precision not in ("fp16", "w8", "w4"):
        raise ValueError("LFM3: fp16, w8 or w4")
    if precision == "w4" and (not rotate or seed != 0 or not w4):
        raise ValueError("LFM3 w4: the weights of a GPTQ export, rotated with the default seed")
    pre = "model.language_model." if any(k.startswith("model.language_model.") for k in src.index) else "model."
    H, L = t["hidden_size"], t["num_hidden_layers"]
    types = t["layer_types"]
    if len(types) != L or set(types) - {"conv", "full_attention", "sliding_attention"}:
        raise ValueError(f"LFM3: layer types {sorted(set(types))!r}")
    nh, kvh = t["num_attention_heads"], t["num_key_value_heads"]
    hd = t.get("head_dim") or H // nh
    if t.get("conv_bias"):
        raise ValueError("LFM3: a convolution with a bias is not handled")
    if not t.get("use_sandwich_norm", True):
        raise ValueError("LFM3: only the sandwich-norm layout is handled")
    I = src.get(pre + "layers.0.feed_forward.w1.weight").shape[0]
    stats = {"zeroed": 0, "subnormal": 0, "max_w8_scale": 0.0}
    out = []
    w8 = precision in ("w8", "w4")
    w4src = SafeTensors([w4]) if precision == "w4" else None
    rot = Rotation(H, H, nh * hd, I, seed) if (w8 and rotate) else None
    if rot and rot.r0 != 1:
        raise ValueError("LFM3: the rotations need a hidden size that is a power of 2")

    def f32(name, x):
        out.append((name, np.ascontiguousarray(x, dtype=np.float32)))

    def quantized(name, keys, rows=0):
        """w4: the export's integer rows of `keys`, merged (and zero rows after them up to `rows`)."""
        qs, ss = [], []
        for k in keys:
            mm, base, meta = w4src.index[k]
            a, b = meta["data_offsets"]
            qs.append(np.frombuffer(mm[base + a: base + b], dtype=np.int8).reshape(meta["shape"]))
            ss.append(w4src.get(k + ".scale"))
        q, sc = np.concatenate(qs), np.concatenate(ss).astype(np.float32)
        if rows > q.shape[0]:
            q = np.concatenate([q, np.zeros((rows - q.shape[0], q.shape[1]), np.int8)])
            sc = np.concatenate([sc, np.ones(rows - sc.size, np.float32)])
        out.append((name, np.ascontiguousarray(q)))
        out.append((name + ".scale", sc))

    def lin(name, x):
        if not w8:
            out.append((name, to_f16(name, x, stats)))
        elif not quantize:
            out.append((name, np.asarray(x, dtype=np.float64)))
        else:
            q, sc = to_w8(x)
            out.append((name, q))
            out.append((name + ".scale", sc))
            live = q.any(axis=1)  # (the gate's zero padding rows have scale 1)
            if live.any():
                stats["max_w8_scale"] = max(stats["max_w8_scale"], float(sc[live].max()))

    def get(name):  # (w8: in float64, for the transforms)
        x = src.get(name)
        return x.astype(np.float64) if w8 else x

    def reader(W, g):  # a layer reading the normed stream: rotated, the norm's factor folded in
        return rot.reader(W, g) if rot else W

    def norm(name, g):  # a pre-norm's factor, or 1 once the layers after it took it
        f32(name, np.ones(H, np.float32) if rot else g)

    E = src.get(pre + "embed_tokens.weight")
    if w8:  # (in blocks of rows: the table is 262 M values)
        qs, ss = [], []
        for r0 in range(0, E.shape[0], 16384):
            blk = E[r0:r0 + 16384].astype(np.float64)
            blk = rot.residual(blk, 1) if rot else blk
            if quantize:
                q, sc = to_w8(blk)
                qs.append(q)
                ss.append(sc)
            else:
                qs.append(blk)
        out.append(("embed", np.concatenate(qs)))
        if quantize:
            out.append(("embed.scale", np.concatenate(ss)))
    else:
        lin("embed", E)
    del E
    kernel = None
    for i in range(L):
        p = f"{pre}layers.{i}."
        g1, g2 = get(p + "operator_norm.weight"), get(p + "ffn_norm.weight")
        norm(f"l{i}.in_norm", g1)
        f32(f"l{i}.sand_op", src.get(p + "post_operator_norm.weight"))
        norm(f"l{i}.post_norm", g2)
        f32(f"l{i}.sand_ffn", src.get(p + "post_ffn_norm.weight"))
        if types[i] == "conv":
            c = p + "conv."
            if w4src:
                quantized(f"l{i}.in_proj", [f"L{i}.in_proj"])
            else:
                lin(f"l{i}.in_proj", reader(get(c + "in_proj.weight"), g1))  # [3H][H]: B, C, x
            taps = src.get(c + "conv.weight")[:, 0, :]  # [H][kernel]
            if kernel not in (None, taps.shape[1]):
                raise ValueError("LFM3: convolutions of different widths")
            kernel = taps.shape[1]
            f32(f"l{i}.conv", taps)
            if w4src:
                quantized(f"l{i}.out_proj", [f"L{i}.out_proj"])
            else:
                W = get(c + "out_proj.weight")
                lin(f"l{i}.out_proj", rot.online(W, rot.s_out) if rot else W)
        elif w4src:
            gate_rows = (nh + 31) // 32 * 32
            quantized(f"l{i}.qkv", [f"L{i}.q_proj", f"L{i}.k_proj", f"L{i}.v_proj"])
            quantized(f"l{i}.qkv_gate", [f"L{i}.gate_proj"], gate_rows)  # (int8)
            f32(f"l{i}.q_norm", src.get(p + "self_attn.q_norm.weight"))
            f32(f"l{i}.k_norm", src.get(p + "self_attn.k_norm.weight"))
            quantized(f"l{i}.o_proj", [f"L{i}.o_proj"])
        else:
            a = p + "self_attn."
            gate = get(a + "gate_proj.weight")  # [heads][H]; zero rows after it up to 32 (whole NPU output groups)
            gate_rows = (nh + 31) // 32 * 32
            W = np.concatenate([get(a + "q_proj.weight"), get(a + "k_proj.weight"), get(a + "v_proj.weight"), gate,
                                np.zeros((gate_rows - nh, H), gate.dtype)])
            if W.shape[0] != nh * hd + 2 * kvh * hd + gate_rows or gate.shape[0] != nh:
                raise ValueError("LFM3: unexpected attention projection shapes")
            lin(f"l{i}.qkv", reader(W, g1))
            f32(f"l{i}.q_norm", src.get(a + "q_norm.weight"))
            f32(f"l{i}.k_norm", src.get(a + "k_norm.weight"))
            W = get(a + "o_proj.weight")
            lin(f"l{i}.o_proj", rot.online(W, rot.s_o) if rot else W)
        m = p + "feed_forward."
        if w4src:
            quantized(f"l{i}.gate_up", [f"L{i}.w1", f"L{i}.w3"])
            quantized(f"l{i}.down", [f"L{i}.w2"])
        else:
            lin(f"l{i}.gate_up", reader(np.concatenate([get(m + "w1.weight"), get(m + "w3.weight")]), g2))
            W = get(m + "w2.weight")
            lin(f"l{i}.down", rot.online_down(W) if rot else W)
        print(f"\r  layer {i + 1}/{L}", end="", file=sys.stderr, flush=True)
    print(file=sys.stderr)
    f32("final_norm", src.get(pre + "embedding_norm.weight"))

    def rope(kind):
        """A layer type's rotary table: the frequencies of the whole head's progression, the
        first `freqs` of them turning and the rest zero (LFM3's partial RoPE keeps the progression
        and zeroes the tail)."""
        r = (t.get("rope_parameters") or {}).get(kind) or {}
        if r.get("rope_type", "default") != "default":
            raise ValueError(f"LFM3: RoPE scaling {r!r} is not handled")
        return {"theta": float(r.get("rope_theta", 1e6)), "rotary_dim": hd,
                "freqs": int(float(r.get("partial_rotary_factor", 1.0)) * hd) // 2}

    config = {
        "hidden": H,
        "intermediate": I,
        "vocab": t["vocab_size"],
        "layers": L,
        "layer_types": [{"conv": "conv", "full_attention": "attention", "sliding_attention": "sliding_attention"}[x]
                        for x in types],
        "rms_eps": t["norm_eps"],
        "tie_embeddings": bool(t.get("tie_word_embeddings", True)),
        "sandwich_norm": True,
        "conv": {"kernel": kernel},
        "attention": {"heads": nh, "kv_heads": kvh, "head_dim": hd, "output_gate": False, "head_gate": True,
                      "sliding_window": t.get("sliding_window") or 0,
                      "rope": {"attention": rope("full_attention"), "sliding_attention": rope("sliding_attention")}},
        "max_position_embeddings": t["max_position_embeddings"],
    }
    if w8:
        config["quant"] = {"weights": "int8 symmetric per output channel" if not w4src else
                           "int4 symmetric per output channel (GPTQ); embedding, head and the per-head gates int8",
                           "activations": "int8 symmetric per token",
                           "rotation": bool(rot), "seed": seed,
                           "online": ["conv.out_proj", "attention.o_proj", "mlp.down"] if rot else [],
                           "down_blocks": [rot.m, rot.block] if rot else None,
                           "residual_blocks": [rot.r0, rot.s0.size] if rot else None,
                           "norms_folded": bool(rot)}
    if rot:
        for name, v in rot.tensors():
            f32(name, v)
    if not config["tie_embeddings"]:
        raise ValueError("untied embeddings: not handled yet")
    return out, config, stats


def convert(src_dir, dst_dir, precision="fp16", rotate=True, seed=0, w4="", source="", license_file=""):
    t0 = time.time()
    cfg = json.load(open(os.path.join(src_dir, "config.json"), encoding="utf-8"))
    arch = (cfg.get("architectures") or [""])[0]
    if arch not in ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM", "Qwen3ForCausalLM",
                    "Qwen3VLForConditionalGeneration", "Lfm3ForCausalLM",
                    "Lfm3VlForConditionalGeneration", "D1Model", "PaddleOCRVLForConditionalGeneration",
                    "LlamaForCausalLM", "NanbeigeForCausalLM", "Spark2_5ForCausalLM"):
        raise ValueError(f"architecture {arch!r}: Qwen3.5 (hybrid), dense Qwen3 / Qwen3-VL, LFM3, LFM3-VL, d1, "
                         "PaddleOCR-VL, Llama (MiniCPM5), Nanbeige and Spark so far")
    # (PaddleOCR-VL: its ERNIE-4.5 decoder, a dense model; the vision tower goes through
    # python -m rcdl.llm.vision)
    ernie = arch == "PaddleOCRVLForConditionalGeneration"
    llama = arch == "LlamaForCausalLM"   # MiniCPM5-2B: a dense Llama with MiniCPM's chat template
    nanbeige = arch == "NanbeigeForCausalLM"  # Nanbeige4.3: a dense looped model
    spark = arch == "Spark2_5ForCausalLM"     # Spark-X2.6: dense sliding/full attention, GELU, head gates
    qwen3_vl = arch == "Qwen3VLForConditionalGeneration"
    dense = qwen3_vl or arch == "Qwen3ForCausalLM" or ernie or llama or nanbeige or spark
    # (LFM3-VL and d1: the language model; the vision tower goes through python -m rcdl.llm.vision)
    liquid = arch in ("Lfm3ForCausalLM", "Lfm3VlForConditionalGeneration", "D1Model")
    d1 = arch == "D1Model"
    lfm3_vl = arch == "Lfm3VlForConditionalGeneration"
    if precision == "w4" and dense and not (qwen3_vl or arch == "Qwen3ForCausalLM"):
        raise ValueError(f"{arch}: dense w4 is supported only for Qwen3 and Qwen3-VL")
    if "text_config" not in cfg:
        cfg = {"text_config": cfg}
    if llama:  # the architecture name is every Llama's; the chat format and the stops here are MiniCPM5's only
        with open(os.path.join(src_dir, "tokenizer.json"), encoding="utf-8") as f:
            have = {a["content"] for a in json.load(f).get("added_tokens", [])}
        if not {"<|im_end|>", "<function", "<param"} <= have:
            raise ValueError("LlamaForCausalLM: only MiniCPM5 is handled, and this tokenizer is not MiniCPM5's")
    # New families: the license, and the publisher's notices and chat template, travel with the weights
    decides = os.path.exists(os.path.join(src_dir, "decision_config.json"))
    licensed = llama or nanbeige or spark or decides
    if license_file and not licensed:
        raise ValueError(f"--license: not used for {arch} (its folder carries the checkpoint's own LICENSE, or none)")
    if licensed and not license_file:
        license_file = os.path.join(src_dir, "LICENSE")
    if licensed and not os.path.exists(license_file):
        raise ValueError(f"no LICENSE in {src_dir}: give the text of the model's license with --license FILE")
    files = sorted(f for f in os.listdir(src_dir) if f.endswith(".safetensors"))
    if not files:
        raise ValueError(f"no .safetensors in {src_dir}")
    src = SafeTensors([os.path.join(src_dir, f) for f in files])
    if liquid:
        tensors, config, stats = lfm3(src, cfg, precision, rotate, seed, w4=w4)
    else:
        tensors, config, stats = qwen35(src, cfg, precision, rotate, seed, w4)
    os.makedirs(dst_dir, exist_ok=True)
    wpath = os.path.join(dst_dir, "weights.safetensors")
    write_safetensors(wpath, tensors, {"format": "rcdl-llm", "version": FORMAT_VERSION})
    copied = ["tokenizer.json", "tokenizer_config.json"]
    for f in copied:
        if not os.path.exists(os.path.join(src_dir, f)):
            raise ValueError(f"{f} missing in {src_dir}")
        shutil.copyfile(os.path.join(src_dir, f), os.path.join(dst_dir, f))
    if liquid:  # the chat template and the license (d1: its calibration) travel with the model
        for f in ("chat_template.jinja", "LICENSE") + (("calibration.json",) if d1 else ()):
            if os.path.exists(os.path.join(src_dir, f)):
                shutil.copyfile(os.path.join(src_dir, f), os.path.join(dst_dir, f))
                copied.append(f)
    if licensed:
        shutil.copyfile(license_file, os.path.join(dst_dir, "LICENSE"))
        copied.append("LICENSE")
        for f in ("NOTICE", "chat_template.jinja"):
            if os.path.exists(os.path.join(src_dir, f)):
                shutil.copyfile(os.path.join(src_dir, f), os.path.join(dst_dir, f))
                copied.append(f)
    tok = json.load(open(os.path.join(src_dir, "tokenizer.json"), encoding="utf-8"))
    special = {a["content"]: a["id"] for a in tok.get("added_tokens", [])}
    tcfg = json.load(open(os.path.join(src_dir, "tokenizer_config.json"), encoding="utf-8"))
    stops = [special[s] for s in ("<|im_end|>", "<|endoftext|>") if s in special]
    if ernie:  # its replies close with eos (</s>), the template's own end of a turn
        stops = [special[tcfg["eos_token"]]]
    if llama:  # MiniCPM5 closes turns with <|im_end|> or </s> (config eos_token_id [1, 130073])
        stops = [special[s] for s in ("<|im_end|>", "</s>", "<|endoftext|>") if s in special]
    if nanbeige:  # its template closes turns with the tokenizer's eos (<|im_end|>)
        stops = [special[tcfg["eos_token"]]] if tcfg.get("eos_token") in special else stops
    if spark:  # eos_token in tokenizer_config is an AddedToken object
        e = tcfg.get("eos_token")
        e = e.get("content") if isinstance(e, dict) else e
        if e in special:
            stops = [special[e]]
    dialect = ("lfm3" if liquid else "paddleocr_vl" if ernie else "minicpm" if llama else
               "nanbeige" if nanbeige else "spark" if spark else "qwen3-instruct" if qwen3_vl
               else "qwen3" if dense else "qwen3.5")
    # StartLux-Decision folders: the typed-question read-out config travels with the weights, and
    # model.json records how the prompt is read (Instant folders read it bidirectionally).
    decision = None
    if decides:
        shutil.copyfile(os.path.join(src_dir, "decision_config.json"),
                        os.path.join(dst_dir, "decision_config.json"))
        copied.append("decision_config.json")
        dcfg = json.load(open(os.path.join(src_dir, "decision_config.json"), encoding="utf-8"))
        # as the reference package reads a folder: config.json decides, the other file must agree
        # (a text-only checkpoint's config was put under "text_config" above)
        mode = cfg.get("jev_prompt_attention", cfg["text_config"].get("jev_prompt_attention", "causal"))
        if mode not in ("causal", "bidirectional"):
            raise ValueError(f"config.json: unknown jev_prompt_attention {mode!r}")
        if dcfg.get("prompt_attention", mode) != mode:
            raise ValueError(f"prompt attention is {mode!r} in config.json (jev_prompt_attention) but "
                             f"{dcfg['prompt_attention']!r} in decision_config.json")
        if mode == "bidirectional" and "auto_think" in dcfg:
            raise ValueError("decision_config.json: a bidirectional (Instant) folder does not think: auto_think")
        decision = {"config": "decision_config.json", "prompt_attention": mode,
                    "format": dcfg.get("format"), "auto_think": dcfg.get("auto_think")}
    manifest = {
        "format": "rcdl-llm",
        "version": 3 if qwen3_vl else format_version(config),
        "arch": "lfm3_hybrid" if liquid else "qwen3_dense" if dense else "qwen35_hybrid",
        "precision": precision,
        "config": config,
        "tokenizer": {"file": "tokenizer.json", "chat_dialect": dialect,
                      "stop_ids": stops, "eos": tcfg.get("eos_token"),
                      "special": {k: v for k, v in special.items() if k.startswith("<")}},
        "files": {f: sha256(os.path.join(dst_dir, f)) for f in ["weights.safetensors"] + copied},
        "source": {"files": {f: os.path.getsize(os.path.join(src_dir, f)) for f in files}},
        "converter": {"fp16_rounded_to_zero": stats["zeroed"], "fp16_subnormal": stats["subnormal"]}
        if precision == "fp16" else {"largest_weight_scale": stats["max_w8_scale"]},
    }
    if decision is not None:
        manifest["decision"] = decision
    if d1:
        if "calibration.json" not in copied:
            raise ValueError(f"calibration.json missing in {src_dir}: d1's answers need its calibration")
        # what d1's prompt takes: its option codes, numbers as single tokens, questions read together, the
        # picture budget it trained with, and the special tokens a state's text must never become
        names = {a["content"] for a in tok.get("added_tokens", []) if a.get("special")}
        names |= {v for k, v in tcfg.items() if k.endswith("_token") and isinstance(v, str)}
        names |= {v for v in tcfg.get("model_specific_special_tokens", {}).values() if isinstance(v, str)}
        if cfg.get("d1_attention", "set") != "set" or cfg.get("d1_prompt", 1) != 1 or \
                cfg.get("d1_box_edges", "median") != "median":
            raise ValueError("d1: set attention, prompt 1 and box edges at the median only (what d1-2B records)")
        manifest["d1"] = {"codes": int(cfg.get("d1_codes", 1)), "numbers": bool(cfg.get("d1_numbers", False)),
                          "set_size": int(cfg.get("d1_set_size", 4)), "attention": "set", "prompt": 1,
                          "vision_max_pixels": int(cfg.get("d1_vision_max_pixels", 1024 * 1024)),
                          "box_edges": cfg.get("d1_box_edges", "median"), "bos": tcfg.get("bos_token"),
                          "calibration": "calibration.json", "specials": sorted(names)}
    if source:
        manifest["source"]["name"] = source
    if liquid or ernie or licensed:
        # the commit it came from (Liquid AI's license asks that the changes be noted: NOTICE.md)
        rev = hf_revision(src_dir)
        if rev:
            manifest["source"]["revision"] = rev
    if liquid:
        manifest["tokenizer"]["bos"] = tcfg.get("bos_token")
        gpath = os.path.join(src_dir, "generation_config.json")
        if os.path.exists(gpath):  # the publisher's sampling settings, for reference (rcdl defaults to greedy)
            g = json.load(open(gpath))
            manifest["generation"] = {k: g[k] for k in ("do_sample", "temperature", "top_k", "top_p",
                                                        "repetition_penalty") if k in g}
    with open(os.path.join(dst_dir, "model.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    if liquid:
        kind = "d1" if d1 else "LFM3-VL" if lfm3_vl else "LFM3"
        with open(os.path.join(dst_dir, "NOTICE.md"), "w", encoding="utf-8") as f:
            f.write(liquid_notice(manifest, kind))
    elif licensed:
        with open(os.path.join(dst_dir, "NOTICE.md"), "w", encoding="utf-8") as f:
            f.write(change_notice(manifest))
    what = (f"{stats['zeroed']} weights rounded to 0 in fp16" if precision == "fp16"
            else ("int4/int8" if precision == "w4" else "int8") + " per channel" +
            (", rotated" if config.get("quant", {}).get("rotation") else ""))
    print(f"{dst_dir}: {len(tensors)} tensors, {os.path.getsize(wpath) / 1e9:.2f} GB, {what}, "
          f"{time.time() - t0:.0f} s", file=sys.stderr)
    return manifest


def _precision(v: str) -> str:
    if v not in ("fp16", "w8", "w4"):
        raise argparse.ArgumentTypeError(f"{v!r}: fp16 or w8")
    return v


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("src")
    ap.add_argument("dst")
    ap.add_argument("--precision", default="fp16", type=_precision, metavar="{fp16,w8}",
                    help="fp16: the reference; w8: int8 weights per output channel, int8 activations per token")
    ap.add_argument("--w4-weights", default="", help=argparse.SUPPRESS)  # (not offered yet)
    ap.add_argument("--no-rotate", action="store_true", help="w8 without the Hadamard rotations")
    ap.add_argument("--seed", type=int, default=0, help="the rotations' random signs")
    ap.add_argument("--source", default="", help="what the checkpoint is, e.g. LiquidAI/LFM3-1.7B: recorded in "
                    "model.json, and for Liquid AI's models in the NOTICE.md of the changes")
    ap.add_argument("--license", default="", metavar="FILE", help="the text of the model's license, for a checkpoint "
                    "that states its license without a LICENSE file (MiniCPM5, Nanbeige)")
    a = ap.parse_args(argv)
    convert(a.src, a.dst, a.precision, not a.no_rotate, a.seed, a.w4_weights, a.source, a.license)


if __name__ == "__main__":
    main()
