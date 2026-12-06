# SPDX-License-Identifier: Apache-2.0
"""Hugging Face checkpoint -> rcdl language-model directory.

    python -m rcdl.llm.convert SRC_DIR DST_DIR [--precision fp16|w8] [--no-rotate]

SRC_DIR holds the checkpoint as published (config.json, *.safetensors,
tokenizer.json, tokenizer_config.json). DST_DIR gets:

    model.json           architecture, sizes, precision, the files and their SHA-256
    weights.safetensors  the weights in the engine's layout (below)
    tokenizer.json, tokenizer_config.json   as published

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
import time

import numpy as np

FORMAT_VERSION = 1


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
        return fwht(W * s[None, :], 1) / np.sqrt(n)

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
    # Qwen3.5 (hybrid: Gated DeltaNet and gated attention, norms scaled by 1 + w) or dense Qwen3
    # (attention only, no output gate, norms scaled by w); the same engine runs both.
    hybrid = "layer_types" in t and "linear_num_value_heads" in t
    pre = "model.language_model." if any(k.startswith("model.language_model.") for k in src.index) else "model."
    H, L, I = t["hidden_size"], t["num_hidden_layers"], t["intermediate_size"]
    types = t["layer_types"] if hybrid else ["full_attention"] * L
    nh, kvh = t["num_attention_heads"], t["num_key_value_heads"]
    hd = t.get("head_dim") or H // nh
    gh, gd = (t["linear_num_value_heads"], t["linear_value_head_dim"]) if hybrid else (0, 0)
    gated = bool(t.get("attn_output_gate", True)) if hybrid else False
    off = 1.0 if hybrid else 0.0  # the norms' factor is off + w
    stats = {"zeroed": 0, "subnormal": 0, "max_w8_scale": 0.0}
    out = []
    if precision == "w4" and not hybrid:
        raise ValueError("w4: Qwen3.5 only so far")
    w4src = SafeTensors([w4]) if precision == "w4" else None
    if precision == "w4" and (not rotate or seed != 0):
        raise ValueError("w4 weights come rotated with the default seed (w4_export)")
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
            qs.append(np.frombuffer(mm[base + a: base + b], dtype=np.int8).reshape(meta["shape"]))
            ss.append(w4src.get(k + ".scale"))
        q, sc = np.concatenate(qs), np.concatenate(ss).astype(np.float32)
        if reorder is not None:
            q, sc = q[reorder], sc[reorder]
        out.append((name, np.ascontiguousarray(q)))
        out.append((name + ".scale", sc))

    def from_w4(name):
        """The w4 export's rows for an engine linear layer (False: not one of the body's)."""
        if not w4src or not name.startswith("l"):
            return False
        i, kind = name[1:].split(".")
        if kind == "in_proj":  # q|k|v|z in int4; the a and b gates int8, a layer of their own
            quantized(name, [f"L{i}.in_proj_qkv", f"L{i}.in_proj_z"])
            quantized(name + "_ab", [f"L{i}.in_proj_a", f"L{i}.in_proj_b"])
        elif kind == "qkv":  # q_proj's rows per head [query | gate] -> all queries | all gates
            per = np.arange(nh * 2 * hd).reshape(nh, 2, hd)
            order = np.concatenate([per[:, 0].ravel(), per[:, 1].ravel(), nh * 2 * hd + np.arange(2 * kvh * hd)])
            quantized(name, [f"L{i}.q_proj", f"L{i}.k_proj", f"L{i}.v_proj"], order)
        elif kind == "gate_up":
            quantized(name, [f"L{i}.gate_proj", f"L{i}.up_proj"])
        else:
            quantized(name, [f"L{i}." + {"out_proj": "out_proj", "o_proj": "o_proj", "down": "down_proj"}[kind]])
        return True

    def lin(name, x):
        if from_w4(name):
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

    E = src.get(pre + "embed_tokens.weight")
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
            if gated:
                q = src.get(a + "q_proj.weight").reshape(nh, 2, hd, H)  # per head [query | gate]
                qs = [q[:, 0].reshape(nh * hd, H), q[:, 1].reshape(nh * hd, H)]
            else:
                qs = [src.get(a + "q_proj.weight")]
            if any(a + x + "_proj.bias" in src.index for x in "qkv"):
                raise ValueError("attention with biases (Qwen2.5): not handled yet")
            W = np.concatenate(qs + [src.get(a + "k_proj.weight"), src.get(a + "v_proj.weight")]).astype(np.float64)
            lin(f"l{i}.qkv", reader(W, g1) if fold else W)
            f32(f"l{i}.q_norm", off + src.get(a + "q_norm.weight"))
            f32(f"l{i}.k_norm", off + src.get(a + "k_norm.weight"))
            W = src.get(a + "o_proj.weight").astype(np.float64)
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
    theta = float(rope.get("rope_theta", t.get("rope_theta", 1e7)))
    config = {
        "hidden": H,
        "intermediate": I,
        "vocab": t["vocab_size"],
        "layers": L,
        "layer_types": ["gdn" if x == "linear_attention" else "attention" for x in types],
        "rms_eps": t["rms_norm_eps"],
        "tie_embeddings": bool(t.get("tie_word_embeddings", cfg.get("tie_word_embeddings", True))),
        "attention": {"heads": nh, "kv_heads": kvh, "head_dim": hd, "output_gate": gated,
                      "rope_theta": theta,
                      "rotary_dim": int(hd * rope.get("partial_rotary_factor",
                                                      t.get("partial_rotary_factor", 0.25 if hybrid else 1.0)))},
        "max_position_embeddings": t["max_position_embeddings"],
    }
    if hybrid and rope.get("mrope_section"):  # (text alone turns by one position; an image's rows by three)
        config["attention"]["mrope_section"] = list(rope["mrope_section"])
        config["attention"]["mrope_interleaved"] = bool(rope.get("mrope_interleaved", False))
    if hybrid:
        config["gdn"] = {"k_heads": t["linear_num_key_heads"], "v_heads": gh, "k_dim": t["linear_key_head_dim"],
                         "v_dim": gd, "conv_kernel": t["linear_conv_kernel_dim"]}
    if mtp:
        config["mtp"] = {"layers": 1, "hidden_input": "after the final norm", "layer_type": "attention"}
    if w8:
        config["quant"] = {"weights": "int8 symmetric per output channel" if not w4src else
                           "int4 symmetric per output channel (GPTQ); embedding, head, GDN a/b and MTP int8",
                           "activations": "int8 symmetric per token",
                           "rotation": bool(rot), "seed": seed,
                           "online": (["gdn.out_proj"] if hybrid else []) + ["attention.o_proj", "mlp.down"]
                           if rot else [],
                           "down_blocks": [rot.m, rot.block] if rot else None,
                           "residual_blocks": [rot.r0, rot.s0.size] if rot else None,
                           "norms_folded": fold}
    if not config["tie_embeddings"]:
        raise ValueError("untied embeddings: not handled yet")
    if hybrid and (gh % config["gdn"]["k_heads"] or config["gdn"]["k_dim"] != gd):
        raise ValueError("Gated DeltaNet: value heads a multiple of key heads, of the same size")
    return out, config, stats


def convert(src_dir, dst_dir, precision="fp16", rotate=True, seed=0, w4=""):
    t0 = time.time()
    cfg = json.load(open(os.path.join(src_dir, "config.json")))
    arch = (cfg.get("architectures") or [""])[0]
    if arch not in ("Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM", "Qwen3ForCausalLM"):
        raise ValueError(f"architecture {arch!r}: Qwen3.5 (hybrid) and dense Qwen3 so far")
    dense = arch == "Qwen3ForCausalLM"
    if "text_config" not in cfg:
        cfg = {"text_config": cfg}
    files = sorted(f for f in os.listdir(src_dir) if f.endswith(".safetensors"))
    if not files:
        raise ValueError(f"no .safetensors in {src_dir}")
    src = SafeTensors([os.path.join(src_dir, f) for f in files])
    tensors, config, stats = qwen35(src, cfg, precision, rotate, seed, w4)
    os.makedirs(dst_dir, exist_ok=True)
    wpath = os.path.join(dst_dir, "weights.safetensors")
    write_safetensors(wpath, tensors, {"format": "rcdl-llm", "version": FORMAT_VERSION})
    for f in ("tokenizer.json", "tokenizer_config.json"):
        if not os.path.exists(os.path.join(src_dir, f)):
            raise ValueError(f"{f} missing in {src_dir}")
        shutil.copyfile(os.path.join(src_dir, f), os.path.join(dst_dir, f))
    tok = json.load(open(os.path.join(src_dir, "tokenizer.json")))
    special = {a["content"]: a["id"] for a in tok.get("added_tokens", [])}
    tcfg = json.load(open(os.path.join(src_dir, "tokenizer_config.json")))
    stops = [special[s] for s in ("<|im_end|>", "<|endoftext|>") if s in special]
    manifest = {
        "format": "rcdl-llm",
        "version": FORMAT_VERSION,
        "arch": "qwen3_dense" if dense else "qwen35_hybrid",
        "precision": precision,
        "config": config,
        "tokenizer": {"file": "tokenizer.json", "chat_dialect": "qwen3" if dense else "qwen3.5", "stop_ids": stops,
                      "eos": tcfg.get("eos_token"), "special": {k: v for k, v in special.items() if k.startswith("<")}},
        "files": {f: sha256(os.path.join(dst_dir, f)) for f in ("weights.safetensors", "tokenizer.json", "tokenizer_config.json")},
        "source": {"files": {f: os.path.getsize(os.path.join(src_dir, f)) for f in files}},
        "converter": {"fp16_rounded_to_zero": stats["zeroed"], "fp16_subnormal": stats["subnormal"]}
        if precision == "fp16" else {"largest_weight_scale": stats["max_w8_scale"]},
    }
    with open(os.path.join(dst_dir, "model.json"), "w") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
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
    a = ap.parse_args(argv)
    convert(a.src, a.dst, a.precision, not a.no_rotate, a.seed, a.w4_weights)


if __name__ == "__main__":
    main()
