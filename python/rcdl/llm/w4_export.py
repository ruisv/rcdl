# -*- coding: utf-8 -*-
"""GPTQ int4 export for rcdl.llm.convert --precision w4 (WeVisOne-VL, Qwen3-VL attention-only).

Output contract (validated by convert.py's from_w4): safetensors with the
checkpoint's body linears keyed L{i}.q_proj / k_proj / v_proj / o_proj /
gate_proj / up_proj / down_proj, int8 rows in [-7, 7] plus a float32 scale per
row, rows already rotated exactly like the w8 conversion (Rotation(H, 0,
nh*hd, I, seed 0), norm factors folded into the readers).

Pipeline (all on the GPU):
  - calibration: the HF checkpoint (bf16) runs COCO images with real task
    prompts plus synthesized replies, covering prefill and decode activations;
  - every body linear's Hessian accumulates in the rotated basis:
      q/k/v, gate/up inputs:  x_cal = (x_hook / g) Q      (norm factor folded out)
      o_proj inputs:          x_cal = x_hook R_o
      down inputs:            x_cal = x_hook R_down
    Q = diag(s0) H_2048 / sqrt(2048), R_o / R_down the online transforms,
    applied with the same butterflies the engine uses (fwht + kron mixing);
  - GPTQ (block 128, damp 1%) quantizes the rotated weights W diag(g) Q /
    Q^T W R with error feedback; per-row scale = max|row| / 7.

Usage:
  python w4_export.py --smoke                 (2 samples, prints errors)
  python w4_export.py --samples 24 [--hess-cache PATH]
"""
import argparse
import importlib.util
import json
import pathlib
import sys
import time
import types

import numpy as np
import torch

REPO = pathlib.Path(r"D:/wv_wt")
root = REPO / "python" / "rcdl"
pkg = types.ModuleType("rcdl")
pkg.__path__ = [str(root)]
sys.modules["rcdl"] = pkg
llm = types.ModuleType("rcdl.llm")
llm.__path__ = [str(root / "llm")]
sys.modules["rcdl.llm"] = llm
spec = importlib.util.spec_from_file_location("rcdl.llm.convert", root / "llm" / "convert.py")
convert = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = convert
spec.loader.exec_module(convert)

CKPT = r"D:/新建文件夹/models_llm/WeVisOne-VL/01_models/hf_original"
IMAGES = r"D:/wv_bench/subset"
OUT = r"D:/wv_bench/w4_export.safetensors"
DEV = "cuda"

cfg = json.load(open(pathlib.Path(CKPT) / "config.json"))
t = cfg["text_config"]
H, L, I = t["hidden_size"], t["num_hidden_layers"], t["intermediate_size"]
nh, kvh, hd = t["num_attention_heads"], t["num_key_value_heads"], t["head_dim"]
rot = convert.Rotation(H, 0, nh * hd, I, seed=0)

st = convert.SafeTensors([pathlib.Path(CKPT) / "model.safetensors"])


def norm_g(li, which):
    return torch.from_numpy(st.get(f"model.language_model.layers.{li}.{which}.weight")).to(DEV)


# ---- the rotations, on torch tensors (same math as convert.py's numpy) ------
def fwht_t(x, axis=-1):
    x = x.moveaxis(axis, -1)
    n = x.shape[-1]
    y = x.reshape(-1, n)
    h = 1
    while h < n:
        y = y.view(y.shape[0], n // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        y[:, :, 0, :] += y[:, :, 1, :]
        y[:, :, 1, :] = a - y[:, :, 1, :]
        h *= 2
    return y.reshape(x.shape).moveaxis(-1, axis)


def residual_t(x, axis):
    """x -> x Q with Q = diag(s0) H / sqrt(n) (H = 2048 = power of 2, r0 == 1)."""
    s = torch.from_numpy(rot.s0).to(x.device, x.dtype)
    shape = [-1 if i == (axis % x.dim()) else 1 for i in range(x.dim())]
    return fwht_t(x * s.view(shape), axis) / np.sqrt(s.numel())


def online_t(x, s_np):
    s = torch.from_numpy(s_np).to(x.device, x.dtype)
    return fwht_t(x * s, -1) / np.sqrt(x.shape[-1])


def online_down_t(x):
    b, m = rot.block, rot.m
    O = torch.from_numpy(rot.o_down).to(x.device, x.dtype)
    s = torch.from_numpy(rot.s_down).to(x.device, x.dtype)
    v = fwht_t(x.reshape(-1, m, b) * s, -1) / np.sqrt(b)          # [n, m, b]
    return torch.einsum("nib,ij->njb", v, O).reshape(x.shape)


# ---------------------------------------------------------------- calibration
def calibrate(n_samples):
    from transformers import AutoConfig, AutoProcessor, Qwen3VLForConditionalGeneration

    mcfg = AutoConfig.from_pretrained(CKPT)
    if mcfg.text_config.rope_scaling is None:   # transformers 4.57.6 crashes on None
        mcfg.text_config.rope_scaling = {"rope_type": "default", "mrope_section": [24, 20, 20]}
    model = Qwen3VLForConditionalGeneration.from_pretrained(CKPT, config=mcfg, dtype=torch.bfloat16).to(DEV).eval()
    processor = AutoProcessor.from_pretrained(r"D:/wv_bench/proc_ckpt")

    targets = []
    for name, mod in model.named_modules():
        parts = name.split(".")
        if len(parts) >= 3 and parts[-3].isdigit() and parts[-2] in ("self_attn", "mlp") \
                and parts[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            targets.append((int(parts[-3]), parts[-2], parts[-1], mod))
    assert len(targets) == L * 7, f"found {len(targets)} linears, expected {L * 7}"

    hess = {(li, k): torch.zeros(d, d, dtype=torch.float32, device=DEV)
            for li in range(L)
            for k, d in (("qkv", H), ("gate_up", H), ("o", nh * hd), ("down", I))}
    kind_of = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
               "gate_proj": "gate_up", "up_proj": "gate_up", "down_proj": "down"}
    handles = []

    def pre_hook_factory(li, kind):
        def pre_hook(module, args):
            x = args[0].detach()[0]                      # [S, in] bf16
            x = x.float()
            if kind == "qkv":
                xc = residual_t(x / norm_g(li, "input_layernorm")[None, :], -1)
            elif kind == "gate_up":
                xc = residual_t(x / norm_g(li, "post_attention_layernorm")[None, :], -1)
            elif kind == "o":
                xc = online_t(x, rot.s_o)
            else:
                xc = online_down_t(x)
            hess[(li, kind)] += xc.T @ xc
        return pre_hook

    for li, block, leaf, mod in targets:
        handles.append(mod.register_forward_pre_hook(pre_hook_factory(li, kind_of[leaf])))

    images = sorted(pathlib.Path(IMAGES).glob("*.jpg"))
    assert images, "no calibration images"
    labels = ["person", "car", "bus", "dog", "chair", "cup", "bicycle", "traffic light"]
    tasks = []
    for i, img in enumerate(images):
        tasks.append((img, "detection", [labels[i % len(labels)], labels[(i + 3) % len(labels)]]))
        tasks.append((img, "point", [labels[(i + 5) % len(labels)]]))
        tasks.append((img, "ocr", []))
    rng = np.random.default_rng(0)

    def prompt_of(task, labels_):
        if task == "detection":
            return "Locate all the instances that match the following description: " + ". ".join(labels_) + "."
        if task == "point":
            return "point to: " + ". ".join(labels_)
        return "detect all the word in the box format"

    def synth_reply(labels_):
        out = []
        for k in range(int(rng.integers(1, 4))):
            lab = labels_[k % len(labels_)] if labels_ else "word"
            x1, y1 = rng.integers(0, 900, 2)
            x2, y2 = x1 + int(rng.integers(20, 100)), y1 + int(rng.integers(20, 100))
            out.append(f"<ref>{lab}</ref><box><{x1}><{y1}><{x2}><{y2}></box>")
        return "".join(out)

    samples = tasks[:n_samples]
    t0 = time.time()
    for si, (img, task, labels_) in enumerate(samples):
        text = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "image"},
                                          {"type": "text", "text": prompt_of(task, labels_) + synth_reply(labels_)}]}],
            tokenize=False, add_generation_prompt=False)
        inputs = processor(images=[str(img)], text=[text], return_tensors="pt").to(DEV)
        with torch.no_grad():
            model(**inputs)
        print(f"  sample {si + 1}/{len(samples)} len={inputs['input_ids'].shape[1]} ({time.time() - t0:.0f}s)", flush=True)
    for h in handles:
        h.remove()
    del model
    torch.cuda.empty_cache()
    return {k: v.cpu().numpy() for k, v in hess.items()}


# ---------------------------------------------------------------------- GPTQ
def gptq(W, Hs, damp=0.01, blocksize=128):
    """W [out,in] fp64 rotated (torch GPU); Hs fp32 Hessian. Returns int8 [-7,7] + fp32 scale."""
    in_dim = W.shape[1]
    H = torch.from_numpy(np.ascontiguousarray(Hs)).double().to(DEV)
    dead = torch.diag(H) == 0
    if dead.any():
        idx = torch.arange(in_dim, device=DEV)[dead]
        H[idx, idx] = 1.0
    s = W.abs().amax(dim=1) / 7.0
    s[s == 0] = 1.0
    mean_diag = H.diag().mean()
    for attempt in range(5):                       # adaptive dampening: rank-deficient
        d = damp * (10.0 ** attempt) * float(mean_diag)   # calibration needs a bigger ridge
        try:
            A = H.clone()
            A[np.arange(in_dim), np.arange(in_dim)] += d
            U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(A)), upper=True)
            break
        except torch._C._LinAlgError:
            if attempt == 4:
                raise
            print(f"    (dampening -> {10 ** (attempt + 1) * damp:.0e}, Hessian rank-deficient)", flush=True)
    Q = torch.empty_like(W)
    rel = 0.0
    for b0 in range(0, in_dim, blocksize):
        b1 = min(b0 + blocksize, in_dim)
        W1 = W[:, b0:b1]
        Q1 = torch.round(W1 / s[:, None]).clamp_(-7, 7)
        Err1 = (W1 - Q1 * s[:, None]) @ torch.linalg.inv(U[b0:b1, b0:b1])
        if b1 < in_dim:
            W[:, b1:] -= Err1 @ U[b0:b1, b1:]
        Q[:, b0:b1] = Q1
        rel += float(((W1 - Q1 * s[:, None]) ** 2).sum())
    assert Q.min() >= -7 and Q.max() <= 7
    return Q, s, rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--hess-cache", default="")
    args = ap.parse_args()

    if args.hess_cache and pathlib.Path(args.hess_cache).exists():
        hess = {tuple(int(a) if a.isdigit() else a for a in k.split(".", 1)): v
                for k, v in np.load(args.hess_cache).items()}
        print(f"loaded Hessian cache {args.hess_cache}", flush=True)
    else:
        hess = calibrate(2 if args.smoke else args.samples)
    if args.hess_cache:
        np.savez(args.hess_cache, **{f"{li}.{kind}": v for (li, kind), v in hess.items()})
        print(f"cached Hessian to {args.hess_cache}", flush=True)

    tensors = []
    report = []
    for li in range(L):
        g1 = torch.from_numpy(st.get(f"model.language_model.layers.{li}.input_layernorm.weight")).to(DEV).double()
        g2 = torch.from_numpy(st.get(f"model.language_model.layers.{li}.post_attention_layernorm.weight")).to(DEV).double()
        for kind, keys, block in (("qkv", ["q_proj", "k_proj", "v_proj"], "self_attn"),
                                  ("o", ["o_proj"], "self_attn"),
                                  ("gate_up", ["gate_proj", "up_proj"], "mlp"),
                                  ("down", ["down_proj"], "mlp")):
            Ws = [torch.from_numpy(st.get(f"model.language_model.layers.{li}.{block}.{k}.weight")).to(DEV).double()
                  for k in keys]
            W = torch.cat(Ws) if len(Ws) > 1 else Ws[0]
            if kind == "qkv":
                W_rot = residual_t(W * g1[None, :], -1)
            elif kind == "gate_up":
                W_rot = residual_t(W * g2[None, :], -1)
            elif kind == "o":
                W_rot = residual_t(online_t(W, rot.s_o), 0)    # writer: Q^T (W R_o) on the out dim
            else:
                W_rot = residual_t(online_down_t(W), 0)        # Q^T (W R_down)
            Q, s, rel = gptq(W_rot.clone(), hess[(li, kind)])
            err = float(torch.sqrt(rel / W_rot.pow(2).sum()))
            report.append((li, kind, err))
            offs = np.cumsum([0] + [w.shape[0] for w in Ws])
            for j, k in enumerate(keys):
                tensors.append((f"L{li}.{k}", Q[offs[j]:offs[j + 1]].cpu().numpy().astype(np.int8)))
                tensors.append((f"L{li}.{k}.scale", s[offs[j]:offs[j + 1]].cpu().numpy().astype(np.float32)))
        errs = [e for (l, k, e) in report if l == li]
        print(f"layer {li + 1}/{L}  qkv {errs[0]:.4f}  o {errs[1]:.4f}  gate_up {errs[2]:.4f}  down {errs[3]:.4f}",
              flush=True)

    convert.write_safetensors(OUT, tensors, {"note": "GPTQ int4 export for convert --precision w4"})
    errs = np.array([r[2] for r in report])
    print(f"\nwrote {OUT}: {len(tensors)} tensors, relative reconstruction error p50 {np.median(errs):.4f} "
          f"max {errs.max():.4f}")


if __name__ == "__main__":
    main()
