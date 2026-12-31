# -*- coding: utf-8 -*-
"""GPTQ int4 export for rcdl.llm.convert --precision w4 (WeVisOne-VL / Qwen3-VL).

Output contract (validated by convert.py's from_w4): safetensors with the
checkpoint's body linears keyed L{i}.q_proj / k_proj / v_proj / o_proj /
gate_proj / up_proj / down_proj, int8 rows in [-7, 7] plus a float32 scale per
row, rows already rotated exactly like the w8 conversion (Rotation(H, 0,
nh*hd, I, seed 0), norm factors folded into the readers).

Pipeline (all on the GPU when one is available):
  - calibration: the HF checkpoint (bf16) runs images with real task prompts
    plus synthesized replies, covering prefill and decode activations;
  - every body linear's Hessian accumulates in the rotated basis:
      q/k/v, gate/up inputs:  x_cal = (x_hook / g) Q      (norm factor folded out)
      o_proj inputs:          x_cal = x_hook R_o
      down inputs:            x_cal = x_hook R_down
    Q = diag(s0) H_H / sqrt(H), R_o / R_down the online transforms, applied with
    the same butterflies the engine uses (fwht + kron mixing);
  - GPTQ (block 128, damp 1%) quantizes the rotated weights W diag(g) Q /
    Q^T W R with error feedback; per-row scale = max|row| / 7.

This is the host-side tool only: the board does not run it.  It supports the
power-of-two hidden size of WeVisOne-VL-2B (r0 == 1); the 4B checkpoint and
other rotation shapes are not covered yet, and the w4 tier is experimental
(accuracy is not at w8 parity on every task -- see docs/LLM.md).

Usage:
  python -m rcdl.llm.w4_export --checkpoint WeVisOne-VL-2B --images calib_images \\
      --out w4.safetensors --hess-cache hess.npz
  python -m rcdl.llm.w4_export --checkpoint ... --images ... --out ... --smoke

Then: ``python -m rcdl.llm.convert WeVisOne-VL-2B dst-w4 --precision w4 \\
    --w4-weights w4.safetensors`` and attach the vision encoder / mask decoder
as for w8 (``rcdl.llm.vision attach``, ``rcdl.llm.wevisone attach-mask``).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import pathlib
import shutil
import sys
import tempfile
import time
import types
from typing import Optional, Sequence

import numpy as np

try:  # the board's Python has no torch; the host calibration does need it
    import torch
except ImportError:  # pragma: no cover
    torch = None

HERE = pathlib.Path(__file__).resolve().parent
IMAGE_SUFFIXES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
LABELS = ["person", "car", "bus", "dog", "chair", "cup", "bicycle", "traffic light"]


def _torch():
    if torch is None:
        raise SystemExit("rcdl.llm.w4_export needs torch and transformers on the host "
                         "(pip install torch transformers)")
    return torch


def _convert():
    """convert.py loaded without importing rcdl (the host has no compiled extension)."""
    name = "rcdl.llm.convert"
    loaded = sys.modules.get(name)
    if loaded is not None and getattr(loaded, "__file__", None) == str(HERE / "convert.py"):
        return loaded
    root = HERE.parent
    pkg = types.ModuleType("rcdl")
    pkg.__path__ = [str(root)]
    sys.modules.setdefault("rcdl", pkg)
    llm = types.ModuleType("rcdl.llm")
    llm.__path__ = [str(HERE)]
    sys.modules.setdefault("rcdl.llm", llm)
    spec = importlib.util.spec_from_file_location(name, HERE / "convert.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# ---- the rotations, on torch tensors (same math as convert.py's numpy) ---------
def fwht_t(x, axis: int = -1):
    y = x.moveaxis(axis, -1)
    n = y.shape[-1]
    y = y.reshape(-1, n)
    h = 1
    while h < n:
        y = y.view(y.shape[0], n // (2 * h), 2, h)
        a = y[:, :, 0, :].clone()
        y[:, :, 0, :] += y[:, :, 1, :]
        y[:, :, 1, :] = a - y[:, :, 1, :]
        h *= 2
    return y.reshape(x.shape).moveaxis(-1, axis)


def residual_t(x, axis: int, rot):
    """x -> x Q with Q = diag(s0) H / sqrt(n) (a power-of-two hidden size, r0 == 1)."""
    if rot.r0 != 1:
        raise ValueError(f"w4 export supports power-of-two hidden sizes only (rotation r0={rot.r0})")
    s = torch.from_numpy(rot.s0).to(x.device, x.dtype)
    shape = [-1 if i == (axis % x.dim()) else 1 for i in range(x.dim())]
    return fwht_t(x * s.view(shape), axis) / np.sqrt(s.numel())


def online_t(x, s_np):
    s = torch.from_numpy(s_np).to(x.device, x.dtype)
    return fwht_t(x * s, -1) / np.sqrt(x.shape[-1])


def online_down_t(x, rot):
    b, m = rot.block, rot.m
    o = torch.from_numpy(rot.o_down).to(x.device, x.dtype)
    s = torch.from_numpy(rot.s_down).to(x.device, x.dtype)
    v = fwht_t(x.reshape(-1, m, b) * s, -1) / np.sqrt(b)          # [n, m, b]
    return torch.einsum("nib,ij->njb", v, o).reshape(x.shape)


# ---------------------------------------------------------------- calibration
def _processor(ckpt: pathlib.Path, processor: Optional[pathlib.Path]):
    """AutoProcessor for the checkpoint, patching the legacy list-form
    extra_special_tokens in a temporary copy when needed (transformers 4.57)."""
    from transformers import AutoProcessor
    src = pathlib.Path(processor) if processor else ckpt
    tmp = None
    tc = src / "tokenizer_config.json"
    if tc.is_file():
        data = json.loads(tc.read_text(encoding="utf-8"))
        extra = data.get("extra_special_tokens")
        if isinstance(extra, list):
            tmp = pathlib.Path(tempfile.mkdtemp(prefix="wevisone_proc_"))
            for f in src.iterdir():
                if f.is_file() and f.suffix in (".json", ".jinja", ".txt"):
                    shutil.copyfile(f, tmp / f.name)
            data["extra_special_tokens"] = {t: t for t in extra}
            (tmp / "tokenizer_config.json").write_text(
                json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
            src = tmp
    try:
        return AutoProcessor.from_pretrained(str(src)), tmp
    except Exception:
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        raise


def calibrate(ckpt: pathlib.Path, images: pathlib.Path, processor: Optional[pathlib.Path],
              n_samples: int, device: str):
    tf = _torch()
    from transformers import AutoConfig, Qwen3VLForConditionalGeneration
    convert = _convert()
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    t = cfg["text_config"]
    H, L, I = int(t["hidden_size"]), int(t["num_hidden_layers"]), int(t["intermediate_size"])
    nh, hd = int(t["num_attention_heads"]), int(t["head_dim"])
    rot = convert.Rotation(H, 0, nh * hd, I, seed=0)
    if rot.r0 != 1:
        raise ValueError(f"hidden size {H} is not a power of two: only the power-of-two rotation is exported")
    st = convert.SafeTensors(sorted(ckpt.glob("*.safetensors")))

    mcfg = AutoConfig.from_pretrained(str(ckpt))
    if getattr(mcfg.text_config, "rope_scaling", None) is None:   # transformers 4.57.6 crashes on None
        mcfg.text_config.rope_scaling = {"rope_type": "default", "mrope_section": [24, 20, 20]}
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        str(ckpt), config=mcfg, dtype=tf.bfloat16).to(device).eval()

    targets = []
    for name, mod in model.named_modules():
        parts = name.split(".")
        if len(parts) >= 3 and parts[-3].isdigit() and parts[-2] in ("self_attn", "mlp") \
                and parts[-1] in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
            targets.append((int(parts[-3]), parts[-2], parts[-1], mod))
    assert len(targets) == L * 7, f"found {len(targets)} linears, expected {L * 7}"

    hess = {(li, k): tf.zeros(d, d, dtype=tf.float32, device=device)
            for li in range(L)
            for k, d in (("qkv", H), ("gate_up", H), ("o", nh * hd), ("down", I))}
    kind_of = {"q_proj": "qkv", "k_proj": "qkv", "v_proj": "qkv", "o_proj": "o",
               "gate_proj": "gate_up", "up_proj": "gate_up", "down_proj": "down"}
    handles = []

    def norm_g(li, which):
        return tf.from_numpy(st.get(f"model.language_model.layers.{li}.{which}.weight")).to(device)

    def pre_hook_factory(li, kind):
        def pre_hook(module, args):
            x = args[0].detach()[0]                      # [S, in] bf16
            x = x.float()
            if kind == "qkv":
                xc = residual_t(x / norm_g(li, "input_layernorm")[None, :], -1, rot)
            elif kind == "gate_up":
                xc = residual_t(x / norm_g(li, "post_attention_layernorm")[None, :], -1, rot)
            elif kind == "o":
                xc = online_t(x, rot.s_o)
            else:
                xc = online_down_t(x, rot)
            hess[(li, kind)] += xc.T @ xc
        return pre_hook

    tmp = None
    try:
        proc, tmp = _processor(ckpt, processor)
        for li, block, leaf, mod in targets:
            handles.append(mod.register_forward_pre_hook(pre_hook_factory(li, kind_of[leaf])))

        paths = sorted(p for p in pathlib.Path(images).iterdir()
                       if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
        assert paths, "no calibration images"
        tasks = []
        for i, img in enumerate(paths):
            tasks.append((img, "detection", [LABELS[i % len(LABELS)], LABELS[(i + 3) % len(LABELS)]]))
            tasks.append((img, "point", [LABELS[(i + 5) % len(LABELS)]]))
            tasks.append((img, "ocr", []))
        rng = np.random.default_rng(0)

        def prompt_of(task, labels):
            if task == "detection":
                return "Locate all the instances that match the following description: " + ". ".join(labels) + "."
            if task == "point":
                return "point to: " + ". ".join(labels)
            return "detect all the word in the box format"

        def synth_reply(labels):
            out = []
            for k in range(int(rng.integers(1, 4))):
                lab = labels[k % len(labels)] if labels else "word"
                x1, y1 = rng.integers(0, 900, 2)
                x2, y2 = x1 + int(rng.integers(20, 100)), y1 + int(rng.integers(20, 100))
                out.append(f"<ref>{lab}</ref><box><{x1}><{y1}><{x2}><{y2}></box>")
            return "".join(out)

        samples = tasks[:n_samples]
        t0 = time.time()
        for si, (img, task, labels) in enumerate(samples):
            text = proc.apply_chat_template(
                [{"role": "user", "content": [{"type": "image"},
                                              {"type": "text", "text": prompt_of(task, labels) + synth_reply(labels)}]}],
                tokenize=False, add_generation_prompt=False)
            inputs = proc(images=[str(img)], text=[text], return_tensors="pt").to(device)
            with tf.no_grad():
                model(**inputs)
            print(f"  sample {si + 1}/{len(samples)} len={inputs['input_ids'].shape[1]} ({time.time() - t0:.0f}s)",
                  flush=True)
    finally:
        for h in handles:
            h.remove()
        if tmp is not None:
            shutil.rmtree(tmp, ignore_errors=True)
        del model
        if tf.cuda.is_available():
            tf.cuda.empty_cache()
    return {k: v.cpu().numpy() for k, v in hess.items()}


# ---------------------------------------------------------------------- GPTQ
def gptq(W, Hs, device: str, damp: float = 0.01, blocksize: int = 128):
    """W [out,in] fp64 rotated (torch GPU); Hs fp32 Hessian. Returns int8 [-7,7] + fp32 scale."""
    tf = _torch()
    in_dim = W.shape[1]
    H = tf.from_numpy(np.ascontiguousarray(Hs)).double().to(device)
    dead = tf.diag(H) == 0
    if dead.any():
        idx = tf.arange(in_dim, device=device)[dead]
        H[idx, idx] = 1.0
    s = W.abs().amax(dim=1) / 7.0
    s[s == 0] = 1.0
    mean_diag = H.diag().mean()
    for attempt in range(5):                       # adaptive dampening: rank-deficient
        d = damp * (10.0 ** attempt) * float(mean_diag)   # calibration needs a bigger ridge
        try:
            A = H.clone()
            A[np.arange(in_dim), np.arange(in_dim)] += d
            U = tf.linalg.cholesky(tf.cholesky_inverse(tf.linalg.cholesky(A)), upper=True)
            break
        except tf._C._LinAlgError:
            if attempt == 4:
                raise
            print(f"    (dampening -> {10 ** (attempt + 1) * damp:.0e}, Hessian rank-deficient)", flush=True)
    Q = tf.empty_like(W)
    rel = 0.0
    for b0 in range(0, in_dim, blocksize):
        b1 = min(b0 + blocksize, in_dim)
        W1 = W[:, b0:b1]
        Q1 = tf.round(W1 / s[:, None]).clamp_(-7, 7)
        Err1 = (W1 - Q1 * s[:, None]) @ tf.linalg.inv(U[b0:b1, b0:b1])
        if b1 < in_dim:
            W[:, b1:] -= Err1 @ U[b0:b1, b1:]
        Q[:, b0:b1] = Q1
        rel += float(((W1 - Q1 * s[:, None]) ** 2).sum())
    assert Q.min() >= -7 and Q.max() <= 7
    return Q, s, rel


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m rcdl.llm.w4_export",
                                 description=__doc__.split("\n\n")[0])
    ap.add_argument("--checkpoint", required=True, type=pathlib.Path,
                    help="Hugging Face checkpoint directory (WeVisOne-VL-2B)")
    ap.add_argument("--images", required=True, type=pathlib.Path,
                    help="calibration image directory")
    ap.add_argument("--out", required=True, type=pathlib.Path,
                    help="output .safetensors for convert.py --precision w4 --w4-weights")
    ap.add_argument("--processor", type=pathlib.Path, default=None,
                    help="optional processor directory (default: the checkpoint; list-form "
                         "extra_special_tokens is patched in a temporary copy)")
    ap.add_argument("--samples", type=int, default=36,
                    help="calibration samples (3 per image: detection, point, ocr)")
    ap.add_argument("--smoke", action="store_true", help="2 samples only (smoke test)")
    ap.add_argument("--hess-cache", type=pathlib.Path, default=None,
                    help="npz file to reuse/store the Hessians")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda when available)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = _parser()
    args = ap.parse_args(argv)
    tf = _torch()
    convert = _convert()
    device = args.device or ("cuda" if tf.cuda.is_available() else "cpu")
    ckpt = args.checkpoint.resolve()
    cfg = json.loads((ckpt / "config.json").read_text(encoding="utf-8"))
    t = cfg["text_config"]
    H, L, I = int(t["hidden_size"]), int(t["num_hidden_layers"]), int(t["intermediate_size"])
    nh, hd = int(t["num_attention_heads"]), int(t["head_dim"])
    if H & (H - 1):
        ap.error(f"hidden size {H} is not a power of two: only WeVisOne-VL-2B's rotation is supported")
    rot = convert.Rotation(H, 0, nh * hd, I, seed=0)
    if rot.r0 != 1:
        ap.error(f"hidden size {H} has residual rotation r0={rot.r0}: only r0 == 1 is supported")
    shards = sorted(ckpt.glob("*.safetensors"))
    if not shards:
        ap.error(f"no model*.safetensors in {ckpt}")
    st = convert.SafeTensors(shards)
    n_samples = 2 if args.smoke else args.samples
    if n_samples <= 0:
        ap.error("--samples must be positive")

    if args.hess_cache and args.hess_cache.exists():
        hess = {tuple(int(a) if a.isdigit() else a for a in k.split(".", 1)): v
                for k, v in np.load(args.hess_cache).items()}
        print(f"loaded Hessian cache {args.hess_cache}", flush=True)
    else:
        hess = calibrate(ckpt, args.images, args.processor, n_samples, device)
        if args.hess_cache:
            args.hess_cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(args.hess_cache, **{f"{li}.{kind}": v for (li, kind), v in hess.items()})
            print(f"cached Hessian to {args.hess_cache}", flush=True)

    tensors = []
    report = []
    for li in range(L):
        g1 = tf.from_numpy(st.get(f"model.language_model.layers.{li}.input_layernorm.weight")).to(device).double()
        g2 = tf.from_numpy(st.get(f"model.language_model.layers.{li}.post_attention_layernorm.weight")).to(device).double()
        for kind, keys, block in (("qkv", ["q_proj", "k_proj", "v_proj"], "self_attn"),
                                  ("o", ["o_proj"], "self_attn"),
                                  ("gate_up", ["gate_proj", "up_proj"], "mlp"),
                                  ("down", ["down_proj"], "mlp")):
            Ws = [tf.from_numpy(st.get(f"model.language_model.layers.{li}.{block}.{k}.weight")).to(device).double()
                  for k in keys]
            W = tf.cat(Ws) if len(Ws) > 1 else Ws[0]
            if kind == "qkv":
                W_rot = residual_t(W * g1[None, :], -1, rot)
            elif kind == "gate_up":
                W_rot = residual_t(W * g2[None, :], -1, rot)
            elif kind == "o":
                W_rot = residual_t(online_t(W, rot.s_o), 0, rot)    # writer: Q^T (W R_o) on the out dim
            else:
                W_rot = residual_t(online_down_t(W, rot), 0, rot)   # writer: Q^T (W R_down)
            Q, s, rel = gptq(W_rot.clone(), hess[(li, kind)], device)
            err = float(tf.sqrt(rel / W_rot.pow(2).sum()))
            report.append((li, kind, err))
            offs = np.cumsum([0] + [w.shape[0] for w in Ws])
            for j, k in enumerate(keys):
                tensors.append((f"L{li}.{k}", Q[offs[j]:offs[j + 1]].cpu().numpy().astype(np.int8)))
                tensors.append((f"L{li}.{k}.scale", s[offs[j]:offs[j + 1]].cpu().numpy().astype(np.float32)))
        errs = [e for (l, k, e) in report if l == li]
        print(f"layer {li + 1}/{L}  qkv {errs[0]:.4f}  o {errs[1]:.4f}  gate_up {errs[2]:.4f}  down {errs[3]:.4f}",
              flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    convert.write_safetensors(str(args.out), tensors,
                              {"note": "GPTQ int4 export for convert --precision w4"})
    errs = np.array([r[2] for r in report])
    print(f"\nwrote {args.out}: {len(tensors)} tensors, relative reconstruction error p50 "
          f"{np.median(errs):.4f} max {errs.max():.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
