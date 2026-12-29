# SPDX-License-Identifier: Apache-2.0
"""NPU graph assets for baidu/Unlimited-SVG's DeepEncoder.

The vision part of Unlimited-SVG runs in two kinds of graphs on the RK3588 NPU
(fp16, RCDL's own compiler ``scripts/rnpu``):

  * every SAM ViT-B block: ``pre`` (LayerNorm1 + qkv projection) and ``post``
    (projection + residual + LayerNorm2 + MLP + residual);
  * every CLIP ViT-L/14 block: ``pre`` (LayerNorm1 + qkv projection) and
    ``post`` (out projection + residual + LayerNorm2 + MLP + residual);
  * the linear projector (2048 -> 1280).

The CPU keeps the window/global attention (with relative position bias), the
neck convolutions, the image patch extraction and the image_newline /
view_separator rows; the C++ runtime feeds the NPU graphs layer by layer.

Usage (needs torch, onnx, onnxruntime, safetensors and a sample image):

    python -m rcdl.llm.unlimited_svg_npu export-vision MODEL_DIR --image sample.png

It writes ``MODEL_DIR/vision_npu/*.rnpu``, ``manifest.json`` and records the
block in ``model.json`` (``unlimited_svg.vision_npu``) and its file hashes in
``model.json.files``.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_state(path: Path):
    try:
        import torch
        from safetensors.torch import load_file
    except Exception as e:  # pragma: no cover - environment dependent
        raise RuntimeError("export-vision needs torch and safetensors") from e
    raw = load_file(str(path))
    return {k: v.float() for k, v in raw.items()}


def _prep_image(image_path: str, torch):
    from PIL import Image, ImageOps
    import torchvision.transforms as T
    with Image.open(image_path) as im:
        if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
            rgba = im.convert("RGBA")
            white = Image.new("RGB", rgba.size, (255, 255, 255))
            white.paste(rgba, mask=rgba.getchannel("A"))
            im = white
        else:
            im = im.convert("RGB")
        im = ImageOps.pad(im, (1024, 1024), method=Image.Resampling.BICUBIC, color=(127, 127, 127))
    tf = T.Compose([T.ToTensor(), T.Normalize(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5))])
    return tf(im).unsqueeze(0)


def _ln2d(x, w, b, eps=1e-6):
    import torch
    u = x.mean(1, keepdim=True)
    s = (x - u).pow(2).mean(1, keepdim=True)
    return (x - u) / torch.sqrt(s + eps) * w[None, :, None, None] + b[None, :, None, None]


def _window_attention(qkv, rel_h, rel_w, torch):
    # qkv: [4900, 2304] (windows wr,wc; tokens row-major 14x14), 12 heads x 64
    qkv = qkv.view(25, 196, 3, 12, 64).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]  # [25,12,196,64]
    q4 = q.reshape(25, 12, 14, 14, 64)
    idx = 13 + torch.arange(14, device=q.device)[:, None] - torch.arange(14, device=q.device)[None, :]
    rh = rel_h[idx]  # [14,14,64] (qh, kh)
    rw = rel_w[idx]  # [14,14,64] (qw, kw)
    relh = torch.einsum("bhijd,ikd->bhijk", q4, rh)  # [25,12,14,14,14]
    relw = torch.einsum("bhijd,jld->bhijl", q4, rw)
    scores = torch.einsum("bhqd,bhkd->bhqk", q, k) * (64.0 ** -0.5)
    scores = scores + (relh.unsqueeze(-1) + relw.unsqueeze(-2)).reshape(25, 12, 196, 196)
    probs = torch.softmax(scores, dim=-1)
    out = torch.einsum("bhqk,bhkd->bhqd", probs, v)  # [25,12,196,64]
    return out.permute(0, 2, 1, 3).reshape(4900, 768)


def _global_attention(qkv, rel_h, rel_w, torch):
    # qkv: [4096, 2304]
    qkv = qkv.view(4096, 3, 12, 64).permute(1, 2, 0, 3)
    q, k, v = qkv[0], qkv[1], qkv[2]  # [12,4096,64]
    idx = 63 + torch.arange(64, device=q.device)[:, None] - torch.arange(64, device=q.device)[None, :]
    rh = rel_h[idx]  # [64,64,64] (qh, kh)
    rw = rel_w[idx]  # [64,64,64] (qw, kw)
    q4 = q.reshape(12, 64, 64, 64)
    # One head at a time: each head's relative-position bias and scores are 4096 x 4096.
    outs = []
    for h in range(12):
        qh = q4[h]
        relh = torch.einsum("ijd,ikd->ijk", qh, rh)
        relw = torch.einsum("ijd,jld->ijl", qh, rw)
        sc = (q[h] @ k[h].transpose(-1, -2)) * (64.0 ** -0.5)
        sc = sc + (relh.unsqueeze(-1) + relw.unsqueeze(-2)).reshape(4096, 4096)
        pr = torch.softmax(sc, dim=-1)
        outs.append(pr @ v[h])
    out = torch.stack(outs, dim=0)
    return out.permute(1, 0, 2).reshape(4096, 768)


def _clip_attention(qkv, torch):
    # qkv: [257, 3072], 16 heads x 64
    qkv = qkv.view(257, 3, 16, 64).permute(1, 2, 0, 3)
    q, k, v = qkv[0], qkv[1], qkv[2]
    scores = torch.matmul(q, k.transpose(-1, -2)) * (64.0 ** -0.5)
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v)  # [16,257,64]
    return out.permute(1, 0, 2).reshape(257, 1024)


def _reference_vision(state, x_img, torch):
    """Run the checkpoint's vision towers in float32 and capture each NPU graph's inputs."""
    import torch.nn.functional as F
    dev = x_img.device
    def T(k):
        return state[k].to(dev).contiguous()

    # ── SAM ──
    patch_w = T("model.sam_model.patch_embed.proj.weight")
    patch_b = T("model.sam_model.patch_embed.proj.bias")
    pos = T("model.sam_model.pos_embed").reshape(4096, 768)
    with torch.no_grad():
        x = F.conv2d(x_img, patch_w, patch_b, stride=16)  # [1,768,64,64]
        x = x.flatten(2).transpose(1, 2).reshape(4096, 768) + pos

    sam_caps = []  # (x_in, qkv_in, mix, x_next) for each block
    for i in range(12):
        p = f"model.sam_model.blocks.{i}."
        n1w, n1b = T(p + "norm1.weight"), T(p + "norm1.bias")
        n2w, n2b = T(p + "norm2.weight"), T(p + "norm2.bias")
        qw, qb = T(p + "attn.qkv.weight"), T(p + "attn.qkv.bias")
        pw, pb = T(p + "attn.proj.weight"), T(p + "attn.proj.bias")
        l1w, l1b = T(p + "mlp.lin1.weight"), T(p + "mlp.lin1.bias")
        l2w, l2b = T(p + "mlp.lin2.weight"), T(p + "mlp.lin2.bias")
        rel_h, rel_w = T(p + "attn.rel_pos_h"), T(p + "attn.rel_pos_w")
        with torch.no_grad():
            x_in = x.clone()
            xn = F.layer_norm(x, (768,), n1w, n1b, eps=1e-6)
            if i in (2, 5, 8, 11):
                qkv = F.linear(xn, qw, qb)
                mix = _global_attention(qkv, rel_h, rel_w, torch)
            else:
                x4 = xn.view(64, 64, 768)
                padded = F.pad(x4, (0, 0, 0, 6, 0, 6))  # [70,70,768]
                wins = padded.view(5, 14, 5, 14, 768).permute(0, 2, 1, 3, 4).reshape(4900, 768)
                qkv_w = F.linear(wins, qw, qb)
                mix_w = _window_attention(qkv_w, rel_h, rel_w, torch)
                mix = mix_w.view(5, 5, 14, 14, 768).permute(0, 2, 1, 3, 4).reshape(70, 70, 768)[:64, :64].reshape(4096, 768)
            h = x_in + F.linear(mix, pw, pb)
            xn2 = F.layer_norm(h, (768,), n2w, n2b, eps=1e-6)
            m = F.gelu(F.linear(xn2, l1w, l1b))
            x_next = h + F.linear(m, l2w, l2b)
        sam_caps.append((x_in.cpu(), mix.cpu(), x_next.cpu()))
        x = x_next

    # ── SAM neck ──
    with torch.no_grad():
        y = x.reshape(1, 64, 64, 768).permute(0, 3, 1, 2)
        y = F.conv2d(y, T("model.sam_model.neck.0.weight"))
        y = _ln2d(y, T("model.sam_model.neck.1.weight"), T("model.sam_model.neck.1.bias"))
        y = F.conv2d(y, T("model.sam_model.neck.2.weight"), padding=1)
        y = _ln2d(y, T("model.sam_model.neck.3.weight"), T("model.sam_model.neck.3.bias"))
        y = F.conv2d(y, T("model.sam_model.net_2.weight"), stride=2, padding=1)
        y = F.conv2d(y, T("model.sam_model.net_3.weight"), stride=2, padding=1)
        sam_tokens = y.flatten(2).transpose(1, 2).reshape(256, 1024)

    # ── CLIP ──
    cls = T("model.vision_model.embeddings.class_embedding")
    cpos = T("model.vision_model.embeddings.position_embedding.weight")
    prew, preb = T("model.vision_model.pre_layrnorm.weight"), T("model.vision_model.pre_layrnorm.bias")
    with torch.no_grad():
        seq = torch.empty(257, 1024, dtype=torch.float32, device=dev)
        seq[0] = cls + cpos[0]
        seq[1:] = sam_tokens + cpos[1:]
        seq = F.layer_norm(seq, (1024,), prew, preb, eps=1e-5)

    clip_caps = []
    for i in range(24):
        p = f"model.vision_model.transformer.layers.{i}."
        n1w, n1b = T(p + "layer_norm1.weight"), T(p + "layer_norm1.bias")
        n2w, n2b = T(p + "layer_norm2.weight"), T(p + "layer_norm2.bias")
        qw, qb = T(p + "self_attn.qkv_proj.weight"), T(p + "self_attn.qkv_proj.bias")
        ow, ob = T(p + "self_attn.out_proj.weight"), T(p + "self_attn.out_proj.bias")
        f1w, f1b = T(p + "mlp.fc1.weight"), T(p + "mlp.fc1.bias")
        f2w, f2b = T(p + "mlp.fc2.weight"), T(p + "mlp.fc2.bias")
        with torch.no_grad():
            x_in = seq.clone()
            xn = F.layer_norm(seq, (1024,), n1w, n1b, eps=1e-5)
            qkv = F.linear(xn, qw, qb)
            mix = _clip_attention(qkv, torch)
            h = x_in + F.linear(mix, ow, ob)
            xn2 = F.layer_norm(h, (1024,), n2w, n2b, eps=1e-5)
            m = F.linear(xn2, f1w, f1b)
            m = m * torch.sigmoid(1.702 * m)
            seq_next = h + F.linear(m, f2w, f2b)
        clip_caps.append((x_in.cpu(), mix.cpu(), seq_next.cpu()))
        seq = seq_next

    # ── projector ──
    with torch.no_grad():
        cat = torch.cat([seq[1:], sam_tokens], dim=-1)  # [256,2048]
    return sam_caps, clip_caps, cat.cpu()


def _make_modules(state, torch):
    import torch.nn as nn
    import torch.nn.functional as F

    class SamPre(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"model.sam_model.blocks.{i}."
            self.register_buffer("nw", state[p + "norm1.weight"].clone())
            self.register_buffer("nb", state[p + "norm1.bias"].clone())
            self.register_buffer("qw", state[p + "attn.qkv.weight"].clone())
            self.register_buffer("qb", state[p + "attn.qkv.bias"].clone())

        def forward(self, x):
            xn = F.layer_norm(x, (768,), self.nw, self.nb, eps=1e-6)
            return F.linear(xn, self.qw, self.qb)

    class SamPost(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"model.sam_model.blocks.{i}."
            self.register_buffer("pw", state[p + "attn.proj.weight"].clone())
            self.register_buffer("pb", state[p + "attn.proj.bias"].clone())
            self.register_buffer("nw", state[p + "norm2.weight"].clone())
            self.register_buffer("nb", state[p + "norm2.bias"].clone())
            self.register_buffer("l1w", state[p + "mlp.lin1.weight"].clone())
            self.register_buffer("l1b", state[p + "mlp.lin1.bias"].clone())
            self.register_buffer("l2w", state[p + "mlp.lin2.weight"].clone())
            self.register_buffer("l2b", state[p + "mlp.lin2.bias"].clone())

        def forward(self, x, mix):
            h = x + F.linear(mix, self.pw, self.pb)
            xn = F.layer_norm(h, (768,), self.nw, self.nb, eps=1e-6)
            m = F.gelu(F.linear(xn, self.l1w, self.l1b))
            return h + F.linear(m, self.l2w, self.l2b)

    class ClipBlock(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"model.vision_model.transformer.layers.{i}."
            self.register_buffer("n1w", state[p + "layer_norm1.weight"].clone())
            self.register_buffer("n1b", state[p + "layer_norm1.bias"].clone())
            self.register_buffer("n2w", state[p + "layer_norm2.weight"].clone())
            self.register_buffer("n2b", state[p + "layer_norm2.bias"].clone())
            self.register_buffer("qw", state[p + "self_attn.qkv_proj.weight"].clone())
            self.register_buffer("qb", state[p + "self_attn.qkv_proj.bias"].clone())
            self.register_buffer("ow", state[p + "self_attn.out_proj.weight"].clone())
            self.register_buffer("ob", state[p + "self_attn.out_proj.bias"].clone())
            self.register_buffer("f1w", state[p + "mlp.fc1.weight"].clone())
            self.register_buffer("f1b", state[p + "mlp.fc1.bias"].clone())
            self.register_buffer("f2w", state[p + "mlp.fc2.weight"].clone())
            self.register_buffer("f2b", state[p + "mlp.fc2.bias"].clone())

        def forward(self, x):  # x: [1, 257, 1024]
            xn = F.layer_norm(x, (1024,), self.n1w, self.n1b, eps=1e-5)
            qkv = F.linear(xn, self.qw, self.qb)  # [1, 257, 3072]
            qkv = qkv.reshape(1, 257, 3, 16, 64).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]  # [1, 16, 257, 64]
            scores = torch.matmul(q, k.transpose(-1, -2)) * (64.0 ** -0.5)
            probs = torch.softmax(scores, dim=-1)
            attn = torch.matmul(probs, v)
            attn = attn.permute(0, 2, 1, 3).reshape(1, 257, 1024)
            h = x + F.linear(attn, self.ow, self.ob)
            xn2 = F.layer_norm(h, (1024,), self.n2w, self.n2b, eps=1e-5)
            m = F.linear(xn2, self.f1w, self.f1b)
            m = m * torch.sigmoid(1.702 * m)
            return h + F.linear(m, self.f2w, self.f2b)

    class Projector(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("w", state["model.projector.layers.weight"].clone())
            self.register_buffer("b", state["model.projector.layers.bias"].clone())

        def forward(self, x):
            return F.linear(x, self.w, self.b)

    return SamPre, SamPost, ClipBlock, Projector


def _compile_rnpu(onnx_path: Path, rnpu_path: Path, sample_path: Path, scripts_dir: Path):
    env = os.environ.copy()
    pp = str(scripts_dir)
    env["PYTHONPATH"] = pp + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    proc = subprocess.run(
        [sys.executable, "-m", "rnpu", str(onnx_path), str(rnpu_path),
         "--precision", "fp16", "--sample", str(sample_path)],
        env=env, text=True, capture_output=True)
    if proc.returncode != 0:
        raise RuntimeError(f"rnpu failed for {onnx_path.name}:\n{proc.stdout}\n{proc.stderr}")
    summary = ""
    for line in (proc.stdout + proc.stderr).splitlines():
        if line.startswith("rnpu:"):
            summary = line
    return summary


def export_vision(model_dir: str, image: str, out_name: str = "vision_npu", jobs: int = 4,
                  keep_tmp: bool = False, scripts_dir: str | None = None) -> dict:
    import torch
    model_path = Path(model_dir)
    state = _load_state(model_path / "vision.safetensors")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_img = _prep_image(image, torch).to(dev)
    with torch.no_grad():
        sam_caps, clip_caps, proj_input = _reference_vision(state, x_img, torch)
        SamPre, SamPost, ClipBlock, Projector = _make_modules(state, torch)
        proj_mod = Projector().eval()
        with torch.no_grad():
            proj_ref = proj_mod(proj_input).numpy()

    # Move weights to CPU float32 for ONNX export and recreate the modules there.
    state_cpu = {k: v.cpu() for k, v in state.items()}
    SamPre, SamPost, ClipBlock, Projector = _make_modules(state_cpu, torch)

    out_dir = model_path / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="unlimited_svg_npu_", dir=str(out_dir)))
    tasks = []  # (rnpu filename, onnx path, sample path, kind, index)
    try:
        def prep(name, module, inputs, pos_ref=None):
            module = module.eval()
            in_names = [f"in{i}" for i in range(len(inputs))]
            onnx_path = tmp / f"{name}.onnx"
            if len(inputs) == 1:
                torch.onnx.export(module, (inputs[0],), str(onnx_path), input_names=in_names,
                                  output_names=["out"], opset_version=17, dynamo=False)
            else:
                torch.onnx.export(module, tuple(inputs), str(onnx_path), input_names=in_names,
                                  output_names=["out"], opset_version=17, dynamo=False)
            sample_path = tmp / f"{name}_sample.npz"
            np.savez(sample_path, **{f"in{i}": np.ascontiguousarray(t.detach().cpu().numpy().astype(np.float32))
                                     for i, t in enumerate(inputs)})
            if pos_ref is not None:
                with torch.no_grad():
                    got = module(*inputs).detach().cpu().numpy()
                if got.shape != pos_ref.shape or not np.allclose(got, pos_ref, rtol=1e-3, atol=2e-3):
                    d = float(np.max(np.abs(got - pos_ref))) if got.shape == pos_ref.shape else float("nan")
                    raise RuntimeError(f"{name}: torch module differs from reference forward (max {d})")
            tasks.append((f"{name}.rnpu", onnx_path, sample_path))

        for i in range(12):
            x_in, mix, x_next = sam_caps[i]
            x_in = torch.from_numpy(np.ascontiguousarray(x_in.numpy()))
            mix = torch.from_numpy(np.ascontiguousarray(mix.numpy()))
            x_next = x_next.numpy()
            prep(f"sam_pre_{i:02d}", SamPre(i), (x_in,))
            prep(f"sam_post_{i:02d}", SamPost(i), (x_in, mix), x_next)
        for i in range(24):
            x_in, _mix, x_next = clip_caps[i]
            x3 = torch.from_numpy(np.ascontiguousarray(x_in.numpy()[None, :, :]))
            y3 = x_next.numpy()[None, :, :]
            prep(f"clip_block_{i:02d}", ClipBlock(i), (x3,), y3)
        pin = torch.from_numpy(np.ascontiguousarray(proj_input.numpy()))
        prep("projector", Projector(), (pin,), proj_ref)

        scripts = Path(scripts_dir) if scripts_dir else Path(__file__).resolve().parents[3] / "scripts"
        summaries = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            futs = {}
            for rnpu_name, onnx_path, sample_path in tasks:
                fut = ex.submit(_compile_rnpu, onnx_path, out_dir / rnpu_name, sample_path, scripts)
                futs[fut] = rnpu_name
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                name = futs[fut]
                summaries[name] = fut.result()
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"compiled {done}/{len(tasks)}", file=sys.stderr, flush=True)
        for name, s in summaries.items():
            if s and "cpu:" in s:
                cpu = s.split("cpu:", 1)[1].split(";", 1)[0]
                extra = cpu.replace("CpuToNpu", "").replace("NpuToCpu", "")
                if any(ch.isalpha() for ch in extra):
                    print(f"warning: {name}: {s}", file=sys.stderr)
    finally:
        if not keep_tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    manifest = {
        "format": "rcdl-unlimited-svg-vision-npu",
        "version": 1,
        "precision": "fp16",
        "sam": {"blocks": 12,
                "pre": [f"sam_pre_{i:02d}.rnpu" for i in range(12)],
                "post": [f"sam_post_{i:02d}.rnpu" for i in range(12)]},
        "clip": {"blocks": 24, "files": [f"clip_block_{i:02d}.rnpu" for i in range(24)]},
        "projector": "projector.rnpu",
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    keep_names = set(manifest["sam"]["pre"] + manifest["sam"]["post"] + manifest["clip"]["files"] + [manifest["projector"]])
    for old in out_dir.glob("*.rnpu"):
        if old.name not in keep_names:
            old.unlink()

    # Record in model.json and hash every asset.
    mp = model_path / "model.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    u = m.setdefault("unlimited_svg", {})
    u["vision_npu"] = {"dir": out_name, "format": manifest["format"], "version": 1,
                       "precision": "fp16", "sam_blocks": 12, "clip_blocks": 24,
                       "projector": "projector.rnpu"}
    files = {k: v for k, v in m.get("files", {}).items() if not k.startswith(out_name + "/")}
    for f in sorted(out_dir.iterdir()):
        if f.is_file():
            files[f"{out_name}/{f.name}"] = _sha256(f)
    m["files"] = files
    mp.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest



# ---------------------------------------------------------------------------
# Text prefill NPU graphs: static token-wise projections/MLPs (M = 276 tokens).

TEXT_PREFILL_TOKENS = 276


def _st_reader(path: Path):
    """Read selected tensors from a safetensors file without loading the whole file."""
    import mmap
    import struct
    import torch
    f = open(path, "rb")
    n = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(n))
    data_start = 8 + n
    mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    dt = {"I8": np.int8, "F32": np.float32, "BF16": np.uint16, "F16": np.uint16}

    def get_i8_f32(name):
        meta = header[name]
        if meta["dtype"] != "I8":
            raise RuntimeError(f"{name}: I8 expected, got {meta['dtype']}")
        shape = [int(x) for x in meta["shape"]]
        a, b = meta["data_offsets"]
        arr = np.frombuffer(mm, dtype=np.int8, count=b - a, offset=data_start + a).reshape(shape).copy()
        return torch.from_numpy(arr.astype(np.float32))
    return f, mm, header, get_i8_f32


def _text_linear(state_get, prefix):
    import torch
    q = state_get(prefix)  # [out, in] float32
    return q


class _TextLayerReader:
    def __init__(self, text_path: Path):
        self.text_path = text_path

    def load(self):
        import torch
        f, mm, header, get_i8 = _st_reader(self.text_path)
        self._f, self._mm, self._header = f, mm, header
        self._get_i8 = get_i8
        self._cache = {}

    def close(self):
        try:
            self._mm.close()
        finally:
            self._f.close()

    def qmat_t(self, name):
        # int8 [out, in] * scale [out] -> float32 [out, in]
        import torch
        if name in self._cache:
            return self._cache[name]
        q = self._get_i8(name)
        sc = self.scale(name + ".scale")
        w = q * sc[:, None]
        self._cache[name] = w
        return w

    def scale(self, name):
        import torch
        meta = self._header[name]
        if meta["dtype"] != "F32":
            raise RuntimeError(f"{name}: F32 expected")
        shape = [int(x) for x in meta["shape"]]
        a, b = meta["data_offsets"]
        arr = np.frombuffer(self._mm, dtype=np.float32, count=(b - a) // 4, offset=8 + self._hdr_len() + a).reshape(shape).copy()
        return torch.from_numpy(arr)

    def _hdr_len(self):
        import struct
        # data_start - 8; header length is the first uint64
        cur = self._mm[:8]
        return struct.unpack("<Q", cur)[0]


def _make_text_modules(reader):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class QKV(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"layers.{i}.attn."
            w = torch.cat([reader.qmat_t(p + "q"), reader.qmat_t(p + "k"), reader.qmat_t(p + "v")], dim=0)
            self.register_buffer("w", w.contiguous())

        def forward(self, x):
            return F.linear(x, self.w)

    class OProj(nn.Module):
        def __init__(self, i):
            super().__init__()
            self.register_buffer("w", reader.qmat_t(f"layers.{i}.attn.o").contiguous())

        def forward(self, x):
            return F.linear(x, self.w)

    class Shared(nn.Module):
        def __init__(self, i):
            super().__init__()
            p = f"layers.{i}.shared."
            self.register_buffer("gw", reader.qmat_t(p + "gate").contiguous())
            self.register_buffer("uw", reader.qmat_t(p + "up").contiguous())
            self.register_buffer("dw", reader.qmat_t(p + "down").contiguous())

        def forward(self, x):
            g = F.silu(F.linear(x, self.gw))
            u = F.linear(x, self.uw)
            return F.linear(g * u, self.dw)

    class Dense(nn.Module):
        def __init__(self):
            super().__init__()
            p = "layers.0.dense."
            self.register_buffer("gw", reader.qmat_t(p + "gate").contiguous())
            self.register_buffer("uw", reader.qmat_t(p + "up").contiguous())
            self.register_buffer("dw", reader.qmat_t(p + "down").contiguous())

        def forward(self, x):
            g = F.silu(F.linear(x, self.gw))
            u = F.linear(x, self.uw)
            return F.linear(g * u, self.dw)

    return QKV, OProj, Shared, Dense


def _load_prefill_samples(samples_dir: str | None, torch):
    rng = np.random.default_rng(0)
    def one(kind, layer):
        if samples_dir:
            p = Path(samples_dir) / f"{kind}_{layer:02d}.bin"
            a = np.fromfile(p, dtype=np.float32)
            if a.size != TEXT_PREFILL_TOKENS * 1280:
                raise RuntimeError(f"{p}: expected {TEXT_PREFILL_TOKENS * 1280} floats, got {a.size}")
            a = a.reshape(TEXT_PREFILL_TOKENS, 1280)
        else:
            a = rng.standard_normal((TEXT_PREFILL_TOKENS, 1280)).astype(np.float32)
        return torch.from_numpy(np.ascontiguousarray(a))
    return one


def export_text(model_dir: str, samples_dir: str | None = None, out_name: str = "text_npu", jobs: int = 4,
                keep_tmp: bool = False, scripts_dir: str | None = None) -> dict:
    """Compile the static text prefill graphs: qkv/o projections (12 layers), shared experts
    (11 layers) and the dense first-layer MLP. They run on NPU fp16 for 276-token chunks."""
    import torch
    model_path = Path(model_dir)
    reader = _TextLayerReader(model_path / "text.safetensors")
    reader.load()
    out_dir = model_path / out_name
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="unlimited_svg_text_npu_", dir=str(out_dir)))
    tasks = []
    try:
        QKV, OProj, Shared, Dense = _make_text_modules(reader)
        one = _load_prefill_samples(samples_dir, torch)

        def prep(name, module, sample):
            module = module.eval()
            onnx_path = tmp / f"{name}.onnx"
            torch.onnx.export(module, (sample,), str(onnx_path), input_names=["in0"], output_names=["out"],
                              opset_version=17, dynamo=False)
            sample_path = tmp / f"{name}_sample.npz"
            np.savez(sample_path, in0=np.ascontiguousarray(sample.detach().cpu().numpy().astype(np.float32)))
            tasks.append((f"{name}.rnpu", onnx_path, sample_path))

        for i in range(12):
            prep(f"qkv_{i:02d}", QKV(i), one("xnorm", i))
            prep(f"o_{i:02d}", OProj(i), one("mix", i))
        for i in range(1, 12):
            prep(f"shared_{i:02d}", Shared(i), one("postnorm", i))
        prep("dense_mlp", Dense(), one("postnorm", 0))
        reader.close()

        scripts = Path(scripts_dir) if scripts_dir else Path(__file__).resolve().parents[3] / "scripts"
        summaries = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, jobs)) as ex:
            futs = {ex.submit(_compile_rnpu, onnx_path, out_dir / rnpu_name, sample_path, scripts): rnpu_name
                    for rnpu_name, onnx_path, sample_path in tasks}
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                name = futs[fut]
                summaries[name] = fut.result()
                done += 1
                if done % 10 == 0 or done == len(tasks):
                    print(f"compiled {done}/{len(tasks)}", file=sys.stderr, flush=True)
        for name, sm in summaries.items():
            if sm and "cpu:" in sm:
                cpu = sm.split("cpu:", 1)[1].split(";", 1)[0]
                extra = cpu.replace("CpuToNpu", "").replace("NpuToCpu", "")
                if any(ch.isalpha() for ch in extra):
                    print(f"warning: {name}: {sm}", file=sys.stderr)
    finally:
        try:
            reader.close()
        except Exception:
            pass
        if not keep_tmp:
            shutil.rmtree(tmp, ignore_errors=True)

    manifest = {
        "format": "rcdl-unlimited-svg-text-npu",
        "version": 1,
        "precision": "fp16",
        "prefill_tokens": TEXT_PREFILL_TOKENS,
        "attn_qkv": [f"qkv_{i:02d}.rnpu" for i in range(12)],
        "attn_o": [f"o_{i:02d}.rnpu" for i in range(12)],
        "shared": [f"shared_{i:02d}.rnpu" for i in range(1, 12)],
        "dense": "dense_mlp.rnpu",
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    keep_names = set(manifest["attn_qkv"] + manifest["attn_o"] + manifest["shared"] + [manifest["dense"]])
    for old in out_dir.glob("*.rnpu"):
        if old.name not in keep_names:
            old.unlink()

    mp = model_path / "model.json"
    m = json.loads(mp.read_text(encoding="utf-8"))
    u = m.setdefault("unlimited_svg", {})
    u["text_npu"] = {"dir": out_name, "format": manifest["format"], "version": 1,
                     "precision": "fp16", "prefill_tokens": TEXT_PREFILL_TOKENS,
                     "attn_qkv": 12, "attn_o": 12, "shared": 11, "dense": "dense_mlp.rnpu"}
    files = {k: v for k, v in m.get("files", {}).items() if not k.startswith(out_name + "/")}
    for f in sorted(out_dir.iterdir()):
        if f.is_file():
            files[f"{out_name}/{f.name}"] = _sha256(f)
    m["files"] = files
    mp.write_text(json.dumps(m, indent=1, ensure_ascii=False), encoding="utf-8")
    return manifest


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m rcdl.llm.unlimited_svg_npu")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ev = sub.add_parser("export-vision", help="compile DeepEncoder NPU graphs into MODEL_DIR/vision_npu")
    ev.add_argument("model_dir")
    ev.add_argument("--image", required=True, help="representative 1024x1024 sample image")
    ev.add_argument("--out-name", default="vision_npu")
    ev.add_argument("--jobs", type=int, default=4)
    ev.add_argument("--keep-tmp", action="store_true")
    ev.add_argument("--scripts-dir", default=None)
    et = sub.add_parser("export-text", help="compile text prefill NPU graphs into MODEL_DIR/text_npu")
    et.add_argument("model_dir")
    et.add_argument("--samples-dir", default=None,
                    help="optional dumped prefill activations (xnorm_XX.bin/mix_XX.bin/postnorm_XX.bin)")
    et.add_argument("--out-name", default="text_npu")
    et.add_argument("--jobs", type=int, default=4)
    et.add_argument("--keep-tmp", action="store_true")
    et.add_argument("--scripts-dir", default=None)
    args = ap.parse_args(argv)
    if args.cmd == "export-vision":
        export_vision(args.model_dir, args.image, args.out_name, args.jobs, args.keep_tmp, args.scripts_dir)
        print("vision NPU graphs written to", Path(args.model_dir) / args.out_name)
    elif args.cmd == "export-text":
        export_text(args.model_dir, args.samples_dir, args.out_name, args.jobs, args.keep_tmp, args.scripts_dir)
        print("text NPU graphs written to", Path(args.model_dir) / args.out_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
