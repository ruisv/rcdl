# SPDX-License-Identifier: Apache-2.0
"""Images for a Qwen3.5 model: its vision encoder on the NPU, at one image size.

The encoder is the checkpoint's vision tower (a 12-layer ViT for 0.8B) compiled for the open NPU
backend at a fixed square size (384: 24 x 24 patches of 16 pixels, merged 2 x 2 into 144 rows of
the language model's input). An image is resized to that size, cut into the patches the tower
reads, and its rows enter the model at three rotary positions each (temporal, height, width).

Making the encoder (on a PC with torch and transformers, then the repository's NPU compiler):

    python -m rcdl.llm.vision export Qwen3.5-0.8B vision_384.onnx [--size 384]
    PYTHONPATH=scripts python -m rnpu vision_384.onnx vision_384.rnpu --precision fp16
    python -m rcdl.llm.vision attach qwen3.5-0.8b-w8 vision_384.rnpu --size 384

`attach` copies the encoder into the model directory and records it in model.json.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import Optional

import numpy as np

PATCH, MERGE, TEMPORAL = 16, 2, 2


def load_image(image, size: int) -> np.ndarray:
    """A path, a PIL image or an HxWx3 uint8 RGB array -> size x size x 3 uint8 RGB (bicubic)."""
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        Image = None
    if isinstance(image, np.ndarray):
        a = np.asarray(image)
        if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
            raise ValueError("an image array must be HxWx3 uint8 RGB")
        if a.shape[:2] == (size, size):
            return a
        if Image is not None:
            return np.asarray(Image.fromarray(a).resize((size, size), Image.BICUBIC))
        import cv2
        return cv2.resize(a, (size, size), interpolation=cv2.INTER_CUBIC)
    if Image is None:
        import cv2
        a = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if a is None:
            raise ValueError(f"cannot read image {image!r}")
        return cv2.resize(a[:, :, ::-1], (size, size), interpolation=cv2.INTER_CUBIC)
    img = image if hasattr(image, "convert") else Image.open(image)
    return np.asarray(img.convert("RGB").resize((size, size), Image.BICUBIC))


def patches(rgb: np.ndarray, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) -> np.ndarray:
    """An S x S x 3 uint8 RGB image -> the tower's input, [(S/16)^2, 1536] float32: normalised,
    repeated as two frames, cut into 16 x 16 patches ordered by 2 x 2 merge block (the order of
    Hugging Face's Qwen2-VL image processor), each flattened channel, frame, row, column."""
    s = rgb.shape[0]
    if rgb.shape != (s, s, 3) or s % (PATCH * MERGE):
        raise ValueError(f"patches: an S x S x 3 image with S a multiple of {PATCH * MERGE}")
    x = rgb.astype(np.float32) * np.float32(1 / 255)
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    x = np.broadcast_to(x.transpose(2, 0, 1)[None], (TEMPORAL, 3, s, s))  # [T, C, H, W]
    g = s // PATCH
    x = x.reshape(1, TEMPORAL, 3, g // MERGE, MERGE, PATCH, g // MERGE, MERGE, PATCH)
    x = x.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(x.reshape(g * g, 3 * TEMPORAL * PATCH * PATCH), dtype=np.float32)


def positions(size: int, start: int) -> np.ndarray:
    """The rotary positions of an image's rows, [(S/32)^2, 3] int32 (temporal, height, width):
    start, start + row, start + column over the merged grid, row by row. Text after the image
    continues at start + S/32."""
    g = size // (PATCH * MERGE)
    r, c = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    return np.ascontiguousarray(np.stack([np.zeros(g * g, np.int64), r.ravel(), c.ravel()], 1) + start,
                                dtype=np.int32)


class Vision:
    """A model directory's vision encoder (model.json "vision")."""

    def __init__(self, model_dir: str, spec: dict, core: Optional[int] = None):
        """core: the NPU core the encoder runs on (None: all three)."""
        self.spec = spec
        self.size = int(spec["size"])
        self.tokens = (self.size // (PATCH * MERGE)) ** 2
        self.image_token = int(spec["image_token"])
        self.mean, self.std = spec.get("mean", (0.5,) * 3), spec.get("std", (0.5,) * 3)
        self._path = os.path.join(model_dir, spec["file"])
        self._core = core
        self._engine = None

    @property
    def engine(self):
        if self._engine is None:
            from .. import Engine, NpuCore
            core = {None: NpuCore.CORE_0_1_2, 0: NpuCore.CORE_0, 1: NpuCore.CORE_1, 2: NpuCore.CORE_2}[self._core]
            self._engine = Engine(self._path, core)
        return self._engine

    def embed(self, image) -> np.ndarray:
        """An image (path, PIL image or RGB array) -> its rows, [tokens, hidden] float32."""
        x = patches(load_image(image, self.size), self.mean, self.std)
        out = self.engine.infer([x])[0]
        return np.ascontiguousarray(out.reshape(self.tokens, -1), dtype=np.float32)

    def positions(self, start: int) -> np.ndarray:
        return positions(self.size, start)


# ── making the encoder ───────────────────────────────────────────────────────────────
def export(ckpt: str, onnx_path: str, size: int = 384) -> None:  # pragma: no cover (torch)
    """The checkpoint's vision tower at size x size -> ONNX, over the patches (patches())."""
    import torch
    from transformers import Qwen3_5ForConditionalGeneration
    import transformers.models.qwen3_5.modeling_qwen3_5 as M

    model = Qwen3_5ForConditionalGeneration.from_pretrained(ckpt, dtype=torch.float32).eval()
    vis = model.model.visual
    grid = torch.tensor([[1, size // PATCH, size // PATCH]])
    with torch.no_grad():
        idx, wts = M.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=vis.num_grid_per_side, mode=vis.interpolation_mode,
            align_corners=vis.interpolation_align_corners, spatial_merge_size=vis.config.spatial_merge_size,
            kwargs={})
        pos = (vis.pos_embed(idx) * wts[:, :, None]).sum(1).float()
        cos, sin = vis.rotary_pos_emb(pos, M.get_vision_position_ids(grid, vis.spatial_merge_size, kwargs={}))

    def rotate_half(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((-b, a), dim=-1)

    class Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vis = vis
            p = vis.patch_embed.proj
            self.register_buffer("w", p.weight.detach().reshape(p.weight.shape[0], -1).clone())
            self.register_buffer("b", p.bias.detach().clone())
            self.register_buffer("pos", pos)
            self.register_buffer("cos", cos.float()[:, None, :])
            self.register_buffer("sin", sin.float()[:, None, :])

        def forward(self, x):
            n = x.shape[0]
            h = x @ self.w.T + self.b + self.pos
            for blk in self.vis.blocks:
                at = blk.attn
                qkv = at.qkv(blk.norm1(h)).reshape(n, 3, at.num_heads, at.head_dim)
                q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
                q = q * self.cos + rotate_half(q) * self.sin
                k = k * self.cos + rotate_half(k) * self.sin
                q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
                a = torch.softmax((q @ k.transpose(1, 2)) * at.scaling, dim=-1) @ v
                h = h + at.proj(a.transpose(0, 1).reshape(n, -1))
                h = h + blk.mlp(blk.norm2(h))
            return self.vis.merger(h)

    x = torch.zeros((size // PATCH) ** 2, 3 * TEMPORAL * PATCH * PATCH)
    torch.onnx.export(Tower().eval(), (x,), onnx_path, input_names=["patches"], output_names=["embeds"],
                      opset_version=17, dynamo=False)


def attach(model_dir: str, rnpu: str, size: int) -> dict:
    """Copies the compiled encoder into the model directory and records it in model.json."""
    mpath = os.path.join(model_dir, "model.json")
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    special = m.get("tokenizer", {}).get("special", {})
    if "<|image_pad|>" not in special:
        raise ValueError("this model's tokenizer has no <|image_pad|> token")
    if "mrope_section" not in m["config"]["attention"]:
        raise ValueError("this model.json predates images (no mrope_section): convert the model again")
    name = os.path.basename(rnpu)
    if os.path.abspath(os.path.join(model_dir, name)) != os.path.abspath(rnpu):
        shutil.copyfile(rnpu, os.path.join(model_dir, name))
    m["vision"] = {"file": name, "size": size, "patch": PATCH, "merge": MERGE, "temporal": TEMPORAL,
                   "tokens": (size // (PATCH * MERGE)) ** 2, "image_token": special["<|image_pad|>"],
                   "mean": [0.5] * 3, "std": [0.5] * 3}
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    return m["vision"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="the vision tower -> ONNX (torch, transformers)")
    e.add_argument("ckpt")
    e.add_argument("onnx")
    e.add_argument("--size", type=int, default=384)
    a = sub.add_parser("attach", help="add a compiled encoder to a converted model")
    a.add_argument("model_dir")
    a.add_argument("rnpu")
    a.add_argument("--size", type=int, default=384)
    args = ap.parse_args(argv)
    if args.size % (PATCH * MERGE):
        sys.exit(f"--size must be a multiple of {PATCH * MERGE}")
    if args.cmd == "export":
        export(args.ckpt, args.onnx, args.size)
    else:
        print(json.dumps(attach(args.model_dir, args.rnpu, args.size)))


if __name__ == "__main__":
    main()
