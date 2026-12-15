# SPDX-License-Identifier: Apache-2.0
"""Images for a Qwen3.5 model: its vision encoder on the NPU, at the image's own aspect ratio.

The encoder is the checkpoint's vision tower (a 12-layer ViT for 0.8B) compiled for the open NPU
backend over a fixed number of 16 x 16 patches (576: a 384 x 384 image's worth). An image is
resized the way Hugging Face's Qwen2-VL image processor resizes it (smart_resize: sides a
multiple of 32, aspect ratio kept, at most 576 patches), cut into patches, padded to 576; the
padding is masked out of the attention, so it changes nothing. Every 2 x 2 patches become one row
of the language model's input, at three rotary positions (temporal, height, width).

Making the encoder (on a PC with torch and transformers, then the repository's NPU compiler):

    python -m rcdl.llm.vision export Qwen3.5-0.8B out/   # out/vision_576.onnx, .npz, _sample.npz
    PYTHONPATH=scripts python -m rnpu out/vision_576.onnx out/vision_576.rnpu --precision fp16 \
        --sample out/vision_576_sample.npz
    python -m rcdl.llm.vision attach qwen3.5-0.8b-w8 out/vision_576.rnpu

`attach` copies the encoder (and the .npz beside it: the learned position table and the rotary
frequencies) into the model directory and records it in model.json.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
from typing import Optional, Tuple

import numpy as np

PATCH, MERGE, TEMPORAL = 16, 2, 2
FACTOR = PATCH * MERGE  # an image's sides are a multiple of this
MASKED = -30000.0       # added to the attention scores of padding patches


def smart_resize(height: int, width: int, min_pixels: int, max_pixels: int, factor: int = FACTOR) -> Tuple[int, int]:
    """The size Hugging Face's Qwen2-VL image processor resizes an image to: sides a multiple of
    factor, the aspect ratio kept as closely as that allows, min_pixels <= H x W <= max_pixels."""
    if height <= 0 or width <= 0:
        raise ValueError(f"an image's sides must be positive ({width} x {height})")
    if max_pixels < factor * factor:
        raise ValueError(f"max_pixels ({max_pixels}) must be at least {factor * factor}")
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"an image's aspect ratio must be under 200 ({width} x {height})")
    lo = min(min_pixels, max_pixels)
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h = max(factor, math.floor(height / beta / factor) * factor)
        w = max(factor, math.floor(width / beta / factor) * factor)
    elif h * w < lo:
        beta = math.sqrt(lo / (height * width))
        h = math.ceil(height * beta / factor) * factor
        w = math.ceil(width * beta / factor) * factor
    if h * w > max_pixels:
        # Clamping the shorter side up to `factor` (or rounding up to `min_pixels`) can push the
        # product past `max_pixels` on extreme aspect ratios: trim the longer side to fit (and,
        # with max_pixels under 2 * factor**2, the shorter one too).
        short = min(h, w, max_pixels // (factor * factor) * factor)
        long = max(factor, max_pixels // (short * factor) * factor)
        h, w = (long, short) if h >= w else (short, long)
    return h, w


def load_image(image) -> np.ndarray:
    """A path, a PIL image or an HxWx3 uint8 RGB array -> HxWx3 uint8 RGB."""
    if isinstance(image, np.ndarray):
        a = np.asarray(image)
        if a.ndim != 3 or a.shape[2] != 3 or a.dtype != np.uint8:
            raise ValueError("an image array must be HxWx3 uint8 RGB")
        return a
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        import cv2
        a = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if a is None:
            raise ValueError(f"cannot read image {image!r}")
        return np.ascontiguousarray(a[:, :, ::-1])
    img = image if hasattr(image, "convert") else Image.open(image)
    return np.asarray(img.convert("RGB"))


def resize(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    """HxWx3 uint8 RGB -> height x width (bicubic; PIL's when it is installed)."""
    if rgb.shape[:2] == (height, width):
        return rgb
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        import cv2
        return cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC)
    return np.asarray(Image.fromarray(rgb).resize((width, height), Image.BICUBIC))


def grid(shape) -> Tuple[int, int]:
    """An image's (resized: sides a multiple of 32) patch grid, rows x columns."""
    h, w = shape[0], shape[1]
    if h % FACTOR or w % FACTOR:
        raise ValueError(f"an encoder image's sides are a multiple of {FACTOR} ({w} x {h})")
    return h // PATCH, w // PATCH


def patches(rgb: np.ndarray, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) -> np.ndarray:
    """An H x W x 3 uint8 RGB image (sides a multiple of 32) -> the tower's input,
    [(H/16)(W/16), 1536] float32: normalised, repeated as two frames, cut into 16 x 16 patches
    ordered by 2 x 2 merge block (the order of Hugging Face's Qwen2-VL image processor), each
    flattened channel, frame, row, column."""
    gh, gw = grid(rgb.shape)
    x = rgb.astype(np.float32) * np.float32(1 / 255)
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    x = np.broadcast_to(x.transpose(2, 0, 1)[None], (TEMPORAL, 3) + rgb.shape[:2])  # [T, C, H, W]
    x = x.reshape(TEMPORAL, 3, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.transpose(2, 5, 3, 6, 1, 0, 4, 7)
    return np.ascontiguousarray(x.reshape(gh * gw, 3 * TEMPORAL * PATCH * PATCH), dtype=np.float32)


def patch_rows_cols(gh: int, gw: int) -> Tuple[np.ndarray, np.ndarray]:
    """Each patch's row and column in the grid, in merge-block order."""
    r, c = np.meshgrid(np.arange(gh), np.arange(gw), indexing="ij")
    blk = (gh // MERGE, MERGE, gw // MERGE, MERGE)
    return r.reshape(blk).transpose(0, 2, 1, 3).ravel(), c.reshape(blk).transpose(0, 2, 1, 3).ravel()


def pos_embed(table: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """The learned position table (side x side rows) resampled to a gh x gw grid, bilinear with
    aligned corners, in merge-block order: [gh * gw, dim] float32 (as the checkpoint does)."""
    side = int(round(math.sqrt(table.shape[0])))
    rows, cols = patch_rows_cols(gh, gw)

    def taps(index, size):
        src = index.astype(np.float32) * np.float32(side - 1) / np.float32(max(size - 1, 1))
        lo = np.floor(src)
        off = np.arange(2)
        t = lo.astype(np.int64)[:, None] + off
        wgt = np.clip(1 - np.abs(src[:, None] - lo[:, None] - off), 0, None).astype(np.float32)
        return np.clip(t, 0, side - 1), wgt

    ht, hw = taps(rows, gh)
    wt, ww = taps(cols, gw)
    idx = (ht[:, :, None] * side + wt[:, None, :]).reshape(-1, 4)
    wgt = (hw[:, :, None] * ww[:, None, :]).reshape(-1, 4)
    return (table[idx] * wgt[:, :, None]).sum(1, dtype=np.float32)


def rotary(inv_freq: np.ndarray, gh: int, gw: int) -> Tuple[np.ndarray, np.ndarray]:
    """The tower's 2D rotary tables for a gh x gw grid, [gh * gw, head_dim] each: the row's
    angles, then the column's, twice."""
    rows, cols = patch_rows_cols(gh, gw)
    inv = np.asarray(inv_freq, np.float32)
    f = np.concatenate([rows[:, None].astype(np.float32) * inv, cols[:, None].astype(np.float32) * inv], 1)
    f = np.concatenate([f, f], 1)
    return np.cos(f).astype(np.float32), np.sin(f).astype(np.float32)


def grid_tables(pos_table: np.ndarray, inv_freq: np.ndarray, gh: int, gw: int) -> tuple:
    """A grid's position embedding and rotary cos and sin (what encoder_inputs needs of it)."""
    return (pos_embed(pos_table, gh, gw),) + rotary(inv_freq, gh, gw)


def encoder_inputs(rgb: np.ndarray, pos_table: np.ndarray, inv_freq: np.ndarray, capacity: int,
                   mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5), tables: Optional[tuple] = None) -> list:
    """A prepared image (sides a multiple of 32) -> the encoder's inputs, each padded to
    `capacity` patches: patches, position embedding, rotary cos and sin ([capacity, 1, head_dim]),
    attention mask ([1, 1, capacity]: 0 for the image's patches, MASKED for the padding).
    tables: the grid's grid_tables, when they are at hand."""
    gh, gw = grid(rgb.shape)
    n = gh * gw
    if n > capacity:
        raise ValueError(f"{rgb.shape[1]} x {rgb.shape[0]} is past the encoder's {capacity} patches")
    x = np.zeros((capacity, 3 * TEMPORAL * PATCH * PATCH), np.float32)
    x[:n] = patches(rgb, mean, std)
    p, c, s = tables if tables is not None else grid_tables(pos_table, inv_freq, gh, gw)
    pos = np.zeros((capacity, pos_table.shape[1]), np.float32)
    pos[:n] = p
    cos = np.ones((capacity, 1, c.shape[1]), np.float32)
    sin = np.zeros((capacity, 1, s.shape[1]), np.float32)
    cos[:n, 0], sin[:n, 0] = c, s
    mask = np.zeros((1, 1, capacity), np.float32)
    mask[..., n:] = MASKED
    return [x, pos, cos, sin, mask]


def positions(shape, start: int) -> np.ndarray:
    """The rotary positions of an image's rows in the language model, [(H/32)(W/32), 3] int32
    (temporal, height, width): start, start + row, start + column over the merged grid, row by
    row. Text after the image continues at start + max(H, W) / 32."""
    gh, gw = grid(shape)
    r, c = np.meshgrid(np.arange(gh // MERGE), np.arange(gw // MERGE), indexing="ij")
    p = np.stack([np.zeros(r.size, np.int64), r.ravel(), c.ravel()], 1) + start
    return np.ascontiguousarray(p, dtype=np.int32)


class Vision:
    """A model directory's vision encoder (model.json "vision")."""

    def __init__(self, model_dir: str, spec: dict, core: Optional[int] = None):
        """core: the NPU core the encoder runs on (None: all three)."""
        if "patches" not in spec:
            raise ValueError("this model's vision encoder is of an older, fixed-size kind: "
                             "export and attach it again (python -m rcdl.llm.vision)")
        self.spec = spec
        self.capacity = int(spec["patches"])
        self.min_pixels, self.max_pixels = int(spec["min_pixels"]), int(spec["max_pixels"])
        self.image_token = int(spec["image_token"])
        self.mean, self.std = spec.get("mean", (0.5,) * 3), spec.get("std", (0.5,) * 3)
        tables = np.load(os.path.join(model_dir, spec["tables"]))
        self._pos, self._inv_freq = tables["pos_embed"].astype(np.float32), tables["inv_freq"]
        self._path = os.path.join(model_dir, spec["file"])
        self._core = core
        self._engine = None
        self._grids = {}  # (rows, columns) -> grid_tables (a few image sizes recur)

    @property
    def engine(self):
        if self._engine is None:
            from .. import Engine, NpuCore
            core = {None: NpuCore.CORE_0_1_2, 0: NpuCore.CORE_0, 1: NpuCore.CORE_1, 2: NpuCore.CORE_2}[self._core]
            self._engine = Engine(self._path, core)
        return self._engine

    def prepare(self, image) -> np.ndarray:
        """An image (path, PIL image or RGB array) -> the encoder's view of it: resized to
        smart_resize's size (sides a multiple of 32, aspect ratio kept, at most `capacity`
        patches), HxWx3 uint8 RGB."""
        rgb = load_image(image)
        h, w = smart_resize(rgb.shape[0], rgb.shape[1], self.min_pixels, self.max_pixels)
        if (h // PATCH) * (w // PATCH) > self.capacity:  # (only past the processor's own limits)
            h, w = smart_resize(rgb.shape[0], rgb.shape[1], FACTOR * FACTOR, self.capacity * PATCH * PATCH)
        return resize(rgb, h, w)

    def tokens(self, shape) -> int:
        """How many rows of the language model's input a prepared image of this shape becomes."""
        gh, gw = grid(shape)
        return gh * gw // (MERGE * MERGE)

    def inputs(self, rgb: np.ndarray) -> list:
        """A prepared image -> the encoder's inputs (encoder_inputs)."""
        g = grid(rgb.shape)
        t = self._grids.get(g)
        if t is None:
            t = self._grids[g] = grid_tables(self._pos, self._inv_freq, *g)
            while len(self._grids) > 8:
                self._grids.pop(next(iter(self._grids)))
        return encoder_inputs(rgb, self._pos, self._inv_freq, self.capacity, self.mean, self.std, t)

    def embed(self, rgb: np.ndarray) -> np.ndarray:
        """A prepared image -> its rows, [tokens, hidden] float32."""
        out = np.asarray(self.engine.infer(self.inputs(rgb))[0])
        out = out.reshape(self.capacity // (MERGE * MERGE), -1)
        return np.ascontiguousarray(out[:self.tokens(rgb.shape)], dtype=np.float32)

    def positions(self, shape, start: int) -> np.ndarray:
        return positions(shape, start)


# ── making the encoder ───────────────────────────────────────────────────────────────
def tower(vis):  # pragma: no cover (torch)
    """A checkpoint's vision tower (transformers' model.model.visual) as the graph the NPU runs:
    forward(patches, pos, cos, sin, mask) -> rows, the inputs those of Vision.inputs."""
    import torch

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

        def forward(self, x, pos, cos, sin, mask):
            n = x.shape[0]
            h = x @ self.w.T + self.b + pos
            for blk in self.vis.blocks:
                at = blk.attn
                qkv = at.qkv(blk.norm1(h)).reshape(n, 3, at.num_heads, at.head_dim)
                q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
                q = q * cos + rotate_half(q) * sin
                k = k * cos + rotate_half(k) * sin
                q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
                a = torch.softmax((q @ k.transpose(1, 2)) * at.scaling + mask, dim=-1) @ v
                h = h + at.proj(a.transpose(0, 1).reshape(n, -1))
                h = h + blk.mlp(blk.norm2(h))
            return self.vis.merger(h)

    if not (vis.interpolation_mode == "bilinear" and vis.interpolation_align_corners):
        raise ValueError("the tower's position table is not resampled bilinear with aligned corners")
    return Tower().eval()


def export(ckpt: str, out_dir: str, capacity: int = 576) -> str:  # pragma: no cover (torch)
    """The checkpoint's vision tower over `capacity` patches -> out_dir/vision_<capacity>.onnx
    (inputs: patches, position embedding, rotary cos and sin, attention mask) and the tables
    Vision.inputs needs -> out_dir/vision_<capacity>.npz."""
    import torch
    from transformers import Qwen3_5ForConditionalGeneration

    model = Qwen3_5ForConditionalGeneration.from_pretrained(ckpt, dtype=torch.float32).eval()
    vis = model.model.visual
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"vision_{capacity}")
    dim, hd = vis.config.hidden_size, vis.config.hidden_size // vis.config.num_heads
    args = (torch.zeros(capacity, 3 * TEMPORAL * PATCH * PATCH), torch.zeros(capacity, dim),
            torch.ones(capacity, 1, hd), torch.zeros(capacity, 1, hd), torch.zeros(1, 1, capacity))
    torch.onnx.export(tower(vis), args, stem + ".onnx", input_names=["patches", "pos", "cos", "sin", "mask"],
                      output_names=["embeds"], opset_version=17, dynamo=False)
    table = vis.pos_embed.weight.detach().float().numpy()
    inv = vis.rotary_pos_emb.inv_freq.detach().float().numpy()
    np.savez(stem + ".npz", pos_embed=table, inv_freq=inv, patches=np.int64(capacity))
    # The compiler's sample (--sample), which it sets the fp16 ranges by: random patches, the
    # tables and the mask of a 4:3 image's grid (padded). Random tables instead cost the
    # encoder's rows a cosine of 0.993 against float32, where these give 0.9995.
    h, w = smart_resize(480, 640, FACTOR * FACTOR, capacity * PATCH * PATCH)
    x = encoder_inputs(np.zeros((h, w, 3), np.uint8), table, inv, capacity)
    x[0] = np.random.default_rng(0).standard_normal(x[0].shape).astype(np.float32)
    np.savez(stem + "_sample.npz", **{f"in{k}": a for k, a in enumerate(x)})
    return stem + ".onnx"


def attach(model_dir: str, rnpu: str, min_pixels: int = 65536, max_pixels: Optional[int] = None) -> dict:
    """Copies the compiled encoder and its tables (the .npz beside it) into the model directory
    and records them in model.json. max_pixels: the encoder's patches' worth by default."""
    mpath = os.path.join(model_dir, "model.json")
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    special = m.get("tokenizer", {}).get("special", {})
    if "<|image_pad|>" not in special:
        raise ValueError("this model's tokenizer has no <|image_pad|> token")
    if "mrope_section" not in m["config"]["attention"]:
        raise ValueError("this model.json predates images (no mrope_section): convert the model again")
    tables = os.path.splitext(rnpu)[0] + ".npz"
    if not os.path.isfile(tables):
        raise ValueError(f"no {os.path.basename(tables)} beside the encoder (python -m rcdl.llm.vision export)")
    capacity = int(np.load(tables)["patches"])
    name = os.path.basename(rnpu)
    for src in (rnpu, tables):
        dst = os.path.join(model_dir, os.path.basename(src))
        if os.path.abspath(dst) != os.path.abspath(src):
            shutil.copyfile(src, dst)
    hi = max_pixels or capacity * PATCH * PATCH
    lo = min(min_pixels, hi)
    m["vision"] = {"file": name, "tables": os.path.basename(tables), "patches": capacity,
                   "min_pixels": lo, "max_pixels": hi,
                   "patch": PATCH, "merge": MERGE, "temporal": TEMPORAL,
                   "image_token": special["<|image_pad|>"], "mean": [0.5] * 3, "std": [0.5] * 3}
    from .convert import sha256
    files = m.setdefault("files", {})
    for f in [f for f in files if f.startswith("vision_")]:  # (an encoder attached before)
        del files[f]
    for f in (name, os.path.basename(tables)):
        files[f] = sha256(os.path.join(model_dir, f))
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    return m["vision"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="the vision tower -> ONNX and its tables (torch, transformers)")
    e.add_argument("ckpt")
    e.add_argument("out_dir")
    e.add_argument("--patches", type=int, default=576, help="the encoder's patch count (576: 384 x 384)")
    a = sub.add_parser("attach", help="add a compiled encoder to a converted model")
    a.add_argument("model_dir")
    a.add_argument("rnpu")
    args = ap.parse_args(argv)
    if args.cmd == "export":
        if args.patches % (MERGE * MERGE):
            sys.exit(f"--patches must be a multiple of {MERGE * MERGE}")
        print(export(args.ckpt, args.out_dir, args.patches))
    else:
        print(json.dumps(attach(args.model_dir, args.rnpu)))


if __name__ == "__main__":
    main()
