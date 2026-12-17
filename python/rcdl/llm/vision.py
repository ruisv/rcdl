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

An LFM3-VL model's tower (gated convolution and attention layers over the image's patch grid) runs
in pieces, its 3 x 3 convolutions on the CPU between them, so one build takes every grid:

    python -m rcdl.llm.vision export-lfm3 LFM3-VL-2B out/ --image photo.jpg   # out/vision_576_p*.onnx, ...
    for f in out/vision_576_p*.onnx; do PYTHONPATH=scripts python -m rnpu $f ${f%.onnx}.rnpu \
        --precision fp16 --sample ${f%.onnx}_sample.npz; done
    python -m rcdl.llm.vision attach lfm3-vl-2b-w8 out/vision_576_p0.rnpu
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
        self.placeholder = spec.get("placeholder", "<|vision_start|><|image_pad|><|vision_end|>")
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


# ── LFM3-VL ──────────────────────────────────────────────────────────────────────────
# LiquidAI's LFM3-VL tower: a linear patchifier and an RMSNorm, then layers of two kinds, each
# followed by a SwiGLU MLP (pre-norms only): gated convolution layers (in_proj to B, C and x; a
# 3 x 3 depthwise convolution of B * x over the image's patch grid; C times that; out_proj) and
# bidirectional attention layers (grouped queries, RMSNorm on each query and key head, the 2D
# rotary embedding of `rotary`). A projector (LayerNorm, then each 2 x 2 block's four rows side by
# side through Linear, GELU, Linear) makes the language model's rows. The NPU runs the tower in
# pieces, because a convolution's grid is the image's own while a compiled piece has one shape:
# piece k ends with convolution layer k's in_proj (outputs: the residual stream h, B * x and C),
# the CPU convolves (z = C * conv(B * x), rcdl_py.llm_vision_conv), and piece k + 1 starts with
# that layer's out_proj. The patches stay in merge-block order (Hugging Face's) throughout; the
# padding up to the pieces' patch count is masked out of the attention and never convolved.


def lfm3_plan(layer_types) -> list:
    """The pieces of an LFM3-VL tower with these layer types: per piece (finish, layers, start):
    the convolution layer whose out_proj and MLP it starts with (None: it starts with the
    patchifier), the attention layers it runs whole, the convolution layer whose norm and in_proj
    it ends with (None: it ends with the projector)."""
    convs = [i for i, t in enumerate(layer_types) if t == "conv"]
    if set(layer_types) - {"conv", "full_attention"}:
        raise ValueError(f"LFM3-VL tower: layer types {sorted(set(layer_types))!r}")
    plan, prev = [], None
    for c in convs + [None]:
        lo = 0 if prev is None else prev + 1
        hi = len(layer_types) if c is None else c
        plan.append((prev, list(range(lo, hi)), c))
        prev = c
    return plan


def conv_grid(gh: int, gw: int) -> np.ndarray:
    """Each patch's 3 x 3 neighbourhood, patches in merge-block order: [gh * gw, 9] rows (the
    kernel's taps row by row), -1 past the grid's edge."""
    rows, cols = patch_rows_cols(gh, gw)
    index = np.empty((gh, gw), np.int64)
    index[rows, cols] = np.arange(gh * gw)
    nb = np.full((gh * gw, 9), -1, np.int64)
    for t in range(9):
        rr, cc = rows + t // 3 - 1, cols + t % 3 - 1
        ok = (rr >= 0) & (rr < gh) & (cc >= 0) & (cc < gw)
        nb[ok, t] = index[rr[ok], cc[ok]]
    return nb


def gated_conv_reference(bx: np.ndarray, c: np.ndarray, taps: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """rcdl_py.llm_vision_conv in numpy: c * conv(bx) over the gh x gw grid for the first gh * gw
    rows (merge-block order), 0 for the rest. bx, c [rows, channels]; taps [9, channels]."""
    n = gh * gw
    nb = conv_grid(gh, gw)
    acc = np.zeros((n, bx.shape[1]), np.float32)
    for t in range(9):
        ok = nb[:, t] >= 0
        acc[ok] += taps[t].astype(np.float32) * bx[nb[ok, t]].astype(np.float32)
    z = np.zeros(bx.shape, np.float32)
    z[:n] = c[:n] * acc
    return z


def gated_conv(bx: np.ndarray, c: np.ndarray, taps: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """The gated convolution between two pieces (the native one when rcdl is built, else numpy)."""
    try:
        import rcdl_py
    except ImportError:  # pragma: no cover (no build: tests on a PC)
        return gated_conv_reference(bx, c, taps, gh, gw)
    f32 = lambda a: np.ascontiguousarray(a, dtype=np.float32)  # noqa: E731
    return rcdl_py.llm_vision_conv(f32(bx), f32(c), f32(taps), gh, gw)


def lfm3_inputs(rgb: np.ndarray, inv_freq: np.ndarray, capacity: int, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5),
                tables: Optional[tuple] = None) -> list:
    """A prepared image (sides a multiple of 32) -> the LFM3-VL pieces' inputs, padded to
    `capacity` patches: patches [capacity, 1536], rotary cos and sin ([capacity, 1, head_dim]),
    attention mask ([1, 1, capacity]: 0 for the image's patches, MASKED for the padding).
    tables: the grid's rotary(inv_freq, ...), when they are at hand."""
    gh, gw = grid(rgb.shape)
    n = gh * gw
    if n > capacity:
        raise ValueError(f"{rgb.shape[1]} x {rgb.shape[0]} is past the encoder's {capacity} patches")
    x = np.zeros((capacity, 3 * TEMPORAL * PATCH * PATCH), np.float32)
    x[:n] = patches(rgb, mean, std)
    c, s = tables if tables is not None else rotary(inv_freq, gh, gw)
    cos = np.ones((capacity, 1, c.shape[1]), np.float32)
    sin = np.zeros((capacity, 1, s.shape[1]), np.float32)
    cos[:n, 0], sin[:n, 0] = c, s
    mask = np.zeros((1, 1, capacity), np.float32)
    mask[..., n:] = MASKED
    return [x, cos, sin, mask]


class Lfm3Vision:
    """A model directory's LFM3-VL vision encoder (model.json "vision", kind "lfm3"): its pieces on
    the NPU, the convolutions between them on the CPU. Rows come at one position each, after the
    text before them (the language model's positions are one-dimensional)."""

    def __init__(self, model_dir: str, spec: dict, core: Optional[int] = None):
        """core: the NPU core the pieces run on (None: all three)."""
        self.spec = spec
        self.capacity = int(spec["patches"])
        self.min_pixels, self.max_pixels = int(spec["min_pixels"]), int(spec["max_pixels"])
        self.image_token = int(spec["image_token"])
        self.placeholder = spec["placeholder"]
        self.mean, self.std = spec.get("mean", (0.5,) * 3), spec.get("std", (0.5,) * 3)
        tables = np.load(os.path.join(model_dir, spec["tables"]))
        self._taps = np.ascontiguousarray(tables["conv_taps"], dtype=np.float32)  # [convs, 9, channels]
        self._inv_freq = tables["inv_freq"]
        self._paths = [os.path.join(model_dir, f) for f in spec["pieces"]]
        self._attention = [bool(a) for a in spec["attention"]]
        if len(self._paths) != len(self._attention) or len(self._taps) != len(self._paths) - 1:
            raise ValueError("model.json's vision pieces do not match their tables: attach the encoder again")
        self._core = core
        self._engines = None
        self._grids = {}  # (rows, columns) -> rotary tables

    @property
    def engines(self) -> list:
        if self._engines is None:
            from .. import Engine, NpuCore
            core = {None: NpuCore.CORE_0_1_2, 0: NpuCore.CORE_0, 1: NpuCore.CORE_1, 2: NpuCore.CORE_2}[self._core]
            self._engines = [Engine(p, core) for p in self._paths]
        return self._engines

    prepare = Vision.prepare
    tokens = Vision.tokens

    def inputs(self, rgb: np.ndarray) -> list:
        """A prepared image -> the first piece's patches and the attention's tables (lfm3_inputs)."""
        g = grid(rgb.shape)
        t = self._grids.get(g)
        if t is None:
            t = self._grids[g] = rotary(self._inv_freq, *g)
            while len(self._grids) > 8:
                self._grids.pop(next(iter(self._grids)))
        return lfm3_inputs(rgb, self._inv_freq, self.capacity, self.mean, self.std, t)

    def embed(self, rgb: np.ndarray) -> np.ndarray:
        """A prepared image -> its rows, [tokens, hidden] float32."""
        return self.run(self.inputs(rgb), *grid(rgb.shape))

    def run(self, inputs: list, gh: int, gw: int) -> np.ndarray:
        """The pieces over a gh x gw grid's inputs (lfm3_inputs) -> its rows, [tokens, hidden]."""
        x, cos, sin, mask = inputs
        engines = self.engines
        h, bx, c = engines[0].infer([x])
        for k in range(1, len(engines)):
            z = gated_conv(bx, c, self._taps[k - 1], gh, gw)
            out = engines[k].infer([np.ascontiguousarray(h, dtype=np.float32), z] +
                                   ([cos, sin, mask] if self._attention[k] else []))
            if k + 1 < len(engines):
                h, bx, c = out
        rows = np.asarray(out[0]).reshape(self.capacity // (MERGE * MERGE), -1)
        return np.ascontiguousarray(rows[:gh * gw // (MERGE * MERGE)], dtype=np.float32)

    def positions(self, shape, start: int) -> np.ndarray:
        """The rows' positions: start, start + 1, ... (each as [p, p, p], the engine's form)."""
        p = np.arange(start, start + self.tokens(shape), dtype=np.int32)
        return np.ascontiguousarray(np.stack([p, p, p], 1))


def open_vision(model_dir: str, spec: dict, core: Optional[int] = None):
    """A model directory's vision encoder, by its model.json "vision" entry."""
    kind = spec.get("kind", "qwen3.5")
    if kind == "lfm3":
        return Lfm3Vision(model_dir, spec, core)
    if kind != "qwen3.5":
        raise ValueError(f"a vision encoder of kind {kind!r}: this version reads qwen3.5 and lfm3")
    return Vision(model_dir, spec, core)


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


def lfm3_pieces(ckpt: str) -> tuple:  # pragma: no cover (torch)
    """An LFM3-VL checkpoint's vision tower and projector as the pieces the NPU runs: torch modules
    (our own code over the checkpoint's weights, float32), and what the CPU needs between them:
    (pieces, plan, conv_taps [convs, 9, channels], inv_freq). A piece's inputs: the first, the
    patches; the others h and z, then cos, sin and mask when it has attention layers. Its
    outputs: h, B * x and C; the last, the language model's rows (2 x 2 patches merged)."""
    import torch
    from .convert import SafeTensors

    F = torch.nn.functional
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    v = cfg["vision_config"]
    files = sorted(f for f in os.listdir(ckpt) if f.endswith(".safetensors"))
    src = SafeTensors([os.path.join(ckpt, f) for f in files])
    pre = "model.vision_tower."
    if v.get("rope_parameters", {}).get("rope_type", "axial") != "axial" or v["spatial_merge_size"] != MERGE or \
            v["patch_size"] != PATCH or v["temporal_patch_size"] != TEMPORAL or cfg.get("downsample_factor", MERGE) != MERGE:
        raise ValueError("an LFM3-VL tower of another shape (patch, merge, rotary)")
    if cfg.get("projector_hidden_act", "gelu") != "gelu" or not cfg.get("projector_bias", True):
        raise ValueError("an LFM3-VL projector of another kind (activation, bias)")
    C, nh, kvh = v["hidden_size"], v["num_attention_heads"], v["num_key_value_heads"]
    hd, eps = C // nh, v["norm_eps"]
    types = v["layer_types"]
    plan = lfm3_plan(types)

    def w(name):
        return torch.from_numpy(np.ascontiguousarray(src.get(name), dtype=np.float32))

    def rms(x, g):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * g

    # rotate_half as a product: x @ R = cat(-x[half:], x[:half]) (on the NPU, not a slice and a concat)
    half = hd // 2
    R = torch.zeros(hd, hd)
    R[torch.arange(half) + half, torch.arange(half)] = -1.0
    R[torch.arange(half), torch.arange(half) + half] = 1.0
    rep = nh // kvh

    class Piece(torch.nn.Module):
        def __init__(self, finish, layers, start):
            super().__init__()
            self.finish, self.layers, self.start = finish, layers, start
            self.register_buffer("R", R.clone())
            used = ([finish] if finish is not None else []) + layers + ([start] if start is not None else [])
            for j in used:
                p = f"{pre}layers.{j}."
                self.register_buffer(f"on{j}", w(p + "operator_norm.weight"))
                self.register_buffer(f"fn{j}", w(p + "ffn_norm.weight"))
                for m in ("w1", "w2", "w3"):
                    self.register_buffer(f"{m}_{j}", w(p + f"feed_forward.{m}.weight"))
                if types[j] == "conv":
                    ip = w(p + "conv.in_proj.weight")
                    self.register_buffer(f"ib{j}", ip[:C].clone())
                    self.register_buffer(f"ic{j}", ip[C:2 * C].clone())
                    self.register_buffer(f"ix{j}", ip[2 * C:].clone())
                    self.register_buffer(f"op{j}", w(p + "conv.out_proj.weight"))
                else:
                    a = p + "self_attn."
                    # each key / value head once per query head of its group: plain multi-head attention
                    k, val = (w(a + f"{n}_proj.weight").reshape(kvh, hd, C) for n in ("k", "v"))
                    self.register_buffer(f"q{j}", w(a + "q_proj.weight"))
                    self.register_buffer(f"k{j}", k.repeat_interleave(rep, 0).reshape(nh * hd, C).clone())
                    self.register_buffer(f"v{j}", val.repeat_interleave(rep, 0).reshape(nh * hd, C).clone())
                    self.register_buffer(f"o{j}", w(a + "out_proj.weight"))
                    self.register_buffer(f"qn{j}", w(a + "q_layernorm.weight"))
                    self.register_buffer(f"kn{j}", w(a + "k_layernorm.weight"))
            if finish is None:
                self.register_buffer("patchify", w(pre + "patchifier.weight"))
                self.register_buffer("enorm", w(pre + "embedding_norm.weight"))
            if start is None:
                q = "model.multi_modal_projector."
                for n in ("layer_norm.weight", "layer_norm.bias", "linear_1.weight", "linear_1.bias",
                          "linear_2.weight", "linear_2.bias"):
                    self.register_buffer("pj_" + n.replace(".", "_"), w(q + n))

        def buf(self, name):
            return getattr(self, name)

        def mlp(self, j, x):
            x = rms(x, self.buf(f"fn{j}"))
            return F.linear(F.silu(F.linear(x, self.buf(f"w1_{j}"))) * F.linear(x, self.buf(f"w3_{j}")),
                            self.buf(f"w2_{j}"))

        def attention(self, j, x, cos, sin, mask):
            n = x.shape[0]
            x = rms(x, self.buf(f"on{j}"))
            q = rms(F.linear(x, self.buf(f"q{j}")).reshape(n, nh, hd), self.buf(f"qn{j}"))
            k = rms(F.linear(x, self.buf(f"k{j}")).reshape(n, nh, hd), self.buf(f"kn{j}"))
            val = F.linear(x, self.buf(f"v{j}")).reshape(n, nh, hd)
            q = q * cos + (q @ self.R) * sin
            k = k * cos + (k @ self.R) * sin
            q, k, val = q.transpose(0, 1), k.transpose(0, 1), val.transpose(0, 1)
            a = torch.softmax((q @ k.transpose(1, 2)) * (hd ** -0.5) + mask, dim=-1) @ val
            return F.linear(a.transpose(0, 1).reshape(n, nh * hd), self.buf(f"o{j}"))

        def forward(self, *xs):
            if self.finish is None:
                h = rms(F.linear(xs[0], self.patchify), self.enorm)
            else:
                h, z = xs[0], xs[1]
                h = h + F.linear(z, self.buf(f"op{self.finish}"))
                h = h + self.mlp(self.finish, h)
            if self.layers:
                cos, sin, mask = xs[-3:]
                for j in self.layers:
                    h = h + self.attention(j, h, cos, sin, mask)
                    h = h + self.mlp(j, h)
            if self.start is not None:
                x = rms(h, self.buf(f"on{self.start}"))
                b = F.linear(x, self.buf(f"ib{self.start}"))
                c = F.linear(x, self.buf(f"ic{self.start}"))
                xx = F.linear(x, self.buf(f"ix{self.start}"))
                return h, b * xx, c
            y = F.layer_norm(h, (C,), self.pj_layer_norm_weight, self.pj_layer_norm_bias,
                             cfg.get("projector_layer_norm_eps", 1e-6))
            y = y.reshape(h.shape[0] // (MERGE * MERGE), MERGE * MERGE * C)
            y = F.gelu(F.linear(y, self.pj_linear_1_weight, self.pj_linear_1_bias))
            return F.linear(y, self.pj_linear_2_weight, self.pj_linear_2_bias)

    pieces = [Piece(*p).eval() for p in plan]
    taps = np.stack([src.get(f"{pre}layers.{j}.conv.spatial_conv.weight").reshape(C, 9).T
                     for j in range(len(types)) if types[j] == "conv"]).astype(np.float32)
    spatial = hd // 2
    inv_freq = (1.0 / (float(v["rope_parameters"]["rope_theta"]) **
                       (np.arange(0, spatial, 2, dtype=np.float32) / spatial))).astype(np.float32)
    return pieces, plan, taps, inv_freq


def lfm3_run(pieces, plan, taps, inv_freq, x: np.ndarray, gh: int, gw: int, record=None) -> np.ndarray:  # pragma: no cover
    """The pieces in torch (float32) on one image's patches (merge-block order, [gh * gw, 1536]),
    the convolutions as the board does them, exactly (gated_conv_reference) -> the rows.
    record(k, inputs): each piece's inputs, as numpy (the compiler's samples)."""
    import torch
    n = gh * gw
    c, s = rotary(inv_freq, gh, gw)
    tabs = [torch.from_numpy(c[:, None].copy()), torch.from_numpy(s[:, None].copy()), torch.zeros(1, 1, n)]
    with torch.no_grad():
        ins = [torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))]
        for k, piece in enumerate(pieces):
            if k and plan[k][1]:
                ins = ins + tabs
            if record is not None:
                record(k, [t.numpy() for t in ins])
            out = piece(*ins)
            if k + 1 == len(pieces):
                return out.numpy()
            h, bx, cc = out
            z = gated_conv_reference(bx.numpy(), cc.numpy(), taps[k], gh, gw)
            ins = [h, torch.from_numpy(z)]


def export_lfm3(ckpt: str, out_dir: str, image: str, capacity: int = 576) -> list:  # pragma: no cover (torch)
    """An LFM3-VL checkpoint's tower over `capacity` patches -> out_dir/vision_<capacity>_p<k>.onnx
    (one per piece), each with a sample for the compiler (_sample.npz: the piece's inputs when
    `image` goes through the tower, padded as the board pads them), and the tables the board
    needs -> out_dir/vision_<capacity>.npz."""
    import torch
    pieces, plan, taps, inv_freq = lfm3_pieces(ckpt)
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    C = cfg["vision_config"]["hidden_size"]
    hd = C // cfg["vision_config"]["num_attention_heads"]
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"vision_{capacity}")
    rgb = load_image(image)
    h, w = smart_resize(rgb.shape[0], rgb.shape[1], FACTOR * FACTOR, capacity * PATCH * PATCH)
    rgb = resize(rgb, h, w)
    gh, gw = grid(rgb.shape)
    n = gh * gw
    x, cos, sin, mask = lfm3_inputs(rgb, inv_freq, capacity)
    samples = {}

    def pad(a):
        out = np.zeros((capacity,) + a.shape[1:], np.float32)
        out[:n] = a
        return out

    def record(k, ins):
        samples[k] = [pad(ins[0])] if k == 0 else [pad(ins[0]), pad(ins[1])] + ([cos, sin, mask] if plan[k][1] else [])
    lfm3_run(pieces, plan, taps, inv_freq, x[:n], gh, gw, record)
    files = []
    for k, piece in enumerate(pieces):
        names = ["patches"] if k == 0 else ["h", "z"] + (["cos", "sin", "mask"] if plan[k][1] else [])
        args = tuple(torch.from_numpy(a) for a in samples[k])
        outs = ["h", "bx", "c"] if k + 1 < len(pieces) else ["rows"]
        path = f"{stem}_p{k}.onnx"
        torch.onnx.export(piece, args, path, input_names=names, output_names=outs, opset_version=17, dynamo=False)
        np.savez(f"{stem}_p{k}_sample.npz", **{f"in{i}": a for i, a in enumerate(samples[k])})
        files.append(path)
    np.savez(stem + ".npz", kind="lfm3", conv_taps=taps, inv_freq=inv_freq, patches=np.int64(capacity),
             pieces=np.int64(len(pieces)), attention=np.array([bool(p[1]) for p in plan]), head_dim=np.int64(hd))
    return files


def attach(model_dir: str, rnpu: str, min_pixels: int = 65536, max_pixels: Optional[int] = None) -> dict:
    """Copies the compiled encoder and its tables (the .npz beside it) into the model directory
    and records them in model.json. max_pixels: the encoder's patches' worth by default. An
    LFM3-VL encoder is given by its first piece (vision_<patches>_p0.rnpu): the others and the
    tables (vision_<patches>.npz) sit beside it."""
    mpath = os.path.join(model_dir, "model.json")
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    special = m.get("tokenizer", {}).get("special", {})
    base = os.path.splitext(rnpu)[0]
    lfm3 = base.endswith("_p0")
    if lfm3:
        if m.get("arch") != "lfm3_hybrid" or "<|image|>" not in special:
            raise ValueError("an LFM3-VL encoder goes with an LFM3-VL language model (converted with its <|image|> token)")
        tables = base[:-len("_p0")] + ".npz"
    else:
        if "<|image_pad|>" not in special:
            raise ValueError("this model's tokenizer has no <|image_pad|> token")
        if "mrope_section" not in m["config"]["attention"]:
            raise ValueError("this model.json predates images (no mrope_section): convert the model again")
        tables = base + ".npz"
    if not os.path.isfile(tables):
        raise ValueError(f"no {os.path.basename(tables)} beside the encoder (python -m rcdl.llm.vision export)")
    z = np.load(tables)
    capacity = int(z["patches"])
    if lfm3:
        srcs = [f"{base[:-len('_p0')]}_p{k}.rnpu" for k in range(int(z["pieces"]))]
        missing = [os.path.basename(f) for f in srcs if not os.path.isfile(f)]
        if missing:
            raise ValueError(f"pieces missing beside {os.path.basename(rnpu)}: {', '.join(missing)}")
    else:
        srcs = [rnpu]
    for src in srcs + [tables]:
        dst = os.path.join(model_dir, os.path.basename(src))
        if os.path.abspath(dst) != os.path.abspath(src):
            shutil.copyfile(src, dst)
    hi = max_pixels or capacity * PATCH * PATCH
    if hi > capacity * PATCH * PATCH:
        raise ValueError(f"max_pixels {hi} is past the encoder's {capacity} patches ({capacity * PATCH * PATCH} pixels)")
    lo = min(min_pixels, hi)
    names = [os.path.basename(f) for f in srcs]
    if lfm3:
        m["vision"] = {"kind": "lfm3", "pieces": names, "attention": [bool(a) for a in z["attention"]],
                       "tables": os.path.basename(tables), "patches": capacity, "min_pixels": lo, "max_pixels": hi,
                       "patch": PATCH, "merge": MERGE, "temporal": TEMPORAL, "image_token": special["<|image|>"],
                       "placeholder": "<|vision_start|><|image|><|vision_end|>", "mean": [0.5] * 3, "std": [0.5] * 3}
    else:
        m["vision"] = {"file": names[0], "tables": os.path.basename(tables), "patches": capacity,
                       "min_pixels": lo, "max_pixels": hi,
                       "patch": PATCH, "merge": MERGE, "temporal": TEMPORAL,
                       "image_token": special["<|image_pad|>"], "mean": [0.5] * 3, "std": [0.5] * 3}
    from .convert import liquid_notice, sha256
    files = m.setdefault("files", {})
    for f in [f for f in files if f.startswith("vision_")]:  # (an encoder attached before)
        del files[f]
    for f in names + [os.path.basename(tables)]:
        files[f] = sha256(os.path.join(model_dir, f))
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    if lfm3:  # (Liquid AI's license: the notice of what changed names the encoder too)
        with open(os.path.join(model_dir, "NOTICE.md"), "w", encoding="utf-8") as f:
            f.write(liquid_notice(m))
    return m["vision"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="the vision tower -> ONNX and its tables (torch, transformers)")
    e.add_argument("ckpt")
    e.add_argument("out_dir")
    e.add_argument("--patches", type=int, default=576, help="the encoder's patch count (576: 384 x 384)")
    x = sub.add_parser("export-lfm3", help="an LFM3-VL tower -> ONNX pieces and their tables (torch)")
    x.add_argument("ckpt")
    x.add_argument("out_dir")
    x.add_argument("--image", required=True, help="a photo: the compiler sets the pieces' fp16 ranges by it")
    x.add_argument("--patches", type=int, default=576, help="the encoder's patch count (576: 147,456 pixels)")
    a = sub.add_parser("attach", help="add a compiled encoder to a converted model")
    a.add_argument("model_dir")
    a.add_argument("rnpu")
    a.add_argument("--max-pixels", type=int, default=None,
                   help="the pictures' pixel budget (default: the encoder's patches' worth; a d1 model rounds its "
                        "pictures' sides up past it, so its encoder takes some patches more)")
    args = ap.parse_args(argv)
    if args.cmd in ("export", "export-lfm3") and args.patches % (MERGE * MERGE):
        sys.exit(f"--patches must be a multiple of {MERGE * MERGE}")
    if args.cmd == "export":
        print(export(args.ckpt, args.out_dir, args.patches))
    elif args.cmd == "export-lfm3":
        print("\n".join(export_lfm3(args.ckpt, args.out_dir, args.image, args.patches)))
    else:
        print(json.dumps(attach(args.model_dir, args.rnpu, max_pixels=args.max_pixels)))


if __name__ == "__main__":
    main()
