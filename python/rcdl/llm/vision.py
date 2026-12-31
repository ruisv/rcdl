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

PaddleOCR-VL's tower (SigLIP's NaViT: 14 x 14 patches, a learned position table resampled to each
image's grid, a 2D rotary embedding) and its projector compile as one piece per patch count; a model
directory may hold several, and an image runs on the smallest that takes it:

    python -m rcdl.llm.vision export-pocr PaddleOCR-VL-1.8 out/ --image crop.png --patches 1024
    PYTHONPATH=scripts python -m rnpu out/pocr_vision_1024.onnx out/pocr_vision_1024.rnpu \
        --precision fp16 --sample out/pocr_vision_1024_sample.npz
    python -m rcdl.llm.vision attach paddleocr-vl-1.8-w8 out/pocr_vision_1024.rnpu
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
        """core: the NPU core the encoder runs on (None: all of them)."""
        if "patches" not in spec:
            raise ValueError("this model's vision encoder is of an older, fixed-size kind: "
                             "export and attach it again (python -m rcdl.llm.vision)")
        self.spec = spec
        self.capacity = int(spec["patches"])
        self.min_pixels, self.max_pixels = int(spec["min_pixels"]), int(spec["max_pixels"])
        self.image_token = int(spec["image_token"])
        self.placeholder = spec.get("placeholder", "<|vision_start|><|image_pad|><|vision_end|>")
        self.mean, self.std = spec.get("mean", (0.5,) * 3), spec.get("std", (0.5,) * 3)
        self.deepstack = spec.get("deepstack", 0)
        if type(self.deepstack) is not int or self.deepstack < 0:
            raise ValueError("vision: invalid DeepStack layer count")
        self.premerge = spec.get("premerge", 0)
        self.premerge_layers = list(spec.get("premerge_layers", ()))
        tables = np.load(os.path.join(model_dir, spec["tables"]))
        if spec.get("kind") == "qwen3_vl" or self.deepstack or "deepstack_visual_indexes" in tables:
            idx = spec.get("deepstack_visual_indexes", [])
            if (spec.get("kind") != "qwen3_vl" or not isinstance(idx, list) or not 0 < self.deepstack == len(idx)
                    or any(type(i) is not int or i < 0 for i in idx) or sorted(set(idx)) != idx
                    or "deepstack_visual_indexes" not in tables
                    or not np.array_equal(tables["deepstack_visual_indexes"], idx)):
                raise ValueError("vision: inconsistent DeepStack indexes in manifest and tables")
        if self.premerge:
            pre = tables["premerge_layers"] if "premerge_layers" in tables else None
            if (self.premerge != len(self.premerge_layers) or any(type(i) is not int or i < 0 for i in self.premerge_layers)
                    or sorted(set(self.premerge_layers)) != self.premerge_layers or pre is None
                    or not np.array_equal(pre, self.premerge_layers)):
                raise ValueError("vision: inconsistent pre-merge layers in manifest and tables")
        elif self.premerge_layers:
            raise ValueError("vision: pre-merge layers without their count")
        self._pos, self._inv_freq = tables["pos_embed"].astype(np.float32), tables["inv_freq"]
        self._path = os.path.join(model_dir, spec["file"])
        self._core = core
        self._engine = None
        self._grids = {}  # (rows, columns) -> grid_tables (a few image sizes recur)

    @property
    def engine(self):
        if self._engine is None:
            from .. import Engine, NpuCore
            core = {None: NpuCore.ALL, 0: NpuCore.CORE_0, 1: NpuCore.CORE_1, 2: NpuCore.CORE_2}[self._core]
            engine = Engine(self._path, core)
            names = [engine.output_name(k) for k in range(engine.num_outputs)]
            want = (["embeds"] + [f"deepstack_{k}" for k in range(self.deepstack)]
                    + [f"premerge_{k}" for k in range(self.premerge)])
            if names != want:
                raise ValueError(f"vision: unexpected output order {names}, expected {want}")
            self._engine = engine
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
        return self.embed_with_deepstack(rgb)[0]

    def embed_with_deepstack(self, rgb: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """A prepared image -> (embeds [tokens, hidden], deepstack [D, tokens, hidden] or None) float32."""
        embeds, ds, _ = self.embed_all(rgb)
        return embeds, ds

    def embed_all(self, rgb: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """A prepared image -> (embeds, deepstack, premerge): rows [tokens, hidden]; DeepStack features
        [D, tokens, hidden] or None; the pre-merge features a mask decoder reads, [P, hidden, rows,
        columns] or None (layers `premerge_layers`, the pre-merge patch tokens unshuffled from the
        merger's block order into a 2-D map), all float32."""
        outs = self.engine.infer(self.inputs(rgb))
        gh, gw = grid(rgb.shape)
        n = gh * gw // (MERGE * MERGE)
        cap_tok = self.capacity // (MERGE * MERGE)
        want = 1 + self.deepstack + self.premerge
        if len(outs) != want:
            raise ValueError(f"vision encoder returned {len(outs)} outputs, expected {want} "
                             f"(embeds + {self.deepstack} deepstack + {self.premerge} premerge)")
        first = np.asarray(outs[0])
        if first.size == 0 or first.size % cap_tok or any(np.shape(a) != first.shape for a in outs[1:1 + self.deepstack]):
            raise ValueError("vision: inconsistent output shapes for DeepStack")
        embeds = np.ascontiguousarray(first.reshape(cap_tok, -1)[:n], dtype=np.float32)
        if not self.deepstack:
            ds = None
        else:
            ds = np.stack([np.asarray(outs[1 + k]).reshape(cap_tok, -1)[:n] for k in range(self.deepstack)], axis=0)
            ds = np.ascontiguousarray(ds, dtype=np.float32)
        pre = None
        if self.premerge:
            layers = []
            for k in range(self.premerge):
                a = np.asarray(outs[1 + self.deepstack + k])
                if a.ndim != 2 or a.shape[0] != self.capacity:
                    raise ValueError(f"vision: pre-merge output {k} has shape {a.shape}, expected "
                                     f"[{self.capacity}, hidden]")
                c = a.shape[1]
                m = MERGE
                # Qwen's merge-block patch order -> an ordinary row-major rows x columns map
                x = a[:gh * gw].reshape(gh // m, gw // m, m, m, c).transpose(0, 2, 1, 3, 4).reshape(gh, gw, c)
                layers.append(x.transpose(2, 0, 1))
            pre = np.ascontiguousarray(np.stack(layers, axis=0).astype(np.float32))  # [P, C, gh, gw]
        return embeds, ds, pre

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
        """core: the NPU core the pieces run on (None: all of them)."""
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
            core = {None: NpuCore.ALL, 0: NpuCore.CORE_0, 1: NpuCore.CORE_1, 2: NpuCore.CORE_2}[self._core]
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


# ── PaddleOCR-VL ─────────────────────────────────────────────────────────────────────
# PaddleOCR-VL's tower: SigLIP's NaViT over 14 x 14 patches (one frame), the learned 27 x 27 position
# table resampled to the image's grid (bilinear, corners not aligned), 27 pre-norm layers (LayerNorm,
# multi-head attention with biases and a 2D rotary embedding, a tanh-GELU MLP), a final LayerNorm;
# then the projector: a LayerNorm, each 2 x 2 block's four rows side by side through Linear, GELU
# (erf), Linear. Hugging Face lays the patches out row by row; full attention does not care about the
# order, so the board keeps them in merge-block order, as for Qwen3.5, and the merge is a reshape.
POCR_PATCH = 14
POCR_FACTOR = POCR_PATCH * MERGE
POCR_PLACEHOLDER = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>"


def pocr_smart_resize(height: int, width: int, min_pixels: int, max_pixels: int,
                      factor: int = POCR_FACTOR) -> Tuple[int, int]:
    """The size PaddleOCR-VL's image processor resizes an image to: a side under `factor` is first
    brought up to it (the other scaled with it, rounded), then both rounded to multiples of
    `factor`, scaled down past max_pixels or up below min_pixels (Python's rounding throughout)."""
    if height <= 0 or width <= 0:
        raise ValueError(f"an image's sides must be positive ({width} x {height})")
    if height < factor:
        width, height = round(width * factor / height), factor
    if width < factor:
        height, width = round(height * factor / width), factor
    if max(height, width) / min(height, width) > 200:
        raise ValueError(f"an image's aspect ratio must be under 200 ({width} x {height})")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def pocr_grid(shape) -> Tuple[int, int]:
    """A resized image's (sides a multiple of 28) patch grid, rows x columns."""
    h, w = shape[0], shape[1]
    if h % POCR_FACTOR or w % POCR_FACTOR or not h or not w:
        raise ValueError(f"a PaddleOCR-VL image's sides are a multiple of {POCR_FACTOR} ({w} x {h})")
    return h // POCR_PATCH, w // POCR_PATCH


def pocr_patches(rgb: np.ndarray, mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)) -> np.ndarray:
    """An H x W x 3 uint8 RGB image (sides a multiple of 28) -> the tower's input, [(H/14)(W/14),
    588] float32 in merge-block order, each patch flattened channel, row, column. The arithmetic is
    the processor's (x / 255 in float64, then (x - mean) / std in float32): the same bits."""
    gh, gw = pocr_grid(rgb.shape)
    x = (rgb.astype(np.float64) * (1 / 255)).astype(np.float32)
    x = (x - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    x = x.transpose(2, 0, 1).reshape(3, gh // MERGE, MERGE, POCR_PATCH, gw // MERGE, MERGE, POCR_PATCH)
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)
    return np.ascontiguousarray(x.reshape(gh * gw, 3 * POCR_PATCH * POCR_PATCH), dtype=np.float32)


def pocr_raster(rows: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """Rows in merge-block order (pocr_patches') -> raster order, Hugging Face's."""
    r, c = patch_rows_cols(gh, gw)
    out = np.empty_like(rows)
    out[r * gw + c] = rows
    return out


def pocr_pos_embed(table: np.ndarray, gh: int, gw: int) -> np.ndarray:
    """The learned position table (side x side rows) resampled to a gh x gw grid, bilinear with the
    corners not aligned (torch's interpolate), in merge-block order: [gh * gw, dim] float32."""
    side = int(round(math.sqrt(table.shape[0])))
    t = np.asarray(table, np.float32).reshape(side, side, -1)

    def taps(n):
        src = np.maximum((np.arange(n, dtype=np.float32) + np.float32(0.5)) * np.float32(side / n) - np.float32(0.5),
                         np.float32(0))
        i0 = np.minimum(np.floor(src).astype(np.int64), side - 1)
        i1 = np.minimum(i0 + 1, side - 1)
        l1 = (src - i0).astype(np.float32)
        return i0, i1, (np.float32(1) - l1).astype(np.float32), l1

    y0, y1, wy0, wy1 = taps(gh)
    x0, x1, wx0, wx1 = taps(gw)
    top = t[y0][:, x0] * wx0[None, :, None] + t[y0][:, x1] * wx1[None, :, None]
    bot = t[y1][:, x0] * wx0[None, :, None] + t[y1][:, x1] * wx1[None, :, None]
    grid_rows = (top * wy0[:, None, None] + bot * wy1[:, None, None]).reshape(gh * gw, -1)
    r, c = patch_rows_cols(gh, gw)
    return np.ascontiguousarray(grid_rows[r * gw + c], dtype=np.float32)


def pocr_inputs(rgb: np.ndarray, table: np.ndarray, inv_freq: np.ndarray, capacity: int, mean=(0.5, 0.5, 0.5),
                std=(0.5, 0.5, 0.5), tables: Optional[tuple] = None) -> list:
    """A prepared image (sides a multiple of 28) -> the tower's inputs, padded to `capacity`
    patches: patches [capacity, 588], position embedding, rotary cos and sin ([capacity, 1, 72]),
    attention mask ([1, 1, capacity]: 0 for the image's patches, MASKED for the padding). tables:
    the grid's (position embedding, cos, sin), when they are at hand."""
    gh, gw = pocr_grid(rgb.shape)
    n = gh * gw
    if n > capacity:
        raise ValueError(f"{rgb.shape[1]} x {rgb.shape[0]} is past the encoder's {capacity} patches")
    x = np.zeros((capacity, 3 * POCR_PATCH * POCR_PATCH), np.float32)
    x[:n] = pocr_patches(rgb, mean, std)
    p, c, s = tables if tables is not None else (pocr_pos_embed(table, gh, gw),) + rotary(inv_freq, gh, gw)
    pos = np.zeros((capacity, table.shape[1]), np.float32)
    pos[:n] = p
    cos = np.ones((capacity, 1, c.shape[1]), np.float32)
    sin = np.zeros((capacity, 1, s.shape[1]), np.float32)
    cos[:n, 0], sin[:n, 0] = c, s
    mask = np.zeros((1, 1, capacity), np.float32)
    mask[..., n:] = MASKED
    return [x, pos, cos, sin, mask]


def pocr_positions(shape, start: int) -> np.ndarray:
    """An image's rows' rotary positions in the language model, [(H/28)(W/28), 3] int32: start,
    start + row, start + column over the merged grid, row by row. Text after the image continues at
    start + max(H, W) / 28."""
    gh, gw = pocr_grid(shape)
    r, c = np.meshgrid(np.arange(gh // MERGE), np.arange(gw // MERGE), indexing="ij")
    p = np.stack([np.zeros(r.size, np.int64), r.ravel(), c.ravel()], 1) + start
    return np.ascontiguousarray(p, dtype=np.int32)


class PaddleOcrVision:
    """A model directory's PaddleOCR-VL vision encoder (model.json "vision", kind "paddleocr_vl"):
    one or more compiled towers, each over a patch count; an image runs on the smallest that takes
    it (the bigger ones load only when an image needs them)."""

    def __init__(self, model_dir: str, spec: dict, core: Optional[int] = None):
        """core: the NPU core the towers run on (None: all of them)."""
        self.spec = spec
        enc = sorted(((int(e["patches"]), e["file"]) for e in spec["encoders"]), key=lambda e: e[0])
        if not enc:
            raise ValueError("model.json's vision lists no encoder: attach one (python -m rcdl.llm.vision attach)")
        self._enc = [(n, os.path.join(model_dir, f)) for n, f in enc]
        self.capacity = enc[-1][0]
        self.min_pixels, self.max_pixels = int(spec["min_pixels"]), int(spec["max_pixels"])
        self.image_token = int(spec["image_token"])
        self.placeholder = spec.get("placeholder", POCR_PLACEHOLDER)
        self.mean, self.std = spec.get("mean", (0.5,) * 3), spec.get("std", (0.5,) * 3)
        tables = np.load(os.path.join(model_dir, spec["tables"]))
        self._pos, self._inv_freq = tables["pos_embed"].astype(np.float32), tables["inv_freq"].astype(np.float32)
        self._core = core
        self._engines: dict = {}
        self._grids: dict = {}  # (rows, columns) -> (position embedding, cos, sin)
        self.last_patches = 0   # the patch count of the encoder the last image ran on

    def engine(self, capacity: int):
        e = self._engines.get(capacity)
        if e is None:
            from .. import Engine, NpuCore
            core = {None: NpuCore.ALL, 0: NpuCore.CORE_0, 1: NpuCore.CORE_1, 2: NpuCore.CORE_2}[self._core]
            e = self._engines[capacity] = Engine(dict(self._enc)[capacity], core)
        return e

    def prepare(self, image) -> np.ndarray:
        """An image (path, PIL image or RGB array) -> the encoder's view of it: resized as the
        processor does (sides a multiple of 28, aspect ratio kept, within the pixel budget; past
        the biggest encoder, down to it), HxWx3 uint8 RGB."""
        rgb = load_image(image)
        h, w = pocr_smart_resize(rgb.shape[0], rgb.shape[1], self.min_pixels, self.max_pixels)
        # (rounding a side up to 28 can take an extreme aspect ratio past the budget: then down to the biggest encoder)
        if (h // POCR_PATCH) * (w // POCR_PATCH) > self.capacity:
            h, w = pocr_smart_resize(rgb.shape[0], rgb.shape[1], POCR_FACTOR * POCR_FACTOR,
                                     self.capacity * POCR_PATCH * POCR_PATCH)
        return resize(rgb, h, w)

    def tokens(self, shape) -> int:
        gh, gw = pocr_grid(shape)
        return gh * gw // (MERGE * MERGE)

    def capacity_for(self, shape) -> int:
        """The patch count of the encoder an image of this (prepared) shape runs on."""
        gh, gw = pocr_grid(shape)
        for n, _ in self._enc:
            if gh * gw <= n:
                return n
        raise ValueError(f"{shape[1]} x {shape[0]} is past the biggest encoder's {self.capacity} patches")

    def inputs(self, rgb: np.ndarray, capacity: Optional[int] = None) -> list:
        g = pocr_grid(rgb.shape)
        t = self._grids.get(g)
        if t is None:
            t = self._grids[g] = (pocr_pos_embed(self._pos, *g),) + rotary(self._inv_freq, *g)
            while len(self._grids) > 8:
                self._grids.pop(next(iter(self._grids)))
        return pocr_inputs(rgb, self._pos, self._inv_freq, capacity or self.capacity_for(rgb.shape), self.mean,
                           self.std, t)

    def embed(self, rgb: np.ndarray) -> np.ndarray:
        """A prepared image -> its rows, [tokens, hidden] float32."""
        cap = self.capacity_for(rgb.shape)
        out = np.asarray(self.engine(cap).infer(self.inputs(rgb, cap))[0]).reshape(cap // (MERGE * MERGE), -1)
        self.last_patches = cap
        return np.ascontiguousarray(out[:self.tokens(rgb.shape)], dtype=np.float32)

    def positions(self, shape, start: int) -> np.ndarray:
        return pocr_positions(shape, start)


def open_vision(model_dir: str, spec: dict, core: Optional[int] = None):
    """A model directory's vision encoder, by its model.json "vision" entry."""
    kind = spec.get("kind", "qwen3.5")
    if kind == "lfm3":
        return Lfm3Vision(model_dir, spec, core)
    if kind == "paddleocr_vl":
        return PaddleOcrVision(model_dir, spec, core)
    if kind not in ("qwen3.5", "qwen3_vl"):
        raise ValueError(f"a vision encoder of kind {kind!r}: this version reads qwen3.5, qwen3_vl, lfm3 and "
                         "paddleocr_vl")
    return Vision(model_dir, spec, core)


# ── making the encoder ───────────────────────────────────────────────────────────────
def tower(vis, premerge: bool = False):  # pragma: no cover (torch)
    """A checkpoint's vision tower (transformers' model.model.visual) as the graph the NPU runs:
    forward(patches, pos, cos, sin, mask) -> rows (or (rows, *deepstack) for Qwen3-VL), the inputs
    those of Vision.inputs. premerge: the tower also returns each capturable block's output before
    its merger (the DeepStack layers' pre-merge tokens, then the last block's), the features a
    mask decoder reads."""
    import torch

    def rotate_half(x):
        a, b = x.chunk(2, dim=-1)
        return torch.cat((-b, a), dim=-1)

    ds_idx = list(getattr(vis, "deepstack_visual_indexes", ()) or ())
    if ds_idx:
        if sorted(set(ds_idx)) != ds_idx or ds_idx[0] < 0 or ds_idx[-1] >= len(vis.blocks):
            raise ValueError("DeepStack indexes must name distinct vision blocks in ascending order")
        mergers = getattr(vis, "deepstack_merger_list", None)
        if mergers is None or len(mergers) != len(ds_idx):
            raise ValueError("deepstack_visual_indexes does not match deepstack_merger_list")
    if premerge and (not ds_idx or ds_idx[-1] == len(vis.blocks) - 1):
        raise ValueError("a tower's pre-merge outputs need DeepStack layers before its last block")
    ds_pos = {layer: k for k, layer in enumerate(ds_idx)}

    class Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.vis = vis
            self.premerge = premerge
            p = vis.patch_embed.proj
            self.register_buffer("w", p.weight.detach().reshape(p.weight.shape[0], -1).clone())
            self.register_buffer("b", p.bias.detach().clone())

        def forward(self, x, pos, cos, sin, mask):
            n = x.shape[0]
            h = x @ self.w.T + self.b + pos
            ds, pre = [], []
            for idx, blk in enumerate(self.vis.blocks):
                at = blk.attn
                qkv = at.qkv(blk.norm1(h)).reshape(n, 3, at.num_heads, at.head_dim)
                q, k, v = qkv[:, 0], qkv[:, 1], qkv[:, 2]
                q = q * cos + rotate_half(q) * sin
                k = k * cos + rotate_half(k) * sin
                q, k, v = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
                a = torch.softmax((q @ k.transpose(1, 2)) * at.scaling + mask, dim=-1) @ v
                h = h + at.proj(a.transpose(0, 1).reshape(n, -1))
                h = h + blk.mlp(blk.norm2(h))
                if idx in ds_pos:
                    ds.append(self.vis.deepstack_merger_list[ds_pos[idx]](h))
                    if self.premerge:
                        pre.append(h)
            if self.premerge:
                pre.append(h)
            out = self.vis.merger(h)
            if self.premerge:
                return (out, *ds, *pre)
            return (out, *ds) if ds else out

    if not (vis.interpolation_mode == "bilinear" and vis.interpolation_align_corners):
        raise ValueError("the tower's position table is not resampled bilinear with aligned corners")
    return Tower().eval()


def _vision_tower(ckpt: str):  # pragma: no cover (torch)
    """A Qwen3.5 checkpoint's vision tower in float32. Loads only the `model.visual.*` tensors
    when transformers' Qwen3.5 vision class is available (much less memory than the whole model,
    and works for 2B / StartLux 4B checkpoints whose text model is large); otherwise falls back
    to loading the full conditional-generation model."""
    import glob
    import torch
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(ckpt, local_files_only=True)
        if cfg.model_type == "qwen3_vl":
            from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel as Tower
        else:
            from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5VisionModel as Tower
        if not hasattr(cfg, "vision_config"):
            raise ValueError("the checkpoint has no vision_config")
        vis = Tower(cfg.vision_config)
        sd = {}
        for f in sorted(glob.glob(os.path.join(ckpt, "*.safetensors"))):
            from safetensors import safe_open
            with safe_open(f, "pt") as sf:
                for k in sf.keys():
                    if k.startswith("model.visual."):
                        sd[k[len("model.visual."):]] = sf.get_tensor(k).float()
        missing, unexpected = vis.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise ValueError(f"vision weights do not match the tower: missing {missing[:3]}, extra {unexpected[:3]}")
        del sd
        vis = vis.to(dtype=torch.float32).eval()
        # The Qwen3.5 processor resamples pos_embed bilinearly with aligned corners; the vision
        # model in transformers does this in fast_pos_embed_interpolate.
        vis.interpolation_mode = "bilinear"
        vis.interpolation_align_corners = True
        return vis
    except ImportError:
        with open(os.path.join(ckpt, "config.json"), encoding="utf-8") as f:
            arch = json.load(f).get("model_type")
        if arch == "qwen3_vl":
            from transformers import Qwen3VLForConditionalGeneration as Model
        else:
            from transformers import Qwen3_5ForConditionalGeneration as Model
        model = Model.from_pretrained(ckpt, dtype=torch.float32, local_files_only=True).eval()
        return model.model.visual


def export(ckpt: str, out_dir: str, capacity: int = 576, image: Optional[str] = None,
           premerge: bool = False) -> str:  # pragma: no cover (torch)
    """The checkpoint's vision tower over `capacity` patches -> out_dir/vision_<capacity>.onnx
    (inputs: patches, position embedding, rotary cos and sin, attention mask; outputs: embeds, plus
    deepstack_0..k for Qwen3-VL, plus premerge_0..k with `premerge`: the DeepStack layers' outputs
    before their mergers and the last block's) and the tables Vision.inputs needs ->
    out_dir/vision_<capacity>.npz."""
    import torch

    vis = _vision_tower(ckpt)
    ds_idx = list(getattr(vis, "deepstack_visual_indexes", ()) or ())
    pre_layers = (ds_idx + [len(vis.blocks) - 1]) if premerge else []
    if premerge and (not ds_idx or ds_idx[-1] == len(vis.blocks) - 1):
        raise ValueError("premerge needs the checkpoint's DeepStack layers before its last block")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"vision_{capacity}")
    dim, hd = vis.config.hidden_size, vis.config.hidden_size // vis.config.num_heads
    args = (torch.zeros(capacity, 3 * TEMPORAL * PATCH * PATCH), torch.zeros(capacity, dim),
            torch.ones(capacity, 1, hd), torch.zeros(capacity, 1, hd), torch.zeros(1, 1, capacity))
    out_names = (["embeds"] + [f"deepstack_{k}" for k in range(len(ds_idx))]
                 + [f"premerge_{k}" for k in range(len(pre_layers))])
    with torch.no_grad():  # (the exporter traces forward only; kept activations only cost memory)
        torch.onnx.export(tower(vis, premerge=premerge), args, stem + ".onnx",
                          input_names=["patches", "pos", "cos", "sin", "mask"],
                          output_names=out_names, opset_version=17, dynamo=False)
    table = vis.pos_embed.weight.detach().float().numpy()
    inv = vis.rotary_pos_emb.inv_freq.detach().float().numpy()
    extra = {"deepstack_visual_indexes": np.asarray(ds_idx, dtype=np.int64)} if ds_idx else {}
    if pre_layers:
        extra["premerge_layers"] = np.asarray(pre_layers, dtype=np.int64)
    np.savez(stem + ".npz", pos_embed=table, inv_freq=inv, patches=np.int64(capacity), **extra)
    # The compiler's sample (--sample), which it sets the fp16 ranges by: a real image when given,
    # else random patches with the tables and mask of a 4:3 image's grid (padded).
    if image:
        rgb = load_image(image)
        h, w = smart_resize(rgb.shape[0], rgb.shape[1], FACTOR * FACTOR, capacity * PATCH * PATCH)
        x = encoder_inputs(resize(rgb, h, w), table, inv, capacity)
    else:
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


def pocr_tower(ckpt: str):  # pragma: no cover (torch)
    """A PaddleOCR-VL checkpoint's vision tower and projector as the graph the NPU runs (our own torch
    code over the checkpoint's weights, float32): forward(patches, pos, cos, sin, mask) -> rows, the
    inputs those of pocr_inputs; and the tables the board needs (position table, rotary
    frequencies). (The rotary products, broadcast over the heads, run on the CPU between the
    NPU's pieces: about a tenth of the tower's time on the board.)"""
    import torch
    from .convert import SafeTensors

    F = torch.nn.functional
    cfg = json.load(open(os.path.join(ckpt, "config.json")))
    v = cfg["vision_config"]
    if v["patch_size"] != POCR_PATCH or v["spatial_merge_size"] != MERGE or v["hidden_act"] != "gelu_pytorch_tanh":
        raise ValueError("a PaddleOCR-VL tower of another shape (patch, merge, activation)")
    files = sorted(f for f in os.listdir(ckpt) if f.endswith(".safetensors"))
    src = SafeTensors([os.path.join(ckpt, f) for f in files])
    pre = "visual.vision_model."
    C, nh, L = v["hidden_size"], v["num_attention_heads"], v["num_hidden_layers"]
    hd, eps = C // nh, v["layer_norm_eps"]

    def w(name):
        return torch.from_numpy(np.ascontiguousarray(src.get(name), dtype=np.float32))

    # rotate_half as a product: x @ R = cat(-x[half:], x[:half]) (on the NPU, not a slice and a concat)
    half = hd // 2
    R = torch.zeros(hd, hd)
    R[torch.arange(half) + half, torch.arange(half)] = -1.0
    R[torch.arange(half), torch.arange(half) + half] = 1.0

    class Tower(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("R", R.clone())
            pw = w(pre + "embeddings.patch_embedding.weight")
            self.register_buffer("pw", pw.reshape(pw.shape[0], -1).clone())
            self.register_buffer("pb", w(pre + "embeddings.patch_embedding.bias"))
            for j in range(L):
                p = f"{pre}encoder.layers.{j}."
                for n in ("layer_norm1", "layer_norm2"):
                    self.register_buffer(f"{n}_w{j}", w(p + n + ".weight"))
                    self.register_buffer(f"{n}_b{j}", w(p + n + ".bias"))
                for n in ("q_proj", "k_proj", "v_proj", "out_proj"):
                    self.register_buffer(f"{n}_w{j}", w(p + "self_attn." + n + ".weight"))
                    self.register_buffer(f"{n}_b{j}", w(p + "self_attn." + n + ".bias"))
                for n in ("fc1", "fc2"):
                    self.register_buffer(f"{n}_w{j}", w(p + "mlp." + n + ".weight"))
                    self.register_buffer(f"{n}_b{j}", w(p + "mlp." + n + ".bias"))
            self.register_buffer("post_w", w(pre + "post_layernorm.weight"))
            self.register_buffer("post_b", w(pre + "post_layernorm.bias"))
            for n in ("pre_norm.weight", "pre_norm.bias", "linear_1.weight", "linear_1.bias", "linear_2.weight",
                      "linear_2.bias"):
                self.register_buffer("pj_" + n.replace(".", "_"), w("mlp_AR." + n))

        def b(self, name):
            return getattr(self, name)

        def forward(self, x, pos, cos, sin, mask):
            n = x.shape[0]
            h = F.linear(x, self.pw, self.pb) + pos
            for j in range(L):
                y = F.layer_norm(h, (C,), self.b(f"layer_norm1_w{j}"), self.b(f"layer_norm1_b{j}"), eps)
                q = F.linear(y, self.b(f"q_proj_w{j}"), self.b(f"q_proj_b{j}")).reshape(n, nh, hd)
                k = F.linear(y, self.b(f"k_proj_w{j}"), self.b(f"k_proj_b{j}")).reshape(n, nh, hd)
                val = F.linear(y, self.b(f"v_proj_w{j}"), self.b(f"v_proj_b{j}")).reshape(n, nh, hd)
                q = q * cos + (q @ self.R) * sin
                k = k * cos + (k @ self.R) * sin
                q, k, val = q.transpose(0, 1), k.transpose(0, 1), val.transpose(0, 1)
                a = torch.softmax((q @ k.transpose(1, 2)) * (hd ** -0.5) + mask, dim=-1) @ val
                h = h + F.linear(a.transpose(0, 1).reshape(n, C), self.b(f"out_proj_w{j}"), self.b(f"out_proj_b{j}"))
                y = F.layer_norm(h, (C,), self.b(f"layer_norm2_w{j}"), self.b(f"layer_norm2_b{j}"), eps)
                y = F.gelu(F.linear(y, self.b(f"fc1_w{j}"), self.b(f"fc1_b{j}")), approximate="tanh")
                h = h + F.linear(y, self.b(f"fc2_w{j}"), self.b(f"fc2_b{j}"))
            h = F.layer_norm(h, (C,), self.post_w, self.post_b, eps)
            y = F.layer_norm(h, (C,), self.pj_pre_norm_weight, self.pj_pre_norm_bias, 1e-5)
            y = y.reshape(n // (MERGE * MERGE), MERGE * MERGE * C)
            y = F.gelu(F.linear(y, self.pj_linear_1_weight, self.pj_linear_1_bias))
            return F.linear(y, self.pj_linear_2_weight, self.pj_linear_2_bias)

    table = src.get(pre + "embeddings.position_embedding.weight").astype(np.float32)
    dim = hd // 2
    inv_freq = (1.0 / (10000.0 ** (np.arange(0, dim, 2, dtype=np.float32) / dim))).astype(np.float32)
    return Tower().eval(), table, inv_freq


def export_pocr(ckpt: str, out_dir: str, image: str, capacity: int = 1024,
                max_pixels: int = 1003520) -> str:  # pragma: no cover (torch)
    """A PaddleOCR-VL checkpoint's tower over `capacity` patches -> out_dir/pocr_vision_<capacity>.onnx
    (inputs: patches, position embedding, rotary cos and sin, attention mask), the tables the board
    needs -> out_dir/pocr_vision_<capacity>.npz, and the compiler's sample (its fp16 ranges):
    `image` (a document crop, prepared as the board prepares it, within the capacity) ->
    out_dir/pocr_vision_<capacity>_sample.npz."""
    import torch
    tower, table, inv_freq = pocr_tower(ckpt)
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.join(out_dir, f"pocr_vision_{capacity}")
    rgb = load_image(image)
    h, w = pocr_smart_resize(rgb.shape[0], rgb.shape[1], 112896, min(max_pixels, capacity * POCR_PATCH * POCR_PATCH))
    x = pocr_inputs(resize(rgb, h, w), table, inv_freq, capacity)
    args = tuple(torch.from_numpy(a) for a in x)
    torch.onnx.export(tower, args, stem + ".onnx", input_names=["patches", "pos", "cos", "sin", "mask"],
                      output_names=["rows"], opset_version=17, dynamo=False)
    np.savez(stem + ".npz", kind="paddleocr_vl", pos_embed=table, inv_freq=inv_freq, patches=np.int64(capacity))
    np.savez(stem + "_sample.npz", **{f"in{k}": a for k, a in enumerate(x)})
    return stem + ".onnx"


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
    if os.path.basename(base).startswith("pocr_vision_"):
        return _attach_pocr(model_dir, m, rnpu, max_pixels)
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
    indexes = z.get("deepstack_visual_indexes")
    qwen3_vl = m.get("arch") == "qwen3_dense" and m.get("tokenizer", {}).get("chat_dialect") == "qwen3-instruct"
    if qwen3_vl or indexes is not None:
        if (not qwen3_vl or indexes is None or indexes.ndim != 1 or indexes.dtype.kind != "i"
                or not 0 < indexes.size <= m["config"].get("layers", 256)
                or indexes[0] < 0 or np.any(indexes[1:] <= indexes[:-1])):
            raise ValueError("vision: expected ordered DeepStack indexes for a Qwen3-VL language model")
        m["version"] = 3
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
        if "deepstack_visual_indexes" in z and len(z["deepstack_visual_indexes"]):
            ds_idx = [int(i) for i in z["deepstack_visual_indexes"]]
            m["vision"]["kind"] = "qwen3_vl"
            m["vision"]["deepstack"] = len(ds_idx)
            m["vision"]["deepstack_visual_indexes"] = ds_idx
        if "premerge_layers" in z and len(z["premerge_layers"]):
            if m["vision"].get("kind") != "qwen3_vl":
                raise ValueError("pre-merge outputs need a Qwen3-VL tower with DeepStack")
            pre = [int(i) for i in z["premerge_layers"]]
            m["vision"]["premerge"] = len(pre)
            m["vision"]["premerge_layers"] = pre
    from .convert import change_notice, liquid_notice, sha256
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
    elif os.path.isfile(os.path.join(model_dir, "NOTICE.md")):  # (written with the license: it names every change)
        with open(os.path.join(model_dir, "NOTICE.md"), "w", encoding="utf-8") as f:
            f.write(change_notice(m))
    return m["vision"]


def _attach_pocr(model_dir: str, m: dict, rnpu: str, max_pixels: Optional[int]) -> dict:
    """attach for a PaddleOCR-VL tower: adds it to the model's encoders (one per patch count; an
    encoder of the same count is replaced). max_pixels: the pictures' budget, at most the biggest
    encoder's patches' worth (default: the processor's 1,003,520, or that worth if smaller)."""
    special = m.get("tokenizer", {}).get("special", {})
    if m.get("tokenizer", {}).get("chat_dialect") != "paddleocr_vl" or "<|IMAGE_PLACEHOLDER|>" not in special:
        raise ValueError("a PaddleOCR-VL encoder goes with a PaddleOCR-VL language model (python -m rcdl.llm.convert)")
    tables = os.path.splitext(rnpu)[0] + ".npz"
    if not os.path.isfile(tables):
        raise ValueError(f"no {os.path.basename(tables)} beside the encoder (python -m rcdl.llm.vision export-pocr)")
    z = np.load(tables)
    capacity = int(z["patches"])
    prev = m.get("vision", {}) if m.get("vision", {}).get("kind") == "paddleocr_vl" else {}
    old_tables = prev.get("tables")
    if old_tables:  # every encoder of a model shares one table file: the same tables
        o = np.load(os.path.join(model_dir, old_tables))
        if not (np.array_equal(o["pos_embed"], z["pos_embed"]) and np.array_equal(o["inv_freq"], z["inv_freq"])):
            raise ValueError("this encoder's tables differ from the model's other encoders': export them from one checkpoint")
    for src in (rnpu,) + (() if old_tables else (tables,)):
        dst = os.path.join(model_dir, os.path.basename(src) if src == rnpu else "pocr_vision_tables.npz")
        if os.path.abspath(dst) != os.path.abspath(src):
            shutil.copyfile(src, dst)
    encoders = [e for e in prev.get("encoders", []) if int(e["patches"]) != capacity]
    encoders = sorted(encoders + [{"patches": capacity, "file": os.path.basename(rnpu)}], key=lambda e: e["patches"])
    biggest = encoders[-1]["patches"] * POCR_PATCH * POCR_PATCH
    hi = max_pixels or min(1003520, biggest)  # (the processor's own budget, or what the encoders take)
    if hi > biggest:
        raise ValueError(f"max_pixels {hi} is past the biggest encoder's {encoders[-1]['patches']} patches ({biggest} pixels)")
    m["vision"] = {"kind": "paddleocr_vl", "encoders": encoders, "tables": "pocr_vision_tables.npz",
                   "min_pixels": min(112896, hi), "max_pixels": hi, "patch": POCR_PATCH, "merge": MERGE, "temporal": 1,
                   "image_token": special["<|IMAGE_PLACEHOLDER|>"], "placeholder": POCR_PLACEHOLDER,
                   "mean": [0.5] * 3, "std": [0.5] * 3}
    from .convert import sha256
    files = m.setdefault("files", {})
    for f in [f for f in files if f.startswith("pocr_vision_")]:
        del files[f]
    for f in [e["file"] for e in encoders] + ["pocr_vision_tables.npz"]:
        files[f] = sha256(os.path.join(model_dir, f))
    with open(os.path.join(model_dir, "model.json"), "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    return m["vision"]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export", help="the vision tower -> ONNX and its tables (torch, transformers)")
    e.add_argument("ckpt")
    e.add_argument("out_dir")
    e.add_argument("--patches", type=int, default=576, help="the encoder's patch count (576: 384 x 384)")
    e.add_argument("--image", default=None, help="optional photo: the compiler sets the fp16 ranges by it")
    e.add_argument("--premerge", action="store_true",
                   help="Qwen3-VL: also output the pre-merge features (a mask decoder's inputs)")
    x = sub.add_parser("export-lfm3", help="an LFM3-VL tower -> ONNX pieces and their tables (torch)")
    x.add_argument("ckpt")
    x.add_argument("out_dir")
    x.add_argument("--image", required=True, help="a photo: the compiler sets the pieces' fp16 ranges by it")
    x.add_argument("--patches", type=int, default=576, help="the encoder's patch count (576: 147,456 pixels)")
    pc = sub.add_parser("export-pocr", help="a PaddleOCR-VL tower and projector -> ONNX and its tables (torch)")
    pc.add_argument("ckpt")
    pc.add_argument("out_dir")
    pc.add_argument("--image", required=True, help="a document crop: the compiler sets the fp16 ranges by it")
    pc.add_argument("--patches", type=int, default=1024, help="the encoder's patch count (1024: 200,704 pixels)")
    a = sub.add_parser("attach", help="add a compiled encoder to a converted model")
    a.add_argument("model_dir")
    a.add_argument("rnpu")
    a.add_argument("--max-pixels", type=int, default=None,
                   help="the pictures' pixel budget (default: the encoder's patches' worth; a d1 model rounds its "
                        "pictures' sides up past it, so its encoder takes some patches more)")
    args = ap.parse_args(argv)
    if args.cmd in ("export", "export-lfm3", "export-pocr") and args.patches % (MERGE * MERGE):
        sys.exit(f"--patches must be a multiple of {MERGE * MERGE}")
    if args.cmd == "export":
        print(export(args.ckpt, args.out_dir, args.patches, args.image, premerge=args.premerge))
    elif args.cmd == "export-pocr":
        print(export_pocr(args.ckpt, args.out_dir, args.image, args.patches))
    elif args.cmd == "export-lfm3":
        print("\n".join(export_lfm3(args.ckpt, args.out_dir, args.image, args.patches)))
    else:
        print(json.dumps(attach(args.model_dir, args.rnpu, max_pixels=args.max_pixels)))


if __name__ == "__main__":
    main()
