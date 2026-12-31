# SPDX-License-Identifier: Apache-2.0
"""WeVisOne-VL structured visual tasks for RCDL.

WeVisOne-VL (Tencent WeChat Vision) is a Qwen3-VL checkpoint whose decoder was trained to
answer a fixed family of *task prompts* with a compact, machine-readable syntax: one
``<ref>label</ref>`` block followed by an annotated shape (``<box>``, ``<point>`` or
``<polygon>``) holding tokenized coordinates (``<0>``..``<1000>``), and, on the pixel
branch, an ``<OBJ>`` marker the mask decoder reads.  This module builds those prompts and
turns the reply back into Python data so the rest of RCDL can expose target-level results
without string parsing.

The released checkpoint does not emit a JSON object; the structured layer below is
intentionally strict about coordinates (bounded to 0..1000, a valid box has
x2 > x1 and y2 > y1) and treats a bare `None` / empty reply as a *rejection*:

    import rcdl.llm
    from rcdl.llm import wevisone

    m = rcdl.llm.load("wevisone-vl-2b-w8")
    result = wevisone.run(m, "scene.jpg", task="detection", query=["person", "car"])
    for obj in result.objects:
        print(obj.label, obj.coords)   # pixel-space x1 y1 x2 y2

The model itself is an ordinary Qwen3-VL checkpoint with a separate ``lm_head`` and an
extended vocabulary (the coordinate and shape tokens above): convert it with
``python -m rcdl.llm.convert`` and attach its vision tower with ``python -m rcdl.llm.vision``
(see docs/LLM.md).

The pixel / alpha branch (`segmentation`, `matting`) runs WeVisOne's 9.6M-parameter coarse
mask decoder on the NPU (``MaskDecoder``, an ``.rnpu`` compiled from the checkpoint's
``mask_decoder.pt`` sidecar): for those tasks the language model sees the image resized to
the decoder's pre-merge grid (448 x 448 for the 28 x 28 build), the reply's ``<OBJ>`` markers'
hidden states and the normalized boxes it wrote are fed to the decoder with the vision
encoder's pre-merge features, and ``VisualTaskResult.masks`` carries one float32 [H, W]
probability map per box.  A model without a mask decoder still parses ``obj_boxes`` and
``<OBJ>`` so a caller can run that decoder separately.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence

import numpy as np


# Released checkpoint task prompts.  `segmentation` and `matting` request the
# pixel branch; they are listed separately so callers can gate them explicitly.
TASKS = (
    "detection",
    "referring",
    "point",
    "count_box",
    "count_point",
    "segmentation",
    "matting",
    "ocr",
    "ocr_grounding",
    "visual_prompt",
    "freeform",
)
PIXEL_TASKS = ("segmentation", "matting")

_STOP = re.compile(r"<\|im_end\|>|<\|endoftext\|>")
_REF = re.compile(
    r"<ref>(.*?)</ref>\s*<(box|point|polygon)>(.*?)(?:</(?:box|point|polygon)>|<ref>|$)",
    re.DOTALL | re.IGNORECASE,
)
_BARE = re.compile(
    r"<(box|point|polygon)>(.*?)(?:</\1>|<(?:box|point|polygon)>|$)",
    re.DOTALL | re.IGNORECASE,
)
_BOX = re.compile(r"<box>(.*?)(?:</box>|$)", re.DOTALL | re.IGNORECASE)
_COORD = re.compile(r"<(\d{1,4})>")
_NONE = re.compile(r"^\s*(?:none|no|nothing)\s*$", re.IGNORECASE)
_EMPTY = re.compile(r"<(?:box|point)>\s*(?:none|nothing)\s*</(?:box|point)>", re.IGNORECASE)
_OBJ = re.compile(r"<OBJ>", re.IGNORECASE)


@dataclass
class VisualObject:
    """One target-level annotation, in normalized and pixel space.

    ``normalized`` and ``coords`` are flat lists: ``[x1, y1, x2, y2]`` for a box,
    ``[x, y]`` for a point and ``[x0, y0, x1, y1, ...]`` for a polygon.
    """

    label: str
    kind: str  # box | point | polygon
    normalized: list[float]
    coords: list[float]
    has_obj: bool = False
    raw: list[int] = field(default_factory=list)

    @property
    def is_box(self) -> bool:
        return self.kind == "box"

    @property
    def is_point(self) -> bool:
        return self.kind == "point"


@dataclass
class VisualTaskResult:
    """One task's parsed reply."""

    task: str
    response: str
    prompt: str = ""
    objects: list[VisualObject] = field(default_factory=list)
    rejected: bool = False
    warnings: list[str] = field(default_factory=list)
    obj_boxes: list[list[float]] = field(default_factory=list)
    raw_boxes: list[list[int]] = field(default_factory=list)
    masks: list = field(default_factory=list)  # pixel tasks: float32 [H, W] probabilities, one per obj box

    @property
    def empty(self) -> bool:
        return not self.objects and not self.rejected and not self.obj_boxes

    def count(self) -> int:
        """The number of distinct annotated targets (points count individually)."""
        return len(self.objects) or len(self.obj_boxes)


# ---- prompt building ----------------------------------------------------------
def _labels(query: str | Iterable[str]) -> list[str]:
    if isinstance(query, str):
        return [item.strip() for item in query.splitlines() if item.strip()]
    return [str(item).strip() for item in query if str(item).strip()]


def _text(query: str | Iterable[str]) -> str:
    if isinstance(query, str):
        return query.strip()
    return " ".join(str(item).strip() for item in query if str(item).strip())


def _phrase(query: str | Iterable[str]) -> str:
    text = _text(query)
    return text if not text or text[-1] in ".?!" else text + "."


def _box_tokens(boxes: Sequence[Sequence[float]], width: int, height: int) -> str:
    encoded = []
    for box in boxes:
        if len(box) < 4 or width <= 0 or height <= 0:
            continue
        values = (
            float(box[0]) / width,
            float(box[1]) / height,
            float(box[2]) / width,
            float(box[3]) / height,
        )
        bins = [max(0, min(1000, int(value * 1000))) for value in values]
        encoded.append("".join(f"<{value}>" for value in bins))
    return ",".join(encoded)


def build_prompt(
    task: str,
    query: str | Iterable[str] = "",
    *,
    reference_boxes: Sequence[Sequence[float]] | None = None,
    image_size: tuple[int, int] = (0, 0),
) -> str:
    """Build the exact instruction family used by the released checkpoint.

    Multiple detection labels can be a list of strings or newline separated; a
    referring expression stays a single phrase even when it contains commas.
    ``reference_boxes`` are pixel-space ``[x1, y1, x2, y2]`` for ``visual_prompt``.
    """
    task = task.strip().lower()
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; choose from {', '.join(TASKS)}")
    labels = _labels(query)
    text_query = _text(query)
    if task == "detection":
        return "Locate all the instances that match the following description: " + ". ".join(labels) + "."
    if task == "referring":
        return "Locate the instances that match the following description: " + _phrase(query)
    if task == "point":
        return "point to: " + ". ".join(labels)
    if task == "count_box":
        return f"How many {text_query or 'objects'} in the image? Please count them with boxes."
    if task == "count_point":
        return f"How many {text_query or 'objects'} in the image?"
    if task in PIXEL_TASKS:
        return (
            "Locate the instances that match the following description and "
            "provide the alpha mattes: " + _phrase(query)
        )
    if task == "ocr":
        return "detect all the word in the box format"
    if task == "ocr_grounding":
        return "Locate the following text in the image: " + text_query
    if task == "visual_prompt":
        width, height = image_size
        coords = _box_tokens(reference_boxes or [], width, height)
        visual_prompt = f"<ref>object 1</ref><box>{coords}</box>"
        return "Locate all similar objects in the image based on the reference boxes: " + visual_prompt
    return text_query


# ---- parsing -------------------------------------------------------------------
def _clean(text: str) -> str:
    return _STOP.split(text or "", 1)[0].strip()


def _tokens(text: str) -> list[int]:
    return [int(value) for value in _COORD.findall(text)]


def _annotations(text: str) -> list[tuple[str, str, str]]:
    """All ``(label, kind, body)`` triples, allowing truncated tails."""
    return [(label.strip() or "object", kind.lower(), body) for label, kind, body in _REF.findall(text)]


def _valid(values: Sequence[int]) -> bool:
    return all(0 <= v <= 1000 for v in values)


def parse_objects(text: str, width: int = 0, height: int = 0, *, allow_bare: bool = False) -> list[VisualObject]:
    """Reply text -> target-level objects in normalized and pixel space.

    ``allow_bare`` accepts shapes without a ``<ref>`` block, as the pointing tasks do
    when the model omits the label.
    """
    text = _clean(text)
    annotations = _annotations(text)
    if not annotations and allow_bare:
        annotations = [("object", kind.lower(), body) for kind, body in _BARE.findall(text)]
    out: list[VisualObject] = []
    for label, kind, body in annotations:
        has_obj = bool(_OBJ.search(body))
        core = _OBJ.sub("", body)
        if kind == "polygon":
            for segment in core.split(","):
                values = _tokens(segment)
                values = values[: len(values) - len(values) % 2]
                if len(values) < 6 or not _valid(values):
                    continue
                norm = [v / 1000.0 for v in values]
                coords = [norm[i] * (width if i % 2 == 0 else height) for i in range(len(norm))]
                out.append(VisualObject(label, kind, norm, coords, has_obj, values))
            continue
        values = _tokens(core)
        size, step = (2, 2) if kind == "point" else (4, 4)
        for offset in range(0, len(values) - size + 1, step):
            chunk = values[offset: offset + size]
            if not _valid(chunk):
                continue
            norm = [v / 1000.0 for v in chunk]
            if kind == "box":
                if not (norm[2] > norm[0] and norm[3] > norm[1]):
                    continue
                coords = [norm[0] * width, norm[1] * height, norm[2] * width, norm[3] * height]
            else:
                coords = [norm[0] * width, norm[1] * height]
            out.append(VisualObject(label, kind, norm, coords, has_obj, chunk))
    return out


def parse_obj_boxes(text: str) -> tuple[list[list[float]], list[list[int]]]:
    """Normalized xyxy boxes immediately followed by ``<OBJ>``, and the raw token values.

    As the official ``parse_seg_boxes``: every ``<box>`` body, split at ``<OBJ>``,
    contributes the last four coordinate tokens before each marker.
    """
    boxes: list[list[float]] = []
    raw: list[list[int]] = []
    for body in _BOX.findall(_clean(text)):
        for prefix in _OBJ.split(body)[:-1]:
            numbers = _tokens(prefix)
            if len(numbers) < 4:
                continue
            chunk = numbers[-4:]
            if not _valid(chunk):
                continue
            x1, y1, x2, y2 = [v / 1000.0 for v in chunk]
            if x2 > x1 and y2 > y1:
                boxes.append([x1, y1, x2, y2])
                raw.append(chunk)
    return boxes, raw


def parse_result(
    response: str,
    task: str = "",
    *,
    width: int = 0,
    height: int = 0,
    prompt: str = "",
) -> VisualTaskResult:
    """A model reply -> ``VisualTaskResult`` (never raises on malformed output)."""
    task = task.strip().lower()
    text = _clean(response)
    warnings: list[str] = []
    if _NONE.match(text) or not text:
        return VisualTaskResult(task=task, response=response, prompt=prompt, rejected=True, warnings=warnings)
    try:
        objects = parse_objects(text, width, height, allow_bare=task in ("point", "count_point"))
    except (ValueError, TypeError) as exc:
        objects = []
        warnings.append(f"coordinates could not be parsed: {exc}")
    boxes, raw = parse_obj_boxes(text)
    if _OBJ.search(text) and not boxes:
        warnings.append("reply contains <OBJ> but no valid xyxy box precedes it")
    if not objects and not boxes and not _EMPTY.search(text):
        warnings.append("reply produced no parseable box / point")
    return VisualTaskResult(
        task=task,
        response=response,
        prompt=prompt,
        objects=objects,
        warnings=warnings,
        obj_boxes=boxes,
        raw_boxes=raw,
    )


# ---- mask decoder --------------------------------------------------------------
def _load_rgb(image: Any) -> np.ndarray:
    """A path, a PIL image or an HxWx3 uint8 RGB array -> HxWx3 uint8 RGB."""
    if isinstance(image, np.ndarray) and image.ndim == 3 and image.shape[2] == 3:
        return np.ascontiguousarray(image if image.dtype == np.uint8 else image.astype(np.uint8))
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        import cv2
        a = cv2.imread(str(image), cv2.IMREAD_COLOR)
        if a is None:
            raise ValueError(f"cannot read image {image!r}")
        return np.ascontiguousarray(a[:, :, ::-1])
    img = image if hasattr(image, "convert") else Image.open(image)
    return np.ascontiguousarray(np.asarray(img.convert("RGB")))


def _resize_rgb(rgb: np.ndarray, height: int, width: int) -> np.ndarray:
    """HxWx3 uint8 RGB -> height x width uint8 RGB (PIL's bicubic, as the decoder's reference)."""
    if rgb.shape[:2] == (height, width):
        return rgb
    try:
        from PIL import Image
    except ImportError:  # pragma: no cover
        import cv2
        return np.ascontiguousarray(cv2.resize(rgb, (width, height), interpolation=cv2.INTER_CUBIC))
    return np.ascontiguousarray(np.asarray(Image.fromarray(rgb).resize((width, height), Image.BICUBIC)))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """A logistic sigmoid over any shape (no overflow at large magnitudes)."""
    x = np.asarray(x, dtype=np.float32)
    pos, neg = x >= 0, x < 0
    out = np.empty_like(x)
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[neg])
    out[neg] = ex / (1.0 + ex)
    return out


def _resize_bilinear(planes: "np.ndarray", height: int, width: int) -> np.ndarray:
    """[Q, h, w] -> [Q, height, width] float32, bilinear with corners not aligned (torch's
    F.interpolate(mode='bilinear', align_corners=False)): what the decoder reference resizes its
    probability maps to the photo with."""
    a = np.asarray(planes, dtype=np.float32)
    if a.ndim == 2:
        a = a[None]
    q, h, w = a.shape
    if (h, w) == (height, width):
        return np.ascontiguousarray(a, dtype=np.float32)

    def taps(dst, src):
        y = (np.arange(dst, dtype=np.float64) + 0.5) * (src / dst) - 0.5
        y = np.clip(y, 0.0, src - 1.0)
        lo = np.floor(y).astype(np.int64)
        hi = np.minimum(lo + 1, src - 1)
        frac = (y - lo).astype(np.float32)
        return lo, hi, frac

    y0, y1, wy = taps(height, h)
    x0, x1, wx = taps(width, w)
    top = a[:, y0][:, :, x0] * (1 - wx)[None, None, :] + a[:, y0][:, :, x1] * wx[None, None, :]
    bot = a[:, y1][:, :, x0] * (1 - wx)[None, None, :] + a[:, y1][:, :, x1] * wx[None, None, :]
    out = top * (1 - wy)[None, :, None] + bot * wy[None, :, None]
    return np.ascontiguousarray(out, dtype=np.float32)



def _unrotate_hidden(hidden: np.ndarray, manifest: Optional[dict]) -> np.ndarray:
    """A captured layer output in a converted model's rotated residual basis -> the checkpoint's
    own basis.

    The w8 converter (default) rotates the residual stream by Q = diag(s0) H_n / sqrt(n)
    (``config.quant.rotation``); the layer outputs the engine captures are in that rotated
    basis, while the mask decoder's weights expect the checkpoint's basis.  For a plain
    Hadamard rotation (``residual_blocks = [1, n]``) the signs are the first draw of the
    converter's RNG seeded with ``config.quant.seed``; the inverse is x H diag(s0) / sqrt(n).
    """
    q = ((manifest or {}).get("config") or {}).get("quant") or {}
    x = np.asarray(hidden, dtype=np.float32)
    if not q.get("rotation"):
        return x
    blocks = q.get("residual_blocks") or []
    if len(blocks) != 2 or int(blocks[0]) != 1:
        raise ValueError(f"residual rotation blocks {blocks} are not a plain Hadamard rotation")
    n = int(blocks[1])
    if x.size != n:
        raise ValueError(f"hidden size {x.size} does not match the residual rotation width {n}")
    rng = np.random.default_rng(int(q.get("seed", 0)))
    s0 = rng.integers(0, 2, n).astype(np.float64) * 2 - 1
    return (fwht(x.astype(np.float64)) * s0 / np.sqrt(n)).astype(np.float32)


def fwht(x: np.ndarray) -> np.ndarray:
    """Fast Walsh-Hadamard transform along the last axis (length a power of two)."""
    x = np.asarray(x, dtype=np.float64).copy()
    h = 1
    while h < x.shape[-1]:
        y = x.reshape(*x.shape[:-1], -1, 2, h)
        a = y[..., 0, :].copy()
        y[..., 0, :] += y[..., 1, :]
        y[..., 1, :] = a - y[..., 1, :]
        h *= 2
    return x


class MaskDecoder:
    """WeVisOne-VL's coarse mask decoder, compiled for the NPU as an ``.rnpu`` (``model.json``
    "mask").

    Inputs (in order): the photo resized to ``image_size`` x ``image_size`` (RGB, [0, 1], NCHW),
    the vision encoder's pre-merge features for layers ``premerge_layers`` ([1, C, g, g] each),
    ``queries`` [hidden] vectors (the language model's hidden state at each ``<OBJ>``) and
    ``queries`` normalized xyxy boxes.  Output: ``queries`` [S/2, S/2] coarse logits.  The
    decoder is compiled for one pre-merge grid ``grid`` x ``grid``; the language model must see
    an image with that patch grid (``side`` = grid x patch pixels a side)."""

    def __init__(self, model_dir: str, spec: dict, core: Optional[int] = None):
        self.spec = dict(spec)
        self.path = os.path.join(model_dir, spec["file"])
        self.patch = int(spec.get("patch", 16))
        self.grid = int(spec.get("grid", 28))
        self.image_size = int(spec.get("image_size", 1024))
        self.queries = int(spec.get("queries", 8))
        self.layers = int(spec.get("layers", 4))
        self.obj_token = int(spec["obj_token"])
        self.premerge_layers = list(spec.get("premerge_layers", []))
        self._core = core
        self._engine = None

    @property
    def side(self) -> int:
        """The language-model image side whose patch grid the decoder was built for."""
        return self.grid * self.patch

    @property
    def engine(self):
        if self._engine is None:
            from .. import Engine, NpuCore
            core = {None: NpuCore.ALL, 0: NpuCore.CORE_0, 1: NpuCore.CORE_1, 2: NpuCore.CORE_2}[self._core]
            engine = Engine(self.path, core)
            want = self.layers + 3  # image, pre-merge features, t_seg, boxes
            if engine.num_inputs != want or engine.num_outputs != 1:
                raise ValueError(f"mask decoder: {engine.num_inputs} inputs / {engine.num_outputs} outputs, "
                                 f"expected {want} / 1")
            self._engine = engine
        return self._engine

    def decode(self, image: Any, boxes01: Sequence[Sequence[float]], t_seg: Sequence[Any],
               premerge: Any) -> list[np.ndarray]:
        """The photo (path, PIL image or RGB array), normalized xyxy boxes, the ``<OBJ>`` hidden
        states and the image's pre-merge features -> one float32 [H, W] probability map per box,
        in the photo's own size.  More boxes than the decoder's compiled ``queries`` are decoded
        in successive calls and concatenated in order."""
        rgb = _load_rgb(image)
        h, w = rgb.shape[:2]
        count = min(len(boxes01), len(t_seg))
        if count <= 0:
            return []
        pre = np.asarray(premerge)
        if pre.ndim != 4 or pre.shape[0] < self.layers or tuple(pre.shape[2:]) != (self.grid, self.grid):
            raise ValueError(f"pre-merge features {pre.shape}: expected [{self.layers}, C, {self.grid}, {self.grid}]")
        s = self.image_size
        img = _resize_rgb(rgb, s, s).astype(np.float32) / np.float32(255.0)
        image_input = np.ascontiguousarray(img.transpose(2, 0, 1)[None], dtype=np.float32)
        pre_inputs = [np.ascontiguousarray(pre[k][None], dtype=np.float32) for k in range(self.layers)]
        dim = int(np.asarray(t_seg[0]).size)
        probs = []
        # The compiled decoder takes `queries` boxes per call; more boxes are decoded in
        # chunked calls (a dense scene can have more targets than one call's fixed shape).
        for start in range(0, count, self.queries):
            stop = min(start + self.queries, count)
            t = np.zeros((self.queries, dim), np.float32)
            b = np.zeros((self.queries, 4), np.float32)
            for j, i in enumerate(range(start, stop)):
                t[j] = np.asarray(t_seg[i], dtype=np.float32).reshape(-1)
                b[j] = np.asarray(boxes01[i], dtype=np.float32).reshape(4)
            out = np.asarray(self.engine.infer([image_input] + pre_inputs + [t, b])[0], dtype=np.float32)
            if out.ndim < 3 or out.shape[0] < stop - start:
                raise ValueError(f"mask decoder output {out.shape}: expected [{self.queries}, h, w]")
            probs.append(_sigmoid(out[: stop - start]))
        return [m for m in _resize_bilinear(np.concatenate(probs, axis=0), h, w)]


def attach_mask(model_dir: str, rnpu: str, *, grid: int = 28, queries: int = 8,
                image_size: int = 1024, layers: int = 4) -> dict:
    """Copy a compiled mask decoder into a converted WeVisOne-VL model directory and record it
    in model.json ("mask").  The vision encoder must have been exported with pre-merge outputs
    (``python -m rcdl.llm.vision export --premerge``) and attached."""
    import hashlib
    import shutil
    mpath = os.path.join(model_dir, "model.json")
    with open(mpath, encoding="utf-8") as f:
        m = json.load(f)
    special = m.get("tokenizer", {}).get("special", {})
    if "<OBJ>" not in special:
        raise ValueError("this model's tokenizer has no <OBJ> token (not a WeVisOne-VL model)")
    vis = m.get("vision", {})
    if vis.get("kind") != "qwen3_vl" or int(vis.get("premerge", 0)) < int(layers):
        raise ValueError("the vision encoder lacks pre-merge outputs: export it with --premerge and attach it first")
    dst = os.path.join(model_dir, os.path.basename(rnpu))
    if os.path.abspath(dst) != os.path.abspath(rnpu):
        shutil.copyfile(rnpu, dst)
    digest = hashlib.sha256()
    with open(dst, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    m["mask"] = {"file": os.path.basename(rnpu), "image_size": int(image_size), "grid": int(grid),
                 "queries": int(queries), "layers": int(layers), "patch": 16,
                 "obj_token": int(special["<OBJ>"]),
                 "premerge_layers": list(vis.get("premerge_layers", []))}
    m.setdefault("files", {})[os.path.basename(rnpu)] = digest.hexdigest()
    with open(mpath, "w", encoding="utf-8") as f:
        json.dump(m, f, indent=1, ensure_ascii=False)
    return m["mask"]


# ---- inference adapter ---------------------------------------------------------
def _image_size(image: Any, width: int, height: int) -> tuple[int, int]:
    if width and height:
        return width, height
    if hasattr(image, "size"):
        return int(image.size[0]), int(image.size[1])
    path = getattr(image, "path", image)
    if isinstance(path, (str, os.PathLike)):
        from PIL import Image
        with Image.open(path) as im:
            return im.size
    import numpy as np
    a = np.asarray(image)
    if a.ndim == 3:
        return int(a.shape[1]), int(a.shape[0])
    raise ValueError("image has no size; pass width and height")



def _image_prefix_end(ids: Sequence[int]) -> int:
    """The length of the part of a prompt's ids that prompts on the same image(s) share: the
    system text and every image's rows, up to the end of the last image's run (0: no image)."""
    end = 0
    for i, t in enumerate(ids):
        if t < 0 and (i + 1 == len(ids) or ids[i + 1] != t):
            end = i + 1
    return end


def _mask_decoder(model, core: Optional[int] = None) -> Optional[MaskDecoder]:
    """The model's mask decoder, when it has one attached (model.json "mask"); cached on it."""
    spec = (getattr(model, "manifest", None) or {}).get("mask")
    if not spec:
        return None
    dec = getattr(model, "_wv_mask", None)
    if dec is None or getattr(model, "_wv_mask_path", None) != model.path:
        dec = MaskDecoder(model.path, spec, core=core)
        model._wv_mask, model._wv_mask_path = dec, model.path
    return dec


def _load_model(model: str, *, address_space_split: int = 0, npu_core: int = -1,
                vision_core: int = -1):
    """A converted model directory (or name) -> a loaded ``rcdl.llm.Model``."""
    import rcdl.llm as _llm
    return _llm.load(model, address_space_split=address_space_split, npu_core=npu_core,
                     vision_core=vision_core)


def run(
    model,
    image,
    *,
    task: str = "detection",
    query: str | Sequence[str] = "",
    reference_boxes: Sequence[Sequence[float]] | None = None,
    width: int = 0,
    height: int = 0,
    max_new_tokens: int = 4096,
    address_space_split: int = 0,
    npu_core: int = -1,
    vision_core: int = -1,
    decode_masks: bool = True,
    **generation_kwargs,
) -> VisualTaskResult:
    """Run one WeVisOne task on a loaded ``rcdl.llm.Model``.

    ``model`` is a model directory or an already-loaded ``Model``.  The image is
    passed as an image content part exactly like ``Model.chat`` expects, with the
    WeVisOne prompt as the text part; the reply is parsed rather than printed.

    For the pixel tasks (``segmentation``, ``matting``) on a model with a mask decoder
    attached (``wevisone.attach_mask``), the image is resized to the decoder's square
    pre-merge grid for the language model, the ``<OBJ>`` positions' hidden states are
    captured during the generation, and ``result.masks`` holds one float32 [H, W]
    probability map per ``obj_boxes`` entry (in the photo's own size).  Without a mask
    decoder the result carries the boxes and ``<OBJ>`` markers only.
    """
    if isinstance(model, str):
        model = _load_model(model, address_space_split=address_space_split, npu_core=npu_core,
                            vision_core=vision_core)
    if not hasattr(model, "chat"):
        raise TypeError("wevisone.run expects an rcdl.llm.Model (got %s)" % type(model).__name__)
    task = task.strip().lower()
    w, h = _image_size(image, width, height)
    prompt = build_prompt(task, query, reference_boxes=reference_boxes, image_size=(w, h))
    decoder = _mask_decoder(model, core=npu_core if npu_core >= 0 else None) if (
        decode_masks and task in PIXEL_TASKS) else None
    img_part = image
    if decoder is not None:
        side = decoder.side
        img_part = _resize_rgb(_load_rgb(image), side, side)
    content = [{"type": "image", "image": img_part}, {"type": "text", "text": prompt}]
    # The released checkpoint was trained with this exact assistant system message and greedy,
    # mildly-penalised decoding; RCDL applies the same so structured coordinates stay calibrated.
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": content}]
    generation_kwargs.setdefault("repetition_penalty", 1.05)
    generation_kwargs.setdefault("top_k", 50)
    generation_kwargs.setdefault("top_p", 0.95)
    ids = None
    if decoder is not None or hasattr(model, "chat_ids"):
        ids = model.chat_ids(messages)
        # Save the context after the image's rows: the next task on the same image resumes from
        # them and prefills only its own text prompt (the image rows are the bulk of a prefill).
        prefix = _image_prefix_end(ids)
        generation_kwargs.setdefault("save_at", prefix or model.system_length(messages, ids))
        generation_kwargs.setdefault("keep_at", model.turn_length(messages, ids))
    if decoder is None:
        response = model.chat(messages, max_new_tokens=max_new_tokens, **generation_kwargs)
        return parse_result(response, task, width=w, height=h, prompt=prompt)
    out = list(model.generate_ids(ids, max_new_tokens=max_new_tokens,
                                  capture_hidden=[decoder.obj_token], **generation_kwargs))
    text = model.decode(out)
    response = model.chat_format.parse_reply(text, enable_thinking=False, tools=None).get("content") or ""
    result = parse_result(response, task, width=w, height=h, prompt=prompt)
    key = next((t for t in ids if t < 0), None)
    pre = model._premerge.get(key) if key is not None else None
    if pre is None:
        result.warnings.append("no pre-merge features for the image; masks were not decoded")
        return result
    if tuple(pre.shape[2:]) != (decoder.grid, decoder.grid):
        result.warnings.append(f"pre-merge grid {tuple(pre.shape[2:])} does not match the decoder's "
                               f"{decoder.grid}; masks were not decoded")
        return result
    manifest = getattr(model, "manifest", None) or {}
    t_seg = [_unrotate_hidden(hidden, manifest)
             for token, hidden in model.last_hidden_captures if token == decoder.obj_token]
    count = min(len(result.obj_boxes), len(t_seg))
    if count:
        result.masks = decoder.decode(image, result.obj_boxes[:count], t_seg[:count], pre)
    elif result.obj_boxes or _OBJ.search(response):
        result.warnings.append("no <OBJ> hidden state was captured for the reply's boxes; masks were not decoded")
    return result


def _result_to_dict(result: VisualTaskResult) -> dict:
    return {
        "task": result.task,
        "rejected": result.rejected,
        "warnings": result.warnings,
        "count": result.count(),
        "objects": [
            {"label": o.label, "kind": o.kind, "normalized": o.normalized, "coords": o.coords,
             "has_obj": o.has_obj}
            for o in result.objects
        ],
        "obj_boxes": result.obj_boxes,
        "masks": [list(m.shape) for m in result.masks],
        "response": result.response,
    }


def _save_masks(masks: Sequence[Any], directory: str) -> list[str]:
    """Write each [H, W] probability map as an 8-bit PNG (0..255) into `directory`."""
    from PIL import Image
    os.makedirs(directory, exist_ok=True)
    paths = []
    for k, m in enumerate(masks):
        a = np.clip(np.asarray(m, dtype=np.float32), 0.0, 1.0)
        p = os.path.join(directory, f"mask_{k}.png")
        Image.fromarray(np.round(a * 255.0).astype(np.uint8)).save(p)
        paths.append(p)
    return paths


def main(argv=None) -> int:
    """Run one image through a WeVisOne task and print the structured result as JSON."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "attach-mask":
        ap = argparse.ArgumentParser(prog="wevisone attach-mask",
                                     description="add a compiled mask decoder to a converted WeVisOne-VL model")
        ap.add_argument("model_dir")
        ap.add_argument("rnpu")
        ap.add_argument("--grid", type=int, default=28, help="pre-merge grid the decoder was compiled for")
        ap.add_argument("--queries", type=int, default=8, help="boxes per call the decoder was compiled for")
        ap.add_argument("--image-size", type=int, default=1024)
        ap.add_argument("--layers", type=int, default=4)
        a = ap.parse_args(argv[1:])
        print(json.dumps(attach_mask(a.model_dir, a.rnpu, grid=a.grid, queries=a.queries,
                                     image_size=a.image_size, layers=a.layers)))
        return 0
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a converted rcdl model directory (or a model name)")
    ap.add_argument("--image", default="")
    ap.add_argument("--batch", default="", metavar="DIR",
                    help="process every image in DIR in one process, reusing the loaded NPU engines")
    ap.add_argument("--task", default="detection", choices=TASKS)
    ap.add_argument("--query", default="", help="label(s), one per line, or a phrase for referring / ocr_grounding")
    ap.add_argument("--reference-boxes", default="", help='pixel-space JSON boxes, e.g. "[[10,20,100,200]]"')
    ap.add_argument("--max-new-tokens", type=int, default=4096)
    ap.add_argument("--address-space-split", type=int, default=0,
                    help="layers at/after this index use a second NPU address space (for vision models)")
    ap.add_argument("--npu-core", type=int, default=-1, help="NPU core(s): -1 all, 0/1/2 one")
    ap.add_argument("--vision-core", type=int, default=-1, help="vision encoder NPU core: -1 all, 0/1/2 one")
    ap.add_argument("--masks", default="", metavar="DIR",
                    help="pixel tasks: write each probability map as an 8-bit PNG into DIR")
    ap.add_argument("--no-masks", action="store_true", help="pixel tasks: skip the mask decoder")
    args = ap.parse_args(argv)
    if bool(args.image) == bool(args.batch):
        ap.error("give exactly one of --image or --batch")
    reference_boxes = json.loads(args.reference_boxes) if args.reference_boxes else None
    kw = dict(task=args.task, query=args.query, reference_boxes=reference_boxes,
              max_new_tokens=args.max_new_tokens, address_space_split=args.address_space_split,
              npu_core=args.npu_core, vision_core=args.vision_core,
              decode_masks=not args.no_masks)
    if args.batch:
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
        paths = sorted(os.path.join(args.batch, f) for f in os.listdir(args.batch)
                       if f.lower().endswith(exts))
        if not paths:
            ap.error(f"no images in {args.batch}")
        # One loaded model for the whole directory: loading per image would pay the
        # engine's first-use setup again every time and defeat the image caches.
        model = _load_model(args.model, address_space_split=args.address_space_split,
                            npu_core=args.npu_core, vision_core=args.vision_core)
        for k in ("address_space_split", "npu_core", "vision_core"):
            kw.pop(k, None)
        for p in paths:
            result = run(model, p, **kw)
            out = {"image": os.path.basename(p), **_result_to_dict(result)}
            if args.masks and result.masks:
                out["mask_files"] = _save_masks(
                    result.masks, os.path.join(args.masks, os.path.splitext(os.path.basename(p))[0]))
            print(json.dumps(out, ensure_ascii=False))
        return 0
    result = run(args.model, args.image, **kw)
    out = _result_to_dict(result)
    if args.masks and result.masks:
        out["mask_files"] = _save_masks(result.masks, args.masks)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "TASKS",
    "PIXEL_TASKS",
    "VisualObject",
    "VisualTaskResult",
    "MaskDecoder",
    "build_prompt",
    "parse_objects",
    "parse_obj_boxes",
    "parse_result",
    "attach_mask",
    "run",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
