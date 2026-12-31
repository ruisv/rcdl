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

The pixel / alpha branch (`segmentation`, `matting`) is *not* produced here: RCDL does not
yet run WeVisOne's 9.6M-parameter mask decoder.  The parser still exposes ``obj_boxes``
(normalized xyxy) and the ``<OBJ>`` positions so a caller can run that decoder separately.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional, Sequence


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
    if not objects and not boxes:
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


def run(
    model,
    image,
    *,
    task: str = "detection",
    query: str | Sequence[str] = "",
    reference_boxes: Sequence[Sequence[float]] | None = None,
    width: int = 0,
    height: int = 0,
    max_new_tokens: int = 512,
    address_space_split: int = 0,
    npu_core: int = -1,
    **generation_kwargs,
) -> VisualTaskResult:
    """Run one WeVisOne task on a loaded ``rcdl.llm.Model``.

    ``model`` is a model directory or an already-loaded ``Model``.  The image is
    passed as an image content part exactly like ``Model.chat`` expects, with the
    WeVisOne prompt as the text part; the reply is parsed rather than printed.
    """
    if isinstance(model, str):
        import rcdl.llm as _llm
        model = _llm.load(model, address_space_split=address_space_split, npu_core=npu_core)
    if not hasattr(model, "chat"):
        raise TypeError("wevisone.run expects an rcdl.llm.Model (got %s)" % type(model).__name__)
    w, h = _image_size(image, width, height)
    prompt = build_prompt(task, query, reference_boxes=reference_boxes, image_size=(w, h))
    content = [{"type": "image", "image": image}, {"type": "text", "text": prompt}]
    # The released checkpoint was trained with this exact assistant system message and greedy,
    # mildly-penalised decoding; RCDL applies the same so structured coordinates stay calibrated.
    messages = [{"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": content}]
    generation_kwargs.setdefault("repetition_penalty", 1.05)
    generation_kwargs.setdefault("top_k", 50)
    generation_kwargs.setdefault("top_p", 0.95)
    response = model.chat(messages, max_new_tokens=max_new_tokens, **generation_kwargs)
    return parse_result(response, task, width=w, height=h, prompt=prompt)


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
        "response": result.response,
    }


def main(argv=None) -> int:
    """Run one image through a WeVisOne task and print the structured result as JSON."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True, help="a converted rcdl model directory (or a model name)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--task", default="detection", choices=TASKS)
    ap.add_argument("--query", default="", help="label(s), one per line, or a phrase for referring / ocr_grounding")
    ap.add_argument("--reference-boxes", default="", help='pixel-space JSON boxes, e.g. "[[10,20,100,200]]"')
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--address-space-split", type=int, default=0,
                    help="layers at/after this index use a second NPU address space (for vision models)")
    ap.add_argument("--npu-core", type=int, default=-1, help="NPU core(s): -1 all, 0/1/2 one")
    args = ap.parse_args(argv)
    reference_boxes = json.loads(args.reference_boxes) if args.reference_boxes else None
    result = run(
        args.model,
        args.image,
        task=args.task,
        query=args.query,
        reference_boxes=reference_boxes,
        max_new_tokens=args.max_new_tokens,
        address_space_split=args.address_space_split,
        npu_core=args.npu_core,
    )
    print(json.dumps(_result_to_dict(result), ensure_ascii=False, indent=2))
    return 0


__all__ = [
    "TASKS",
    "PIXEL_TASKS",
    "VisualObject",
    "VisualTaskResult",
    "build_prompt",
    "parse_objects",
    "parse_obj_boxes",
    "parse_result",
    "run",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())
